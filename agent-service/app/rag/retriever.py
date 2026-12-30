"""按已发布构建版本检索父条款。"""
import asyncio
import re
from uuid import UUID

from sqlalchemy import select

from app.infra.database import AsyncSessionFactory
from app.rag.models import ParentChunk, RagPublication
from app.rag.repository import ParentChunkRepository


NUMBER_PATTERN = re.compile(r"第[一二三四五六七八九十百零〇0-9]+条|(?<![\d.])\d+(?:\.\d+)+(?![\d.])")


def clause_number(text: str) -> str | None:
    # 只从明确的条款编号提取，避免将年龄或金额当作编号。
    match = NUMBER_PATTERN.search(text)
    if not match:
        return None
    value = match.group(0)
    if not value.startswith("第"):
        return value
    raw = value[1:-1]
    if raw.isascii() and raw.isdigit():
        return f"第{int(raw)}条"
    digits = dict(zip("零一二三四五六七八九〇", (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0)))
    units = {"十": 10, "百": 100}
    total = current = 0
    for char in raw:
        if char in digits:
            current = digits[char]
        elif char in units:
            total += (current or 1) * units[char]
            current = 0
        elif char.isdigit():
            current = int(char)
    return f"第{total + current}条"


def clause_numbers(text: str) -> list[str]:
    numbers = []
    for match in NUMBER_PATTERN.finditer(text):
        value = match.group()
        if not value.startswith("第"):
            before, after = text[:match.start()].rstrip(), text[match.end():].lstrip()
            if before and not before.endswith(("第", "条款", "章节", "编号")) and not after.startswith(("条", "节", "款", "项")):
                continue
        numbers.append(clause_number(value))
    return list(dict.fromkeys(numbers))


def create_reranker(query: str):
    from pymilvus import Function, FunctionType
    return Function(
        name="dashscope_semantic_ranker", input_field_names=["text"],
        function_type=FunctionType.RERANK,
        params={"reranker": "model", "provider": "ali", "model_name": "gte-rerank-v2",
                "queries": [query], "max_client_batch_size": 128,
                "credential": "dashscope_apikey"},
    )


class ParentChunkRetrieve:
    def __init__(self, vectorstore_factory):
        self.vectorstore_factory = vectorstore_factory

    async def published_build(self, product_id: int) -> str | None:
        async with AsyncSessionFactory() as session:
            return await session.scalar(select(RagPublication.build_id).where(
                RagPublication.product_id == product_id))

    async def exact(self, product_id: int, build_id: str, number: str, k: int):
        async with AsyncSessionFactory() as session:
            rows = await session.scalars(select(ParentChunk).where(
                ParentChunk.product_id == product_id, ParentChunk.build_id == build_id,
                ParentChunk.clause_number == number).order_by(ParentChunk.id).limit(k))
            return list(rows.all())

    async def retrieve(self, query: str, product_id: int, k: int = 4,
                       *, build_id: str | None = None, mode: str = "rerank"):
        if product_id <= 0 or not 1 <= k <= 20 or mode not in {"dense", "bm25", "hybrid", "rerank"}:
            raise ValueError("产品、检索数量或模式无效")
        build_id = build_id or await self.published_build(product_id)
        if not build_id:
            return []
        build_id = str(UUID(build_id))
        store = await asyncio.to_thread(self.vectorstore_factory)
        expr = f'product_id == {product_id} and build_id == "{build_id}"'
        if mode in {"hybrid", "rerank"}:
            # 多向量集合使用 dense + sparse 的 hybrid_search。
            options = {"reranker": create_reranker(query)} if mode == "rerank" else {"ranker_type": "rrf", "ranker_params": {"k": 60}}
            docs = await store.asimilarity_search(query=query, k=k * 3, fetch_k=max(20, k * 3),
                                                  expr=expr, **options)
            ids = [d.metadata.get("parent_id") for d in docs]
        else:
            if mode == "dense":
                embedding = store.embedding_func
                if isinstance(embedding, list):
                    embedding = embedding[0]
                data = await embedding.aembed_query(query)
                field = "dense"
            else:
                data, field = query, "sparse"
            rows = await asyncio.to_thread(store.client.search, collection_name=store.collection_name,
                data=[data], anns_field=field, filter=expr, limit=k * 3,
                output_fields=["parent_id"])
            ids = [row["entity"].get("parent_id") for row in rows[0]] if rows else []
        valid = []
        for value in ids:
            try:
                value = UUID(str(value))
            except (ValueError, TypeError, AttributeError):
                continue
            if value not in valid:
                valid.append(value)
        if not valid:
            return []
        async with AsyncSessionFactory() as session:
            chunks = await ParentChunkRepository(session).find_parent_by_id(valid, product_id, build_id)
        by_id = {c.id: c for c in chunks}
        return [by_id[i] for i in valid if i in by_id][:k]

