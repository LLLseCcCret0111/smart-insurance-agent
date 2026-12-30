## 组装工作管线
from pathlib import Path
from typing import Any
from uuid import uuid4
import asyncio
import hashlib
import re
from pypdf import PdfReader

from langchain_deepseek import ChatDeepSeek
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter,MarkdownHeaderTextSplitter
from mineru import MinerU
from langchain_milvus import Milvus,BM25BuiltInFunction

from app.core.config import settings, APP_ROOT
from app.infra.database import AsyncSessionFactory
from app.modules.product.models import Product
from app.rag.models import ParentChunk, RagBuild, RagPublication
from app.rag.retriever import clause_number
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy import update
from app.rag.repository import ParentChunkRepository
from app.core.logging import get_logger
logger = get_logger(__name__)


def normalized_markdown(text: str) -> str:
    # 仅忽略常见排版符号。正文有变化时保留解析原文。
    text = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", text)
    text = re.sub(r"(?m)^\s*\|?\s*:?-{3,}[-:|\s]*$", "", text)
    return re.sub(r"[\s*|_]", "", text)


def verified_markdown(original: str, optimized: str) -> str:
    if isinstance(optimized, str) and normalized_markdown(original) == normalized_markdown(optimized):
        return optimized
    logger.warning("条款整理结果与解析原文不一致，使用解析原文")
    return original


def pdf_page_texts(path: Path) -> list[str]:
    try:
        return [normalized_markdown(page.extract_text() or "") for page in PdfReader(path).pages]
    except Exception:
        logger.warning("PDF 页码提取失败，保留空页码")
        return []


def page_for_section(content: str, pages: list[str]) -> int | None:
    anchor = normalized_markdown(content)[:32]
    if len(anchor) < 24:
        return None
    matches = [i for i, page in enumerate(pages, 1) if anchor in page]
    return matches[0] if len(matches) == 1 else None

MARKDOWN_OPTIMIZATION_PROMPT = """
下面这份 Markdown 文档是从保险条款 PDF 解析得来，由于 PDF 中的各个小节是以表格形式存在，所以解析时出现错乱。你分析内容，帮我转为格式正确的 Markdown，特别是标题编号要正确。
- 标题等级要从 1 级标题开始，逐层增加，目录和文档名不计入标题等级。
- 输出结果中不要包含正文开始之前的部分。
- 输出结果只包含 Markdown 正文，不要解释或代码围栏。
- 不要修改保险条款。
""".strip()


class RAGPipeline:
    def __init__(self,vectorstore:Milvus):
        self._mineru  = MinerU(settings.rag.mineru_token)
        self._model = ChatDeepSeek(model=settings.llm.chat_model, api_key=settings.llm.api_key,
                                   extra_body={'thinking': {"type": 'disabled'}}, max_tokens=10000,
                                   timeout=40, max_retries=0)
        self._markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[
                ("#",'h1'),
                ("##",'h2'),
                ("###",'h3'),
                ('####','h4')
            ],
        )
        self._children_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", "。", "；", ";", "，", ","],
            keep_separator="end",
        )
        self._vector_store = vectorstore
        logger.info("RAG pipeline 初始化完成！！！")


    async def ingest(self,product:Product, on_progress=None):
        build_id = str(uuid4())
        if on_progress:
            await on_progress("hashing", 5, build_id)
        path = self._source_path(product)
        source_hash = await asyncio.to_thread(lambda: hashlib.sha256(path.read_bytes()).hexdigest())
        async with AsyncSessionFactory.begin() as session:
            session.add(RagBuild(id=build_id, product_id=product.id, status="building",
                                 source_sha256=source_hash, document_name=path.name))
        try:
            if on_progress:
                await on_progress("parsing", 15, build_id)
            markdown = await asyncio.to_thread(self._parse_and_optimizer, product)
            if source_hash != await asyncio.to_thread(lambda: hashlib.sha256(path.read_bytes()).hexdigest()):
                raise RuntimeError("条款文件在构建期间发生变化")
            pages = await asyncio.to_thread(pdf_page_texts, path)
            if on_progress:
                await on_progress("splitting", 40, build_id)
            parents, children = self._spliter(markdown, product, build_id, pages)
            if not parents or not children:
                raise ValueError("条款切分结果为空")
            # 先持久化父块，在线查询仍指向旧版本。
            async with AsyncSessionFactory.begin() as session:
                session.add_all(parents)
            if on_progress:
                await on_progress("indexing", 60, build_id)
            await asyncio.to_thread(self._vector_store.add_documents, children)
            expr = f'product_id == {product.id} and build_id == "{build_id}"'
            count = await asyncio.to_thread(
                self._vector_store.client.query,
                collection_name=self._vector_store.collection_name,
                filter=expr, output_fields=["count(*)"], consistency_level="Strong",
            )
            if not count or count[0]["count(*)"] != len(children):
                raise RuntimeError("向量子块数量校验失败")
            if on_progress:
                await on_progress("publishing", 90, build_id)
            async with AsyncSessionFactory.begin() as session:
                stmt = insert(RagPublication).values(product_id=product.id, build_id=build_id)
                await session.execute(stmt.on_conflict_do_update(
                    index_elements=[RagPublication.product_id], set_={"build_id": build_id}
                ))
                await session.execute(update(RagBuild).where(RagBuild.id == build_id).values(status="published"))
            return build_id
        except Exception:
            async with AsyncSessionFactory.begin() as session:
                await session.execute(update(RagBuild).where(RagBuild.id == build_id).values(status="failed"))
            raise


    def _spliter(self, markdown, product, build_id, pages=None) -> tuple[list[ParentChunk], list[Document]]:
        sections = self._markdown_splitter.split_text(markdown)
        ## 定义两个容器-保存子，父块
        parent_chunks: list[ParentChunk] = []
        children_chunks: list[Document] = []
        ## 处理父块和子块
        for section in sections:
            ## 父块
            ## 1-生成章节路径
            section_path = list(section.metadata.values())
            ## 2-组织parent_chunk
            parent = ParentChunk(
                id=uuid4(),
                product_id=product.id,
                build_id=build_id,
                content=section.page_content,
                clause_name=product.clause_name,
                section_path=section_path,
                clause_number=next((n for h in reversed(section_path) if (n := clause_number(h))), None),
                source_page=page_for_section(section.page_content, pages or []),
            )
            parent_chunks.append(parent)

            ## 子块
            ## 元数据
            section.metadata = {
                'product_id': product.id,
                'parent_id': str(parent.id),
                'build_id': build_id
            }
            ## 切分section，生成child的Document列表，并且沿用section的metadata
            children = self._children_splitter.split_documents([section])
            ## 拼接信息
            section_path_header = '\n'.join(section_path) + '\n'
            for i in children:
                i.page_content = section_path_header + i.page_content

            children_chunks.extend(children)

        return parent_chunks,children_chunks


    @staticmethod
    def _source_path(product: Product):
        return APP_ROOT / "app" / "data" / "raw" / "kb" / Path(product.clause_name).name

    def _parse_and_optimizer(self, product:Product):
        result = self._mineru.extract(str(self._source_path(product)), timeout=300)
        response = self._model.invoke([
            {'role': 'system', 'content': MARKDOWN_OPTIMIZATION_PROMPT},
            {'role': 'user', 'content': result.markdown}
        ])
        return verified_markdown(result.markdown, response.content)

    def close(self):
        self._mineru.close()
