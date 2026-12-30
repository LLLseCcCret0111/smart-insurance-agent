from decimal import Decimal
from typing import Literal
from fastapi.encoders import jsonable_encoder
from langchain_core.tools import tool

from app.infra.database import AsyncSessionFactory
from app.modules.product.services import ProductService
from app.infra.observability import cached_read


@tool(parse_docstring=True)
async def query_candidate_product(
    categories: list[Literal["medical", "critical_illness", "life", "accident"]],
    premium_min: Decimal | None = None,
    limit_per_category: int = 5,
):
    """按险种查询有效产品。最低保费仅用于初筛，不能作为个人实际报价。

    Args:
        categories: 需要查询的险种。
        premium_min: 可选的产品最低保费上限。
        limit_per_category: 每类最多返回数量。
    """
    if not 1 <= limit_per_category <= 20 or (premium_min is not None and premium_min < 0):
        raise ValueError("查询条件超出范围")
    async def read():
        async with AsyncSessionFactory() as session:
            products = await ProductService(session).list_candidates(categories, premium_min, limit_per_category)
            return jsonable_encoder(products)
    return await cached_read("query_candidate_product", [sorted(set(categories)), premium_min, limit_per_category], read)


@tool
async def query_product_clause(query: str, product_id: int, k: int = 4) -> str:
    """查询已明确产品的保险条款，回答具体保障、等待期和免责问题时使用。

    Args:
        query: 用户的具体条款问题。
        product_id: 已确认的产品 ID。
        k: 返回的候选子块数量。
    """
    from app.rag import retriever
    chunks = await cached_read("query_product_clause", [query, product_id, k],
                               lambda: retriever.retrieve(query=query, product_id=product_id, k=k))
    if not chunks:
        return "没有查询到相关保险条款，请说明证据不足。"
    return "\n\n".join(
        f"章节：{' > '.join(chunk.section_path)}\n来源：{chunk.clause_name}\n内容：{chunk.content}"
        for chunk in chunks
    )

