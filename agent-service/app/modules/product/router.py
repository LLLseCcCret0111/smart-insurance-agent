from fastapi import APIRouter
from fastapi.params import Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession
from decimal import Decimal
from typing import Annotated
from app.infra.database import get_session
from app.modules.product.schemas import ProductResponse
from app.modules.product.services import ProductService

router = APIRouter(prefix='/api/v1/products',tags = ['products'])

# 抽取公共函数-来生成service
def get_product_services(session:AsyncSession = Depends(get_session)):
    service = ProductService(session)
    yield service

## 接口1--查询产品列表
@router.get('',response_model=list[ProductResponse])
async def list_products(category: str | None = None,
                        service:ProductService = Depends(get_product_services)):
    return await service.list_products(category)

## 接口2--查询候选产品接口
@router.get('/candidates',response_model=list[ProductResponse])
async def list_candidates(
        categories: list[str] = Query(min_length=1),
        premium_min: Decimal | None = None,
        limit_per_category: int = 5,
        service:ProductService = Depends(get_product_services)
) -> list[ProductResponse]:
    res  = await service.list_candidates(
        categories=categories,
        premium_min=premium_min,
        limit_per_category=limit_per_category,
    )
    return res
