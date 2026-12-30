from sqlalchemy import select,update,delete
from sqlalchemy.ext.asyncio import AsyncSession
from app.modules.product.models import Product
from decimal import Decimal

class ProductRepository:
    def __init__(self,session:AsyncSession):
        self.session = session


    async def find_by_category(self,category:str|None=None) -> list[Product]:
        # 1-组装查询条件
        # 1.1-默认只查询状态为"active"的产品
        conditions =  [Product.status =='active']
        # 1.2-如果有category，则添加category过滤
        if category:
            conditions.append(Product.category == category)

        # 2-查询产品列表
        products = await self.session.scalars(
            select(Product)
            .where(*conditions)
            .order_by(Product.id.asc())
        )

        return products.all()


    async def find_limited_by_category(
            self,
            category,
            premium_min:Decimal | None,
            limit : int
    ) -> list[Product]:
        conditions = [
            Product.status =='active',
            Product.category ==category,
        ]
        if premium_min:
            conditions.append(Product.min_premium < premium_min)

        products = await self.session.scalars(
            select(Product)
            .where(*conditions)
            .order_by(
                Product.min_premium.asc().nullslast(),
                Product.id.asc()
            )
            .limit(limit)

        )
        return products.all()
