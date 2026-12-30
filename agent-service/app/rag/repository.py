from sqlalchemy import delete,select
from sqlalchemy.ext.asyncio import AsyncSession

from app.rag.models import ParentChunk

class ParentChunkRepository:
    def __init__(self,session:AsyncSession):
        self.session = session


    ## 删库
    async def delete_by_product_id(self,product_id:int):
        stmt = delete(ParentChunk).where(ParentChunk.product_id == product_id)
        await self.session.execute(stmt)


    ## 入库
    def add_all(self,parent_chunk:list[ParentChunk]):
        self.session.add_all(parent_chunk)


    ## 根据parent_id 查询父块
    async def find_parent_by_id(self,parent_ids, product_id, build_id) -> list[ParentChunk]:
        result = await self.session.scalars(
            select(ParentChunk).where(ParentChunk.id.in_(parent_ids),
                ParentChunk.product_id == product_id, ParentChunk.build_id == build_id)
        )
        return result.all()
