## 数据库增删改查
from langgraph.graph.state import CompiledStateGraph
from pydantic.v1 import UUID4

from .models import ChatThread
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

class ChatThreadRepository:
    def __init__(self,session:AsyncSession,agent: CompiledStateGraph,):
        self.session = session
        self.agent = agent

    ## 创建会话
    async def add(self,chat_thread:ChatThread):
        self.session.add(chat_thread)


    ## 查询当前用户的会话历史
    async def list_by_user_id(self,user_id:int):
        res = await self.session.scalars(
            select(ChatThread).where(ChatThread.user_id==user_id)
            .order_by(ChatThread.updated_at.desc(),
                      ChatThread.created_at.desc())
        )
        return list(res.all())


    ## 更改会话标题 - repository 只负责增删改查-所以更新操作放到service层
    ## 这个函数只是验证了当前会话是否属于当前用户
    async def change_title(self,
                           chat_thread_id:UUID4,
                           user_id:int
                           ) -> ChatThread | None:
        res = await self.session.scalar(
            select(ChatThread)
            .where(ChatThread.id == chat_thread_id,
                   ChatThread.user_id==user_id)
        )
        return res


    ## 删除会话
    async def delete(self,chat_thread:ChatThread):
        await self.session.delete(chat_thread)


