## 业务逻辑层，处理业务逻辑
from uuid import UUID

from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph.state import CompiledStateGraph
from pydantic.v1 import UUID4
from app.modules.chat_thread.schemas import ChatHistoryResponse,ChatMessageResponse
from .models import ChatThread
from .repository import ChatThreadRepository
from sqlalchemy.ext.asyncio import AsyncSession
from .exceptions import *
from app.infra.thread_lock import try_lock_thread
class ChatThreadService:
    def __init__(self,session:AsyncSession,agent: CompiledStateGraph,):
        self.session = session
        self.repository = ChatThreadRepository(session,agent)
        self.agent = agent

    async def add(self,user_id,title):
        async with self.session.begin():
            chat_thread=ChatThread(user_id=user_id,title=title)
            await self.repository.add(chat_thread)
            return chat_thread

    async def list_by_user_id(self,user_id:int):
        return await self.repository.list_by_user_id(user_id)


    async def change_title(self,
                           chat_thread_id:UUID4,
                           user_id:int,
                           title:str
                           )->ChatThread | None:
        async with self.session.begin():
            res = await self.repository.change_title(chat_thread_id=chat_thread_id,user_id=user_id)
            if not res:
                raise ChatThreadNotFoundError

            res.title = title
            await self.session.flush()
            await self.session.refresh(res)

        return res


    async def delete(self,chat_thread_id:UUID4,user_id:int):
        async with self.session.begin():
            if not await try_lock_thread(self.session, chat_thread_id):
                raise ChatThreadBusyError()
            res = await self.repository.change_title(chat_thread_id,user_id)
            if not res:
                raise ChatThreadNotFoundError

            await self.repository.delete(res)
            await self.agent.checkpointer.adelete_thread(str(chat_thread_id))
            # await self.repository.delete()

    ## 查询会话历史
    async def get_history(self,user_id:int,thread_id:UUID4 | UUID) -> ChatHistoryResponse:
        # 1-判断当前会话是否属于当前用户
        res = await self.repository.change_title(thread_id,user_id)
        if not res:
            raise ChatThreadNotFoundError()

        config = {"configurable":{'thread_id':str(thread_id)}}
        history = await self.agent.aget_state(config)

        messages = []
        for msg in history.values.get('messages',[]):
            if isinstance(msg,HumanMessage):
                role = 'user'
            elif isinstance(msg,AIMessage):
                role = 'assistant'
            else:
                continue

            if msg.text:
                messages.append(ChatMessageResponse(role=role,content = msg.text))

        pending = history.values.get("pending")
        interrupt = None
        if pending and pending.get("id") and pending.get("plan") and history.values.get("confirmed_id") != pending["id"]:
            interrupt = {"confirmationId": pending["id"], "plan": pending["plan"],
                         "confirm_info": "确认保存保险方案", "action": ["approve", "reject"]}
        return ChatHistoryResponse(
            thread_id=thread_id,
            messages=messages, interrupt=interrupt,
        )

