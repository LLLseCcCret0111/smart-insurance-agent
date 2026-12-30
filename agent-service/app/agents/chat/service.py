import asyncio

from fastapi.sse import ServerSentEvent
from langchain_core.messages import HumanMessage
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.schemas import InsuranceAgentContext
from app.agents.chat.scemas import ChatRequest
from app.infra.database import AsyncSessionFactory
from app.infra.thread_lock import try_lock_thread
from app.infra.observability import request_scope, AgentMetrics
from app.infra.reliability import DependencyUnavailable
from app.core.logging import get_logger
from app.modules.chat_thread.exceptions import ChatThreadNotFoundError
from app.modules.chat_thread.repository import ChatThreadRepository

logger = get_logger(__name__)


class ChatService:
    def __init__(self, session: AsyncSession, agent):
        self.session = session
        self.agent = agent
        self.repository = ChatThreadRepository(session, agent)

    async def authorize(self, user_id: int, request: ChatRequest):
        if not await self.repository.change_title(request.thread_id, user_id):
            raise ChatThreadNotFoundError()

    async def chat_stream(self, user_id: int, request: ChatRequest):
        with request_scope(request.thread_id) as request_id:
            yield ServerSentEvent(data={"request_id": request_id}, event="request")
            try:
                async with asyncio.timeout(120):
                    async for event in self._stream(user_id, request):
                        yield event
            except (TimeoutError, DependencyUnavailable):
                logger.warning("聊天依赖超时", request_id=request_id)
                yield ServerSentEvent(data={"code": "DEPENDENCY_UNAVAILABLE", "message": "服务响应超时，请稍后重试。",
                                           "request_id": request_id}, event="error")
            except SQLAlchemyError:
                logger.warning("聊天数据库操作失败", request_id=request_id)
                yield ServerSentEvent(data={"code": "DATABASE_ERROR", "message": "数据服务暂时不可用，请稍后重试。",
                                           "request_id": request_id}, event="error")
            except Exception as exc:
                logger.warning("聊天处理失败", request_id=request_id, error_type=type(exc).__name__)
                yield ServerSentEvent(data={"code": "CHAT_ERROR", "message": "请求未能完成，请稍后重试。",
                                           "request_id": request_id}, event="error")

    async def _stream(self, user_id: int, request: ChatRequest):
        # PostgreSQL 事务级锁跨进程生效，断开连接时随事务释放。
        async with AsyncSessionFactory() as lock_session:
            locked = await try_lock_thread(lock_session, request.thread_id)
            if not locked:
                yield ServerSentEvent(data="当前会话正在处理请求，请稍后重试。", event="error")
                return
            try:
                repository = ChatThreadRepository(lock_session, self.agent)
                if not await repository.change_title(request.thread_id, user_id):
                    yield ServerSentEvent(data="会话不存在或无权访问。", event="error")
                    return
                inputs = {
                    "messages": [HumanMessage(content=request.message or "确认保存方案")],
                    "confirmation_id": str(request.confirmation_id) if request.confirmation_id else None,
                }
                config = {"configurable": {"thread_id": str(request.thread_id)},
                          "callbacks": [AgentMetrics()], "recursion_limit": 30}
                async for mode, data in self.agent.astream(
                    inputs, config=config, context=InsuranceAgentContext(user_id=user_id),
                    stream_mode=["custom", "updates"],
                ):
                    if mode == "custom" and isinstance(data, dict) and data.get("text"):
                        yield ServerSentEvent(data=data["text"], event="message")
                    elif mode == "updates":
                        for node in ("social", "ask_profile", "recommend", "confirm", "ask_product", "clause_qa",
                                     "clarify", "unavailable", "compare", "plan_query", "plan_modify", "unrelated", "explain", "rag_test"):
                            if node in data:
                                if node in ("clause_qa", "compare", "explain", "recommend", "rag_test") and data[node].get("sources"):
                                    yield ServerSentEvent(data=data[node]["sources"], event="sources")
                                for message in data[node].get("messages", []):
                                    if message.text:
                                        yield ServerSentEvent(data=message.text, event="message")
                                if node in ("recommend", "plan_modify") and data[node].get("pending"):
                                    yield ServerSentEvent(data=data[node]["pending"], event="confirmation")
                yield ServerSentEvent(data="END", event="done")
            finally:
                await lock_session.rollback()

