from fastapi import APIRouter,Request,Response,status,Header,Depends
from app.agents.chat.service import ChatService
from typing import Annotated
from sqlalchemy.ext.asyncio import AsyncSession
from app.infra.database import get_session
from app.infra.auth import get_current_user_id
from .scemas import ChatRequest
from fastapi.sse import EventSourceResponse,ServerSentEvent
router = APIRouter(prefix='/api/v1/chat',tags=['与AI对话接口'])


def get_service(request:Request,session:AsyncSession = Depends(get_session))->ChatService:
    agent = request.app.state.agent
    return ChatService(session,agent)

async def authorized_service(
    request: ChatRequest,
    user_id: Annotated[int, Depends(get_current_user_id)],
    service: ChatService = Depends(get_service),
) -> ChatService:
    await service.authorize(user_id, request)
    return service

@router.post('',response_class=EventSourceResponse)
async def chat(request:ChatRequest,
               user_id:Annotated[int,Depends(get_current_user_id)],
               service:ChatService = Depends(authorized_service)):
    async for event in service.chat_stream(user_id, request):
        yield event

