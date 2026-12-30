from IPython.utils.timing import timings_out
from pydantic import UUID4
from fastapi import status,Response,Request
from .service import ChatThreadService
from app.infra.database import get_session
from app.infra.auth import get_current_user_id
from fastapi import Depends,APIRouter,Header
from sqlalchemy.ext.asyncio import AsyncSession
from typing import Annotated
from .schemas import *

router = APIRouter(prefix='/api/v1/chat-threads',tags=['会话管理的接口'])

def get_service(request:Request,session:AsyncSession = Depends(get_session)):
    return ChatThreadService(session,request.app.state.agent)

## 接口1：创建会话
@router.post("",response_model=ChatThreadResponse)
async def create_chat_thread(
        request:ChatThreadRequest,
        user_id:Annotated[int,Depends(get_current_user_id)],
        service:ChatThreadService = Depends(get_service)
):
    """创建会话"""
    return await service.add(user_id=user_id,title=request.title)

## 接口2：根据用户ID查询会话列表
@router.get('',response_model=list[ChatThreadResponse])
async def list_by_user_id(
        # request:ChatThreadRequest,
        user_id:Annotated[int,Depends(get_current_user_id)],
        service:ChatThreadService = Depends(get_service)
):
    """根据用户ID列表会话"""
    return await service.list_by_user_id(user_id=user_id)


## 接口3-重命名会话
@router.patch('/{thread_id}',response_model=ChatThreadResponse)
async def change_title(
        thread_id:UUID4,
        user_id:Annotated[int,Depends(get_current_user_id)],
        request:ChatThreadRequest,
        service:ChatThreadService = Depends(get_service)
):
    return await service.change_title(chat_thread_id=thread_id,user_id=user_id,title=request.title)


## 接口4-删除会话
@router.delete('/{thread_id}',status_code=status.HTTP_204_NO_CONTENT)
async def delete(
        thread_id:UUID4,
        user_id:Annotated[int,Depends(get_current_user_id)],
        service:ChatThreadService = Depends(get_service)
) -> Response:
    await  service.delete(chat_thread_id=thread_id,user_id=user_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


## 接口4-查询与ai的历史对话记录
@router.get('/{thread_id}/messages',response_model=ChatHistoryResponse)
async def get_history(
        user_id:Annotated[int,Depends(get_current_user_id)],
        thread_id:UUID,
        service : ChatThreadService = Depends(get_service)

):
    return await service.get_history(user_id, thread_id)
