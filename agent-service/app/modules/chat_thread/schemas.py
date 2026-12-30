##　后端和前端的-请求-响应类

from datetime import timedelta,datetime
from typing import Literal

from uuid import UUID
from pydantic import BaseModel, Field, field_validator, UUID4


class ChatThreadRequest(BaseModel):
    """创建会话请求"""

    title:str = Field(description="会话标题",max_length=200,min_length=1)

    @field_validator('title',mode='before')
    @classmethod
    def normalize_title(cls,value:str) -> str:
        return value.strip()

class ChatThreadResponse(BaseModel):
    """创建会话响应类"""

    id:UUID
    title:str
    created_at:datetime
    updated_at:datetime


class ChatMessageResponse(BaseModel):
    """会话消息响应类"""
    role:Literal['user','assistant','system']
    content:str

class ChatHistoryResponse(BaseModel):
    """会话历史响应类"""
    thread_id:UUID
    messages:list[ChatMessageResponse]
    interrupt: dict | None = None
