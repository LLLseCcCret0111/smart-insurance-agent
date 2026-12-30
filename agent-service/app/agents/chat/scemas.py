from uuid import UUID
from pydantic import BaseModel, Field, model_validator


class ChatRequest(BaseModel):
    thread_id: UUID
    message: str = Field(default="", max_length=8000)
    confirmation_id: UUID | None = None

    @model_validator(mode="after")
    def require_input(self):
        if not self.message.strip() and not self.confirmation_id:
            raise ValueError("需要消息或确认编号")
        return self

