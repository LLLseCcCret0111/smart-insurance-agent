from app.common.errors import ApplicationError

## 与chat_thread模块有关的异常类


## 基类
class ChatThreadErrorBase(ApplicationError):
    status_code:int = 500
    code:str = 'APPLICATION_ERROR'
    message:str = "服务器内部错误"

class ChatThreadNotFoundError(ChatThreadErrorBase):
    status_code:int = 404
    code:str = 'CHAT_THREAD_NOT_FOUND'
    message:str = "当前会话不存在或不属于当前用户"

class ChatThreadBusyError(ChatThreadErrorBase):
    status_code = 409
    code = "CHAT_THREAD_BUSY"
    message = "当前会话正在处理请求，请稍后重试"

