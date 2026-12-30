"""可安全返回给客户端的业务错误。"""
class ApplicationError(Exception):
    status_code = 500
    code = "APPLICATION_ERROR"
    message = "服务器内部错误"
