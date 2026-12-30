
from fastapi import Request
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import sys
from app.infra.checkpointer import init_checkpointer,close_checkpointer
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError
from app.common.errors import ApplicationError
from app.infra.observability import request_id_var
from app.core.config import settings
from app.core.logging import configure_logging, get_logger
from app.infra.observability import RequestIdMiddleware
import uvicorn
from contextlib import asynccontextmanager
from app.modules.product.router import router as product_router
from app.modules.chat_thread.router import router as chat_thread_router
from app.modules.chat_thread.exceptions import *
from app.agents.insurance_advisor import init_insurance_agents
from app.agents.chat.router import router as chat_router
from app.modules.account.router import router as account_router
from app.modules.insurance_plan.router import router as insurance_plan_router
# 初始化日志系统
configure_logging(settings.logging.level)
logger = get_logger(__name__)


# 生命周期管理(预留)
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f'【{settings.app.name}】应用启动中')
    from app.infra.database import check_database,close_database
    from app.rag import close_rag
    try:
        await check_database()

        checkpointer = await init_checkpointer()

        app.state.agent = init_insurance_agents(checkpointer)
        # print("app.state", app.state)
        yield
    finally:
        logger.info(f'【{settings.app.name}】应用关闭中')
        await close_rag()
        await close_checkpointer()
        await close_database()

app = FastAPI(
    title=settings.app.name,
    debug=settings.app.debug,
    lifespan=lifespan
)
app.add_middleware(RequestIdMiddleware)

# CORS配置，解决跨域问题
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health", summary="健康检测接口")
async def health_check() -> dict[str, str]:
    logger.info("执行健康检查")
    return {"status": "ok"}

app.include_router(product_router)
app.include_router(account_router)
app.include_router(insurance_plan_router)

app.include_router(chat_thread_router)

app.include_router(chat_router)

# 统一异常处理
@app.exception_handler(ApplicationError)
async def handle_exception(request: Request, exc: ApplicationError) -> JSONResponse:
    logger.warning("业务请求失败", code=exc.code, request_id=request_id_var.get())
    return JSONResponse(
        status_code=exc.status_code,
        content={"code": exc.code, "message": exc.message, "request_id": request_id_var.get()}
    )


@app.exception_handler(SQLAlchemyError)
async def handle_database_error(request: Request, exc: SQLAlchemyError) -> JSONResponse:
    logger.warning("数据库请求失败", error_type=type(exc).__name__, request_id=request_id_var.get())
    return JSONResponse(status_code=503, content={"code": "DATABASE_ERROR",
        "message": "数据服务暂时不可用，请稍后重试。", "request_id": request_id_var.get()})
if __name__ == "__main__":
    # print("🥰🥰🥰🥰🥰", __name__, "🤣🤣🤣🤣")
    uvicorn.run(
        "app.main:app",
        host=settings.app.host,
        port=settings.app.port,
        reload=False,
        loop="app.infra.event_loop:selector_loop_factory" if sys.platform == "win32" else "auto",
    )
