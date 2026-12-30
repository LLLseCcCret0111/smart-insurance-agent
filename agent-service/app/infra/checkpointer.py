from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

checkpointer_pool = AsyncConnectionPool(
    conninfo=settings.db.checkpoint_url,
    min_size=1,
    max_size=10,
    kwargs={
        'autocommit':True,
        'prepare_threshold':0,
        'row_factory':dict_row
    },
    open=False
)


async def init_checkpointer() -> AsyncPostgresSaver:
    """初始化checkpointer"""

    # 1-初始化连接池
    await checkpointer_pool.open()
    await checkpointer_pool.wait()

    # 2-创建checkpointer
    cp = AsyncPostgresSaver(checkpointer_pool)
    await cp.setup()
    logger.info("checkpointer初始化完成√")
    return cp


async def close_checkpointer() -> None:
    """关闭checkpointer"""
    await checkpointer_pool.close()
    logger.info("checkpointer已关闭√")

