from collections.abc import AsyncGenerator
from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
    AsyncEngine
)

from app.core.config import settings
from app.core.logging import get_logger
logger = get_logger(__name__)

# 1-配置数据库连接地址
if not settings.db or not settings.db.url:
    raise RuntimeError('db.url未配置，初始化数据库失败！')

DATABASE_URL  =settings.db.url

# 2-创建异步数据库引擎
engine: AsyncEngine = create_async_engine(
    DATABASE_URL,
    hide_parameters=True,
    echo=settings.db.echo,                          # 是否打印sql语句
    pool_size = settings.db.pool_size,              # 连接池大小
    max_overflow  =settings.db.max_overflow,        # 连接池最大溢出数
    pool_timeout=settings.db.pool_timeout,  # 获取连接的最长等待时间，单位：秒
    pool_recycle = settings.db.pool_recycle,        # 连接池回收时间
    pool_pre_ping  =True                            # 从连接池取出连接时，先检查连接是否有效

)

# 3-创建异步 Session 工厂
AsyncSessionFactory = async_sessionmaker(
    bind = engine,
    autoflush=False,            # 执行查询前不自动flush
    expire_on_commit=False,     # commit后保留 ORM 对象中的属性值
)

# 4-获取Session的函数
async def get_session() -> AsyncGenerator[AsyncSession,None]:
    """ 为每个FastApi请求创建独立的 AsyncSession 适用于依赖注入"""
    async with AsyncSessionFactory() as session:
        yield session

# 5-释放数据库连接池
async def close_database():
    """ 释放数据库连接池中的连接-应在应用关闭时调用"""
    await engine.dispose()
    logger.info('数据库连接池已关闭')

# 6-数据库健康检查
async def check_database():
    """ 测试数据库连接是否正常-应在应用启动时调用"""
    async with engine.connect() as connection:
        await connection.execute(text("SELECT 1"))
    logger.info('数据库连接池初始化成功！')

