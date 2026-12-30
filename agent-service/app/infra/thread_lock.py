from hashlib import sha256
from uuid import UUID
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession


async def try_lock_thread(session: AsyncSession, thread_id: UUID) -> bool:
    """事务结束时 PostgreSQL 自动释放锁。"""
    key = int.from_bytes(sha256(str(thread_id).encode()).digest()[:8], "big", signed=True)
    return bool(await session.scalar(text("SELECT pg_try_advisory_xact_lock(:key)"), {"key": key}))
