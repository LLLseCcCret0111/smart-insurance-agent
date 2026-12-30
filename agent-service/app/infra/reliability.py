"""仅对可安全重复的读取操作应用超时与退避。"""
import asyncio
import random
import httpx
from sqlalchemy.exc import DisconnectionError

from app.core.logging import get_logger

logger = get_logger(__name__)


class DependencyUnavailable(RuntimeError):
    def __init__(self, dependency: str):
        self.dependency = dependency
        super().__init__(f"{dependency} 暂时不可用")


async def safe_read(operation, *, dependency: str, timeout: float, attempts: int = 1):
    if not 1 <= attempts <= 3 or timeout <= 0:
        raise ValueError("无效的超时或重试次数")
    for attempt in range(attempts):
        try:
            async with asyncio.timeout(timeout):
                return await operation()
        except (TimeoutError, ConnectionError, httpx.TransportError, DisconnectionError) as exc:
            if attempt + 1 == attempts:
                raise DependencyUnavailable(dependency) from exc
            await asyncio.sleep(min(0.2 * 2 ** attempt + random.random() * 0.1, 2))
    raise AssertionError("unreachable")

