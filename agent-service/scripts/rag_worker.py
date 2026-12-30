"""独立工作进程，处理 PostgreSQL 入库队列。"""
import argparse
import asyncio
from app.rag.jobs import run_once, status
from app.infra.database import close_database
from app.core.logging import configure_logging
from app.core.config import settings
from app.core.logging import get_logger
from app.rag import close_rag

logger = get_logger(__name__)


async def main(args):
    try:
        if args.status:
            import json
            print(json.dumps(await status(None if args.status == "all" else args.status),
                             ensure_ascii=False, indent=2))
            return
        delay = 1
        while True:
            try:
                processed = await run_once()
                delay = 1
            except Exception as exc:
                if args.once:
                    raise
                logger.warning("工作进程暂时无法领取或更新任务", error_type=type(exc).__name__, retry_seconds=delay)
                await asyncio.sleep(delay)
                delay = min(delay * 2, 30)
                continue
            if args.once:
                break
            if not processed:
                await asyncio.sleep(3)
    finally:
        await close_rag()
        await close_database()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--once", action="store_true")
    group.add_argument("--status", nargs="?", const="all")
    args = parser.parse_args()
    configure_logging(settings.logging.level)
    try:
        asyncio.run(main(args))
    except KeyboardInterrupt:
        pass

