"""PostgreSQL 持久化入库队列。工作进程持有会话级咨询锁。"""
from hashlib import sha256
from uuid import uuid4
from sqlalchemy import select, update, text, func
from sqlalchemy.dialects.postgresql import insert

from app.infra.database import AsyncSessionFactory, engine
from app.rag.models import RagJob, RagBuild, RagPublication
from app.modules.product.models import Product
from app.core.logging import get_logger

logger = get_logger(__name__)


def lock_key(job_id):
    return int.from_bytes(sha256(("rag-job:" + job_id).encode()).digest()[:8], "big", signed=True)


async def enqueue(product_id):
    async with AsyncSessionFactory.begin() as session:
        active = await session.scalar(select(Product.id).where(Product.id == product_id, Product.status == "active"))
        if not active:
            raise ValueError("产品不存在或已下架")
        for _ in range(3):
            job_id = str(uuid4())
            result = await session.scalar(insert(RagJob).values(id=job_id, product_id=product_id,
                status="queued", stage="queued", progress=0, attempts=0)
                .on_conflict_do_nothing().returning(RagJob.id))
            if result:
                return result
            existing = await session.scalar(select(RagJob.id).where(RagJob.product_id == product_id,
                                            RagJob.status.in_(["queued", "running"])))
            if existing:
                return existing
        raise RuntimeError("任务状态正在变化，请稍后重试")


async def status(job_id=None):
    async with AsyncSessionFactory() as session:
        stmt = select(RagJob).order_by(RagJob.created_at.desc()).limit(50)
        if job_id:
            stmt = stmt.where(RagJob.id == job_id)
        return [{"id": j.id, "product_id": j.product_id, "status": j.status, "stage": j.stage,
                 "progress": j.progress, "attempts": j.attempts, "build_id": j.build_id,
                 "error_code": j.error_code} for j in (await session.scalars(stmt)).all()]


async def release(connection, key):
    try:
        await connection.execute(text("SELECT pg_advisory_unlock(:key)"), {"key": key})
        await connection.commit()
    except Exception:
        # 连接失效时销毁物理连接，避免带锁连接返回连接池。
        await connection.invalidate()
    finally:
        await connection.close()


async def claim():
    async with AsyncSessionFactory.begin() as session:
        rows = (await session.scalars(select(RagJob).where(RagJob.status.in_(["queued", "running"]))
                .order_by(RagJob.created_at).limit(50).with_for_update(skip_locked=True))).all()
        for job in rows:
            connection = await engine.connect()
            key = lock_key(job.id)
            try:
                locked = await connection.scalar(text("SELECT pg_try_advisory_lock(:key)"), {"key": key})
                await connection.commit()
                if not locked:
                    await connection.close()
                    continue
                if job.build_id:
                    published = await session.scalar(select(RagPublication.build_id).where(
                        RagPublication.product_id == job.product_id, RagPublication.build_id == job.build_id))
                    if published:
                        job.status, job.stage, job.progress = "succeeded", "published", 100
                        await release(connection, key)
                        continue
                    await session.execute(update(RagBuild).where(
                        RagBuild.id == job.build_id, RagBuild.status == "building").values(status="failed"))
                if job.attempts >= 3:
                    job.status, job.stage, job.error_code = "failed", "failed", "WORKER_RECOVERY_LIMIT"
                    await release(connection, key)
                    continue
                job.status, job.stage, job.progress = "running", "starting", 0
                job.attempts += 1
                job.updated_at = func.now()
                await session.commit()
                return {"id": job.id, "product_id": job.product_id}, connection, key
            except BaseException:
                await release(connection, key)
                raise
    return None


async def update_job(job_id, **values):
    async with AsyncSessionFactory.begin() as session:
        await session.execute(update(RagJob).where(RagJob.id == job_id)
                              .values(**values, updated_at=func.now()))


async def run_once():
    claimed = await claim()
    if not claimed:
        return False
    job, connection, key = claimed
    pipeline = None
    current_stage = "starting"
    current_build = None
    try:
        import asyncio
        from app.rag import get_vector_store
        from app.rag.pipeline import RAGPipeline
        async with AsyncSessionFactory() as session:
            product = await session.scalar(select(Product).where(
                Product.id == job["product_id"], Product.status == "active"))
        if not product:
            await update_job(job["id"], status="failed", stage="failed", error_code="PRODUCT_UNAVAILABLE")
            return True
        store = await asyncio.to_thread(get_vector_store)
        pipeline = RAGPipeline(store)

        async def progress(stage, value, build_id):
            nonlocal current_stage, current_build
            current_stage = stage
            current_build = build_id
            await update_job(job["id"], stage=stage, progress=value, build_id=build_id)

        build_id = await pipeline.ingest(product, on_progress=progress)
        await update_job(job["id"], status="succeeded", stage="published", progress=100, build_id=build_id)
    except Exception as exc:
        logger.warning("入库任务失败", job_id=job["id"], error_type=type(exc).__name__)
        async with AsyncSessionFactory() as session:
            published = current_build and await session.scalar(select(RagPublication.build_id).where(
                RagPublication.product_id == job["product_id"], RagPublication.build_id == current_build))
        if published:
            await update_job(job["id"], status="succeeded", stage="published", progress=100, build_id=current_build)
        else:
            await update_job(job["id"], status="failed", stage=current_stage,
                             error_code=f"{current_stage.upper()}_{type(exc).__name__}"[:80])
    finally:
        try:
            if pipeline:
                try:
                    pipeline.close()
                except Exception as exc:
                    logger.warning("解析资源关闭失败", error_type=type(exc).__name__)
        finally:
            await release(connection, key)
    return True

