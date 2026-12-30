"""将产品入库任务写入持久队列，由 rag_worker 执行。"""
import argparse
import asyncio
from app.infra.database import AsyncSessionFactory, close_database
from app.modules.product.services import ProductService
from app.rag.jobs import enqueue


async def main(product_id):
    try:
        if product_id:
            ids = [product_id]
        else:
            async with AsyncSessionFactory() as session:
                ids = [p.id for p in await ProductService(session).list_products()]
        for pid in ids:
            print(f"产品 {pid}，任务 {await enqueue(pid)}")
    finally:
        await close_database()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--product-id", type=int)
    args = parser.parse_args()
    asyncio.run(main(args.product_id))

