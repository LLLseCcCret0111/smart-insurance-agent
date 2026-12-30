from functools import lru_cache

from langchain_milvus import Milvus, BM25BuiltInFunction
from langchain_ollama import OllamaEmbeddings

from app.core.config import settings
from app.rag.retriever import ParentChunkRetrieve


@lru_cache
def get_vector_store() -> Milvus:
    # 独立集合隔离旧版索引，升级期间不删除旧数据。
    return Milvus(
        embedding_function=OllamaEmbeddings(model="qwen3-embedding:0.6b", dimensions=1024),
        collection_name="insurance_collection_v2",
        builtin_function=BM25BuiltInFunction(analyzer_params={"type": "chinese"}),
        vector_field=["dense", "sparse"],
        # 首次写入时由子块元数据创建标量字段，重启后仍能返回 parent_id。
        enable_dynamic_field=False,
        timeout=30,
        connection_args={"uri": settings.rag.milvus_url},
        auto_id=True,
    )


retriever = ParentChunkRetrieve(get_vector_store)


async def close_rag():
    if get_vector_store.cache_info().currsize:
        store = get_vector_store()
        try:
            async_client = getattr(store, "_async_milvus_client", None)
            if async_client is not None:
                await async_client.close()
        finally:
            store.client.close()
            get_vector_store.cache_clear()

