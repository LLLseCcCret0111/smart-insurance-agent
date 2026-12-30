"""使用已配置的 Ollama 预计算路由样例向量。"""
import asyncio
import json
from pathlib import Path
from uuid import uuid4
from langchain_ollama import OllamaEmbeddings
from app.routing.router import RoutingSettings, INTENTS


async def main():
    config = RoutingSettings()
    examples = json.loads((Path(__file__).resolve().parents[1] / "evals/route_examples.json").read_text(encoding="utf-8"))
    if not examples or any(e["intent"] not in INTENTS for e in examples):
        raise ValueError("样例标签无效")
    model = OllamaEmbeddings(model=config.embedding_model, dimensions=config.dimensions)
    vectors = await asyncio.wait_for(model.aembed_documents([e["text"] for e in examples]), 120)
    if any(len(v) != config.dimensions for v in vectors):
        raise ValueError("向量维数与配置不一致")
    data = {"format_version": 1, "model": config.embedding_model, "dimensions": config.dimensions,
            "entries": [{**e, "vector": v} for e, v in zip(examples, vectors)]}
    path = config.index_path
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + str(uuid4()) + ".tmp")
    try:
        temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    print(f"已写入 {len(vectors)} 条路由向量至 {path}")


if __name__ == "__main__":
    asyncio.run(main())

