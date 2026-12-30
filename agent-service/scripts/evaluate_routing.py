"""路由对照实验。模型与向量模式需要对应服务。"""
import argparse
import asyncio
import json
import time
from pathlib import Path
from langchain_core.messages import SystemMessage, HumanMessage
from langchain.chat_models import init_chat_model
from app.core.config import settings
from app.routing.router import get_router
from app.agents.insurance_advisor import RouteDecision
from app.agents.structured import invoke_structured
from app.evaluation.metrics import evaluate


async def run(path, modes):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    cases = [{"id": str(i), "expected_intent": r["expected_intent"]} for i, r in enumerate(rows)]
    router = get_router()
    model = None
    if "llm" in modes or "cascade" in modes:
        model = init_chat_model(model=settings.llm.chat_model, model_provider="deepseek",
                                api_key=settings.llm.api_key, timeout=40, max_retries=0,
                                extra_body={"thinking": {"type": "disabled"}})
    reports = {}
    for mode in modes:
        predictions, times = [], []
        for i, row in enumerate(rows):
            start = time.perf_counter()
            intent, method = None, "llm"
            try:
                if mode != "llm":
                    hit = await router.decide(row["text"], rules=mode != "vector", vectors=mode != "rules")
                    intent, method = hit.intent, hit.method
                if mode == "llm" or (mode == "cascade" and intent is None):
                    decision = await invoke_structured(model, RouteDecision, [
                        SystemMessage(content="仅分类用户任务。可选 answer、clause_qa、recommend、compare、plan_modify、plan_query、unrelated。"),
                        HumanMessage(content=row["text"])])
                    intent, method = decision.intent, "llm"
            except Exception:
                method = "error"
            times.append((time.perf_counter() - start) * 1000)
            predictions.append({"id": str(i), "intent": intent or "unresolved", "route_fallback": method == "llm"})
        report = evaluate(cases, predictions)
        from app.evaluation.metrics import percentile
        report["latency_p50_ms"] = percentile(times, .5)
        report["latency_p95_ms"] = percentile(times, .95)
        reports[mode] = report
    return reports


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default="evals/route_test.jsonl")
    parser.add_argument("--mode", choices=["rules", "vector", "llm", "cascade", "all"], default="all")
    args = parser.parse_args()
    modes = ["rules", "vector", "llm", "cascade"] if args.mode == "all" else [args.mode]
    print(json.dumps(asyncio.run(run(args.cases, modes)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

