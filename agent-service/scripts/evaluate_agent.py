"""运行方式见 Agent P0-P1 实施记录。默认不访问外部服务。"""
import argparse
import asyncio
import json
import time
from pathlib import Path

from app.evaluation.metrics import evaluate


def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


async def live_predictions(cases, mode, k):
    from uuid import uuid4
    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.messages import HumanMessage
    from langgraph.checkpoint.memory import InMemorySaver
    from app.agents.insurance_advisor import init_insurance_agents
    from app.agents.schemas import InsuranceAgentContext

    class Usage(BaseCallbackHandler):
        def __init__(self):
            self.inputs = self.outputs = self.tool_calls = self.tool_successes = 0
            self.has_usage = False

        def on_llm_end(self, response, **kwargs):
            for group in response.generations:
                if not group:
                    continue
                message = getattr(group[0], "message", None)
                usage = getattr(message, "usage_metadata", None)
                if usage:
                    self.has_usage = True
                    self.inputs += usage.get("input_tokens", 0)
                    self.outputs += usage.get("output_tokens", 0)

        def on_tool_start(self, serialized, input_str, **kwargs):
            self.tool_calls += 1

        def on_tool_end(self, output, **kwargs):
            self.tool_successes += 1

    graph = init_insurance_agents(InMemorySaver())
    predictions = []
    terminal = {"answer", "ask_profile", "recommend", "confirm", "ask_product", "clause_qa", "clarify", "unavailable"}
    for case in cases:
        if case.get("synthetic"):
            raise ValueError("合成演示样本不能用于在线评测")
        turns = case.get("turns", [])
        if not turns or not all(isinstance(t, str) and t.strip() for t in turns):
            raise ValueError("每个样本必须包含非空 turns")
        usage = Usage()
        config = {"configurable": {"thread_id": str(uuid4())}, "callbacks": [usage]}
        context = InsuranceAgentContext(user_id=1, retrieval_mode=mode, retrieval_k=k, allow_degraded=False)
        row = {"id": case["id"]}
        try:
            for index, turn in enumerate(turns):
                start = time.perf_counter()
                first = None
                state, node = {}, None
                async with asyncio.timeout(180):
                    async for event, data in graph.astream(
                        {"messages": [HumanMessage(content=turn)], "confirmation_id": None},
                        config=config, context=context, stream_mode=["custom", "updates", "values"]
                    ):
                        if event == "custom" and isinstance(data, dict) and data.get("text") and first is None:
                            first = (time.perf_counter() - start) * 1000
                        elif event == "updates":
                            for name in data:
                                if name in terminal:
                                    node = name
                        elif event == "values":
                            state = data
                if index == len(turns) - 1:
                    row.update(intent=state.get("intent"), route_fallback=state.get("route_fallback"),
                        retrieved_ids=state.get("retrieved_ids", []),
                        source_ids=[s["id"] for s in state.get("sources", [])],
                        workflow=("draft" if node == "recommend" and state.get("pending") else node),
                        latency_ms=(time.perf_counter() - start) * 1000, first_token_ms=first)
                    if state.get("messages"):
                        row["answer"] = state["messages"][-1].text
                    if node == "clause_qa":
                        row["insufficient_evidence"] = not bool(state.get("sources"))
                        row["product_id"] = (state.get("selected_product") or {}).get("id")
                        row["build_id"] = state.get("retrieval_build_id")
                    if node == "recommend" and state.get("pending"):
                        from decimal import Decimal
                        items = state["pending"]["plan"]["items"]
                        prices = {p["id"]: p["min_premium"] for p in state.get("candidates", [])}
                        row["budget_satisfied"] = all(prices.get(i["product_id"]) is not None for i in items) and sum(
                            Decimal(str(prices[i["product_id"]])) for i in items
                        ) <= Decimal(str(state["profile"]["annual_budget"]))
            row.update(tool_calls=usage.tool_calls, tool_successes=usage.tool_successes)
            if usage.has_usage:
                row.update(input_tokens=usage.inputs, output_tokens=usage.outputs)
        except Exception as exc:
            row["error"] = type(exc).__name__
        predictions.append(row)
    return predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", required=True, help="标注样本 JSONL")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--predictions", help="已有预测 JSONL，离线计算")
    group.add_argument("--live", action="store_true", help="调用真实模型与数据库，产生费用")
    parser.add_argument("--mode", choices=["dense", "bm25", "hybrid", "rerank", "all"], default="rerank")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--split", help="仅评测指定 split，例如 test")
    parser.add_argument("--predictions-out")
    parser.add_argument("--report")
    parser.add_argument("--input-price", type=float, help="每百万输入 Token 价格")
    parser.add_argument("--output-price", type=float, help="每百万输出 Token 价格")
    args = parser.parse_args()
    if not 1 <= args.k <= 20:
        parser.error("k 必须在 1 到 20 之间")
    if args.mode == "all" and not args.live:
        parser.error("all 仅用于在线评测")
    cases = read_jsonl(args.cases)
    if args.split:
        cases = [c for c in cases if c.get("split") == args.split]
        if not cases:
            parser.error("指定 split 没有样本")
    if args.live and args.mode == "all":
        async def compare():
            return {mode: await live_predictions(cases, mode, args.k)
                    for mode in ("dense", "bm25", "hybrid", "rerank")}
        runs = asyncio.run(compare())
        reports = {}
        for mode, rows in runs.items():
            if args.predictions_out:
                path = Path(args.predictions_out)
                write_jsonl(path.with_name(f"{path.stem}.{mode}{path.suffix}"), rows)
            reports[mode] = evaluate(cases, rows, args.k, args.input_price, args.output_price)
            reports[mode]["errors"] = [{"id": p["id"], "error": p["error"]} for p in rows if "error" in p]
        text = json.dumps(reports, ensure_ascii=False, indent=2)
        if args.report:
            Path(args.report).write_text(text + "\n", encoding="utf-8")
        print(text)
        return
    if args.live:
        predictions = asyncio.run(live_predictions(cases, args.mode, args.k))
    else:
        predictions = read_jsonl(args.predictions)
        if args.split:
            ids = {c["id"] for c in cases}
            predictions = [p for p in predictions if p["id"] in ids]
    if args.predictions_out:
        write_jsonl(args.predictions_out, predictions)
    report = evaluate(cases, predictions, args.k, args.input_price, args.output_price)
    report["errors"] = [{"id": p["id"], "error": p["error"]} for p in predictions if "error" in p]
    report["mode"] = args.mode if args.live else "offline"
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.report:
        Path(args.report).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

