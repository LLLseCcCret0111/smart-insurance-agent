"""基于人工标注与预测计算指标。缺失标注不计入分母。"""
from collections import Counter
from math import ceil


def mean(values):
    return sum(values) / len(values) if values else None


def percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, ceil(p * len(ordered)) - 1)]


def evaluate(cases, predictions, k=4, input_price=None, output_price=None):
    if k < 1:
        raise ValueError("k 必须为正数")
    by_id = {p["id"]: p for p in predictions}
    if len(by_id) != len(predictions) or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("样本或预测 ID 重复")
    unknown = set(by_id) - {c["id"] for c in cases}
    if unknown:
        raise ValueError("预测包含未知样本 ID")
    pairs = [(c, by_id[c["id"]]) for c in cases if c["id"] in by_id]
    routed = [(c["expected_intent"], by_id.get(c["id"], {}).get("intent") or "<missing>")
              for c in cases if c.get("expected_intent") is not None]
    labels = sorted({v for pair in routed for v in pair if v != "<missing>"})
    matrix = Counter(routed)
    recalls, f1s, per_class = [], [], {}
    for label in labels:
        tp = matrix[label, label]
        actual = sum(n for (a, _), n in matrix.items() if a == label)
        predicted = sum(n for (_, b), n in matrix.items() if b == label)
        recall = tp / actual if actual else 0.0
        f1 = 2 * tp / (actual + predicted) if actual + predicted else 0.0
        recalls.append(recall)
        f1s.append(f1)
        per_class[label] = {"recall": recall, "f1": f1, "support": actual}
    recall_k, rr, coverage = [], [], []
    cited_correct = cited_total = 0
    for c in cases:
        if "relevant_ids" not in c:
            continue
        p = by_id.get(c["id"], {})
        relevant = set(c["relevant_ids"])
        retrieved = list(dict.fromkeys(p.get("retrieved_ids", [])))[:k]
        if relevant:
            hits = relevant.intersection(retrieved)
            recall_k.append(len(hits) / len(relevant))
            rr.append(next((1 / i for i, v in enumerate(retrieved, 1) if v in relevant), 0.0))
            coverage.append(bool(hits))
    for c, p in pairs:
        if "relevant_ids" in c and "source_ids" in p:
            ids = set(p["source_ids"])
            cited_total += len(ids)
            cited_correct += len(ids.intersection(c["relevant_ids"]))
    def measured(key):
        return [p[key] for _, p in pairs if p.get(key) is not None]
    factual = measured("human_factual")
    unsupported = measured("human_unsupported")
    workflow = [c["expected_workflow"] == by_id.get(c["id"], {}).get("workflow") for c in cases
                if c.get("expected_workflow") is not None]
    answerable = [c["answerable"] == (not p["insufficient_evidence"]) for c, p in pairs
                  if "answerable" in c and "insufficient_evidence" in p]
    product_match = [c["product_id"] == by_id.get(c["id"], {}).get("product_id") for c in cases if "product_id" in c]
    build_match = [c["build_id"] == by_id.get(c["id"], {}).get("build_id") for c in cases if "build_id" in c]
    calls = sum(measured("tool_calls"))
    successes = sum(measured("tool_successes"))
    latencies, first = measured("latency_ms"), measured("first_token_ms")
    inp, out = measured("input_tokens"), measured("output_tokens")
    cost = None
    if input_price is not None and output_price is not None and inp and out:
        cost = (sum(inp) * input_price + sum(out) * output_price) / 1_000_000
    return {
        "cases": len(cases), "predictions": len(pairs),
        "routing": {"n": len(routed), "accuracy": mean([a == b for a, b in routed]),
                    "macro_f1": mean(f1s), "per_class": per_class,
                    "confusion_matrix": {a: {b: matrix[a, b] for b in labels + ["<missing>"]} for a in labels},
                    "fallback_rate": mean(measured("route_fallback"))},
        "retrieval": {"k": k, "n": len(recall_k), "recall_at_k": mean(recall_k),
                      "mrr_at_k": mean(rr), "correct_clause_coverage": mean(coverage),
                      "product_accuracy": mean(product_match), "version_accuracy": mean(build_match)},
        "answer": {"citation_precision": cited_correct / cited_total if cited_total else None,
                   "citation_count": cited_total, "answerability_accuracy": mean(answerable),
                   "human_factual_accuracy": mean(factual), "human_unsupported_rate": mean(unsupported),
                   "human_factual_n": len(factual), "human_unsupported_n": len(unsupported)},
        "workflow": {"completion_rate": mean(workflow), "n": len(workflow),
                     "budget_satisfaction": mean(measured("budget_satisfied")),
                     "tool_success_rate": successes / calls if calls else None},
        "performance": {"latency_p50_ms": percentile(latencies, .5),
                        "latency_p95_ms": percentile(latencies, .95),
                        "first_token_p50_ms": percentile(first, .5),
                        "first_token_p95_ms": percentile(first, .95),
                        "input_tokens": sum(inp) if inp else None,
                        "output_tokens": sum(out) if out else None,
                        "estimated_cost": cost},
    }

