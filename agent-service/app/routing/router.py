"""高精度规则、可选的本地向量索引与低置信度回退。"""
import json
import math
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from app.core.config import APP_ROOT, EnvSettings
from app.core.logging import get_logger
from app.infra.reliability import safe_read, DependencyUnavailable

logger = get_logger(__name__)
INTENTS = {"answer", "clause_qa", "recommend", "compare", "plan_modify", "plan_query", "unrelated"}


class RoutingSettings(EnvSettings):
    index_path: Path = Field(default=APP_ROOT / "app" / "data" / "route_index.json", alias="ROUTE_INDEX_PATH")
    embedding_model: str = Field(default="qwen3-embedding:0.6b", alias="ROUTE_EMBEDDING_MODEL")
    dimensions: int = Field(default=1024, gt=0, alias="ROUTE_EMBEDDING_DIMENSIONS")
    threshold: float = Field(default=0.86, ge=-1, le=1, alias="ROUTE_SIMILARITY_THRESHOLD")
    margin: float = Field(default=0.08, ge=0, le=2, alias="ROUTE_MARGIN_THRESHOLD")


@dataclass(frozen=True)
class RouteHit:
    intent: str | None
    method: str
    score: float | None = None
    margin: float | None = None


def social_reply(text: str) -> str | None:
    """只匹配独立问候，带业务问题的句子继续进入正常路由。"""
    value = unicodedata.normalize("NFKC", text).strip().casefold()
    value = re.sub(r"[!。?.,，、~～\s]+$", "", value).strip()
    if value in {"你好", "您好", "嗨", "哈喽", "hello", "hi", "早上好", "上午好", "下午好", "晚上好", "在吗"}:
        return "您好！我是保险顾问，有什么保险问题可以帮您？"
    if value in {"谢谢", "谢谢你", "感谢", "thank you", "thanks"}:
        return "不客气，有保险问题随时问我。"
    if value in {"再见", "拜拜", "bye"}:
        return "再见，祝您生活愉快！"
    return None


def rule_intent(text: str) -> str | None:
    text = text.strip()
    if social_reply(text):
        return "social"
    # 定义、解释和科普问题交给大模型组织回答，不把它们误送到产品条款检索。
    if re.search(r"(什么是|是什么|什么意思|是什么意思|怎么理解|解释|介绍|科普)", text):
        return None
    # 多任务输入交给分类模型处理。
    patterns = {
        "compare": r"(对比|比较|相比|区别)",
        "plan_modify": r"(修改|调整|更改|删掉|添加).{0,12}(方案|计划)",
        "plan_query": r"(查询|查看|列出|查看一下|看看).{0,10}(已保存的?方案|我的方案|保险方案)",
        "recommend": r"(推荐|配置|搭配).{0,12}(保险|险种|医疗险|重疾险|寿险|意外险|方案)|"
                     r"(?:险种|保险).{0,8}(?:你给我推荐|帮我推荐|给我推荐|由你决定)|"
                     r"你(?:给我|帮我|替我).{0,8}(?:推荐|选择|选).{0,8}(?:保险|险种)",
        "clause_qa": r"(等待期|免责|保险责任|条款|赔付条件)",
    }
    hits = [label for label, pattern in patterns.items() if re.search(pattern, text)]
    if len(hits) == 1:
        return hits[0]
    if not hits and re.fullmatch(r"(今天天气怎么样|帮我写一段代码|讲个笑话)[！!。吗？?\s]*", text):
        return "unrelated"
    return None


def cosine(a, b):
    if len(a) != len(b) or not a:
        return -1.0
    denom = math.sqrt(sum(x*x for x in a) * sum(x*x for x in b))
    return sum(x*y for x, y in zip(a, b)) / denom if denom else -1.0


def vector_decision(vector, entries, threshold, margin):
    best = {}
    for entry in entries:
        label = entry["intent"]
        best[label] = max(best.get(label, -1.0), cosine(vector, entry["vector"]))
    ranked = sorted(best.items(), key=lambda item: item[1], reverse=True)
    if len(ranked) < 2:
        return RouteHit(None, "low_confidence")
    (label, score), (_, second) = ranked[:2]
    gap = score - second
    return RouteHit(label if score >= threshold and gap >= margin else None, "vector", score, gap)


class IntentRouter:
    def __init__(self, config=None):
        self.config = config or RoutingSettings()
        self.entries = []
        self.embedding = None
        try:
            data = json.loads(self.config.index_path.read_text(encoding="utf-8"))
            if (data["model"] != self.config.embedding_model or data["dimensions"] != self.config.dimensions
                    or data["format_version"] != 1):
                raise ValueError("索引配置不匹配")
            entries = data["entries"]
            if not entries or any(e["intent"] not in INTENTS or len(e["vector"]) != self.config.dimensions
                                  or not all(math.isfinite(v) for v in e["vector"]) for e in entries):
                raise ValueError("索引内容无效")
            self.entries = entries
        except (OSError, ValueError, KeyError, TypeError):
            logger.info("路由向量索引不可用，使用规则和模型")
 
    async def decide(self, text, *, rules=True, vectors=True):
        if rules:
            label = rule_intent(text)
            if label:
                return RouteHit(label, "rule")
        if vectors and self.entries:
            try:
                if self.embedding is None:
                    from langchain_ollama import OllamaEmbeddings
                    self.embedding = OllamaEmbeddings(model=self.config.embedding_model,
                                                      dimensions=self.config.dimensions)
                vector = await safe_read(lambda: self.embedding.aembed_query(text),
                                         dependency="route_embedding", timeout=3)
                if len(vector) == self.config.dimensions and all(math.isfinite(v) for v in vector):
                    hit = vector_decision(vector, self.entries, self.config.threshold, self.config.margin)
                    if hit.intent:
                        return hit
            except Exception as exc:
                logger.warning("路由向量不可用，回退模型", error_type=type(exc).__name__)
        return RouteHit(None, "llm")


@lru_cache
def get_router():
    return IntentRouter()

