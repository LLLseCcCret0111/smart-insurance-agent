from dataclasses import dataclass

@dataclass(frozen=True)
class InsuranceAgentContext:
    """
    保险顾问agent运行时上下文
    """
    user_id:int
    retrieval_mode: str = "rerank"
    retrieval_k: int = 4
    allow_degraded: bool = True
