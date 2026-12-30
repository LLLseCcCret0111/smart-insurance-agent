import unittest
from contextlib import asynccontextmanager
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from app.agents import insurance_advisor as advisor
from app.agents.schemas import InsuranceAgentContext
from app.rag.qa import ClauseResult, Source
from app.routing.router import RouteHit


@asynccontextmanager
async def session():
    yield None


class Model:
    def with_structured_output(self, schema):
        self.schema = schema
        return self

    async def ainvoke(self, messages):
        if self.schema is advisor.PlanProposal:
            return advisor.PlanProposal(items=[{"product_id": 7, "reason": "险种初筛"}])
        return advisor.EntityExtraction(profile=advisor.ProfileUpdate(
            age=23, annual_budget=Decimal("8000"), categories=["medical"]))


class RecommendationRagTests(unittest.IsolatedAsyncioTestCase):
    async def test_draft_and_followup_retrieve_evidence(self):
        product = SimpleNamespace(id=7, name="测试医疗险", category="medical", min_premium=Decimal("500"))
        products = SimpleNamespace(list_candidates=AsyncMock(return_value=[product]))
        source = Source(id="parent", product_id=7, build_id="build", document_name="条款.pdf",
                        section_path=["保险责任"])
        retrieve = AsyncMock(return_value=ClauseResult(answer="保障以条款为准。", sources=[source],
                                                       retrieved_ids=["parent"]))
        with patch.object(advisor, "init_chat_model", return_value=Model()), \
             patch.object(advisor, "create_agent", return_value=object()), \
             patch.object(advisor, "get_router", return_value=SimpleNamespace(
                 decide=AsyncMock(return_value=RouteHit("recommend", "rule")))), \
             patch.object(advisor, "AsyncSessionFactory", session), \
             patch.object(advisor, "ProductService", return_value=products), \
             patch.object(advisor, "answer_clause", retrieve):
            graph = advisor.init_insurance_agents(InMemorySaver())
            config = {"configurable": {"thread_id": str(uuid4())}}
            context = InsuranceAgentContext(user_id=42)
            draft = await graph.ainvoke({"messages": [HumanMessage(content="推荐医疗险")]}, config, context=context)
            self.assertEqual(draft["sources"][0]["id"], "parent")
            followup = await graph.ainvoke({"messages": [
                HumanMessage(content="为什么选这个，给出理由或参考文献")]}, config, context=context)
        self.assertEqual(followup["intent"], "explain")
        self.assertEqual(followup["pending"]["id"], draft["pending"]["id"])
        self.assertEqual(followup["sources"][0]["product_id"], 7)
        self.assertEqual(retrieve.await_count, 2)
        self.assertEqual(retrieve.await_args.args[2], 7)
