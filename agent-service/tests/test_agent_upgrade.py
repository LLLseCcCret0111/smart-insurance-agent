import unittest
from contextlib import asynccontextmanager
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import patch, AsyncMock
from uuid import uuid4
from datetime import datetime, timedelta, timezone

import jwt
from pydantic import SecretStr
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agents.schemas import InsuranceAgentContext
from app.agents import insurance_advisor as advisor
from app.infra import auth
from app.core.config import settings
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from fastapi.sse import ServerSentEvent
from app.agents.chat.router import router as chat_router, get_service
from app.infra.auth import get_current_user_id


class AuthTests(unittest.TestCase):
    def test_database_name_in_both_urls(self):
        self.assertTrue(settings.db.url.endswith("/" + settings.db.name))
        self.assertTrue(settings.db.checkpoint_url.endswith("/" + settings.db.name))

    def test_jwt_and_expiry(self):
        secret = "test-only-secret-32-bytes-long-value"
        config = SimpleNamespace(auth=SimpleNamespace(
            secret=SecretStr(secret), issuer="test", audience="api"))
        claims = {"sub": "42", "iss": "test", "aud": "api",
                  "exp": datetime.now(timezone.utc) + timedelta(minutes=1)}
        def credential(payload):
            return SimpleNamespace(credentials=jwt.encode(payload, secret, algorithm="HS256"))
        with patch.object(auth, "settings", config):
            self.assertEqual(auth.get_current_user_id(credential(claims)), 42)
            with self.assertRaises(Exception) as error:
                auth.get_current_user_id(credential({**claims, "exp": 1}))
            self.assertEqual(error.exception.status_code, 401)
            with self.assertRaises(Exception) as error:
                auth.get_current_user_id(None)
            self.assertEqual(error.exception.status_code, 401)


class FakeChatService:
    async def authorize(self, user_id, request):
        if request.message == "deny":
            raise HTTPException(status_code=404, detail="not found")

    async def chat_stream(self, user_id, request):
        yield ServerSentEvent(data="测试", event="message")
        yield ServerSentEvent(data="END", event="done")


class StreamTests(unittest.TestCase):
    def test_sse_and_authorization_before_stream(self):
        app = FastAPI()
        app.include_router(chat_router)
        app.dependency_overrides[get_current_user_id] = lambda: 42
        app.dependency_overrides[get_service] = lambda: FakeChatService()
        with TestClient(app) as client:
            response = client.post("/api/v1/chat", json={"thread_id": str(uuid4()), "message": "你好"})
            self.assertEqual(response.status_code, 200)
            self.assertIn("text/event-stream", response.headers["content-type"])
            self.assertIn("event: message", response.text)
            denied = client.post("/api/v1/chat", json={"thread_id": str(uuid4()), "message": "deny"})
            self.assertEqual(denied.status_code, 404)


class FakeModel:
    def with_structured_output(self, schema):
        return self

    async def ainvoke(self, messages):
        return advisor.RouteDecision(intent="recommend", profile=advisor.ProfileUpdate(
            age=30, annual_budget=Decimal("5000"), categories=["medical"]))


class IncompleteModel(FakeModel):
    async def ainvoke(self, messages):
        return advisor.RouteDecision(intent="recommend")


@asynccontextmanager
async def fake_session():
    yield None


class FakeProducts:
    def __init__(self, session):
        pass

    async def list_candidates(self, *args):
        return [SimpleNamespace(id=12, name="测试产品", category="medical", min_premium=Decimal("100"))]


class FakePlans:
    calls = []

    def __init__(self, session):
        pass

    async def create_plan(self, user_id, plan, operation_id):
        self.calls.append((user_id, plan, operation_id))
        return operation_id


class WorkflowTests(unittest.IsolatedAsyncioTestCase):
    async def test_missing_profile_asks_without_querying_products(self):
        with patch.object(advisor, "init_chat_model", return_value=IncompleteModel()), \
             patch.object(advisor, "create_agent", return_value=object()), \
             patch.object(advisor, "ProductService", side_effect=AssertionError("unexpected query")):
            graph = advisor.init_insurance_agents(InMemorySaver())
            result = await graph.ainvoke(
                {"messages": [HumanMessage(content="推荐保险")], "confirmation_id": None},
                {"configurable": {"thread_id": str(uuid4())}},
                context=InsuranceAgentContext(user_id=42),
            )
            self.assertIn("被保险人年龄", result["messages"][-1].text)
            self.assertIsNone(result.get("pending"))

    async def test_recommend_requires_explicit_confirmation(self):
        FakePlans.calls = []
        with patch.object(advisor, "init_chat_model", return_value=FakeModel()), \
             patch.object(advisor, "create_agent", return_value=object()), \
             patch.object(advisor, "answer_clause", AsyncMock(return_value=SimpleNamespace(
                 sources=[], retrieved_ids=[], answer="证据不足"))), \
             patch.object(advisor, "AsyncSessionFactory", fake_session), \
             patch.object(advisor, "ProductService", FakeProducts), \
             patch.object(advisor, "InsurancePlanService", FakePlans):
            graph = advisor.init_insurance_agents(InMemorySaver())
            config = {"configurable": {"thread_id": str(uuid4())}}
            context = InsuranceAgentContext(user_id=42)
            draft = await graph.ainvoke({"messages": [HumanMessage(content="推荐医疗险")],
                                         "confirmation_id": None}, config, context=context)
            self.assertEqual(FakePlans.calls, [])
            operation = draft["pending"]["id"]
            wrong = await graph.ainvoke({"messages": [HumanMessage(content="确认")],
                                        "confirmation_id": str(uuid4())}, config, context=context)
            self.assertEqual(FakePlans.calls, [])
            await graph.ainvoke({"messages": [HumanMessage(content="确认")],
                                 "confirmation_id": operation}, config, context=context)
            self.assertEqual(len(FakePlans.calls), 1)
            self.assertEqual(FakePlans.calls[0][0], 42)

    def test_context_keeps_recent_after_summary(self):
        messages = [HumanMessage(content=str(i)) for i in range(10)]
        context = advisor.model_context({"messages": messages, "summary": "预算 5000",
                                         "summarized_count": 4})
        self.assertEqual(len(context), 7)
        self.assertEqual(context[-1].content, "9")
