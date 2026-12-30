import asyncio
import unittest
from contextlib import asynccontextmanager
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from app.routing.router import rule_intent, vector_decision
from app.infra.reliability import safe_read, DependencyUnavailable
from app.infra.observability import request_scope, cached_read, request_id_var
from app.agents import business_routes as business
from app.rag import qa
from app.rag.jobs import lock_key
from app.rag import jobs
from app.agents.chat.service import ChatService
from app.agents.chat.scemas import ChatRequest
from app.infra.observability import RequestIdMiddleware
from fastapi import FastAPI
from fastapi.sse import EventSourceResponse, ServerSentEvent
from fastapi.testclient import TestClient


@asynccontextmanager
async def session():
    yield None


class RoutingTests(unittest.TestCase):
    def test_rules_and_ambiguity(self):
        self.assertEqual(rule_intent("什么是等待期"), "answer")
        self.assertEqual(rule_intent("康宁险等待期多久"), "clause_qa")
        self.assertEqual(rule_intent("比较两款产品"), "compare")
        self.assertIsNone(rule_intent("推荐医疗险并比较区别"))
        self.assertEqual(rule_intent("讲个笑话"), "unrelated")

    def test_vector_requires_score_and_margin(self):
        entries = [{"intent": "answer", "vector": [1, 0]},
                   {"intent": "compare", "vector": [0, 1]}]
        self.assertEqual(vector_decision([1, 0], entries, .8, .1).intent, "answer")
        self.assertIsNone(vector_decision([1, 1], entries, .6, .1).intent)
        self.assertIsNone(vector_decision([0, 0], entries, .8, .1).intent)
        self.assertIsNone(vector_decision([1], entries, .8, .1).intent)

    def test_plan_ids_and_job_locks(self):
        pid = uuid4()
        self.assertEqual(business.explicit_plan_id("方案编号" + str(pid), None, False), pid)
        self.assertIsNone(business.explicit_plan_id("这个方案", str(pid), False))
        self.assertEqual(business.explicit_plan_id("这个方案", str(pid), True), pid)
        self.assertEqual(lock_key(str(pid)), lock_key(str(pid)))
        self.assertNotEqual(lock_key(str(pid)), lock_key(str(uuid4())))

    def test_stream_request_id_and_context_cleanup(self):
        app = FastAPI()
        app.add_middleware(RequestIdMiddleware)

        async def stream(service, user_id, request):
            yield ServerSentEvent(data="回答", event="message")
            yield ServerSentEvent(data="END", event="done")

        @app.post("/chat", response_class=EventSourceResponse)
        async def chat(request: ChatRequest):
            async for event in ChatService(None, None).chat_stream(1, request):
                yield event

        with patch.object(ChatService, "_stream", stream), TestClient(app) as client:
            response = client.post("/chat", json={"thread_id": str(uuid4()), "message": "你好"})
        self.assertEqual(response.status_code, 200)
        self.assertIn(response.headers["x-request-id"], response.text)
        self.assertIn("event: done", response.text)


class ReliabilityTests(unittest.IsolatedAsyncioTestCase):
    async def test_safe_read_bounded(self):
        op = AsyncMock(side_effect=TimeoutError())
        with self.assertRaises(DependencyUnavailable):
            await safe_read(op, dependency="test", timeout=.1, attempts=2)
        self.assertEqual(op.await_count, 2)

    async def test_tool_cache_is_request_scoped(self):
        op = AsyncMock(return_value=[1])
        with request_scope("thread") as rid:
            self.assertEqual(request_id_var.get(), rid)
            result = await asyncio.gather(*(cached_read("read", {"a": 1}, op) for _ in range(3)))
            self.assertEqual(result, [[1]] * 3)
            self.assertEqual(op.await_count, 1)
        with request_scope("thread"):
            await cached_read("read", {"a": 1}, op)
        self.assertEqual(op.await_count, 2)

    async def test_plan_query_checks_owner(self):
        pid = uuid4()
        lookup = AsyncMock(return_value=None)
        with patch.object(business, "AsyncSessionFactory", session), patch.object(business, "get_owned_plan", lookup):
            result = await business.query_plans(42, str(pid), None, False)
        lookup.assert_awaited_once_with(None, 42, pid)
        self.assertIn("无权", result["messages"][0].text)

    async def test_edit_creates_only_a_draft(self):
        pid = uuid4()
        plan = {"id": str(pid), "name": "方案", "profile": {"annual_budget": "1000"},
                "items": [{"id": 1, "name": "甲", "category": "medical",
                           "min_premium": "100", "status": "active"}]}
        products = SimpleNamespace(list_products=AsyncMock(return_value=[]))
        with patch.object(business, "AsyncSessionFactory", session), \
             patch.object(business, "get_owned_plan", AsyncMock(return_value=plan)) as lookup, \
             patch.object(business, "ProductService", return_value=products), \
             patch.object(business, "invoke_structured", AsyncMock(return_value=business.PlanEdit(annual_budget=Decimal("500")))):
            result = await business.edit_plan(None, 42, "修改方案 " + str(pid), None, False)
        lookup.assert_awaited_once_with(None, 42, pid)
        self.assertEqual(result["pending"]["plan"]["insured_profile"]["annual_budget"], "500")
        self.assertEqual(plan["profile"]["annual_budget"], "1000")
        self.assertIn("确认", result["messages"][0].text)

    async def test_rerank_degrades_only_when_allowed(self):
        build = SimpleNamespace(id="build")
        retriever = SimpleNamespace(retrieve=AsyncMock(side_effect=RuntimeError("unavailable")))
        with patch.object(qa, "published_info", AsyncMock(return_value=build)):
            with self.assertRaises(RuntimeError):
                await qa.answer_clause(None, "等待多久", 7, retriever=retriever, allow_degraded=False)
        retriever.retrieve = AsyncMock(side_effect=[RuntimeError("ranker"), []])
        with patch.object(qa, "published_info", AsyncMock(return_value=build)):
            result = await qa.answer_clause(None, "等待多久", 7, retriever=retriever)
        self.assertTrue(result.insufficient_evidence)
        self.assertEqual(retriever.retrieve.await_args.kwargs["mode"], "hybrid")

    async def test_worker_records_failure_and_releases_lock(self):
        class Session:
            async def scalar(self, stmt):
                return SimpleNamespace(id=7) if stmt.column_descriptions[0]["name"] == "Product" else None

        @asynccontextmanager
        async def db():
            yield Session()

        class Pipeline:
            def __init__(self, store):
                self.closed = False

            async def ingest(self, product, on_progress):
                await on_progress("indexing", 60, "build")
                raise ConnectionError("sensitive detail")

            def close(self):
                self.closed = True

        with patch.object(jobs, "claim", AsyncMock(return_value=({"id": "job", "product_id": 7}, "conn", 12))), \
             patch.object(jobs, "AsyncSessionFactory", db), \
             patch("app.rag.get_vector_store", return_value=object()), \
             patch("app.rag.pipeline.RAGPipeline", Pipeline), \
             patch.object(jobs, "update_job", AsyncMock()) as update, \
             patch.object(jobs, "release", AsyncMock()) as release:
            self.assertTrue(await jobs.run_once())
        self.assertEqual(update.await_args.kwargs["error_code"], "INDEXING_ConnectionError")
        self.assertNotIn("sensitive", str(update.await_args))
        release.assert_awaited_once_with("conn", 12)

