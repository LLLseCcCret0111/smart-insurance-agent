import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from contextlib import asynccontextmanager
from uuid import uuid4

from langchain_core.messages import HumanMessage

from app.agents.structured import invoke_structured, StructuredOutputError
from app.rag import qa
from app.rag.retriever import clause_number, ParentChunkRetrieve
from app.rag.pipeline import verified_markdown, page_for_section
from app.evaluation.metrics import evaluate, percentile
from app.agents import insurance_advisor as advisor
from app.agents.schemas import InsuranceAgentContext
from langgraph.checkpoint.memory import InMemorySaver


class Model:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []
        self.schemas = []

    def with_structured_output(self, schema):
        self.schemas.append(schema)
        return self

    async def ainvoke(self, messages):
        self.calls.append(list(messages))
        return self.outputs.pop(0)


def chunk(product=7, build="build", number="第3条"):
    return SimpleNamespace(id=uuid4(), product_id=product, build_id=build,
        clause_name="条款.pdf", clause_number=number, source_page=2,
        section_path=["保险责任", "第3条"], content="等待期为合同约定的期限。")


class QualityTests(unittest.IsolatedAsyncioTestCase):
    async def test_structured_retry_is_bounded(self):
        model = Model([{"answer": "x"}, {"answer": "有效", "source_ids": ["a"], "insufficient_evidence": False}])
        result = await invoke_structured(model, qa.ClauseAnswer, [HumanMessage(content="问题")])
        self.assertEqual(result.answer, "有效")
        self.assertEqual(len(model.calls), 2)
        self.assertEqual(len(model.calls[1]), 2)
        bad = Model([{}, {}])
        with self.assertRaises(StructuredOutputError):
            await invoke_structured(bad, qa.ClauseAnswer, [])
        self.assertEqual(len(bad.calls), 2)

    async def test_exact_lookup_and_verified_citations(self):
        c = chunk()
        build = SimpleNamespace(id="build", document_name="原文.pdf", source_sha256="abc")
        retriever = SimpleNamespace(exact=AsyncMock(return_value=[c]), retrieve=AsyncMock())
        model = Model([{"answer": "按合同约定。", "source_ids": [str(c.id)], "insufficient_evidence": False}])
        with patch.object(qa, "published_info", AsyncMock(return_value=build)):
            result = await qa.answer_clause(model, "第3条是什么", 7, retriever=retriever)
        retriever.exact.assert_awaited_once_with(7, "build", "第3条", 2)
        retriever.retrieve.assert_not_awaited()
        self.assertEqual(result.sources[0].page, 2)
        self.assertEqual(result.sources[0].source_sha256, "abc")
        self.assertEqual(result.retrieved_ids, [str(c.id)])

    async def test_rewrite_and_reject_fabricated_or_foreign_evidence(self):
        c, foreign = chunk(), chunk(product=8)
        build = SimpleNamespace(id="build", document_name=None, source_sha256=None)
        retriever = SimpleNamespace(retrieve=AsyncMock(return_value=[c, foreign]))
        model = Model([{"query": "该产品等待期多久"}, {"answer": "不可信", "source_ids": [str(foreign.id)],
                                                   "insufficient_evidence": False}])
        with patch.object(qa, "published_info", AsyncMock(return_value=build)):
            result = await qa.answer_clause(model, "那要等多久", 7, [HumanMessage(content="询问产品")],
                                            retriever=retriever, mode="hybrid")
        self.assertTrue(result.insufficient_evidence)
        self.assertEqual(result.sources, [])
        self.assertEqual(result.retrieved_ids, [str(c.id)])
        retriever.retrieve.assert_awaited_once_with("该产品等待期多久", 7, 4, build_id="build", mode="hybrid")
        self.assertNotIn(str(foreign.id), str(model.calls[-1]))

    async def test_no_published_version(self):
        with patch.object(qa, "published_info", AsyncMock(return_value=None)):
            result = await qa.answer_clause(Model([]), "等待期", 7, retriever=object())
        self.assertTrue(result.insufficient_evidence)

    async def test_ambiguous_exact_clause_is_not_guessed(self):
        build = SimpleNamespace(id="build")
        retriever = SimpleNamespace(exact=AsyncMock(return_value=[chunk(), chunk()]))
        with patch.object(qa, "published_info", AsyncMock(return_value=build)):
            result = await qa.answer_clause(Model([]), "第3条", 7, retriever=retriever)
        self.assertTrue(result.insufficient_evidence)

    async def test_retrieval_modes_preserve_parent_order_and_version(self):
        build = str(uuid4())
        a, b = chunk(build=build), chunk(build=build)
        docs = [SimpleNamespace(metadata={"parent_id": str(c.id)}) for c in (b, a, b)]
        store = SimpleNamespace(collection_name="test", embedding_func=SimpleNamespace(
            aembed_query=AsyncMock(return_value=[0.1])), asimilarity_search=AsyncMock(return_value=docs),
            client=SimpleNamespace(search=Mock(return_value=[[{"entity": {"parent_id": str(b.id)}},
                                                            {"entity": {"parent_id": str(a.id)}}]])))
        @asynccontextmanager
        async def session():
            yield None
        repo = SimpleNamespace(find_parent_by_id=AsyncMock(return_value=[a, b]))
        with patch("app.rag.retriever.AsyncSessionFactory", session), \
             patch("app.rag.retriever.ParentChunkRepository", return_value=repo), \
             patch("app.rag.retriever.create_reranker", return_value="ranker"):
            retriever = ParentChunkRetrieve(lambda: store)
            for mode in ("dense", "bm25", "hybrid", "rerank"):
                result = await retriever.retrieve("等待期", 7, 2, build_id=build, mode=mode)
                self.assertEqual([c.id for c in result], [b.id, a.id])
                self.assertEqual(repo.find_parent_by_id.await_args.args[1:], (7, build))
            self.assertEqual(store.client.search.call_args.kwargs["anns_field"], "sparse")
            self.assertEqual(store.asimilarity_search.await_args.kwargs["reranker"], "ranker")
            with self.assertRaises(ValueError):
                await retriever.retrieve("问题", 7, 0, build_id=build)

    def test_source_validation_and_page_matching(self):
        self.assertEqual(clause_number("第十二条 保险责任"), "第12条")
        self.assertEqual(clause_number("2.3 等待期"), "2.3")
        self.assertEqual(verified_markdown("## 标题\n正文", "# 标题\n正文"), "# 标题\n正文")
        self.assertEqual(verified_markdown("赔付金额为十元", "赔付金额为百元"), "赔付金额为十元")
        s = "这是用于验证页码的足够长的保险合同条款正文内容示例"
        self.assertEqual(page_for_section(s, ["其他", s]), 2)
        self.assertIsNone(page_for_section(s, [s, s]))


class MetricsTests(unittest.TestCase):
    def test_metrics_and_missing_labels(self):
        cases = [{"id": "a", "expected_intent": "x", "relevant_ids": ["a", "b"], "answerable": True},
                 {"id": "b", "expected_intent": "y"}]
        predictions = [{"id": "a", "intent": "x", "retrieved_ids": ["z", "b"], "source_ids": ["b", "z"],
                        "insufficient_evidence": False, "latency_ms": 10},
                       {"id": "b", "intent": "x", "latency_ms": 20}]
        report = evaluate(cases, predictions, 2)
        self.assertAlmostEqual(report["retrieval"]["recall_at_k"], .5)
        self.assertAlmostEqual(report["retrieval"]["mrr_at_k"], .5)
        self.assertAlmostEqual(report["answer"]["citation_precision"], .5)
        self.assertAlmostEqual(report["routing"]["macro_f1"], 1 / 3)
        self.assertIsNone(report["answer"]["human_factual_accuracy"])
        self.assertEqual(percentile([10, 20], .95), 20)
        with self.assertRaises(ValueError):
            evaluate(cases, predictions + [predictions[0]])


class ClauseGraphTests(unittest.IsolatedAsyncioTestCase):
    async def test_product_resolution_and_citations(self):
        @asynccontextmanager
        async def session():
            yield None
        products = SimpleNamespace(list_products=AsyncMock(return_value=[
            SimpleNamespace(id=7, name="安心医疗甲"), SimpleNamespace(id=8, name="安心医疗乙")]))
        model = Model([{"intent": "clause_qa", "product_name": "安心医疗"},
                       {"intent": "clause_qa", "product_name": "安心医疗甲"}])
        result = qa.ClauseResult(answer="等待期以合同为准。", build_id="build", retrieved_ids=["a"],
            sources=[qa.Source(id="a", product_id=7, build_id="build", document_name="甲.pdf",
                               section_path=["保险责任"])])
        with patch.object(advisor, "init_chat_model", return_value=model), \
             patch.object(advisor, "create_agent", return_value=object()), \
             patch.object(advisor, "AsyncSessionFactory", session), \
             patch.object(advisor, "ProductService", return_value=products), \
             patch.object(advisor, "answer_clause", AsyncMock(return_value=result)) as answer:
            graph = advisor.init_insurance_agents(InMemorySaver())
            config = {"configurable": {"thread_id": str(uuid4())}}
            context = InsuranceAgentContext(user_id=42)
            first = await graph.ainvoke({"messages": [HumanMessage(content="安心医疗的等待期？")]},
                                        config, context=context)
            self.assertIn("完整", first["messages"][-1].text)
            answer.assert_not_awaited()
            second = await graph.ainvoke({"messages": [HumanMessage(content="安心医疗甲呢？")]},
                                         config, context=context)
            self.assertEqual(second["sources"][0]["product_id"], 7)
            self.assertEqual(second["retrieval_build_id"], "build")
            self.assertIn("参考条款", second["messages"][-1].text)
            answer.assert_awaited_once()

