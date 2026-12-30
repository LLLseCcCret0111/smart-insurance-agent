import unittest
from unittest.mock import AsyncMock, patch

from app.rag import legacy_test


class LegacyRagTests(unittest.IsolatedAsyncioTestCase):
    async def test_uses_real_milvus_pk_and_rejects_unknown_citations(self):
        row = {"pk": 123, "entity": {"product_id": 1, "text": "1.1 基本保险金额\n条款内容"}}
        source = legacy_test.source_for(row)
        self.assertTrue(source.id.endswith(":123"))
        self.assertTrue(source.build_id.startswith("legacy:"))
        with patch.object(legacy_test, "legacy_settings", legacy_test.LegacyTestSettings(
                RAG_LEGACY_TEST_ENABLED=True)), \
             patch.object(legacy_test, "search_legacy", return_value=[row]), \
             patch.object(legacy_test, "invoke_structured", AsyncMock(return_value=legacy_test.ClauseAnswer(
                 answer="不可信", source_ids=["unknown"], insufficient_evidence=False))):
            result = await legacy_test.answer_legacy_test(None, "测试条款")
        self.assertTrue(result.insufficient_evidence)
        self.assertEqual(result.sources, [])
