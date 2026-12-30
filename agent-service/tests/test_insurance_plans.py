import unittest
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.infra.auth import get_current_user_id
from app.infra.database import get_session
from app.modules.insurance_plan import router as plans
from app.modules.insurance_plan.service import PlanOperationConflict


class PlanApiTests(unittest.TestCase):
    def setUp(self):
        self.app = FastAPI()
        self.app.include_router(plans.router)
        self.app.dependency_overrides[get_current_user_id] = lambda: 42
        self.app.dependency_overrides[get_session] = lambda: None
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)
        self.key = str(uuid4())
        self.body = {"plan_name": "测试方案", "insured_profile": {"annual_budget": 8000},
                     "items": [{"product_id": 1, "product_name": "产品", "category": "medical"}]}

    def test_save_uses_authenticated_user_and_key(self):
        plan_id = uuid4()
        with patch.object(plans.InsurancePlanService, "create_plan", new_callable=AsyncMock,
                          return_value=plan_id) as save:
            response = self.client.post("/api/v1/insurance-plans", json=self.body,
                                        headers={"Idempotency-Key": self.key})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["id"], str(plan_id))
        self.assertEqual(save.await_args.args[0], 42)
        self.assertEqual(str(save.await_args.args[2]), self.key)

    def test_conflict_and_invalid_request(self):
        with patch.object(plans.InsurancePlanService, "create_plan", new_callable=AsyncMock,
                          side_effect=PlanOperationConflict("确认编号冲突")):
            response = self.client.post("/api/v1/insurance-plans", json=self.body,
                                        headers={"Idempotency-Key": self.key})
        self.assertEqual(response.status_code, 409)
        self.assertEqual(self.client.post("/api/v1/insurance-plans", json=self.body).status_code, 422)

    def test_auth_is_required(self):
        self.app.dependency_overrides.pop(get_current_user_id)
        self.assertEqual(self.client.post("/api/v1/insurance-plans", json=self.body,
                                          headers={"Idempotency-Key": self.key}).status_code, 401)
