import unittest
from types import SimpleNamespace
from unittest.mock import patch

import bcrypt
import jwt
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.modules.account import security, router as account_router
from app.infra import auth
from app.infra.database import get_session


class LoginTests(unittest.TestCase):
    def test_bcrypt_login_and_bearer_identity(self):
        hashed = bcrypt.hashpw(b"test-password", bcrypt.gensalt(rounds=4)).decode()
        user = SimpleNamespace(id=17, username="tester", email="test@example.invalid",
                               display_name="测试", status="active", password_hash=hashed)

        class Session:
            async def scalar(self, stmt):
                return user

        async def session():
            yield Session()

        config = SimpleNamespace(auth=SimpleNamespace(
            secret=SecretStr("test-secret-with-at-least-32-bytes-long"),
            issuer="insurance-auth", audience="insurance-api", access_token_minutes=60))
        app = FastAPI()
        app.include_router(account_router.router)
        app.dependency_overrides[get_session] = session
        account_router._attempts.clear()
        with patch.object(security, "settings", config), patch.object(auth, "settings", config), TestClient(app) as client:
            self.assertEqual(client.post("/api/v1/auth/login", json={
                "username": "tester", "password": "wrong"}).status_code, 401)
            response = client.post("/api/v1/auth/login", json={"username": "tester", "password": "test-password"})
            self.assertEqual(response.status_code, 200)
            token = response.json()["access_token"]
            self.assertEqual(jwt.decode(token, config.auth.secret.get_secret_value(), algorithms=["HS256"],
                                        audience="insurance-api")["sub"], "17")
            self.assertEqual(client.get("/api/v1/auth/me").status_code, 401)
            self.assertEqual(client.get("/api/v1/auth/me", headers={"Authorization": "Bearer " + token}).status_code, 200)
            self.assertEqual(client.get("/api/v1/auth/me", headers={"x-user-id": "17"}).status_code, 401)

    def test_unknown_hash_is_rejected(self):
        self.assertFalse(security.verify_password("password", "invalid-hash"))
        self.assertFalse(security.verify_password("password", None))

    def test_registration_hashes_password_and_returns_token(self):
        class Session:
            user = None
            committed = False

            async def scalar(self, stmt):
                return None

            def add(self, user):
                self.user = user

            async def flush(self):
                self.user.id = 23

            async def commit(self):
                self.committed = True

            async def rollback(self):
                pass

        db = Session()

        async def session():
            yield db

        config = SimpleNamespace(auth=SimpleNamespace(
            secret=SecretStr("test-secret-with-at-least-32-bytes-long"),
            issuer="insurance-auth", audience="insurance-api", access_token_minutes=60))
        app = FastAPI()
        app.include_router(account_router.router)
        app.dependency_overrides[get_session] = session
        account_router._attempts.clear()
        with patch.object(security, "settings", config), TestClient(app) as client:
            invalid = client.post("/api/v1/auth/register", json={
                "username": "test", "email": "bad", "password": "short"})
            self.assertEqual(invalid.status_code, 422)
            response = client.post("/api/v1/auth/register", json={
                "username": "Tester", "email": "TEST@example.com", "password": "test-password"})
            self.assertEqual(response.status_code, 201)
            self.assertEqual(response.json()["user"]["username"], "tester")
            self.assertTrue(response.json()["access_token"])
        self.assertTrue(db.committed)
        self.assertNotEqual(db.user.password_hash, "test-password")
        self.assertTrue(security.verify_password("test-password", db.user.password_hash))

    def test_registration_duplicate_is_rejected(self):
        class Session:
            async def scalar(self, stmt):
                return 1

        async def session():
            yield Session()

        app = FastAPI()
        app.include_router(account_router.router)
        app.dependency_overrides[get_session] = session
        account_router._attempts.clear()
        with TestClient(app) as client:
            response = client.post("/api/v1/auth/register", json={
                "username": "tester", "email": "test@example.com", "password": "test-password"})
        self.assertEqual(response.status_code, 409)
