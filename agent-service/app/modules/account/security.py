from datetime import datetime, timedelta, timezone
import secrets
import jwt
from pwdlib import PasswordHash
from pwdlib.exceptions import PwdlibError
from argon2.exceptions import VerificationError
from pwdlib.hashers.argon2 import Argon2Hasher
from pwdlib.hashers.bcrypt import BcryptHasher
from app.core.config import settings

passwords = PasswordHash((Argon2Hasher(), BcryptHasher()))
# 未找到用户时执行同等开销的验证。
_dummy_hash = passwords.hash(secrets.token_urlsafe(32))


def verify_password(password: str, stored: str | None) -> bool:
    try:
        valid = passwords.verify(password, stored or _dummy_hash)
        return bool(stored) and valid
    except (PwdlibError, VerificationError, ValueError, TypeError):
        return False


def issue_token(user_id: int) -> str:
    secret = settings.auth.secret
    if not secret or len(secret.get_secret_value().encode()) < 32:
        raise RuntimeError("JWT 签名密钥未配置或长度不足")
    now = datetime.now(timezone.utc)
    return jwt.encode({"sub": str(user_id), "iss": settings.auth.issuer, "aud": settings.auth.audience,
                       "iat": now, "exp": now + timedelta(minutes=settings.auth.access_token_minutes)},
                      secret.get_secret_value(), algorithm="HS256")
