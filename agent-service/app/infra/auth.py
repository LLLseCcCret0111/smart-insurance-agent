from typing import Annotated

import jwt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.config import settings

bearer = HTTPBearer(auto_error=False)


def get_current_user_id(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> int:
    """身份只来自验证通过的令牌，不信任客户端提供的用户 ID。"""
    unauthorized = HTTPException(
        status_code=401, detail="身份凭证无效或已过期",
        headers={"WWW-Authenticate": "Bearer"},
    )
    if not credentials or not settings.auth.secret:
        raise unauthorized
    try:
        claims = jwt.decode(
            credentials.credentials, settings.auth.secret.get_secret_value(),
            algorithms=["HS256"], issuer=settings.auth.issuer,
            audience=settings.auth.audience, options={"require": ["exp", "sub", "iss", "aud"]},
        )
        subject = claims["sub"]
        if not isinstance(subject, str) or not subject.isascii() or not subject.isdecimal():
            raise ValueError("invalid subject")
        user_id = int(subject)
        if not 0 < user_id < 2**63:
            raise ValueError("invalid user id")
        return user_id
    except (jwt.PyJWTError, ValueError):
        raise unauthorized from None
