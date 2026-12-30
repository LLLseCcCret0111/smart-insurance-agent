import asyncio
import re
from collections import OrderedDict
from time import monotonic
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select, func, or_
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from app.infra.auth import get_current_user_id
from app.infra.database import get_session
from app.modules.account.models import User
from app.modules.account.security import issue_token, verify_password, passwords

router = APIRouter(prefix="/api/v1/auth", tags=["账户"])
_attempts = OrderedDict()
_guard = asyncio.Lock()


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=128)


class RegisterRequest(BaseModel):
    username: str = Field(min_length=3, max_length=32, pattern=r"^[a-zA-Z0-9_]+$")
    email: str = Field(min_length=5, max_length=254)
    password: str = Field(min_length=8, max_length=128)

    @field_validator("username", "email", mode="before")
    @classmethod
    def normalize(cls, value):
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("email")
    @classmethod
    def validate_email(cls, value):
        if not re.fullmatch(r"[^\s@]+@[^\s@.]+(?:\.[^\s@.]+)+", value):
            raise ValueError("邮箱格式不正确")
        return value


class UserView(BaseModel):
    id: int
    username: str
    email: str
    displayName: str | None


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserView


def view(user):
    return UserView(id=user.id, username=user.username, email=user.email, displayName=user.display_name)


async def check_rate(ip, action="login"):
    async with _guard:
        now = monotonic()
        key = (action, ip)
        start, count = _attempts.pop(key, (now, 0))
        if now - start >= 60:
            start, count = now, 0
        if count >= 20:
            _attempts[key] = (start, count)
            raise HTTPException(429, "登录尝试过多，请一分钟后重试", headers={"Retry-After": "60"})
        _attempts[key] = (start, count + 1)
        while len(_attempts) > 4096:
            _attempts.popitem(last=False)


@router.post("/login", response_model=LoginResponse)
async def login(data: LoginRequest, request: Request, session: Annotated[AsyncSession, Depends(get_session)]):
    await check_rate(request.client.host if request.client else "unknown")
    username = data.username.strip()
    user = await session.scalar(select(User).where(User.username == username))
    if not user:
        matches = (await session.scalars(select(User).where(func.lower(User.username) == username.lower()).limit(2))).all()
        user = matches[0] if len(matches) == 1 else None
    valid = await asyncio.to_thread(verify_password, data.password, user.password_hash if user else None)
    if not valid or not user or user.status != "active":
        raise HTTPException(401, "用户名或密码错误", headers={"WWW-Authenticate": "Bearer"})
    try:
        token = issue_token(user.id)
    except RuntimeError:
        raise HTTPException(503, "登录服务尚未配置") from None
    return LoginResponse(access_token=token, user=view(user))


@router.post("/register", response_model=LoginResponse, status_code=201)
async def register(data: RegisterRequest, request: Request,
                   session: Annotated[AsyncSession, Depends(get_session)]):
    await check_rate(request.client.host if request.client else "unknown", "register")
    existing = await session.scalar(select(User.id).where(or_(
        func.lower(User.username) == data.username, func.lower(User.email) == data.email)))
    if existing:
        raise HTTPException(409, "用户名或邮箱已被使用")
    hashed = await asyncio.to_thread(passwords.hash, data.password)
    user = User(username=data.username, email=data.email, password_hash=hashed,
                display_name=data.username, status="active")
    try:
        session.add(user)
        await session.flush()
        try:
            token = issue_token(user.id)
        except RuntimeError:
            raise HTTPException(503, "登录服务尚未配置") from None
        await session.commit()
    except IntegrityError:
        await session.rollback()
        raise HTTPException(409, "用户名或邮箱已被使用") from None
    except Exception:
        await session.rollback()
        raise
    return LoginResponse(access_token=token, user=view(user))


@router.get("/me", response_model=UserView)
async def me(user_id: Annotated[int, Depends(get_current_user_id)],
             session: Annotated[AsyncSession, Depends(get_session)]):
    user = await session.scalar(select(User).where(User.id == user_id, User.status == "active"))
    if not user:
        raise HTTPException(401, "账户不存在或已停用")
    return view(user)
