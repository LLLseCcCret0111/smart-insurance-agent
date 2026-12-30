"""由管理员显式创建账户，已有账户不会被覆盖。"""
import argparse
import asyncio
from getpass import getpass
from sqlalchemy import select
from app.infra.database import AsyncSessionFactory, close_database
from app.modules.account.models import User
from app.modules.account.security import passwords


async def create(username, email, password):
    try:
        async with AsyncSessionFactory.begin() as session:
            existing = await session.scalar(select(User.id).where(
                (User.username == username) | (User.email == email)))
            if existing:
                raise ValueError("用户名或邮箱已存在，未修改已有账户")
            hashed = await asyncio.to_thread(passwords.hash, password)
            session.add(User(username=username, email=email, password_hash=hashed,
                             display_name=username, status="active"))
    finally:
        await close_database()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--username", required=True)
    parser.add_argument("--email", required=True)
    args = parser.parse_args()
    if not args.username.strip() or not args.email.strip():
        raise SystemExit("用户名和邮箱不能为空")
    password = getpass("新账户密码（至少 12 位）")
    if not 12 <= len(password) <= 128 or password != getpass("再次输入密码"):
        raise SystemExit("密码长度不足或两次输入不一致")
    asyncio.run(create(args.username.strip(), args.email.strip(), password))
    print("账户已创建。")


if __name__ == "__main__":
    main()
