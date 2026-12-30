"""为本地开发服务生成 JWT 密钥，不修改数据库。"""
import os
import re
import secrets
from app.core.config import APP_ROOT, settings


def set_local_value(key, value):
    path = APP_ROOT / ".env"
    content = path.read_text(encoding="utf-8-sig") if path.exists() else ""
    pattern = rf"(?m)^{re.escape(key)}\s*=.*$"
    line = f"{key}={value}"
    content = re.sub(pattern, lambda _: line, content) if re.search(pattern, content) else content.rstrip() + "\n" + line + "\n"
    path.write_text(content, encoding="utf-8")


def main():
    if not settings.app.debug:
        raise RuntimeError("非调试环境请通过部署系统配置 JWT_SECRET")
    if settings.auth.secret:
        if len(settings.auth.secret.get_secret_value().encode()) < 32:
            raise RuntimeError("已有 JWT_SECRET 长度不足，请手动调整")
        print("JWT_SECRET 已配置，未修改。")
        return
    if "JWT_SECRET" in os.environ:
        raise RuntimeError("请先移除空的 JWT_SECRET 环境变量覆盖")
    set_local_value("JWT_SECRET", secrets.token_urlsafe(48))
    print("本地 JWT_SECRET 已写入 .env，请重启后端。")


if __name__ == "__main__":
    main()
