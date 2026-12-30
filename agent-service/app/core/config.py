from pathlib import Path

from dashscope import settings
from pydantic import Field,computed_field,PostgresDsn,SecretStr
from pydantic_settings import BaseSettings,SettingsConfigDict

# 定位项目的根目录
APP_ROOT = Path(__file__).resolve().parents[2]
# print('项目根目录',APP_ROOT)

class EnvSettings(BaseSettings):
    """公共settings-配置.env文件位置"""
    model_config = SettingsConfigDict(
        env_file=APP_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

class AppSettings(EnvSettings):
    """应用配置"""
    name: str = Field(alias="APP_NAME")
    host: str = Field(alias="APP_HOST",default='127.0.0.1')
    port: int = Field(alias='APP_PORT',default=8001)
    debug : bool = Field(alias="APP_DEBUG",default=True,description="是否开启FastAPI调试模式")

class DatabaseSettings(EnvSettings):
    """数据库相关设置"""
    host: str = Field(alias="DB_HOST", default="localhost")
    port: int = Field(alias="DB_PORT", default=5432)
    name: str = Field(alias="DB_NAME", default="insurance")
    user: str = Field(alias="DB_USER", default="insurance")
    password: str = Field(alias="DB_PASSWORD", default="insurance123")

    # 数据库连接池相关配置
    echo: bool = Field(alias="DB_ECHO",default=False)
    pool_size: int = Field(alias="DB_POOL_SIZE", default=10)
    max_overflow: int = Field(alias='DB_MAX_OVERFLOW',default=10)
    pool_timeout: int = Field(alias="DB_POOL_TIMEOUT", default=30)
    pool_recycle: int = Field(alias='DB_POOL_RECYCLE',default=1800)

    def build_url(self, scheme: str):
        # 自动拼接URL路径
        return PostgresDsn.build(
            scheme=scheme,
            host=self.host,
            port=self.port,
            username=self.user,
            password=self.password,
            path=self.name
        ).encoded_string()

    @computed_field
    @property
    def url(self) -> str:
        # 自动拼接URL路径
        return self.build_url("postgresql+asyncpg")

    @computed_field
    @property
    def checkpoint_url(self) -> str:
        # 自动拼接URL路径
        return self.build_url("postgresql")


class LLMSettings(EnvSettings):
    """模型相关配置"""
    api_key: str = Field(alias="DEEPSEEK_API_KEY")
    chat_model: str = Field(alias="CHAT_MODEL", default="deepseek-flash")


class AuthSettings(EnvSettings):
    """HS256 登录令牌配置。未配置密钥时拒绝认证。"""
    secret: SecretStr | None = Field(default=None, alias="JWT_SECRET")
    issuer: str = Field(default="insurance-auth", alias="JWT_ISSUER")
    audience: str = Field(default="insurance-api", alias="JWT_AUDIENCE")
    access_token_minutes: int = Field(default=60, gt=0, le=1440, alias="JWT_ACCESS_TOKEN_MINUTES")

class LoggingSettings(EnvSettings):
    """日志相关配置"""
    level: str = Field(alias='LOGGING_LEVEL',default="INFO")
    # 可选值：DEBUG、INFO、WARNING、ERROR、CRITICAL


class RAGSettings(EnvSettings):
    """RAG 相关配置"""
    mineru_token :str = Field(alias = "MINERU_TOKEN")
    milvus_host : str = Field(alias = "MILVUS_HOST",default='127.0.0.1')
    milvus_port :int  = Field(alias='MILVUS_PORT',default =19530)

    @computed_field
    @property
    def milvus_url(self) ->str :
        return f'http://{self.milvus_host}:{self.milvus_port}'

class Settings(BaseSettings):
    app: AppSettings = Field(default_factory=AppSettings)
    db: DatabaseSettings = Field(default_factory=DatabaseSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    auth: AuthSettings = Field(default_factory=AuthSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)
    rag : RAGSettings = Field(default_factory= RAGSettings)



settings  = Settings()
if __name__ == "__main__":
    print(settings.app.name)
    # print('项目根目录',APP_ROOT)
    pass

