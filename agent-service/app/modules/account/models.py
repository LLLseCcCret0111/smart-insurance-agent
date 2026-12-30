from sqlalchemy import BigInteger, String
from sqlalchemy.orm import Mapped, mapped_column
from app.common.models import Base


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    username: Mapped[str] = mapped_column(String)
    email: Mapped[str] = mapped_column(String)
    password_hash: Mapped[str] = mapped_column(String)
    display_name: Mapped[str | None] = mapped_column(String)
    status: Mapped[str] = mapped_column(String)
