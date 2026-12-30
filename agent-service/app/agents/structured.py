"""有界的模型结构化输出调用。"""
import asyncio
from typing import TypeVar

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, ValidationError
from app.core.logging import get_logger

logger = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)


class StructuredOutputError(RuntimeError):
    pass


async def invoke_structured(model, schema: type[T], messages, attempts: int = 2) -> T:
    if not 1 <= attempts <= 3:
        raise ValueError("attempts 必须在 1 到 3 之间")
    chain = model.with_structured_output(schema)
    current = list(messages)
    for attempt in range(attempts):
        try:
            async with asyncio.timeout(45):
                result = await chain.ainvoke(current)
            return schema.model_validate(result)
        except (ValidationError, OutputParserException) as exc:
            logger.warning("结构化输出校验失败", schema=schema.__name__, attempt=attempt + 1)
            if attempt + 1 == attempts:
                raise StructuredOutputError(f"{schema.__name__} 输出校验失败") from exc
            # 不回传原始输出，避免将敏感内容带入下一次请求。
            current.append(HumanMessage(content=f"上次输出未通过 {schema.__name__} 格式校验，请严格按给定 Schema 重新生成。"))
    raise AssertionError("unreachable")

