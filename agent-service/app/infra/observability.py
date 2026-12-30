"""请求范围的脱敏指标与调用耗时。"""
import time
import asyncio
import json
from contextlib import contextmanager
from contextvars import ContextVar
from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler
from app.core.logging import get_logger
from app.infra.reliability import safe_read

logger = get_logger(__name__)
request_id_var = ContextVar("request_id", default=None)
tool_cache = ContextVar("tool_cache", default=None)


@contextmanager
def span(name, **fields):
    fields.setdefault("request_id", request_id_var.get())
    start = time.perf_counter()
    error = None
    try:
        yield
    except BaseException as exc:
        error = type(exc).__name__
        raise
    finally:
        logger.info("调用完成", operation=name, duration_ms=round((time.perf_counter() - start) * 1000, 2),
                    error_type=error, **fields)


@contextmanager
def request_scope(thread_id):
    rid = request_id_var.set(request_id_var.get() or str(uuid4()))
    cache = tool_cache.set({})
    try:
        with span("chat", thread_id=str(thread_id), request_id=request_id_var.get()):
            yield request_id_var.get()
    finally:
        tool_cache.reset(cache)
        request_id_var.reset(rid)


async def cached_read(name, arguments, operation):
    cache = tool_cache.get()
    if cache is None:
        return await safe_read(operation, dependency=name, timeout=20, attempts=2)
    counter = ("__count__",)
    cache[counter] = cache.get(counter, 0) + 1
    if cache[counter] > 20:
        raise ValueError("本轮工具调用次数超出限制")
    key = (name, json.dumps(arguments, sort_keys=True, ensure_ascii=False, default=str))
    if key not in cache:
        if len(cache) >= 13:
            raise ValueError("本轮工具调用次数超出限制")
        cache[key] = asyncio.create_task(safe_read(operation, dependency=name, timeout=20, attempts=2))
    task = cache[key]
    try:
        return await task
    except BaseException:
        cache.pop(key, None)
        raise


class AgentMetrics(BaseCallbackHandler):
    """不记录提示词、工具参数、工具结果或模型回答。"""
    def __init__(self):
        self.starts = {}

    def on_tool_start(self, serialized, input_str, *, run_id, **kwargs):
        self.starts[run_id] = time.perf_counter()
        logger.info("工具开始", request_id=request_id_var.get(), tool=(serialized or {}).get("name", "unknown"))

    def on_tool_end(self, output, *, run_id, **kwargs):
        self._finish(run_id, None)

    def on_tool_error(self, error, *, run_id, **kwargs):
        self._finish(run_id, type(error).__name__)

    def _finish(self, run_id, error):
        start = self.starts.pop(run_id, None)
        if start is not None:
            logger.info("工具结束", request_id=request_id_var.get(),
                        duration_ms=round((time.perf_counter() - start) * 1000, 2), error_type=error)

    def on_llm_end(self, response, **kwargs):
        inp = out = 0
        found = False
        for group in response.generations:
            if group:
                usage = getattr(getattr(group[0], "message", None), "usage_metadata", None)
                if usage:
                    found = True
                    inp += usage.get("input_tokens", 0)
                    out += usage.get("output_tokens", 0)
        if found:
            logger.info("模型用量", request_id=request_id_var.get(), input_tokens=inp, output_tokens=out)

    def on_llm_error(self, error, **kwargs):
        logger.warning("模型调用失败", request_id=request_id_var.get(), error_type=type(error).__name__)


class RequestIdMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        rid = str(uuid4())
        token = request_id_var.set(rid)

        async def send_with_id(message):
            if message["type"] == "http.response.start":
                message["headers"] = list(message.get("headers", [])) + [(b"x-request-id", rid.encode())]
            await send(message)

        try:
            with span("http", method=scope["method"]):
                await self.app(scope, receive, send_with_id)
        finally:
            request_id_var.reset(token)

