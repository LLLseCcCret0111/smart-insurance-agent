"""Windows 上为异步 psycopg 提供 Selector 事件循环。"""
import asyncio


def selector_loop_factory():
    return asyncio.SelectorEventLoop()
