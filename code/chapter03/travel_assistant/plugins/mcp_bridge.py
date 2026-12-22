"""2.4 节：MCP 客户端桥接——连接服务端、拉工具定义、登记到 ToolRegistry。

难点：MCP 的 ClientSession 必须活在 asyncio 事件循环里，
而 agent_loop 是同步的（第一章就是同步循环）。
解决：把会话留在异步线程，同步循环通过 run_coroutine_threadsafe 调用它。
"""
import asyncio
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
import sys


@asynccontextmanager
async def document_service(registry):
    """异步上下文管理器：进入时建立会话并登记工具，退出时释放连接。

    连接必须覆盖整个行动循环——登记工具只是拿到「能做什么」的说明，
    后续每次实际调用都要复用同一个会话，所以不能在登记后就关闭。
    """
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    # 用当前解释器启动服务端子进程，运行 documents_server.py。
    parameters = StdioServerParameters(
        command=sys.executable,
        args=[str(Path(__file__).with_name("documents_server.py"))],
    )

    async with stdio_client(parameters) as (reader, writer):
        async with ClientSession(reader, writer, read_timeout_seconds=timedelta(seconds=30)) as session:
            # 1) 初始化会话：协商协议版本与能力。
            await session.initialize()

            # 2) tools/list：拉取服务端发布的工具定义。
            tools = await session.list_tools()
            definition = next(t for t in tools.tools if t.name == "read_document")

            # 记住当前事件循环，供同步线程回调使用。
            loop = asyncio.get_running_loop()

            def read_remote(**arguments):
                """同步函数：供 registry.execute() 调用。

                主循环在同步线程里，不能直接 await，所以用 run_coroutine_threadsafe
                把 session.call_tool() 提交给 MCP 所在的事件循环，并等待结果。
                """
                future = asyncio.run_coroutine_threadsafe(
                    session.call_tool("read_document", arguments), loop,
                )
                try:
                    result = future.result(timeout=35)
                except TimeoutError:
                    future.cancel()
                    raise
                # 3) 检查 isError：工具执行失败的标志，不能笼统当空内容。
                if result.isError:
                    return {"ok": False, "error": "MCP 资料读取失败，请检查文件名。"}
                # 优先用结构化结果（FastMCP 返回的 dict）；
                # 否则退回文本结果列表。
                if result.structuredContent is not None:
                    return result.structuredContent
                return {"ok": True, "content": [
                    item.text for item in result.content if item.type == "text"
                ]}

            # 4) 登记到助手自己的登记表：执行入口不是本地函数，而是 read_remote。
            #    definitions() 会把它作为普通工具提供给模型，execute() 自动派发。
            registry.add(definition.name, definition.description or "读取旅行资料",
                         definition.inputSchema, read_remote)
            yield  # 保持会话打开，直到行动循环结束（由 with 控制）
