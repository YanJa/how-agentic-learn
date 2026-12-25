"""通过高德官方 MCP 服务查询地点与步行路线；沿用原登记表与循环。

这是 2.4.4 节「接入地图服务」：
  前面 documents_server 是本地子进程（stdio 传输），
  高德地图是远程服务（streamable HTTP 传输）——但接入模式完全一致：
  连接 → 拉工具定义 → 登记到 ToolRegistry → 循环里统一 execute。

只需接入当前任务需要的 4 个只读工具，定义仍从服务端动态取得。
"""
import asyncio
import os
from contextlib import asynccontextmanager
from datetime import timedelta
from urllib.parse import quote

# 只接入任务需要的工具；名字来自高德 MCP 服务的工具清单。
TOOLS = {"maps_text_search", "maps_geo", "maps_direction_walking", "maps_search_detail"}


def register_remote(registry, session, definitions):
    """把远程工具登记到助手自己的登记表，执行入口是 call_tool 的包装。"""
    loop = asyncio.get_running_loop()

    def handler(name):
        def invoke(**arguments):
            # 同步循环 → 异步会话的桥接（和 documents 的 read_remote 同样套路）。
            future = asyncio.run_coroutine_threadsafe(session.call_tool(name, arguments), loop)
            try:
                result = future.result(timeout=65)
            except TimeoutError:
                future.cancel()
                return {"ok": False, "error": "地图查询超时，请稍后再试。"}
            except Exception:
                # 连接中断（ConnectError）等也要转成友好错误：
                # 不能让底层异常冒泡到 TaskGroup，否则整个循环会崩溃。
                future.cancel()
                return {"ok": False, "error": "地图服务连接中断，请稍后重试。"}
            if result.isError:
                return {"ok": False, "error": "地图服务未完成查询，请检查地点和服务权限。"}
            # 关键：协议成功 ≠ 业务成功。保留原始业务状态供模型核对，
            # 不把错误笼统替换为空内容（文档 2.4.3 的要求）。
            return {"ok": True, "source": "高德地图 MCP",
                    "data": result.structuredContent if result.structuredContent is not None else
                    [item.text for item in result.content if item.type == "text"]}
        return invoke

    # 防御：服务端工具清单变化时宁可报错，也不要登记错的工具。
    found = {tool.name for tool in definitions}
    if not TOOLS <= found:
        raise RuntimeError("地图服务工具清单已变化，请核对接入文档。")

    for tool in definitions:
        if tool.name in TOOLS:
            registry.add(tool.name, tool.description or tool.name, tool.inputSchema, handler(tool.name))


@asynccontextmanager
async def map_service(registry):
    """异步上下文：进入时连接高德 MCP、拉工具定义并登记；退出时释放连接。

    高德服务在长时间会话后可能单方面关闭 HTTP 连接，退出阶段的清理
    可能抛 ConnectError。任务本身已完成时，这个清理错误不应导致程序失败。
    """
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client

    key = os.getenv("AMAP_API_KEY", "").strip()
    if not key:
        raise ValueError("请在 .env 中填写 AMAP_API_KEY（Web 服务类型的 Key）。")

    # URL 里带凭据：绝不能写进运行记录、也不能把异常原文打印出来。
    url = "https://mcp.amap.com/mcp?key=" + quote(key, safe="")

    try:
        async with streamablehttp_client(url) as (reader, writer, _):
            async with ClientSession(reader, writer, read_timeout_seconds=timedelta(seconds=60)) as session:
                await session.initialize()

                # 工具清单可能分页：逐页拉取直到没有 nextCursor。
                definitions = []
                cursor = None
                while True:
                    page = await session.list_tools(cursor=cursor)
                    definitions.extend(page.tools)
                    cursor = page.nextCursor
                    if not cursor:
                        break

                register_remote(registry, session, definitions)
                yield  # 保持连接直到循环结束
    except Exception as exc:
        # 只在「循环已经跑完」后才忽略清理错误：
        # 判断依据是 registry 里是否已登记了地图工具（说明进入阶段成功）。
        if any(name.startswith("maps_") for name in registry.tools):
            return  # 任务已完成，清理连接时的错误可以忽略
        raise  # 进入阶段就失败，必须报错
