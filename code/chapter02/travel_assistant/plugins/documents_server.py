"""2.4 节：MCP 服务端——把本地的 read_document 发布成 MCP 工具。

MCP = Model Context Protocol，连接 AI 应用和外部能力的开放协议。
三个角色：
  宿主(host)   = 旅行助手（负责模型调用、工具可见性、结果组织）
  客户端(client)= 助手内部负责 MCP 通信的组件
  服务端(server)= 独立进程，提供能力（这里就是本文件）

通信方式用 stdio：客户端启动这个进程，双方通过标准输入/输出交换协议消息。
注意：stdout 被协议占用，服务端不能 print 任何日志到 stdout！
"""
from pathlib import Path
import sys
from typing import Any

# 让服务端进程能 import 到上一级的 travel_tools.py
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcp.server.fastmcp import FastMCP
from travel_tools import read_document as read_local_document  # 复用第一章的原函数

# FastMCP 会依据函数类型标注和 docstring 自动生成工具定义（name/description/inputSchema）。
server = FastMCP("旅行资料")


@server.tool()
def read_document(name: str) -> dict[str, Any]:
    """按相对路径读取旅行资料目录中的 UTF-8 文件。"""
    # 实际读取仍调用原来的本地函数，目录范围与路径检查规则继续生效。
    return read_local_document(name)


if __name__ == "__main__":
    # stdio 传输：通过 stdin/stdout 通信，不要往 stdout 打印日志。
    server.run(transport="stdio")
