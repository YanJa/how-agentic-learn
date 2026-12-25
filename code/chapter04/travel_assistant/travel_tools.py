"""工具函数：只做「真正干活」的部分，不涉及模型、循环、注册表。

为什么拆出来：
  第 1 章所有东西都在一个 main.py 里。第 2 章引入 ToolRegistry 后，
  工具函数应当是可复用的「普通函数」——注册表只保存它们的函数对象，
  调用时由 registry.execute() 统一传参进来。所以把函数单独放一个文件。
"""
from pathlib import Path

# ROOT 指向本文件所在目录（travel_assistant/），用 __file__ 而非 cwd，
# 这样从任何目录运行脚本都能找到 documents/。
ROOT = Path(__file__).resolve().parent


def read_document(name):
    """读取 documents/ 目录下的 UTF-8 文本文件。"""
    # 防御 1：参数本身必须是非空字符串（模型有时会传数字或空串）。
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name 必须是非空的相对文件路径")

    # 防御 2：不允许越界读取。把基础目录和拼接后的路径都 resolve()，
    # 再检查目标是否仍在基础目录内，防止 ../../etc/passwd 这类路径穿越。
    relative = Path(name)
    base = (ROOT / "documents").resolve()
    path = (base / relative).resolve()
    if relative.is_absolute() or relative.drive or not path.is_relative_to(base):
        raise ValueError("只允许读取资料目录内的文件")
    if not path.is_file():
        raise ValueError("文件不存在或路径不是文件")

    # 返回 dict 而不是纯文本：带上 ok / name，模型能知道「读的是哪个文件、成没成功」。
    return {
        "ok": True,
        "name": path.relative_to(base).as_posix(),
        "text": path.read_text(encoding="utf-8"),
    }


def search_web(client, query):
    """调用 Tavily 搜索网页，返回标题、链接、摘要。"""
    # 同样先校验参数：搜索是花钱/花额度的操作，不能让模型随便传个空串就调用。
    if not isinstance(query, str) or not query.strip() or len(query) > 200:
        raise ValueError("query 必须为 1 到 200 个字符的非空文本")

    # 把模型给的关键词交给搜索服务；限制结果数、截断摘要，控制回灌到上下文的体积。
    response = client.search(
        query=query, search_depth="basic", max_results=3,
        include_answer=False, include_raw_content=False, timeout=30,
    )
    return {
        "ok": True,
        "query": query,
        "results": [
            {"title": item["title"], "url": item["url"], "content": item["content"][:1500]}
            for item in response["results"]
        ],
    }
