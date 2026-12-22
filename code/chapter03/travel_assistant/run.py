"""第 3 章入口：连续对话 + 明确命令更新约束 + 查看每轮真正提交的输入。

运行后先完成首轮行程，然后可以输入：
  /walk 5       —— 每日步行上限改为 5 公里
  /budget 1200  —— 总预算改为 1200 元
  /return 16:00 —— 第二天返回截止时间改为 16:00
  /quit         —— 退出
命令只更新 TaskState 的确认值并追加一条用户消息；旧要求留在完整历史里。
"""
import argparse
import asyncio
from datetime import datetime
import os
import json
import math
import re
from pathlib import Path
import tomllib
import uuid

from dotenv import load_dotenv

from context import Archive, ContextBuilder, TaskState
from harness import run_agent
from model_client import ChatCompletionsClient

ROOT = Path(__file__).resolve().parent


def user_update(text, state):
    """把用户命令解析为状态更新 + 一条给模型的新任务消息。"""
    command, _, value = text.partition(" ")
    fields = {"/walk": ("walk_km_per_day", "每日步行上限"),
              "/budget": ("budget_yuan", "总预算"),
              "/return": ("return_by", "第二天返回龙翔桥取行李的截止时间")}
    if command not in fields:
        if text.startswith("/"):
            raise ValueError("可用命令：/walk 数值、/budget 数值、/return HH:MM、/quit")
        return text  # 普通自然语言：直接作为新任务发给模型
    field, label = fields[command]
    if command == "/return":
        if not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", value):
            raise ValueError("时间请填写 HH:MM，例如 16:00")
        confirmed = "第二天 " + value + " 前返回龙翔桥取行李"
    else:
        confirmed = float(value)
        if not math.isfinite(confirmed) or confirmed <= 0:
            raise ValueError("请填写大于 0 的数值")
    # 关键：只有这里能调用 confirm，且记录来源（用户命令文本）。
    state.confirm(field, confirmed, text)
    return f"我确认将{label}改为 {value}，其余要求不变。请读取当前行程，修改后保存并回读。"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", action="store_true", help="高德 MCP 地图工具")
    parser.add_argument("--mcp", action="store_true", help="MCP 资料读取")
    parser.add_argument("--skill", action="store_true", help="启用 Skill")
    parser.add_argument("--task", help="替换默认任务")
    parser.add_argument("--once", action="store_true", help="完成首轮后退出")
    args = parser.parse_args()

    # 默认配置（也可放 config.toml，这里内联省事）。
    config = {
        "max_calls": 40, "max_tools": 60, "max_searches": 4,
        "plugins": {"mcp": args.mcp, "skill": args.skill,
                    "discovery": False, "maps": args.maps},
        "task": args.task or (
            "读取 A.md 和 B.md，搜索相关资料，安排杭州两日游，"
            "注明待确认事项，保存为 itinerary.md 并回读。"
        ),
    }
    load_dotenv(ROOT.parent / ".env", override=False)  # .env 在 chapter03/ 根目录
    required = ("BOOK_BASE_URL", "BOOK_API_KEY", "BOOK_MODEL")
    missing = [k for k in required if not os.getenv(k)]
    if missing:
        raise SystemExit("请配置 .env：" + ", ".join(missing))

    search_client = None
    if os.getenv("TAVILY_API_KEY"):
        from tavily import TavilyClient
        search_client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])

    output = ROOT / "runs" / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6])
    (output / "archive").mkdir(parents=True)
    print("本次输出：", output)
    client = ChatCompletionsClient(os.environ["BOOK_API_KEY"], os.environ["BOOK_BASE_URL"])

    state = TaskState()
    (output / "state.json").write_text(json.dumps(state.values, ensure_ascii=False, indent=2), encoding="utf-8")
    archive = Archive(output / "archive")
    # 输入预算：总 60000，预留 5000 → 本轮输入上限 55000。
    # 首轮任务里模型连续调用十几次工具都属同一轮（按 user 消息切分），
    # 本轮工具结果完整保留不压缩，所以预算要足够大；连续修改场景才体现压缩效果。
    builder = ContextBuilder(state, archive, max_tokens=60000, reserve_tokens=5000)
    messages = []

    while True:
        try:
            answer = asyncio.run(run_agent(client, os.environ["BOOK_MODEL"], config,
                                           output, search_client, messages, builder))
        except Exception as exc:
            raise SystemExit(f"运行停止（{type(exc).__name__}）：{str(exc)[:150]}；检查 messages.json。") from None
        (output / "answer.md").write_text(answer, encoding="utf-8")
        print(answer)
        print("\n行程：", output / "itinerary.md")
        if args.once:
            break
        print("\n继续提问，或 /walk 5、/budget 1200、/return 16:00；/quit 退出。")
        while True:
            try:
                text = input("你：").strip()
            except (EOFError, KeyboardInterrupt):
                return
            if text == "/quit":
                return
            if not text:
                continue
            try:
                config["task"] = user_update(text, state)
            except ValueError as exc:
                print(exc)
                continue
            (output / "state.json").write_text(json.dumps(state.values, ensure_ascii=False, indent=2), encoding="utf-8")
            break


if __name__ == "__main__":
    main()
