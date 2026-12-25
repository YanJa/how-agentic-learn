"""在同一循环上组合检索和记忆；--remember 保存明确确认的要求。"""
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

from harness import run_agent
from context import Archive, ContextBuilder, TaskState
from model_client import ChatCompletionsClient

ROOT = Path(__file__).resolve().parent


def user_update(text, state):
    command, _, value = text.partition(" ")
    fields = {"/walk": ("walk_km_per_day", "每日步行上限"),
              "/budget": ("budget_yuan", "总预算"),
              "/return": ("return_by", "第二天返回龙翔桥取行李的截止时间")}
    if command not in fields:
        if text.startswith("/"):
            raise ValueError("可用命令：/walk 数值、/budget 数值、/return HH:MM、/quit")
        return text
    field, label = fields[command]
    if command == "/return":
        if not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", value):
            raise ValueError("时间请填写 HH:MM，例如 16:00")
        confirmed = "第二天 " + value + " 前返回龙翔桥取行李"
    else:
        confirmed = float(value)
        if not math.isfinite(confirmed) or confirmed <= 0:
            raise ValueError("请填写大于 0 的数值")
    state.confirm(field, confirmed, text)
    return f"我确认将{label}改为 {value}，其余要求不变。请读取当前行程，修改后保存并回读。"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", action="store_true", help="通过高德 MCP 查询地点和步行路线")
    parser.add_argument("--mcp", action="store_true", help="通过 MCP 读取旅行资料")
    parser.add_argument("--discovery", action="store_true", help="先提供工具目录，再按需加载定义")
    parser.add_argument("--skill", action="store_true", help="启用按需加载行程指南")
    parser.add_argument("--knowledge", action="store_true", help="加入本地资料检索与回读")
    parser.add_argument("--memory", action="store_true", help="读取本用户、本行程的已确认偏好")
    parser.add_argument("--retrieval", choices=["lexical", "dense", "hybrid", "rerank"], help="选择同一个检索工具使用的排序方法")
    parser.add_argument("--knowledge-dir", type=Path, help="使用另一份资料目录，例如实验生成的副本")
    parser.add_argument("--memory-path", type=Path, help="使用另一份偏好数据库，例如实验生成的数据库")
    parser.add_argument("--memory-at", help="按指定的有效时间读取偏好，ISO 时间须带时区")
    parser.add_argument("--valid-from", help="本次保存的偏好从何时生效，默认现在")
    parser.add_argument("--valid-until", help="本次保存的偏好何时失效，默认持续有效")
    parser.add_argument("--remember", help='保存确认，例如 --remember "/walk 5"，无需模型')
    parser.add_argument("--forget", choices=["walk_km_per_day", "budget_yuan", "return_by", "travel_interests"], help="撤回一个已保存字段，无需模型")
    parser.add_argument("--task", help="替换 config.toml 中的任务")
    parser.add_argument("--once", action="store_true", help="完成首轮后退出")
    parser.add_argument("--config", type=Path, default=ROOT / "config.toml")
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    for key in ("max_calls", "max_tools", "max_searches"):
        if type(config[key]) is not int or config[key] < 1:
            raise SystemExit(f"{key} 必须为正整数")
    config["plugins"]["maps"] = config["plugins"].get("maps", False) or args.maps
    config["plugins"]["mcp"] = config["plugins"]["mcp"] or args.mcp
    config["plugins"]["skill"] = config["plugins"]["skill"] or args.skill
    config["plugins"]["discovery"] = config["plugins"].get("discovery", False) or args.discovery
    config["plugins"]["knowledge"] = config["plugins"]["knowledge"] or args.knowledge
    config["plugins"]["memory"] = config["plugins"]["memory"] or args.memory
    if args.retrieval:
        config.setdefault("retrieval", {})["mode"] = args.retrieval
        config["plugins"]["knowledge"] = True
    if args.memory_at:
        from memory import timestamp
        config["memory_at"] = timestamp(args.memory_at)
        config["plugins"]["memory"] = True
    if (args.valid_from or args.valid_until) and not (args.remember or args.forget):
        raise SystemExit("有效区间需与 --remember 或 --forget 一起使用")
    config["knowledge_dir"] = ROOT / config["knowledge_dir"]
    config["memory_path"] = ROOT / config["memory_path"]
    if args.knowledge_dir:
        config["knowledge_dir"] = args.knowledge_dir.resolve()
        config["plugins"]["knowledge"] = True
    if args.memory_path:
        config["memory_path"] = args.memory_path.resolve()
        config["plugins"]["memory"] = True
    if args.remember or args.forget:
        from memory import latest_revision, confirm
        if args.remember and args.forget:
            raise SystemExit("一次只保存或撤回一个字段")
        if args.remember:
            confirmed = TaskState()
            try:
                user_update(args.remember, confirmed)
            except ValueError as exc:
                raise SystemExit(str(exc)) from None
            if len(confirmed.values) != 1:
                raise SystemExit("请使用 /walk、/budget 或 /return 明确确认一个值")
            field, record = next(iter(confirmed.values.items()))
            value, source = record["value"], args.remember
        else:
            field, value, source = args.forget, None, "用户撤回字段：" + args.forget
        expected = latest_revision(config["memory_path"], **config["scope"], field=field)
        revision = confirm(config["memory_path"], **config["scope"], field=field,
                           value=value, source=source, expected_revision=expected,
                           valid_from=args.valid_from, valid_until=args.valid_until)
        print(f"已{'撤回' if value is None else '保存'} {field}，版本 {revision}。")
        return
    default_task = config.get("knowledge_task", config["task"]) if config["plugins"]["knowledge"] else config["task"]
    config["task"] = args.task or default_task
    load_dotenv(ROOT.parent / ".env", override=False)  # 本项目 .env 在 chapter04/ 根目录
    required = ("BOOK_BASE_URL", "BOOK_API_KEY", "BOOK_MODEL")
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        raise SystemExit("请在本目录 .env 中配置：" + ", ".join(missing))
    if config["plugins"]["mcp"] or config["plugins"].get("maps"):
        from importlib.util import find_spec
        if find_spec("mcp") is None:
            raise SystemExit("请先执行 uv sync --locked --extra mcp")
    search_client = None
    if os.getenv("TAVILY_API_KEY"):
        from tavily import TavilyClient
        search_client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
    else:
        print("未配置搜索密钥：可以读写本地资料，但无法查询网页。")
    output = ROOT / config["output_dir"] / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6])
    output.mkdir(parents=True, exist_ok=False)
    print("本次输出：", output)
    client = ChatCompletionsClient(os.environ["BOOK_API_KEY"], os.environ["BOOK_BASE_URL"])
    state = TaskState()
    if not args.task:
        for field, value in config.get("constraints", {}).items():
            state.confirm(field, value, "config.toml：默认任务已确认约束")
    (output / "state.json").write_text(json.dumps(state.values, ensure_ascii=False, indent=2), encoding="utf-8")
    archive = Archive(output / "archive")
    builder = ContextBuilder(state, archive, **config["context"])
    messages = []
    while True:
        review = None
        if config["plugins"]["memory"]:
            from memory_review import MemoryReview
            review = MemoryReview(config["memory_path"], config["scope"], config["task"])
        try:
            answer = asyncio.run(run_agent(client, os.environ["BOOK_MODEL"], config,
                                           output, search_client, messages, builder, memory_review=review))
        except Exception as exc:
            raise SystemExit(f"运行停止（{type(exc).__name__}）。检查预算、配置和本次 messages.json。") from None
        (output / "answer.md").write_text(answer, encoding="utf-8")
        print(answer)
        print("\n回答：", output / "answer.md")
        if review and review.pending:
            if args.once:
                print("以下候选尚未保存；去掉 --once 可逐项确认：")
                print(json.dumps(list(review.pending.values()), ensure_ascii=False, indent=2))
            else:
                accepted = review.ask()
                for item in accepted:
                    state.values.pop(item["field"], None)
                if accepted:
                    messages.append({"role": "user", "content": "我已在确认入口保存以下偏好：" +
                                     json.dumps(accepted, ensure_ascii=False)})
        if (output / "itinerary.md").exists():
            print("行程：", output / "itinerary.md")
        if args.once:
            break
        print("继续聊天；/memory 查看已保存偏好；/new 新会话；/quit 退出。/walk 等命令只改当前任务。")
        while True:
            try:
                text = input("你：").strip()
            except (EOFError, KeyboardInterrupt):
                return
            if text == "/quit":
                return
            if not text:
                continue
            if text == "/memory":
                from memory import current
                print(json.dumps(current(config["memory_path"], **config["scope"], include_retracted=True), ensure_ascii=False, indent=2))
                continue
            if text == "/new":
                messages.clear()
                state.values.clear()
                print("已开始新会话。对话历史已清空，已确认记忆仍保留。")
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
