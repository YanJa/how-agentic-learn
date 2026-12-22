"""context.py 的自测脚本：逐项验证你填的 TODO。

用法：
    cd code/chapter03/travel_assistant
    uv run python verify_context.py

每个测试独立，失败会明确告诉你是哪个 TODO 没填对。
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from context import (TaskState, Archive, split_turns, ContextBuilder,
                     ContextBudgetExceeded)

passed = failed = 0


def check(name, fn):
    global passed, failed
    try:
        fn()
        print(f"  ✅ {name}")
        passed += 1
    except Exception as e:
        print(f"  ❌ {name}: {type(e).__name__}: {e}")
        failed += 1


def test_state():
    st = TaskState()
    check("TaskState.confirm 记录值和来源", lambda: (
        st.confirm("walk", 8, "初始"),
        assert_eq(st.values["walk"], {"value": 8, "source": "初始"}),
    ))
    check("TaskState.confirm 新值覆盖旧值", lambda: (
        st.confirm("walk", 5, "/walk 5"),
        assert_eq(st.values["walk"]["value"], 5),
    ))
    check("TaskState.message 是 user 消息且含约束", lambda: (
        assert_eq(st.message()["role"], "user"),
        assert_true("walk" in st.message()["content"]),
    ))


def test_archive():
    arc = Archive(Path(tempfile.mkdtemp()) / "archive")

    def roundtrip():
        key = arc.save("一段很长的归档正文" * 20)
        assert_eq(len(key), 64)
        r = arc.read(key)
        assert_true(r["ok"] and r["text"].startswith("一段很长"))

    check("Archive.save/read 往返一致", roundtrip)
    check("Archive.read 拒绝无效 key", lambda: assert_raises(ValueError, arc.read, "bad"))
    check("Archive.read 找不到文件时报错", lambda: assert_eq(
        arc.read("0" * 64)["error"], "archive_not_found"))


def test_split():
    good = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "任务1"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "r", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "结果1"},
        {"role": "user", "content": "任务2"},
        {"role": "assistant", "content": "回答"},
    ]

    def normal():
        system, turns = split_turns(good)
        assert_eq(len(system), 1)
        assert_eq(len(turns), 2)
        assert_eq([len(t) for t in turns], [3, 2])

    check("split_turns 正常切两轮", normal)

    bad = good[:3] + [{"role": "user", "content": "新轮"}]
    check("split_turns 拒绝未配对请求",
          lambda: assert_raises(ValueError, split_turns, bad))

    orphan = [good[0], good[1], {"role": "tool", "tool_call_id": "c9", "content": "x"}]
    check("split_turns 拒绝孤儿工具结果",
          lambda: assert_raises(ValueError, split_turns, orphan))


def test_builder():
    # 依赖前面的组件：没填好就明确提示，不在这里崩掉。
    try:
        st = TaskState()
        st.confirm("walk", 5, "/walk 5")
        arc = Archive(Path(tempfile.mkdtemp()) / "archive")
        arc.save("probe")
    except NotImplementedError:
        print("  ⏭️  跳过：请先完成 TaskState 和 Archive 的 TODO")
        return
    b = ContextBuilder(st, arc, max_tokens=12000, reserve_tokens=3000)

    check("estimate 返回正整数", lambda: assert_true(
        b.estimate([{"role": "user", "content": "测试"}], []) > 0))

    long_text = "景区公告全文..." * 100
    turn = [
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "r", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": long_text},
    ]

    def compact_ok():
        c = b.compact(turn)
        payload = json.loads(c[1]["content"])
        assert_true(payload["archived"])
        assert_eq(c[1]["tool_call_id"], "c1")  # 配对关系保留
        assert_true(arc.read(payload["archive_key"])["text"].startswith("景区公告"))

    check("compact 归档长正文且保留 tool_call_id", compact_ok)

    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "任务"},
    ] + turn + [
        {"role": "user", "content": "/walk 5"},
        {"role": "assistant", "content": "回答"},
    ]

    def build_ok():
        view, diag = b.build(msgs, [])
        assert_true(diag["estimated_tokens"] <= diag["input_limit"])
        assert_true(diag["input_messages"] >= len(msgs))
        assert_true(any("archived" in str(m.get("content", "")) for m in view))

    check("build 组装视图并归档旧轮次", build_ok)

    tiny = ContextBuilder(st, arc, max_tokens=100, reserve_tokens=80)  # limit=20，必选内容一定超
    check("build 必选超预算时抛 ContextBudgetExceeded",
          lambda: assert_raises(ContextBudgetExceeded, tiny.build, msgs, []))


# ---- 小工具 ----
def assert_eq(a, b):
    if a != b:
        raise AssertionError(f"期望 {b!r}，实际 {a!r}")


def assert_true(cond, msg="条件不成立"):
    if not cond:
        raise AssertionError(msg)


def assert_raises(exc_type, fn, *args):
    try:
        fn(*args)
    except exc_type:
        return
    raise AssertionError(f"期望抛 {exc_type.__name__}，但没有")


if __name__ == "__main__":
    print("=== TaskState ===")
    test_state()
    print("=== Archive ===")
    test_archive()
    print("=== split_turns ===")
    test_split()
    print("=== ContextBuilder ===")
    test_builder()
    print(f"\n结果：{passed} 通过，{failed} 失败")
    sys.exit(1 if failed else 0)
