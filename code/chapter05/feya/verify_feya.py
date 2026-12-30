"""Feya 记忆核心自测：Store 版本与撤回、scope 覆盖、TemporalMemory、候选校验、select_memories。"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from store import Store
from temporal import TemporalMemory
from memory_writer import validate
from engine import select_memories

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


def eq(a, b):
    assert a == b, f"期望 {b!r}，实际 {a!r}"


def ok(cond, msg=""):
    assert cond, msg


def test_store():
    s = Store(Path(tempfile.mkdtemp()) / "feya.sqlite")
    sess = s.new_session("第一次见面", "global")
    msg = s.add_message(sess["id"], "user", "回答尽量简短，先说重点。")

    # 候选 → 用户确认 → 正式记忆
    # 真实流程中 engine.extract 会给候选补上 source_id 与 event_time
    def call_propose(value):
        return s.propose({"key": "reply_style", "title": "回答风格", "value": value,
                          "kind": "preference", "scope": "global", "quote": "回答尽量简短，先说重点。",
                          "source_id": msg["id"], "event_time": msg["event_time"]})

    p = call_propose("回答尽量简短，先说重点")
    check("propose 不写入正式记忆", lambda: eq([r for r in s.memories() if r["key"] == "reply_style"], []))
    check("decide(accept=False) 不写入", lambda: (
        s.decide(p["id"], False),
        eq([r for r in s.memories() if r["key"] == "reply_style"], []),
    ))

    p2 = call_propose("回答尽量简短，先说重点")
    mem = s.decide(p2["id"], True)
    check("确认后成为 active", lambda: eq(mem["status"], "active"))

    # 同一 key 新值 → 旧记录 superseded
    p3 = call_propose("回答简短")
    s.decide(p3["id"], True)
    check("同 key 更新：旧记录变 superseded", lambda: eq(
        {r["id"]: r["status"] for r in s.memories(history=True) if r["key"] == "reply_style"}[mem["id"]],
        "superseded"))
    check("同 key 更新：当前 active 是新值", lambda: eq(
        [r["value"] for r in s.active("global") if r["key"] == "reply_style"], ["回答简短"]))

    # scope 覆盖：global 与 local 同名 key，local 优先
    sl = s.new_session("读书计划", "读书计划")
    lm = s.add_message(sl["id"], "user", "读书时回答详细解释")
    p4 = s.propose({"key": "reply_style", "title": "回答风格", "value": "详细解释",
                    "kind": "preference", "scope": "读书计划", "quote": "x",
                    "source_id": lm["id"], "event_time": lm["event_time"]})
    s.decide(p4["id"], True)
    check("scope 覆盖：读书计划内取 local 值", lambda: eq(
        [r["value"] for r in s.active("读书计划") if r["key"] == "reply_style"], ["详细解释"]))
    check("scope 覆盖：其他 scope 仍取 global", lambda: eq(
        [r["value"] for r in s.active("运动计划") if r["key"] == "reply_style"], ["回答简短"]))

    # 停用：退出 active，但历史仍在
    cur = [r for r in s.active("global") if r["key"] == "reply_style"][0]
    s.withdraw(cur["id"])
    check("停用后不在 active", lambda: eq(
        [r for r in s.active("global") if r["key"] == "reply_style"], []))
    check("停用后仍在完整历史", lambda: ok(
        any(r["id"] == cur["id"] and r["status"] == "withdrawn"
            for r in s.memories(history=True))))


def test_temporal():
    s = Store(Path(tempfile.mkdtemp()) / "feya.sqlite")
    t = TemporalMemory(s)

    def ev(eid, key, scope, valid_from, received_on, op, value):
        return {"id": eid, "key": key, "scope": scope, "valid_from": valid_from,
                "received_on": received_on, "operation": op, "value": value,
                "source_id": "s1", "quote": "q"}

    # 6月5日起 10 分钟；6月16收到 6月18起25分钟；6月19收到迟到补录 6月10起12分钟
    for e in [
        ev("e1", "read_min", "读书", "2026-06-05", "2026-06-05", "set", "10"),
        ev("e2", "read_min", "读书", "2026-06-18", "2026-06-16", "set", "25"),
        ev("e3", "read_min", "读书", "2026-06-10", "2026-06-19", "set", "12"),
    ]:
        with s.connect() as db:
            t.insert(db, e)

    check("今天(6-20)看当前要适用 25", lambda: eq(
        t.resolve("read_min", "读书", "2026-06-20", "2026-06-20")["value"], "25"))
    check("现在回看 6-12 → 12（已补录、已生效）", lambda: eq(
        t.resolve("read_min", "读书", "2026-06-12", "2026-06-20")["value"], "12"))
    check("6-12 当时已知 → 10（迟到记录还没收到）", lambda: eq(
        t.resolve("read_min", "读书", "2026-06-12", "2026-06-12")["value"], "10"))
    check("6-17 回看 6-17 → 12（补录从 6-10 起已生效）", lambda: eq(
        t.resolve("read_min", "读书", "2026-06-17", "2026-06-20")["value"], "12"))


def test_writer_validate():
    source = {"text": "我打算每天读书二十分钟。"}
    good = json.dumps({"items": [{"key": "read_min", "title": "读书时长",
                                  "value": "计划每天读书二十分钟", "kind": "preference",
                                  "scope": "读书计划", "quote": "每天读书二十分钟"}]})
    acc, rej = validate(good, source, "读书计划")
    check("validate 接受合法候选", lambda: ok(len(acc) == 1 and not rej))

    fake = json.dumps({"items": [{"key": "read_min", "title": "读书时长",
                                  "value": "每天读书二十分钟", "kind": "preference",
                                  "scope": "读书计划", "quote": "我每天都读书"}]})
    acc2, rej2 = validate(fake, source, "读书计划")
    check("validate 拒绝 quote 不在原话的候选", lambda: ok(len(rej2) == 1 and len(acc2) == 0))

    dup = json.dumps({"items": [
        {"key": "k", "title": "a", "value": "a", "kind": "fact", "scope": "读书计划", "quote": "每天读书"},
        {"key": "k", "title": "b", "value": "b", "kind": "fact", "scope": "读书计划", "quote": "每天读书"}]})
    acc3, rej3 = validate(dup, source, "读书计划")
    check("validate 拒绝同批重复 key", lambda: ok(len(acc3) == 0 and len(rej3) == 2))


def test_select():
    records = [
        {"key": "read", "title": "读书安排", "value": "每天读书二十分钟", "scope": "读书计划",
         "kind": "preference", "event_time": "2026-01-01"},
        {"key": "sport", "title": "运动安排", "value": "每天运动三十分钟", "scope": "运动计划",
         "kind": "preference", "event_time": "2026-01-02"},
    ]
    ranked = select_memories(records, "我每天读书多久", "读书计划", limit=1)
    check("select_memories 按查询词+scope 选中最相关的", lambda: eq(ranked[0]["key"], "read"))


if __name__ == "__main__":
    print("=== Store ==="); test_store()
    print("=== Temporal ==="); test_temporal()
    print("=== memory_writer.validate ==="); test_writer_validate()
    print("=== select_memories ==="); test_select()
    print(f"\n结果：{passed} 通过，{failed} 失败")
    sys.exit(1 if failed else 0)
