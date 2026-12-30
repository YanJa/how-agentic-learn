"""演示 Feya 跨会话记忆（对应 5.1.1）：保存一条偏好，再开新会话提问。

用 chapter05/.env 里的 BOOK_BASE_URL / BOOK_API_KEY / BOOK_MODEL 作为模型服务。
全程：会话1 发消息 → 回答 → 提炼候选 → 确认入库 → 会话2 新会话提问 → 答案参考记忆。
"""
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from engine import Engine, Provider
from store import Store

ROOT = Path(__file__).resolve().parent


def main():
    load_dotenv(ROOT.parent / ".env")
    base_url = os.environ["BOOK_BASE_URL"]
    model = os.environ["BOOK_MODEL"]
    key = os.environ["BOOK_API_KEY"]

    data_dir = ROOT / "workspace"
    db_path = data_dir / "feya-demo.sqlite"
    if db_path.exists():
        db_path.unlink()  # 每次演示用干净的库
    store = Store(db_path)
    provider = Provider(store, {"base_url": base_url, "model": model,
                                "thinking_disabled": False}, key)
    engine = Engine(store, provider)

    # ---------- 会话 1：留下一条偏好 ----------
    s1 = store.new_session("第一次见面", "global")
    text1 = "回答尽量简短，先说重点。"
    msg1 = store.add_message(s1["id"], "user", text1)
    run_id = store.start_run("chat", s1["id"], {"question": text1}, "demo-run-1")
    snap = engine.snapshot("global", text1)
    assert isinstance(snap, dict)
    out1 = engine.respond(run_id, text1, snap, "memory", recent=[])
    store.add_message(s1["id"], "assistant", out1["text"])
    print("【会话1 回答】", out1["text"][:120].replace("\n", " "))

    # 回答之后：从用户原话提炼记忆候选（默认待确认，不直接入库）
    ext = engine.extract(run_id, msg1, "global", auto_save=False)
    print("【提炼候选】", json.dumps([{k: p["data"][k] for k in ("key", "value", "kind", "scope")}
                                     for p in ext["proposals"]], ensure_ascii=False))
    print("【被拒候选】", len(ext["rejected"]))
    saved = []
    for p in ext["proposals"]:
        mem = store.decide(p["id"], True)  # 模拟用户点击「保留」
        store.finish(run_id, {"answer": out1["text"]})
        saved.append(mem)
    print("【确认入库】", [(m["key"], m["value"]) for m in saved])

    # ---------- 会话 2：新会话，不再提偏好 ----------
    s2 = store.new_session("新会话", "global")
    text2 = "我希望你怎么回答？"
    store.add_message(s2["id"], "user", text2)
    run_id2 = store.start_run("chat", s2["id"], {"question": text2}, "demo-run-2")
    snap2 = engine.snapshot("global", text2)
    print("【本次记忆】", [(m["key"], m["value"]) for m in snap2["memories"]])
    out2 = engine.respond(run_id2, text2, snap2, "memory", recent=[])
    store.add_message(s2["id"], "assistant", out2["text"])
    store.finish(run_id2, {"answer": out2["text"]})
    print("【会话2 回答】", out2["text"][:200].replace("\n", " "))

    evidence = {
        "session1": {"question": text1, "answer": out1["text"],
                     "proposals": [p["data"] for p in ext["proposals"]],
                     "saved": [{k: m[k] for k in ("key", "value", "kind", "scope", "status")} for m in saved]},
        "session2": {"question": text2, "memories_used": snap2["memories"], "answer": out2["text"]},
        "run_usage": {"run1": [c["response"].get("usage") for c in store.run(run_id)["calls"]],
                      "run2": [c["response"].get("usage") for c in store.run(run_id2)["calls"]]},
    }
    (data_dir / "demo-evidence.json").write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n证据已保存到 workspace/demo-evidence.json")


if __name__ == "__main__":
    main()
