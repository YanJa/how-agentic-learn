"""第 4 章 4.4：持久偏好记忆——SQLite 存用户确认过的偏好，按范围与有效时间选当前记录。

一条记录包含：user_id/task_id（归属范围）、field/value（哪项偏好）、
revision（修订号）、source（用户原话）、valid_from/valid_until（生效区间）。
"""
from contextlib import contextmanager
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

from context import TaskState, ContextBuilder
from registry import object_schema


@contextmanager
def database(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("""CREATE TABLE IF NOT EXISTS preferences (
            user_id TEXT, task_id TEXT, field TEXT, revision INTEGER,
            value TEXT, source TEXT, recorded_at TEXT, valid_from TEXT, valid_until TEXT,
            PRIMARY KEY(user_id, task_id, field, revision))""")
        connection.commit()
        with connection:
            yield connection
    finally:
        connection.close()


def timestamp(value=None):
    instant = datetime.now(timezone.utc) if value is None else datetime.fromisoformat(value)
    if instant.tzinfo is None:
        raise ValueError("时间必须包含时区，例如 2026-12-01T09:00:00+08:00")
    return instant.astimezone(timezone.utc).isoformat()


def latest_revision(path, user_id, task_id, field):
    # 写入版本看全部记录，不使用某个有效时刻选中的历史版本。
    with database(path) as db:
        return db.execute("""SELECT COALESCE(MAX(revision), 0) FROM preferences
            WHERE user_id=? AND task_id=? AND field=?""", (user_id, task_id, field)).fetchone()[0]


def current(path, user_id, task_id, include_retracted=False, at=None):
    """按生效时间挑出当前适用的记录（每字段一条）。
    - 先按 valid_from <= at < valid_until 筛有效区间，
      再对同字段选 valid_from 更晚、同生效时间 revision 更大的一条；
    - 默认过滤 value 为 None 的撤回记录；include_retracted=True 时保留它们，
      供上下文组装把「已撤回」标记也注入输入（避免模型从旧对话里翻出旧限制）。
    """
    at = timestamp(at)
    with database(path) as db:
        rows = db.execute("""SELECT p.* FROM preferences p
            WHERE user_id=? AND task_id=? AND valid_from<=?
              AND (valid_until IS NULL OR ?<valid_until)
            ORDER BY field, valid_from DESC, revision DESC""", (user_id, task_id, at, at)).fetchall()
    selected = {}
    for row in rows:
        selected.setdefault(row["field"], {**dict(row), "value": json.loads(row["value"])})
    # 先选择版本再过滤撤回，不能让被撤回的旧值重新浮现。
    return {key: item for key, item in selected.items() if include_retracted or item["value"] is not None}


def confirm(path, user_id, task_id, field, value, source, expected_revision,
            valid_from=None, valid_until=None):
    """追加一条确认（或撤回）记录，返回新修订号。
    - 只有用户入口（--remember / 确认流程）能调用，模型工具没有写权限。
    - value=None 表示撤回（不是删行，而是一条新修订）。
    - expected_revision 必须等于当前最新修订号，否则报冲突（同一事务内核对+插入）。
    """
    # 只有明确的用户入口调用；模型工具没有写权限。None 表示撤回。
    if not all(isinstance(x, str) and x.strip() for x in (user_id, task_id, field, source)):
        raise ValueError("用户、任务、字段和来源不能为空")
    serialized = json.dumps(value, ensure_ascii=False, allow_nan=False)
    recorded_at = timestamp()
    valid_from = timestamp(valid_from) if valid_from else recorded_at
    valid_until = timestamp(valid_until) if valid_until else None
    if valid_until is not None and valid_until <= valid_from:
        raise ValueError("有效区间的结束必须晚于开始")
    with database(path) as db:
        db.execute("BEGIN IMMEDIATE")
        # 追加新修订：在同一个事务里先核对最新修订号再插入，防止并发覆盖。
        revision = db.execute("""SELECT COALESCE(MAX(revision), 0) FROM preferences
            WHERE user_id=? AND task_id=? AND field=?""", (user_id, task_id, field)).fetchone()[0]
        if revision != expected_revision:
            raise ValueError("偏好版本已变化，请回读后再确认")
        db.execute("INSERT INTO preferences VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                   (user_id, task_id, field, revision + 1, serialized, source,
                    recorded_at, valid_from, valid_until))
    return revision + 1


def register_memory(registry, path, user_id, task_id, at=None):
    # 范围由宿主绑定，模型不能更换用户或行程。
    # read_memory 是只读工具：模型核对某项偏好的原始出处时才调。
    registry.add("read_memory", "读取本用户在当前行程中已确认、仍有效的偏好及其来源。",
                 object_schema(), lambda: {"ok": True, "records": current(path, user_id, task_id, at=at)})


def build_with_memory(builder, messages, tools, path, user_id, task_id, at=None):
    """每次调用模型前：从数据库读当前偏好，合并本轮任务状态，再交给第 3 章的上下文组装器。
    - 本轮明确确认的 state 优先覆盖历史偏好，但不自动回写数据库；
    - 历史里旧的 read_memory 工具结果也要替换为当前值（防止同一输入里新旧矛盾）。
    """
    state = TaskState()
    records = current(path, user_id, task_id, include_retracted=True, at=at)
    for field, record in records.items():
        # 撤回也要进入当前状态，避免旧工具结果继续充当有效偏好。
        state.confirm(field, record["value"], record["source"])
        state.values[field]["origin"] = "saved_memory"
        state.values[field]["revision"] = record["revision"]
    # 本轮明确要求覆盖历史偏好，但不回写长期存储。
    state.values.update(builder.state.values)
    # 保存完整历史，但本次输入中的旧读取结果必须使用当前视图。
    view = copy.deepcopy(messages)
    calls = {}
    for message in view:
        for call in message.get("tool_calls") or []:
            calls[call["id"]] = call["function"]["name"]
        if message["role"] == "tool" and calls.get(message.get("tool_call_id")) == "read_memory":
            message["content"] = json.dumps({"ok": True, "records": records}, ensure_ascii=False)
    view_builder = ContextBuilder(state, builder.archive, builder.limit, reserve_tokens=0)
    return view_builder.build(view, tools)
