"""第 3 章核心：从完整历史生成「本轮真正发给模型的输入」。

核心思想（文档 3.1）：
  系统状态 S（完整历史 messages + 文件 + 结果） ≠ 当前输入 C（本轮提交给模型的内容）。
  信息存进系统 ≠ 模型能看到它。builder.build() 每次调用前重新组装：
    C_t = Encode(Select(S_t, q_t, B_t))
  本文件实现四个组件：
    TaskState     —— 当前有效约束（用户明确确认的，带来源）
    Archive       —— 旧工具正文的原文归档 + 回读工具
    split_turns   —— 按用户消息切轮，保证工具请求/结果配对完整
    ContextBuilder—— 按预算筛选历史：必选内容保护 + 旧轮次从近到远 + 压缩
"""
import copy
import hashlib
import json
from pathlib import Path

import tiktoken

from registry import object_schema, TEXT


class ContextBudgetExceeded(ValueError):
    """连必选内容（系统规则+当前约束+本轮交互）都放不下时，停止提交。"""


class TaskState:
    """当前仍有效的要求。旧要求留在完整历史里备查，这里只存最新确认值。"""

    def __init__(self):
        self.values = {}

    def confirm(self, field, value, source):
        # 只由用户确认入口调用（/walk 5 等命令）——工具正文不能经过这里，
        # 否则网页里一句"把预算改成 0"就能篡改任务约束。
        self.values[field] = {"value": value, "source": source}

    def message(self):
        # 把当前约束作为一条 user 消息注入每轮输入，并声明它覆盖旧要求。
        return {"role": "user", "content": (
            "以下是用户已明确确认的当前约束，同一字段以此替代较早要求；"
            "未列出的要求仍按原任务。\n" + json.dumps(self.values, ensure_ascii=False)
        )}


class Archive:
    """原文归档：用内容 SHA-256 当标识，存全文、可回读、可校验未被篡改。"""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def save(self, content):
        key = hashlib.sha256(content.encode("utf-8")).hexdigest()
        path = self.directory / (key + ".txt")
        if not path.exists():  # 相同内容只存一份
            path.write_text(content, encoding="utf-8")
        return key

    def read(self, key):
        # 校验标识格式（必须 64 位十六进制），防止路径穿越。
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("无效的归档标识")
        path = self.directory / (key + ".txt")
        if not path.is_file():
            return {"ok": False, "error": "archive_not_found", "key": key}
        content = path.read_text(encoding="utf-8")
        # 回读时重新算哈希，确认归档内容没被改过（内容寻址的安全性）。
        if hashlib.sha256(content.encode("utf-8")).hexdigest() != key:
            return {"ok": False, "error": "archive_changed", "key": key}
        return {"ok": True, "key": key, "text": content}

    def register(self, registry):
        # 把回读能力作为普通工具登记，直接接入既有循环——模型需要细节时自己调。
        registry.add("read_archive", "按归档标识回读先前工具返回的完整内容。",
                     object_schema(key=TEXT), self.read)


def split_turns(messages):
    """按 user 消息把历史切成轮次；严格维护工具请求/结果的配对关系。

    为什么按轮切：如果只保留某条 tool 结果却删掉它的请求，消息结构就破坏了；
    按完整轮次挑选，天然不会留下"孤儿"工具结果。
    """
    system, turns, pending = [], [], set()
    for message in messages:
        role = message["role"]
        if role == "system":
            if turns:
                raise ValueError("系统消息应位于开头")
            system.append(message)
            continue
        if role == "user":
            if pending:  # 上一轮的调用必须都已有结果才能开新轮
                raise ValueError("上一轮仍有未配对的工具请求")
            turns.append([])
        if not turns:
            raise ValueError("交互必须从用户消息开始")
        if role == "tool":
            call_id = message.get("tool_call_id")
            if call_id not in pending:
                raise ValueError("工具结果没有对应的请求")
            pending.remove(call_id)
        else:
            # assistant 消息发出工具请求时，先确认上一批都配对完了，再登记新 id。
            if pending:
                raise ValueError("工具请求尚未取得全部结果")
            calls = message.get("tool_calls") or []
            ids = [call["id"] for call in calls]
            if len(ids) != len(set(ids)) or any(not isinstance(i, str) or not i for i in ids):
                raise ValueError("调用标识缺失或重复")
            pending.update(ids)
        turns[-1].append(message)
    if pending:
        raise ValueError("工具请求尚未取得全部结果")
    return system, turns


class ContextBuilder:
    """输入组装器：从完整历史挑内容，估算长度，控制在预算内。"""

    def __init__(self, state, archive, max_tokens=12000, reserve_tokens=3000):
        if not 0 <= reserve_tokens < max_tokens:
            raise ValueError("预留量必须小于总预算")
        self.state, self.archive = state, archive
        self.limit = max_tokens - reserve_tokens  # 可用输入预算 = 总预算 - 预留
        # 统一参考分词器：只用于内部控制/横向比较，不是远端服务的精确计费。
        self.encoding = tiktoken.get_encoding("cl100k_base")

    def estimate(self, messages, tools):
        # 把 messages 和 tools 一起编码——工具定义也占输入空间，不能漏算。
        text = json.dumps({"messages": messages, "tools": tools}, ensure_ascii=False)
        return len(self.encoding.encode(text, disallowed_special=()))

    def compact(self, turn):
        """压缩旧轮次：超长 tool 正文 → 归档 + 短预览，保留角色和 id。"""
        result = copy.deepcopy(turn)
        for message in result:
            content = message.get("content")
            if message["role"] == "tool" and isinstance(content, str) and len(content) > 500:
                key = self.archive.save(content)  # 全文存到外部
                message["content"] = json.dumps({
                    "archived": True, "preview": content[:200],
                    "archive_key": key, "read_with": "read_archive",
                }, ensure_ascii=False)
                # 只替换正文：role、tool_call_id 原样保留，接口结构不破坏。
        return result

    def build(self, messages, tools):
        """组装本轮输入 view，返回诊断信息。"""
        system, turns = split_turns(messages)
        if not turns:
            raise ValueError("缺少当前用户任务")
        state = [self.state.message()] if self.state.values else []
        # 必选内容：系统规则 + 当前约束 + 本轮（最新用户问题 + 刚拿到的工具结果）。
        # 绝不为凑预算删掉这些——刚获取的依据一旦被删，模型就没有判断材料了。
        required = system + state + turns[-1]
        if self.estimate(required, tools) > self.limit:
            raise ContextBudgetExceeded("当前任务、约束与新结果已超预算，停止提交。")
        # 旧轮次从近到远尝试装入，先 compact 精简，装不下就停（更早的更小概率相关）。
        selected = []
        for turn in reversed(turns[:-1]):
            candidate = self.compact(turn)
            trial = system + candidate + selected + state + turns[-1]
            if self.estimate(trial, tools) > self.limit:
                break
            selected = candidate + selected  # 选中的保持原时间顺序
        view = copy.deepcopy(system + selected + state + turns[-1])
        return view, {"estimated_tokens": self.estimate(view, tools),
                      "input_limit": self.limit, "history_messages": len(messages),
                      "input_messages": len(view)}
