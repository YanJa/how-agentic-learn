"""第 4 章 4.2/4.3：本地 Markdown 资料库——读取、切分、BM25 检索、原文回读、版本刷新。

核心链路：documents() 读全文+版本 → chunks() 固定窗切分 → search() BM25 排序
→ read_source() 按命中位置回读原文 → refresh_evidence() 文件变了就让旧证据失效。
"""
import copy
import hashlib
import json
from pathlib import Path
import re
from rank_bm25 import BM25Okapi

from registry import object_schema, TEXT


def terms(text):
    # 中文采用相邻双字，英文按词切分；查询和材料使用相同规则。
    # 注意：这是「检索用的词项」，与生成模型的分词 token 是两回事。
    result = re.findall(r"[a-z0-9]+", text.lower())
    for part in re.findall(r"[\u4e00-\u9fff]+", text):
        result.extend(part[i:i + 2] for i in range(len(part) - 1))
        if len(part) == 1:
            result.append(part)
    return result


def documents(directory):
    """读取目录下所有 *.md：每条记录保留 name（文件名）+ text（正文）+ version（正文 SHA-256）。
    version 用来核对「这份资料自检索以来有没有被改过」。
    """
    root = Path(directory).resolve()
    result = {}
    for path in sorted(root.glob("*.md")):
        if not path.resolve().is_relative_to(root):
            continue
        text = path.read_text(encoding="utf-8")
        result[path.name] = {"name": path.name, "text": text,
                             "version": hashlib.sha256(text.encode("utf-8")).hexdigest()}
    return result


def chunks(docs, size=420, overlap=100):
    """固定窗切分：每片最多 420 字符，相邻片重叠 100 字符。
    片段记录来源 name、版本 version、以及字符区间 [start, end)——
    这三样都必须随片段保留，否则事后无法回查原文。
    """
    if not 0 <= overlap < size:
        raise ValueError("重叠量须小于片段长度")
    result = []
    for doc in docs.values():
        for start in range(0, len(doc["text"]), size - overlap):
            end = min(start + size, len(doc["text"]))
            result.append({"name": doc["name"], "version": doc["version"],
                           "start": start, "end": end, "text": doc["text"][start:end]})
            if end == len(doc["text"]):
                break
    return result


def rank_lexical(candidates, query):
    """由现成 BM25Okapi 评分，将结果对应回原来的片段记录。
    BM25 综合考虑：词项在库中的稀有度、在当前片段的频次、片段长度。
    """
    corpus = [terms(item["text"]) for item in candidates]
    query_terms = set(terms(query))
    if not query_terms or not any(corpus):
        return []
    scores = BM25Okapi(corpus).get_scores(list(query_terms))
    # 无共同词项的片段不进入词项候选；分数本身不是相关概率。
    scored = [{**item, "score": float(score)}
              for item, words, score in zip(candidates, corpus, scores)
              if query_terms.intersection(words)]
    return sorted(scored, key=lambda item: -item["score"])


def search(directory, query, limit=3, size=420, overlap=100, ranker=None):
    """统一检索入口：读资料→切分→排序（默认词项 BM25，可换向量/混合/重排）→取前 limit 个。
    每条结果仍带 name / version / start / end，方便 read_source 回读。
    """
    if not query.strip() or not 1 <= limit <= 10:
        raise ValueError("查询不能为空，候选数量为 1 到 10")
    candidates = chunks(documents(directory), size, overlap)
    # 默认只用词项检索；加入其他排序器不改变工具协议。
    ranking = (ranker or rank_lexical)(candidates, query)
    return ranking[:limit]


def read_source(directory, name, version, start=0, end=None):
    """按文件名 + 版本 + 字符区间 [start, end) 回读原文（默认取 2000 字符）。
    关键安全点：文件版本必须与当时检索记录的 version 一致，否则旧区间已失效，
    返回 source_changed 让模型重新检索——不能拿旧位置去切新文件。
    """
    doc = documents(directory).get(name)
    if doc is None:
        return {"ok": False, "error": "source_not_found"}
    if doc["version"] != version:
        return {"ok": False, "error": "source_changed", "hint": "资料已更新，请重新检索。"}
    length = len(doc["text"])
    if end is None:
        end = min(start + 2000, length)
    if (type(start) is not int or type(end) is not int
            or not 0 <= start < end <= length or end - start > 2000):
        return {"ok": False, "error": "invalid_range", "length": length,
                "hint": "按检索命中的字符位置回读，每次最多 2000 字符；end 不包含在范围内。"}
    return {"ok": True, **doc, "text": doc["text"][start:end],
            "start": start, "end": end, "length": length, "partial": start > 0 or end < length}


def refresh_evidence(messages, directory):
    """在提交新输入前检查：历史里的检索/回读结果，所依据的文件是否已变。
    变了就把输入副本里的那条 tool 消息换成「来源已更新，请重新检索」；
    完整历史 messages 仍保留当初的原始结果（不改写历史）。
    """
    view = copy.deepcopy(messages)
    latest = documents(directory)
    calls = {}
    for message in view:
        for call in message.get("tool_calls") or []:
            calls[call["id"]] = call["function"]["name"]
        if message["role"] != "tool":
            continue
        tool = calls.get(message.get("tool_call_id"))
        if tool not in {"search_knowledge", "read_source", "read_archive"}:
            continue
        try:
            result = json.loads(message["content"])
            # read_archive 可能回读了此前的检索工具结果。
            evidence = json.loads(result["text"]) if tool == "read_archive" else result
        except (KeyError, TypeError, ValueError):
            continue
        if not isinstance(evidence, dict):
            continue
        items = evidence.get("hits", [evidence])
        stale = [item["name"] for item in items if isinstance(item, dict)
                 and "name" in item and "version" in item
                 and latest.get(item["name"], {}).get("version") != item["version"]]
        if stale:
            message["content"] = json.dumps({
                "ok": False, "error": "source_changed", "sources": sorted(set(stale)),
                "hint": "这些资料已更新或删除，请重新检索并回读；旧结果不再作为当前依据。",
            }, ensure_ascii=False)
    return view


def register_knowledge(registry, directory, size=420, overlap=100, ranker=None):
    """把两个工具登记进第 2 章的登记表（沿用同一套 execute 与循环）：
      search_knowledge — 检索候选片段（带文件名/版本/位置）
      read_source      — 按版本+位置回读原文
    """
    def retrieve(query):
        return {"ok": True, "query": query,
                "hits": search(directory, query, size=size, overlap=overlap, ranker=ranker)}

    registry.add("search_knowledge", "检索本地资料，返回候选片段、文件名、版本和位置。",
                 object_schema(query={**TEXT, "maxLength": 200}), retrieve)
    schema = object_schema(name=TEXT, version=TEXT)
    schema["properties"].update(start={"type": "integer", "minimum": 0},
                                end={"type": "integer", "minimum": 1})
    registry.add("read_source", "按文件名、版本和字符位置回读原文。短文可省略位置；长文应围绕命中 start/end 扩展上下文，每次最多 2000 字符。partial 表示尚未读完整篇；版本变化须重新检索。",
                 schema, lambda name, version, start=0, end=None:
                 read_source(directory, name, version, start, end))
