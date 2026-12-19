"""模型客户端：只负责「发 HTTP 请求拿模型回复」，不知道工具是什么。

为什么拆出来：
  第 1 章 call_model 里写死了 tools=TOOLS。第 2 章工具变成注册表动态生成，
  所以 tools 参数要由调用方传进来。客户端的职责就变纯了：
  给它 messages + tools，它返回 message。
"""
import copy
import json
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener
from urllib.parse import urlsplit


class NoRedirect(HTTPRedirectHandler):
    """禁止 HTTP 自动跳转：防止带 Authorization 头的请求被转发到别的地址。"""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class ChatCompletionsClient:
    def __init__(self, api_key, base_url):
        base_url = base_url.strip().rstrip("/")
        parts = urlsplit(base_url)
        # 校验 Base URL：必须是干净 HTTP(S) 地址，不能带密钥/查询参数/片段，
        # 也不能直接写到 /chat/completions（我们自己在 complete() 里拼路径）。
        if (parts.scheme not in ("http", "https") or not parts.hostname
                or parts.username is not None or parts.password is not None
                or parts.query or parts.fragment):
            raise ValueError("Base URL 必须是 HTTP(S) 接口根地址，不含凭证/查询参数/片段")
        if parts.path.endswith(("/chat/completions", "/models")):
            raise ValueError("Base URL 不应包含 /chat/completions 或 /models；保留 /v1 等前缀")
        self.api_key = api_key
        self.base_url = base_url
        self.opener = build_opener(NoRedirect)

    def complete(self, model, messages, tools):
        payload = {
            "model": model,
            # 深拷贝：防止模型接口那边意外改动我们手里的 messages 历史。
            "messages": copy.deepcopy(messages),
            "tools": tools,                 # 由调用方（run.py）动态生成，不再写死
            "tool_choice": "auto",          # 让模型自己决定调用工具还是直接回答
            "stream": False,
        }
        req = Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": "Bearer " + self.api_key,
                     "Content-Type": "application/json"},
        )
        try:
            with self.opener.open(req, timeout=60) as response:
                result = json.load(response)
        except HTTPError as exc:
            status = exc.code
            exc.close()
            raise RuntimeError(f"模型接口返回 HTTP {status}，请检查服务配置与额度。") from None
        except URLError:
            raise RuntimeError("模型连接失败，请检查接口地址与网络。") from None

        choice = result["choices"][0]
        # 只接受正常停止或工具请求两种结束状态，避免把被截断的输出当成完整回答。
        if choice.get("finish_reason") not in ("stop", "tool_calls"):
            raise RuntimeError("模型输出未正常结束，请检查服务返回。")
        return choice["message"]
