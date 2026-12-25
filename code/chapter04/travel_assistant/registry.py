"""工具说明和函数登记在一起，执行前统一校验参数。"""
from typing import Any, Callable, Dict
import json

from jsonschema import Draft202012Validator, ValidationError

class ToolRegistry:
    """
    工具注册
    """

    def __init__(self, max_tools=16):
        self.tools = {}
        self.calls = 0
        self.max_tools = max_tools
        self.events = []
        self.visible = None  # None 表示全部提供；集合表示本轮已加载的工具。

    def add(self, name: str, description: str, parameters: dict[str, Any], handler: Callable):
        """
        添加工具
        :param name:
        :param description:
        :param parameters:
        :param handler:
        :return:
        """
        # 防止重复注册
        if name in self.tools:
            raise ValueError(f"工具重复注册：{name}")
        # 校验参数是否合法
        Draft202012Validator.check_schema(parameters)
        self.tools[name] = (description, parameters, handler)

    def definitions(self):
        """
        定义的tool 列表
        :return:
        """
        return [
            {"type": "function", "function": {
                "name": name, "description": description, "parameters": schema,
            }}
            for name, (description, schema, _) in self.tools.items()
            if self.visible is None or name in self.visible
        ]

    def execute(self, call: Dict):
        """
        执行工具
        :param call:
        :return:
        :raises RuntimeError:
        """
        # 超出总预算时停止循环；不会继续执行后面的工具。
        if self.calls >= self.max_tools:
            raise RuntimeError("已达到调用上限")  # 停止循环，不再执行工具

        self.calls += 1
        name = "<invalid>"

        try:
            request = call["function"]
            name = request["name"]
            arguments = json.loads(request["arguments"])
            if self.visible is not None and name not in self.visible:
                raise ValueError("工具尚未加载")

            _, schema, handler = self.tools[name]
            Draft202012Validator(schema).validate(arguments)

            result = handler(**arguments)
        except (KeyError, TypeError, ValueError, ValidationError):
            result = {"ok": False, "error": "工具名称、参数或目标无效；请按工具说明修正。"}
        except Exception:
            # 外部服务异常可能带有凭据，不将原始异常正文交给模型。
            result = {"ok": False, "error": "执行失败，请检查连接或回读当前结果。"}
        self.events.append({"tool": name, "result": result})

        print(f"  {name}: {'失败' if result.get('ok') is False else '完成'}")
        
        return json.dumps(result, ensure_ascii=False)

def object_schema(**properties):
    return {"type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False}

TEXT = {"type": "string", "minLength": 1}
