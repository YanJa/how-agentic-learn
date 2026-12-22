"""2.6 节：按需发现工具——在原登记表之上加一层「可见性过滤」。

解决的问题：工具少时全量提供给模型没问题；工具多了以后，完整定义占用上下文，
名称相近的工具还会干扰选择。做法：先只给模型一个 discover_tools 入口，
它先看目录（名称+用途），再加载需要的工具定义，之后才能调用那些工具。

关键：不改变工具的实现与执行路径——只操作 registry.visible 这个集合，
definitions() 和 execute() 本来就检查它（见 registry.py）。
"""
from registry import object_schema  # noqa: F401  (保留导入以便扩展 schema 时复用)


def register_discovery(registry):
    def discover_tools(names=None):
        # 第一阶段：不传 names → 返回工具目录（只有名称和简短用途，省上下文）。
        if not names:
            return {"ok": True, "catalog": [
                {"name": name, "description": definition[0]}
                for name, definition in registry.tools.items() if name != "discover_tools"
            ]}

        # 第二阶段：传入 names → 校验名字都存在，否则拒绝（防止模型编造工具名）。
        if any(name not in registry.tools for name in names):
            return {"ok": False, "error": "unknown_tool", "hint": "先查询目录，再选择其中的工具。"}

        # 把选中的工具加入 visible 集合：此后 definitions() 才会提供它们的完整定义，
        # execute() 才会放行对它们的调用。
        registry.visible.update(names)
        return {"ok": True, "definitions": [item for item in registry.definitions()
                                              if item["function"]["name"] in names]}

    # names 是可选的字符串数组：最多 8 个、不重复。required 为空表示可以不传。
    schema = {"type": "object", "properties": {
        "names": {"type": "array", "items": {"type": "string"}, "maxItems": 8, "uniqueItems": True}},
        "required": [], "additionalProperties": False}
    registry.add("discover_tools",
                 "不传 names 时查看工具目录；传入工具名列表时加载完整定义，随后再调用。",
                 schema, discover_tools)

    # 关键一步：把 visible 从 None（全部可见）改成只开放发现入口。
    # 这样模型一开始只能看到 discover_tools，其它工具要靠它自己加载。
    registry.visible = {"discover_tools"}

    # 返回一句说明，由 Harness 加进系统消息，告诉模型「先发现、再加载、再调用」。
    return "工具按需加载。先调用 discover_tools 查看目录，再加载所需工具的定义；未加载的工具不能执行。"
