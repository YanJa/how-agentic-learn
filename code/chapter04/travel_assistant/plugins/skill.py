"""2.5 节：按需读取一个 Skill；加载器只提供指导文本，不自动执行里面的文字。

Agent Skill = 用独立目录（核心是 SKILL.md）沉淀「做一类任务的方法」。
和 MCP 互补：MCP 解决「外部能力怎么连」，Skill 解决「有了能力后怎么组织使用」。
渐进式加载：先只给模型一句简短用途（skill_summary），它需要时再调 load_skill 读全文——
避免每次模型调用都把长篇指导塞进系统提示。
"""
from pathlib import Path

from registry import object_schema


def register_skill(registry):
    """把 load_skill 工具登记到 registry，返回一句简短用途供 Harness 加进系统消息。"""
    skill = Path(__file__).parent / "skills/travel-plan/SKILL.md"

    def load_skill(name):
        # 加载 = 读文件，把完整指导作为工具结果返回。
        # 注意：这里不会自动执行 SKILL.md 里写的任何步骤（比如回读）——
        # 是否照做由模型决定；而版本检查这类硬要求仍由工具函数在代码层落实。
        return {"ok": True, "name": name, "text": skill.read_text(encoding="utf-8")}

    registry.add(
        "load_skill",
        "加载 travel-plan：整理旅行约束、备选安排以及保存和回读行程的方法。",
        # 用 enum 限制只能加载 travel-plan 这一个已知技能。
        object_schema(name={"type": "string", "enum": ["travel-plan"]}),
        load_skill,
    )
    # 这句简短说明由 run.py 拼到 SYSTEM 末尾，模型据此判断是否需要加载。
    return "可用技能 travel-plan：整理和修改旅行方案。需要这些方法时，先调用 load_skill 读取指导。"
