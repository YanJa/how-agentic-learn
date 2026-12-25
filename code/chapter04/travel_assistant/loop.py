"""行动循环：第 1 章的原样搬来，第 2 章的重点不是改循环，而是改「工具怎么接进来」。

为什么单独成文件：
  文档 2.1 说「loop.py 保留行动循环」。循环只依赖三个东西：
  messages（对话历史）、model（拿下一条模型消息）、run_tool（执行工具）。
  它不关心工具是 if/else 写的还是 ToolRegistry 管的——这就是解耦。
"""


def agent_loop(messages, model, run_tool, max_calls=6):
    for _ in range(max_calls):  # 最多调用模型 max_calls 次，防止无限循环
        # 1) 把当前全部对话发给模型，拿到下一条消息。
        reply = model(messages)
        # 2) 模型消息追加进历史：下一轮它就能看到自己刚才说了什么。
        messages.append(reply)

        # 3) 看这条消息里有没有工具请求。
        calls = reply.get("tool_calls") or []
        if not calls:
            # 没有工具请求 = 模型给出了最终回答，循环结束。
            return reply.get("content") or ""

        # 4) 逐个执行工具请求，把结果作为 tool 消息塞回历史。
        for call in calls:
            result = run_tool(call)
            messages.append({
                "role": "tool",
                # tool_call_id 必须与请求里的 id 一致，模型才知道这条结果对应哪次请求。
                "tool_call_id": call["id"],
                "content": result,  # 必须是字符串（registry.execute 返回的正是 JSON 字符串）
            })
    raise RuntimeError("已达到模型调用上限")
