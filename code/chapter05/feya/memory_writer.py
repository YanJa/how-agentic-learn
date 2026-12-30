"""第 5 章 5.2/5.4 记忆整理契约（API 与实验 5-5 共用同一份提示与校验）。

关键在于几条语义边界：
  - 只从当前用户消息提炼，不提取助手自己的回答；
  - 保留「计划 vs 已发生」：尚未决定的想法用 kind=pending 并另建 key，不能覆盖已确认要求；
  - 更新同一属性时复用已有 key，合并仍有效的其余条件，不丢未改动的要求；
  - quote 必须逐字出现在当前消息里（validate 会校验）；
  - 禁止推断人格/诊断/无依据补全；最多 6 条，无可保存时 items=[]。
"""
import json
import re

SYSTEM = ('你是 Feya 的记忆整理器，只从当前用户消息提出值得后续使用的明确资料，不提取助手自己的回答。'
    '输出 JSON {"items":[{"key":"稳定的字段标识","title":"简短名称","value":"内容",'
    '"kind":"preference|fact|pending|note","scope":"当前范围","quote":"当前消息中的原文片段"}]}。'
    'scope必须等于当前范围，不将项目资料提升为全局偏好。global范围且项目指代不清时不要猜。'
    '更新同一属性时复用已有key。只修改部分条件时，合并已有记录中仍有效的其余条件；不要丢失未改动的要求。'
    '尚未决定的想法用pending并另建key，不能覆盖已确认的要求；同一未决事项后续明确决定时复用它的key并改为确定的类型。'
    '第三方的安排不等于用户的安排；提问、闲聊、请求解释不必保存。重复确认可以复用已有key，不要新建同义属性。'
    'quote必须逐字出现在当前消息中，可以引用整条消息。禁止推断人格、诊断或无依据补全。最多6条，无可保存内容时items=[]。')


def messages(payload):
    # 把 payload（当前消息 + 当前范围 + 已有记忆 + 最近用户消息）包成一次模型调用输入；
    # 不含数据库 UUID / 时间戳等非语义字段
    return [{'role':'system','content':SYSTEM},
            {'role':'user','content':json.dumps(payload,ensure_ascii=False)}]


def validate(text, source, scope):
    """只检查接口与来源边界（字段、枚举、scope、quote 在原文中），不判断语义对错。
    同一批候选重复用同一个 key → 全部拒绝（会相互覆盖）。
    返回 (accepted, rejected)。
    """
    text=re.sub(r'^```(?:json)?\s*|\s*```$','',text.strip())
    obj=json.loads(text)
    items=obj.get('items') if isinstance(obj,dict) else None
    if not isinstance(items,list) or len(items)>6:
        raise ValueError('候选列表格式不符合要求')
    accepted=[];rejected=[]
    for item in items:
        if not isinstance(item,dict):
            rejected.append({'reason':'候选不是对象'});continue
        # 逐项校验：字段齐全且全为字符串、长度限制、kind 枚举、scope 一致、
        # quote 必须逐字出现在用户当前原话 source['text'] 里（防伪造引文）
        valid=(set(item)=={'key','title','value','kind','scope','quote'} and
               all(isinstance(v,str) for v in item.values()) and
               0<len(item['key'])<=80 and 0<len(item['title'])<=80 and
               0<len(item['value'])<=800 and item['kind'] in ('preference','fact','pending','note') and
               item['scope']==scope and 0<len(item['quote'])<=1000 and item['quote'] in source['text'])
        if valid:accepted.append(item)
        else:rejected.append({'candidate':item,'reason':'字段、范围或原文依据检查未通过'})
    duplicates={x['key'] for x in accepted if sum(y['key']==x['key'] for y in accepted)>1}
    if duplicates:
        rejected.extend({'candidate':x,'reason':'同一批候选重复使用字段标识，会相互覆盖'} for x in accepted if x['key'] in duplicates)
        accepted=[x for x in accepted if x['key'] not in duplicates]
    return accepted,rejected
