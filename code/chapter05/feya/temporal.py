"""第 5 章 5.3.2 时间记忆：同时记录「生效日 valid_from」与「获知日 received_on」。

两个日期回答不同问题：
  - 现在回看某天应适用哪条 → known_at=现在, effective_at=那天
  - 某天当时系统知道什么 → known_at=那天, effective_at=那天
事件只追加不修改（不可变）；release 只撤销专属范围的覆盖，不删历史。
"""
import json
import sqlite3
from datetime import date


def day(value):
    if not isinstance(value, str) or date.fromisoformat(value).isoformat() != value:
        raise ValueError('日期须为 YYYY-MM-DD')
    return value


class TemporalMemory:
    def __init__(self, store):
        self.store = store
        with store.connect() as db:
            db.execute('''CREATE TABLE IF NOT EXISTS temporal_events (
                id TEXT PRIMARY KEY, key TEXT NOT NULL, scope TEXT NOT NULL,
                valid_from TEXT NOT NULL, received_on TEXT NOT NULL, payload TEXT NOT NULL,
                UNIQUE(key, scope, valid_from))''')

    @staticmethod
    def validate(event):
        required = {'id','key','scope','valid_from','received_on','operation','value','source_id','quote'}
        if set(event) != required or not all(isinstance(v,str) for v in event.values()):
            raise ValueError('时间事件字段不完整')
        if not all(event[k].strip() for k in ('id','key','scope','source_id','quote')):
            raise ValueError('标识与来源不能为空')
        day(event['valid_from']); day(event['received_on'])
        if event['operation'] not in ('set','release') or (event['operation']=='release' and event['scope']=='global'):
            raise ValueError('撤销只适用于专属范围')
        if event['operation']=='set' and not event['value'].strip():
            raise ValueError('设置值不能为空')
    @staticmethod
    def insert(db, event):
        payload=json.dumps(event,ensure_ascii=False,sort_keys=True)
        old=db.execute('SELECT payload FROM temporal_events WHERE id=?',(event['id'],)).fetchone()
        if old:
            if old['payload'] != payload:raise ValueError('同一事件编号的内容发生冲突')
            return False
        try:
            db.execute('INSERT INTO temporal_events VALUES (?,?,?,?,?,?)',
                tuple(event[k] for k in ('id','key','scope','valid_from','received_on'))+(payload,))
        except sqlite3.IntegrityError:
            raise ValueError('同一范围与生效日存在冲突，请先明确采用哪项要求') from None
        return True

    def put(self, event):
        self.validate(event)
        source=self.store.source(event['source_id'],event['scope'])
        if source['scope']!=event['scope'] or event['quote'] not in source['text']:
            raise ValueError('来源范围或逐字引用不匹配')
        with self.store.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            return self.insert(db,event)

    def keys(self, scope):
        # 当前 scope（含 global）下所有被时间管理的安排 key
        return [r['key'] for r in self.store.rows('SELECT DISTINCT key FROM temporal_events WHERE scope IN (?,?)',('global',scope))]

    def record(self, event):
        """Import an explicitly confirmed source; replay keeps the original source ID."""
        from store import uid, now
        event=dict(event)
        text=event.pop('source_text')
        if not isinstance(text,str) or not text or event['quote'] not in text:
            raise ValueError('逐字引用不在原文中')
        with self.store.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            old=db.execute('SELECT payload FROM temporal_events WHERE id=?',(event['id'],)).fetchone()
            if old:
                original=json.loads(old['payload']);event['source_id']=original['source_id']
                source=db.execute('SELECT text FROM messages WHERE id=?',(event['source_id'],)).fetchone()
                if not source or source['text']!=text:raise ValueError('同编号来源内容冲突')
            else:
                event['source_id']=uid()
            self.validate(event)
            inserted=self.insert(db,event)
            if inserted:
                session_id=uid();created=now()
                db.execute('INSERT INTO sessions VALUES (?,?,?,?)',(session_id,'安排来源',event['scope'],created))
                db.execute('INSERT INTO messages VALUES (?,?,?,?,?,?)',(event['source_id'],session_id,'user',text,
                           event['received_on']+'T00:00:00+00:00',created))
            return inserted

    def resolve(self, key, scope, effective_at, known_at):
        """给定 (生效日, 已知日) 选出当前应该适用的值。
        1. 先过滤：received_on<=known_at 且 valid_from<=effective_at（只允许已获知且已生效的事件）
        2. 按 valid_from, received_on, id 排序后取最新（注意：不是取「最近收到」的！）
           —— 迟到补录的旧事件 valid_from 更早，不会盖掉更新的要求
        3. 专属 scope 优先于 global；release 可撤销专属覆盖回到一般偏好
        """
        day(effective_at); day(known_at)
        rows=self.store.rows('''SELECT payload FROM temporal_events
            WHERE key=? AND scope IN ('global',?) AND received_on<=? AND valid_from<=?
            ORDER BY valid_from, received_on, id''',(key,scope,known_at,effective_at))
        latest={}
        for row in rows:
            event=json.loads(row['payload']);latest[event['scope']]=event
        local=latest.get(scope)
        if local and local['operation']=='set': selected=[local]
        else:
            selected=([latest['global']] if 'global' in latest else [])
            if local and scope!='global': selected.append(local)
        value=next((e['value'] for e in selected if e['operation']=='set'),None)
        return {'key':key,'scope':scope,'effective_at':effective_at,'known_at':known_at,
                'value':value,'events':selected,'status':'known' if value is not None else 'unknown'}

    def memories(self, scope, effective_at, known_at, key=None):
        # 把时间解析结果转成 Feya 通用记忆记录格式，供 snapshot/respond 直接拼进输入
        results=[self.resolve(k,scope,effective_at,known_at) for k in ([key] if key else self.keys(scope))]
        records=[]
        for result in results:
            for event in result['events']:
                records.append({'id':event['id'],'key':event['key'],'scope':event['scope'],
                    'title':event['key'],'kind':'preference','value':event['value'] if event['operation']=='set' else '撤销专属要求，恢复一般偏好',
                    'quote':event['quote'],'source_id':event['source_id'],'event_time':event['valid_from'],
                    'received_on':event['received_on'],'operation':event['operation']})
        return records,results
