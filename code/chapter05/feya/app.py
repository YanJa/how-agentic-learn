"""第 5 章 Feya：本地优先的个人助手（FastAPI + SQLite + 静态前端）。

运行 python app.py 即可，无需构建步骤。
本文件是 HTTP 接口层：只做参数校验、鉴权、锁与状态持久化，
真正的记忆逻辑在 store.py（存储）和 engine.py（选记忆/回答/提候选）。
"""
import argparse
import json
import os
import re
import secrets
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from store import Store, now, uid
from engine import Engine, Provider, ModelError, usage
from writer_bridge import local_writer, compare_writers, EXAMPLE

HERE=Path(__file__).resolve().parent
DEFAULT_DATA=Path(os.environ.get('LOCALAPPDATA') or Path.home()/'.local/share')/'Feya'


class SessionInput(BaseModel):
    title:str=Field(default='新的对话',min_length=1,max_length=60)
    scope:str=Field(default='global',min_length=1,max_length=80)


class ChatInput(BaseModel):
    session_id:str
    text:str=Field(min_length=1,max_length=6000)
    mode:str='readback'
    remember:bool=True
    style:str=Field(default='chat',pattern=r'^(chat|focus)$')
    request_id:str=Field(default_factory=uid,pattern=r'^[a-zA-Z0-9_-]{8,80}$')
    event_date:str|None=None
    temporal_key:str|None=None
    effective_at:str|None=None
    known_at:str|None=None


class SettingsInput(BaseModel):
    base_url:str=Field(max_length=300)
    model:str=Field(min_length=1,max_length=120)
    api_key:str=Field(default='',max_length=500)
    clear_key:bool=False
    thinking_disabled:bool=True
    auto_save:bool=False
    writer_mode:str=Field(default='api',pattern=r'^(api|base|trained)$')


class WriterCompareInput(BaseModel):
    session_id:str|None=None
    use_example:bool=True
    text:str=Field(min_length=1,max_length=6000)
    question:str=Field(default='',max_length=2000)
    request_id:str=Field(default_factory=uid,pattern=r'^[a-zA-Z0-9_-]{8,80}$')


class DecisionInput(BaseModel):
    accept:bool


class TemporalInput(BaseModel):
    id:str=Field(min_length=1,max_length=80)
    key:str=Field(min_length=1,max_length=80)
    scope:str=Field(min_length=1,max_length=80)
    valid_from:str
    received_on:str
    operation:str
    value:str=Field(max_length=800)
    source_text:str=Field(min_length=1,max_length=2000)
    quote:str=Field(min_length=1,max_length=2000)


class EditInput(BaseModel):
    value:str=Field(min_length=1,max_length=800)
    kind:str|None=None


def create_app(data_dir=None, access_token=None, provider_factory=Provider):
    """创建 FastAPI 应用：挂上 SQLite 存储、访问口令鉴权、全局锁与所有 /api 路由。
    - 模型 API 密钥只放在进程内存 state['key']（不写库、不输出）；
    - 访问口令（access_token）只保护本地 HTTP 接口，两套凭据不要混。
    """
    store=Store(Path(data_dir or os.environ.get('FEYA_DATA_DIR') or DEFAULT_DATA)/'feya.sqlite')
    token=access_token or os.environ.get('FEYA_ACCESS_TOKEN') or secrets.token_urlsafe(24)
    state={'key':os.environ.get('LLM_API_KEY','')}  # 仅内存：重启即失，可用环境变量预填
    lock=threading.Lock()  # 单进程串行化：同一时刻只允许一个写/模型操作
    app=FastAPI(title='Feya',docs_url=None,redoc_url=None,openapi_url=None)
    app.state.store=store;app.state.token=token

    @app.middleware('http')
    async def authentication(request:Request,call_next):
        # /api/* 需要 Bearer 口令（从页面拿到的 access token，不是模型密钥）
        if request.url.path.startswith('/api/'):
            supplied=request.headers.get('authorization','').removeprefix('Bearer ')
            if not secrets.compare_digest(supplied,token):
                return JSONResponse({'detail':'请输入启动窗口中的访问口令。'},status_code=401)
        response=await call_next(request)
        # 安全响应头：禁缓存、禁内联脚本、禁被 iframe 嵌入；本应用不引用外部资源
        response.headers['X-Content-Type-Options']='nosniff'
        response.headers['Referrer-Policy']='no-referrer'
        response.headers['Cache-Control']='no-store'
        response.headers['Content-Security-Policy']="default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'"
        return response

    def config():
        # 环境变量默认值 + 数据库里用户保存的设置（用户设置优先）
        return {'base_url':os.environ.get('LLM_BASE_URL','https://api.deepseek.com'),
            'model':os.environ.get('LLM_MODEL','deepseek-flash'),'thinking_disabled':True,'auto_save':False,
            'writer_mode':'api',**store.settings()}

    def engine():
        # 组装 Engine：回答模型 = API Provider；整理模型默认也是 API，
        # 若 writer_mode 选了 base/trained 则使用实验 5-5 的本地整理服务。
        if not state['key']:raise HTTPException(400,'请先在设置中配置 API。')
        settings=config();provider=provider_factory(store,settings,state['key'])
        writer=local_writer(store,settings['writer_mode']) if settings['writer_mode']!='api' else provider
        return Engine(store,provider,writer)

    def guarded(fn):
        # 用非阻塞锁把写/模型操作串行化；同一时间只能一个请求，冲突返 409、未处理请求可凭 request_id 避免重跑
        def invoke(*args,**kwargs):
            if not lock.acquire(blocking=False):raise HTTPException(409,'Feya 正在处理上一项操作，请稍后再试。')
            try:return fn(*args,**kwargs)
            except ValueError as exc:raise HTTPException(400,str(exc)) from None
            except sqlite3.IntegrityError:raise HTTPException(409,'这项请求已经处理或正在处理，请刷新查看记录。') from None
            finally:lock.release()
        return invoke

    @app.get('/api/state')
    def get_state():
        # 页面初始化：一次拿齐设置（不含密钥）、会话、记忆、候选、最近运行、时间事件
        runs=store.rows('SELECT id,kind,session_id,status,created FROM runs ORDER BY created DESC LIMIT 30')
        return {'settings':{**config(),'key_configured':bool(state['key']),
                            'local_writer_configured':bool(os.environ.get('FEYA_WRITER_TOKEN'))},
            'writer_example':EXAMPLE,
            'sessions':store.rows('SELECT * FROM sessions ORDER BY created DESC'),'memories':store.memories(),
            'proposals':store.proposals(),'runs':runs,'busy':lock.locked(),
            'temporal_events':[json.loads(r['payload']) for r in store.rows('SELECT payload FROM temporal_events ORDER BY received_on,id')]}

    @app.post('/api/settings')
    def set_settings(body:SettingsInput):
        def change():
            # 安全校验：服务地址不能带密钥/查询参数；远程必须 https，仅本机可用 http
            parsed=urlparse(body.base_url)
            if parsed.username or parsed.password or parsed.query or parsed.fragment or not parsed.hostname:
                raise ValueError('服务地址不能包含密钥、查询参数或账户信息。')
            if parsed.scheme!='https' and not(parsed.scheme=='http' and parsed.hostname in ('localhost','127.0.0.1','::1')):
                raise ValueError('远程模型服务请使用 HTTPS；本机服务可以使用 HTTP。')
            old=config()
            # 改了地址或要求清除 → 丢弃旧密钥；新密钥只存内存
            if body.clear_key or old['base_url']!=body.base_url.rstrip('/'):
                state['key']=''
            if body.api_key and not body.clear_key:state['key']=body.api_key.strip()
            store.configure({'base_url':body.base_url.rstrip('/'),'model':body.model,
                'thinking_disabled':body.thinking_disabled,'auto_save':body.auto_save,'writer_mode':body.writer_mode})
            return {'ok':True,'key_configured':bool(state['key'])}
        return guarded(change)()

    @app.post('/api/temporal')
    def temporal_write(body:TemporalInput):
        # 写入一条时间事件（生效日/获知日）；来源与逐字引用由 temporal.record 校验
        return guarded(lambda:{'inserted':store.temporal.record(body.model_dump())})()

    @app.post('/api/test')
    def test_connection():
        # “测试连接”：发一条最短的模型调用，记录用量（会真实消耗 token）
        def call():
            e=engine();rid=store.start_run('connection','',{},uid())
            try:
                e.provider.call(rid,'connection',[{'role':'user','content':'只回复 OK。'}],max_tokens=32)
                store.finish(rid,{'connected':True})
                return {'ok':True,'run_id':rid,'usage':usage(store.run(rid))}
            except ModelError as exc:
                store.finish(rid,{'error':str(exc)},'failed');raise HTTPException(502,str(exc)) from None
        return guarded(call)()

    @app.post('/api/sessions')
    def new_session(body:SessionInput):
        # 新建会话：scope 留空或写 global 都归为日常通用范围
        def add():
            scope=body.scope.strip()
            if not scope or scope.lower()=='global':scope='global'
            return store.new_session(body.title.strip(),scope)
        return guarded(add)()

    @app.get('/api/sessions/{session_id}')
    def session(session_id:str):
        # 读一个会话的元信息与全部消息
        try:return {'session':store.session(session_id),'messages':store.messages(session_id)}
        except ValueError as exc:raise HTTPException(404,str(exc)) from None

    @app.post('/api/chat')
    def chat(body:ChatInput):
        def work():
            # 一次对话的主流程：
            # 1) 保存用户原话（可带补录日期 / 时间查询两个日期）
            # 2) snapshot 选记忆 → respond 调模型回答（mode: history/memory/readback）
            # 3) 若 remember=True 且非时间查询：extract 提炼候选（待用户确认）
            if body.mode not in ('history','memory','readback'):raise ValueError('未知记忆方式')
            e=engine();s=store.session(body.session_id)
            event_time=now()
            if body.event_date:
                # 补录旧对话：显式指定原消息发生时间（不能是未来日期）
                if not re.fullmatch(r'\d{4}-\d{2}-\d{2}',body.event_date):raise ValueError('补录日期格式应为 YYYY-MM-DD')
                date=datetime.fromisoformat(body.event_date).replace(tzinfo=timezone.utc)
                if date.date()>datetime.now(timezone.utc).date():raise ValueError('补录日期不能晚于今天')
                event_time=date.isoformat(timespec='milliseconds')
            temporal_query=None
            if body.temporal_key:
                # 时间记忆查询：同时给「所问的生效日」和「允许知道的截止日」
                from temporal import day
                temporal_query={'key':body.temporal_key,'effective_at':day(body.effective_at),
                                'known_at':day(body.known_at)}
            elif body.effective_at or body.known_at:
                raise ValueError('时间查询需要指定安排标识与两个日期')
            snapshot=e.snapshot(s['scope'],body.text,temporal_query)
            recent=store.messages(body.session_id)
            rid=store.start_run('chat',body.session_id,{'snapshot':snapshot,'question':body.text,'mode':body.mode,'style':body.style},body.request_id)
            source=store.add_message(body.session_id,'user',body.text,event_time)
            result={'snapshot':snapshot,'question':body.text,'source':source,'mode':body.mode,'style':body.style}
            try:
                result['answer']=e.respond(rid,body.text,snapshot,body.mode,recent,style=body.style)
                assistant=store.add_message(body.session_id,'assistant',result['answer']['text'])
                result['assistant_message_id']=assistant['id']
                if body.remember and not temporal_query:
                    try:result['memory_update']=e.extract(rid,source,s['scope'],config()['auto_save'])
                    except (ModelError,ValueError,TypeError,KeyError) as exc:
                        # 整理失败不影响已经给出的回答，单独记录 memory_error
                        result['memory_error']=str(exc) if isinstance(exc,ModelError) else '记忆候选格式检查未通过，本轮未完成整理。'
                store.finish(rid,result,'partial' if result.get('memory_error') else 'completed')
                return {'run_id':rid,**result,'usage':usage(store.run(rid))}
            except ModelError as exc:
                result['error']=str(exc);store.finish(rid,result,'failed')
                raise HTTPException(502,{'message':str(exc),'run_id':rid}) from None
            except Exception:
                store.finish(rid,{**result,'error':'处理未完成，请查看记录。'},'failed')
                raise
        return guarded(work)()

    @app.post('/api/compare')
    def compare(body:ChatInput):
        # 观察室：对同一份快照、同一个问题，并行跑 history / memory / readback 三种方式；
        # 只读不写（不写入会话消息，不产生候选）。
        def work():
            e=engine();s=store.session(body.session_id)
            snapshot=e.snapshot(s['scope'],body.text)
            if len(json.dumps(snapshot['history'],ensure_ascii=False))>48000:
                raise ValueError('完整历史超过 48,000 字符，请选较小范围。比较不会静默截断。')
            recent=store.messages(body.session_id)
            rid=store.start_run('comparison',body.session_id,{'snapshot':snapshot,'question':body.text},body.request_id)
            result={'snapshot':snapshot,'question':body.text,'answers':[],'read_only':True}
            for mode in ('history','memory','readback'):
                try:result['answers'].append(e.respond(rid,body.text,snapshot,mode,recent))
                except ModelError as exc:result['answers'].append({'mode':mode,'error':str(exc)})
                except Exception:
                    store.finish(rid,{**result,'error':'比较未完成，已保留完成的调用。'},'failed')
                    raise
                store.finish(rid,result,'running')
            store.finish(rid,result,'partial' if any('error' in r for r in result['answers']) else 'completed')
            return {'run_id':rid,**result,'usage':usage(store.run(rid))}
        return guarded(work)()

    @app.post('/api/writer-compare')
    def writer_compare(body:WriterCompareInput):
        # 整理模型比较（实验 5-5）：在隔离副本里分别用 base/trained 整理同一句话，看候选差异
        def work():
            fields=('key','title','value','kind','scope','quote')
            if body.use_example:
                scope=EXAMPLE['scope'];initial=EXAMPLE['initial']
            else:
                if not body.session_id:raise ValueError('请选择用于比较的会话')
                scope=store.session(body.session_id)['scope']
                if store.temporal.keys(scope):raise ValueError('时间安排请使用日期与事件接口，本项比较只处理普通记忆。')
                initial=[{k:m[k] for k in fields} for m in store.active(scope)]
            provider=None
            if body.question:
                if not state['key']:raise ValueError('查看后续回答需要先连接聊天模型；也可以留空问题，只比较记忆。')
                provider=provider_factory(store,config(),state['key'])
            rid=store.start_run('writer_comparison',body.session_id,{},body.request_id)
            result=compare_writers(store,rid,initial,scope,body.text,body.question,provider)
            store.finish(rid,result,'partial' if any('error' in b for b in result['branches']) else 'completed')
            return {'run_id':rid,**result,'usage':usage(store.run(rid))}
        return guarded(work)()

    @app.post('/api/proposals/{proposal_id}')
    def decide(proposal_id:str,body:DecisionInput):
        # 用户确认/拒绝一条记忆候选（accept=True 才写入正式记忆）
        return guarded(lambda:{'memory':store.decide(proposal_id,body.accept)})()

    @app.patch('/api/memories/{memory_id}')
    def edit(memory_id:str,body:EditInput):
        # 手动纠正一条 active 记忆：生成新版本，旧版保留（status 变 superseded）
        def update():
            if not body.value.strip():raise ValueError('记忆内容不能为空')
            return store.edit(memory_id,body.value.strip(),body.kind)
        return guarded(update)()

    @app.delete('/api/memories/{memory_id}')
    def withdraw(memory_id:str):
        # 停用记忆（不是删历史：原话和旧版本都还在，见 Store.withdraw）
        return guarded(lambda:store.withdraw(memory_id) or {'ok':True})()

    @app.get('/api/memories')
    def all_memories():return {'memories':store.memories(history=True)}

    @app.get('/api/source/{source_id}')
    def source(source_id:str,scope:str='global'):
        # 按来源编号回读原话（限定在当前 scope 或 global 内）
        try:return store.source(source_id,scope)
        except ValueError as exc:raise HTTPException(404,str(exc)) from None

    @app.get('/api/runs/{run_id}')
    def run(run_id:str):
        # 查看一次运行的完整轨迹：每次模型调用的请求/响应、用量等
        try:
            r=store.run(run_id);r['usage']=usage(r);return r
        except ValueError as exc:raise HTTPException(404,str(exc)) from None

    @app.get('/api/export')
    def export():
        # 导出会话/记忆/运行记录（不含 API 密钥）
        return JSONResponse(store.export(),headers={'Content-Disposition':'attachment; filename="feya-export.json"'})

    @app.get('/')
    def index():return FileResponse(HERE/'web/index.html')

    @app.get('/{filename}')
    def asset(filename:str):
        # 静态前端资源白名单（防路径穿越）
        if filename not in ('app.js','style.css','icon.svg','manifest.webmanifest'):raise HTTPException(404)
        return FileResponse(HERE/'web'/filename)

    return app


if __name__=='__main__':
    import uvicorn
    parser=argparse.ArgumentParser(description='Feya 本地个人助手')
    parser.add_argument('--host',default='127.0.0.1');parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--data-dir',type=Path)
    parser.add_argument('--open-browser',action='store_true')
    args=parser.parse_args();app=create_app(args.data_dir)
    print(f'Feya 已启动。打开 http://127.0.0.1:{args.port}/#access={app.state.token}',flush=True)
    print('API 密钥只保存在当前进程内存。关闭后需重新配置，或通过本机环境变量提供。',flush=True)
    if args.open_browser:
        import webbrowser
        threading.Timer(1.5,lambda:webbrowser.open(f'http://127.0.0.1:{args.port}/#access={app.state.token}')).start()
    uvicorn.run(app,host=args.host,port=args.port,access_log=False)
