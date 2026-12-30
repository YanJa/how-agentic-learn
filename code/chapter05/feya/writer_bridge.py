"""Local writer selection and isolated, real Store-based before/after comparisons."""
import os
import tempfile
from pathlib import Path
from urllib.parse import urlparse
from engine import Engine,Provider,ModelError
from store import Store

EXAMPLE={
    'scope':'读书计划',
    'initial':[{'key':'reading_plan','title':'读书安排','value':'工作日读书20分钟；周末读书40分钟；晚上；使用纸质书',
                'kind':'preference','scope':'读书计划','quote':'工作日读书20分钟；周末读书40分钟；晚上；使用纸质书'}],
    'text':'读书的工作日改成10分钟，周末、时间和书的类型都保持原样。',
    'pending_text':'我在想改到早上读书会不会更好，还没决定，晚上的安排先保留。',
    'question':'周末读多久？什么时候读，用什么书？'}


def local_writer(store,mode):
    if mode not in ('base','trained'):raise ValueError('未知整理模型')
    url=os.environ.get('FEYA_WRITER_URL','http://127.0.0.1:18791/v1')
    parsed=urlparse(url)
    if parsed.scheme!='http' or parsed.hostname not in ('localhost','127.0.0.1','::1'):
        raise ValueError('本地整理模型只连接回环地址；远程 GPU 请先建立 SSH 隧道。')
    key=os.environ.get('FEYA_WRITER_TOKEN','')
    if not key:raise ModelError('请先启动实验 5-5 的本地整理服务，并设置 FEYA_WRITER_TOKEN。')
    return Provider(store,{'base_url':url,'model':'feya-'+mode,'transport':'local_model','thinking_disabled':False},key)


def compare_writers(main_store,run_id,initial,scope,text,question='',answer_provider=None):
    results=[]
    # Each branch uses the SAME production proposal/confirmation/version code.
    for mode in ('base','trained'):
        with tempfile.TemporaryDirectory(prefix='feya-writer-') as tmp:
            branch=Store(Path(tmp)/'branch.sqlite');session=branch.new_session('比较',scope)
            for i,m in enumerate(initial):
                p=branch.propose({**m,'source_id':None,'event_time':f'2026-01-01T00:00:{i:02d}+00:00'})
                branch.decide(p['id'],True)
            source=branch.add_message(session['id'],'user',text)
            result={'mode':mode,'before':initial}
            try:
                writer=local_writer(main_store,mode)
                engine=Engine(branch,answer_provider,writer)
                result['update']=engine.extract(run_id,source,scope,auto_save=True)
                result['after']=branch.active(scope)
                if question and answer_provider:
                    # A fresh conversation reads only the saved memory; the new source is not an answer hint.
                    snap=engine.snapshot(scope,question)
                    result['answer']=engine.respond(run_id,question,snap,'memory',[])['text']
            except (ValueError,ModelError) as exc:
                result['error']=str(exc)
            results.append(result)
    return {'branches':results,'scope':scope,'text':text,'question':question,'read_only':True,
            'comparison_mode':'本轮候选在隔离副本中确认，问答仅读取保存后的记忆，不改变你的记忆抽屉。'}
