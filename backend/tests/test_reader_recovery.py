"""Real deadline boundaries and reserved recovery, without external services."""
import json
import threading
import time
from types import SimpleNamespace
import pytest
import requests
from harness_ocr.config import LLMProviderConfig
from harness_ocr.model_client import OpenAICompatibleClient
from harness_ocr.reader_recovery import failure_kind
from harness_ocr.tool_transport import before_deadline


class Response:
    status_code=200
    def __init__(self,text='complete',reason='stop'):
        self.content=text;self.reason=reason;self.closed=threading.Event()
    def json(self):return {'choices':[{'finish_reason':self.reason,'message':{'content':self.content}}],
                           'usage':{'completion_tokens':2048 if self.reason=='length' else 10}}
    def close(self):self.closed.set()


def client(sequence,seconds=.5):
    class Session:
        def post(self,*a,**kwargs):
            calls.append(kwargs);result=sequence.pop(0)
            if isinstance(result,Exception):raise result
            return result() if callable(result) else result
    calls=[];reserved=[];observed=[]
    c=OpenAICompatibleClient(LLMProviderConfig(name='fake',base_url='http://unused.invalid',api_key='fake',timeout=seconds),session_factory=Session)
    c.deadline=time.monotonic()+seconds;c.recovery_attempts=1;c.retry_min_seconds=.01
    c.retry_reservation=lambda:reserved.append(True);c.response_observer=observed.append
    return c,calls,reserved,observed


def test_truncated_output_is_preserved_but_only_complete_retry_can_be_returned():
    first=Response('incomplete','length');last=Response('whole document')
    c,calls,reserved,observed=client([first,last])
    assert c._complete_payload({'max_tokens':2048})=='whole document'
    assert len(calls)==2 and len(reserved)==1
    assert calls[1]['json']['max_tokens']==8192
    assert observed[0]['content']=='incomplete' and observed[0]['finish_reason']=='length'
    assert first.closed.is_set() and last.closed.is_set()


def test_connect_timeout_retries_once_and_read_timeout_does_not_duplicate_work():
    c,calls,reserved,_=client([requests.ConnectTimeout('connect'),Response()])
    assert c._complete_payload({})=='complete' and len(reserved)==1
    assert isinstance(calls[0]['timeout'],tuple)
    c,calls,reserved,_=client([requests.ReadTimeout('read')])
    with pytest.raises(RuntimeError) as e:c._complete_payload({})
    assert failure_kind(e.value)=='read_timeout' and len(calls)==1 and not reserved


def test_deadline_returns_promptly_and_late_response_is_closed_not_accepted():
    release=threading.Event();late=Response('late valid text')
    c,calls,reserved,_=client([lambda:(release.wait(1),late)[1]],seconds=.03)
    tick=time.monotonic()
    try:
        with pytest.raises(TimeoutError):c._complete_payload({})
        assert time.monotonic()-tick<.2 and not reserved
    finally:release.set()
    assert late.closed.wait(.5)


def test_late_pp_response_is_disposed_without_extending_wait():
    release=threading.Event();response=Response()
    try:
        with pytest.raises(TimeoutError):before_deadline(lambda:(release.wait(1),response)[1],
            time.monotonic()+.02,dispose_late=lambda r:r.close())
    finally:release.set()
    assert response.closed.wait(.5)


def test_retry_exhaustion_never_returns_partial_text_or_exceeds_one_reservation():
    c,calls,reserved,_=client([Response('a','length'),Response('b','length')])
    with pytest.raises(RuntimeError) as e:c._complete_payload({'max_tokens':2048})
    assert failure_kind(e.value)=='output_limit'
    assert len(calls)==2 and len(reserved)==1


def test_retry_shares_original_deadline_instead_of_starting_another_full_wait():
    release=threading.Event();late=Response('too late')
    def first():time.sleep(.02);return Response('cut','length')
    c,calls,reserved,_=client([first,lambda:(release.wait(1),late)[1]],seconds=.06)
    c.retry_min_seconds=.005;tick=time.monotonic()
    try:
        with pytest.raises(TimeoutError):c._complete_payload({'max_tokens':2048})
        assert time.monotonic()-tick<.2 and len(calls)==2 and len(reserved)==1
    finally:release.set()
    assert late.closed.wait(.5)


def test_missing_finish_marker_and_no_time_left_are_not_retried():
    c,calls,reserved,_=client([Response('plausible but unfinished',None)])
    with pytest.raises(RuntimeError):c._complete_payload({})
    assert len(calls)==1 and not reserved
    c,calls,reserved,_=client([Response('cut','length')])
    c.retry_min_seconds=10
    with pytest.raises(RuntimeError):c._complete_payload({})
    assert not reserved


def test_slow_qwen_cannot_starve_other_routes_or_charge_unsent_requests(tmp_path):
    from test_integrated import case
    from harness_ocr.fast_pipeline import FastPipeline
    p=FastPipeline(case(tmp_path));release=threading.Event();jobs=[]
    # Isolate scheduling from Windows filesystem/SQLite latency. Reservations
    # are still counted, and real ledger accounting is covered separately.
    reservations=[]
    p.tools.shared_budget=SimpleNamespace(reserve=lambda kind:reservations.append(kind),
        snapshot=lambda:{'model_calls':len(reservations)})
    p.emit=lambda **event:None
    p.finish_call=lambda *args,**kwargs:None
    for page in range(12):
        for model in ['pp_ocr','hunyuan_ocr','qwen']:
            def action(model=model):
                if model=='qwen':release.wait(1)
                return model
            jobs.append(('recognize_image',{'asset_id':str(page),'model':model},'test',action))
    tick=time.monotonic()
    try:results=p.parallel(jobs,time.time()+.12)
    finally:release.set()
    assert time.monotonic()-tick<.5
    assert sum(result in ['pp_ocr','hunyuan_ocr'] for _,result in results)==24
    assert p.tools.shared_budget.snapshot()['model_calls']<36
    assert p.metrics['skipped_requests']


def test_failed_source_is_explicitly_partial_and_preserves_business_output(tmp_path):
    from test_verification_orchestration import run,SourceBackend
    class Missing(SourceBackend):
        def recognize(self,model,path,fields):
            if model=='pp_ocr':raise requests.ConnectTimeout('offline injected connect timeout')
            return super().recognize(model,path,fields)
    p,b=run(tmp_path,backend=Missing)
    assert p.metrics['output_status']=='partial'
    assert 'reader_errors_require_review' in b['warnings']
    assert any(r['model']=='pp_ocr' for r in p.metrics['missing_source_reads'])
    assert json.loads((p.root/'run.json').read_text(encoding='utf-8'))['output_status']=='partial'


def test_real_socket_read_timeout_is_bounded_and_not_retried():
    from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
    release=threading.Event();calls=[]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*a):pass
        def do_POST(self):
            self.rfile.read(int(self.headers.get('Content-Length',0)));calls.append(True)
            release.wait(1)
            try:self.send_response(200);self.end_headers();self.wfile.write(b'{}')
            except (BrokenPipeError,ConnectionResetError):pass
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=lambda:server.serve_forever(poll_interval=.01),daemon=True);thread.start()
    c=OpenAICompatibleClient(LLMProviderConfig(name='local',base_url='http://127.0.0.1:'+str(server.server_port),api_key='fake',timeout=.05))
    c.deadline=time.monotonic()+.5;c.recovery_attempts=1;c.retry_min_seconds=.01
    retries=[];c.retry_reservation=lambda:retries.append(True)
    tick=time.monotonic()
    try:
        with pytest.raises(RuntimeError) as e:c._complete_payload({})
        assert failure_kind(e.value)=='read_timeout'
        assert time.monotonic()-tick<.4 and len(calls)==1 and not retries
    finally:
        release.set();server.shutdown();server.server_close();thread.join(1)


def test_missing_primary_reader_saves_unvalidated_draft_instead_of_success(tmp_path):
    from PIL import Image
    from harness_ocr.preparation import prepare
    from test_verification_orchestration import Pipeline,SourceBackend
    class Missing(SourceBackend):
        def recognize(self,model,path,fields):
            if model=='qwen':raise TimeoutError('injected reader timeout')
            return super().recognize(model,path,fields)
    image=tmp_path/'page.png';Image.new('RGB',(100,100),'white').save(image)
    root=prepare([image],'commercial_insurance',output_root=tmp_path/'runs',reasoning='off')
    p=Pipeline(root,backend_factory=Missing)
    assert p.run()==1 and p.metrics['output_status']=='failed'
    assert not (root/'business_result.json').exists()
    draft=json.loads((root/'draft.json').read_text(encoding='utf-8'))
    assert draft['validated'] is False and draft['evidence_ids']


def test_windows_state_read_retries_sharing_violation_but_not_corrupt_json(tmp_path,monkeypatch):
    from pathlib import Path
    from harness_ocr.workbench import _read
    p=tmp_path/'state.json';p.write_text('{"valid":true}',encoding='utf-8')
    original=Path.read_text;attempts=[]
    def locked(path,*a,**kw):
        if path==p:
            attempts.append(True)
            if len(attempts)<3:raise PermissionError('sharing violation')
        return original(path,*a,**kw)
    monkeypatch.setattr(Path,'read_text',locked)
    assert _read(p)=={'valid':True} and len(attempts)==3
    p.write_text('{broken',encoding='utf-8')
    with pytest.raises(json.JSONDecodeError):_read(p)
    assert len(attempts)==4


def test_one_timed_out_page_preserves_other_page_reading_in_draft(tmp_path):
    from PIL import Image
    from harness_ocr.preparation import prepare
    from test_verification_orchestration import Pipeline,SourceBackend
    class Missing(SourceBackend):
        def recognize(self,model,path,fields):
            if model=='qwen' and 'page002' in path.name:raise TimeoutError('injected page timeout')
            return super().recognize(model,path,fields)
    images=[]
    for i in range(2):
        p=tmp_path/f'input{i}.png';Image.new('RGB',(200,100),'white').save(p);images.append(p)
    root=prepare(images,'commercial_insurance',output_root=tmp_path/'runs',reasoning='off')
    p=Pipeline(root,backend_factory=Missing)
    assert p.run()==1
    draft=json.loads((root/'draft.json').read_text(encoding='utf-8'))
    assert draft['validated'] is False and len(draft['reading_ids'])==1
    assert draft['business_result'] is not None
    assert len(json.loads((root/'initial.qwen.json').read_text(encoding='utf-8')))==1


@pytest.mark.parametrize('raw,valid',[('{}',True),('[]',False),('{"fields":"invented"}',False)])
def test_complete_empty_focus_result_is_no_candidate_not_a_fabricated_value(tmp_path,monkeypatch,raw,valid):
    from test_integrated import case
    from harness_ocr.three_model_verification import ThreeModelVerification
    p=ThreeModelVerification(case(tmp_path))
    c=SimpleNamespace(build_general_vision_payload=lambda *a,**kw:{},_complete_payload=lambda payload:raw)
    monkeypatch.setattr(p,'backend',lambda *a:SimpleNamespace(_client=lambda m:c,_audit=lambda *a:None))
    if valid:
        result=p.extract(p.tools._asset('page001'),'qwen',[],time.time()+1,image=True)
        assert result['fields']=={} and result['raw_response']=='{}'
        assert result['protocol_normalization']=='empty_no_candidates'
    else:
        with pytest.raises(ValueError):p.extract(p.tools._asset('page001'),'qwen',[],time.time()+1,image=True)
