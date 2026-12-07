import json
import time

import pytest

from harness_ocr.config import LLMProviderConfig
from harness_ocr.model_client import OpenAICompatibleClient, parse_streaming_content
from harness_ocr.reader_recovery import failure_kind
from harness_ocr.reader_repetition import ReaderRepetitionError, tail_repetition


def event(content=None,reason=None,usage=None):
    data={'choices':[{'delta':{'content':content} if content is not None else {},'finish_reason':reason}]}
    if usage:data['usage']=usage
    return 'data: '+json.dumps(data,ensure_ascii=False)


class Stream:
    status_code=200
    def __init__(self,lines):self.lines=lines;self.closed=False;self.read_count=0
    def iter_lines(self,**kwargs):
        for line in self.lines:
            self.read_count+=1
            yield line.encode('utf-8')
    def close(self):self.closed=True


def test_exact_suffix_and_blank_generation_loops_are_detected():
    assert tail_repetition('document\n'+('company name\n'*400))['kind']=='repeated_suffix'
    assert tail_repetition('document\n'+(' \n'*2100))['kind']=='whitespace_tail'
    assert tail_repetition('同名字段\n'*5) is None
    assert tail_repetition(''.join(f'item {i}: {i*7}\n' for i in range(1000))) is None


def test_stream_closes_early_preserves_partial_audit_and_never_expands_repeated_output():
    looping='company name\n'*400
    response=Stream([event(looping),event('must not be consumed'),event(reason='stop')])
    calls=[];reservations=[];audit=[]
    class Session:
        def post(self,*args,**kwargs):calls.append(kwargs);return response
    client=OpenAICompatibleClient(LLMProviderConfig(name='fake',base_url='http://fake',api_key='fake'),session_factory=Session)
    client.deadline=time.monotonic()+2;client.repetition_guard=True;client.recovery_attempts=1
    client.retry_min_seconds=.01;client.retry_reservation=lambda:reservations.append(True);client.response_observer=audit.append
    with pytest.raises(RuntimeError) as error:client._complete_payload({'stream':True,'max_tokens':8192})
    assert failure_kind(error.value)=='repetition_detected'
    assert len(calls)==1 and not reservations and response.closed and response.read_count==1
    assert audit[0]['finish_reason']=='repetition_detected' and audit[0]['content']==looping
    assert audit[0]['repetition']['kind']=='repeated_suffix'


def test_complete_utf8_stream_keeps_usage_and_requires_explicit_stop():
    response=Stream([event('保险单号：AB123\n'),event('保险费合计：123.45'),event(reason='stop'),
        'data: '+json.dumps({'choices':[],'usage':{'completion_tokens':15}}),'data: [DONE]'])
    usage=[];completed=[]
    result=parse_streaming_content(response,usage_observer=usage.append,completion_observer=completed.append,repetition_guard=True)
    assert result=='保险单号：AB123\n保险费合计：123.45'
    assert usage==[{'completion_tokens':15}] and completed[0]['finish_reason']=='stop'
    response=Stream([event('plausible but unfinished')]);completed=[]
    with pytest.raises(ValueError):parse_streaming_content(response,completion_observer=completed.append,repetition_guard=True)
    assert completed[0]['finish_reason'] is None


def test_guarded_nonstream_truncation_does_not_retry_a_loop():
    class Response:
        status_code=200
        def json(self):return {'choices':[{'finish_reason':'length','message':{'content':'x\n'*2500}}]}
        def close(self):pass
    calls=[]
    class Session:
        def post(self,*args,**kwargs):calls.append(kwargs);return Response()
    client=OpenAICompatibleClient(LLMProviderConfig(name='fake',base_url='http://fake',api_key='fake'),session_factory=Session)
    client.deadline=time.monotonic()+2;client.repetition_guard=True;client.recovery_attempts=1
    client.retry_min_seconds=.01;client.retry_reservation=lambda:pytest.fail('A repetition loop must not expand its output')
    with pytest.raises(RuntimeError) as error:client._complete_payload({'max_tokens':8192})
    assert failure_kind(error.value)=='repetition_detected' and len(calls)==1


def test_hunyuan_transport_adds_guard_sampling_and_streaming_without_relaxing_output_cap():
    from harness_ocr.ocr_tools import ModelBackend
    class Client:
        image_transport={}
        def build_general_vision_payload(self,*args,**kwargs):return {'max_tokens':2048}
        def _complete_payload(self,payload):
            assert payload['stream'] is True and payload['stream_options']['include_usage'] is True
            assert payload['repetition_penalty']==1.08 and payload['top_p']==1.0 and payload['top_k']==-1
            assert payload['skip_special_tokens'] is True and payload['max_tokens']==8192
            assert self.repetition_guard is True
            return 'raw source text'
    backend=object.__new__(ModelBackend);backend.settings={'reader_recovery':{'hunyuan_output_tokens':8192}}
    backend._client=lambda model:Client();backend._audit=lambda *args:None
    assert backend.recognize('hunyuan_ocr',None,[])=={'text':'raw source text'}


def test_interrupted_stream_is_audited_but_not_returned_as_complete():
    class Interrupted:
        def iter_lines(self,**kwargs):
            yield event('partial text')
            raise ConnectionError('injected stream failure')
    audit=[]
    with pytest.raises(ConnectionError):parse_streaming_content(Interrupted(),completion_observer=audit.append,repetition_guard=True)
    assert audit[0]['finish_reason']=='stream_interrupted' and audit[0]['content']=='partial text'


def test_provider_ignoring_stream_must_supply_an_explicit_complete_json_envelope():
    class Response:
        status_code=200
        headers={'Content-Type':'application/json; charset=utf-8'}
        def json(self):return {'choices':[{'finish_reason':'stop','message':{'content':'保险单号：AA123'}}]}
        def close(self):pass
    class Session:
        def post(self,*args,**kwargs):return Response()
    client=OpenAICompatibleClient(LLMProviderConfig(name='fake',base_url='http://fake',api_key='fake'),session_factory=Session)
    client.repetition_guard=True
    assert client._complete_payload({'stream':True})=='保险单号：AA123'
