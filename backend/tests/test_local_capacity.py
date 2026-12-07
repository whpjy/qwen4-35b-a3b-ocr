import base64
from dataclasses import replace
import io
import json
import threading
import time
from types import SimpleNamespace

from PIL import Image
import pytest

from harness_ocr.config import LLMProviderConfig
from harness_ocr.local_capacity import plan_context, request_slot
from harness_ocr.model_client import OpenAICompatibleClient
from harness_ocr.commercial_reading import prompt
from harness_ocr.documents.field_schemas import load_schema


def test_compact_dictionary_keeps_all_nondefault_field_semantics():
    definitions = load_schema('commercial_insurance').fields
    original = json.loads(prompt(definitions).rsplit('字典：', 1)[1])
    compact = json.loads(prompt(definitions, compact=True).rsplit('字典：', 1)[1])
    for full, small in zip(original, compact, strict=True):
        restored = {key: small.get(key, {'mode':'labeled_value', 'scope':'unrestricted'}.get(key, [] if isinstance(value,list) else ''))
                    for key,value in full.items()}
        assert restored == full
    assert len(prompt(definitions, compact=True)) < len(prompt(definitions))*.6


def test_local_grammar_separates_standard_and_arbitrary_extra_keys():
    from harness_ocr.commercial_reading import bounded_response_format
    definitions=load_schema('commercial_insurance').fields
    schema=bounded_response_format(definitions)['json_schema']['schema']
    standard=schema['properties']['fields']['items']['properties']['key']
    extra=schema['properties']['extra_fields']['items']['properties']['key']
    assert set(standard['enum'])=={d.key for d in definitions}
    assert 'dispute_resolution_method' not in standard['enum']
    assert extra=={'type':'string'}
    # Only field identities are constrained: never bake recognized values into the grammar.
    assert schema['properties']['fields']['items']['properties']['value_original']=={'type':'string'}


def test_shared_slot_expires_queued_work_without_admitting_it():
    config = LLMProviderConfig(name='local',base_url='http://queue.test',max_concurrency=1,timeout=2)
    entered, release = threading.Event(), threading.Event()
    def client(seconds):
        return SimpleNamespace(config=config,deadline=time.monotonic()+seconds,_cancelled=threading.Event())
    def hold():
        with request_slot(client(2)):
            entered.set();release.wait(2)
    worker=threading.Thread(target=hold);worker.start()
    try:
        assert entered.wait(1)
        with pytest.raises(TimeoutError,match='queue expired'):
            with request_slot(client(.03)):
                pytest.fail('Expired queued call must not be submitted')
    finally:
        release.set();worker.join(1)
    # Expiry did not leak/release the other request's permit.
    with request_slot(client(.5)):
        pass


def planner(text_tokens,window=2048):
    calls=[]
    class Response:
        def __init__(self,data):self.data=data
        def raise_for_status(self):pass
        def json(self):return self.data
        def close(self):pass
    class Session:
        def post(self,url,**kwargs):
            calls.append((url,kwargs['json']))
            return Response({'prompt':'whole original prompt'} if url.endswith('/apply-template') else {'tokens':[1]*text_tokens})
    config=LLMProviderConfig(name='local',base_url='http://local.test/v1',context_window=window,max_output_tokens=1500)
    client=SimpleNamespace(config=config,get_session=lambda:Session(),_cancelled=threading.Event(),deadline=time.monotonic()+2)
    output=io.BytesIO();Image.new('RGB',(32,32),'white').save(output,format='PNG')
    uri='data:image/png;base64,'+base64.b64encode(output.getvalue()).decode()
    payload={'messages':[{'role':'user','content':[{'type':'text','text':'Complete OCR evidence; do not remove any characters.'},
        {'type':'image_url','image_url':{'url':uri}}]}], 'max_tokens':1500}
    return client,payload,calls


def test_context_plan_caps_only_output_and_preserves_all_evidence():
    client,payload,calls=planner(1000)
    before=json.dumps(payload,sort_keys=True)
    result=plan_context(client,payload,{})
    assert result['max_tokens']==2048-1000-129-256
    assert result['messages']==payload['messages']
    assert json.dumps(payload,sort_keys=True)==before
    assert len(calls)==2 and all('base64' not in json.dumps(body) for _,body in calls)


def test_context_exhaustion_is_explicit_and_does_not_submit_a_completion():
    client,payload,calls=planner(1900)
    with pytest.raises(ValueError,match='local_context_exhausted'):
        plan_context(client,payload,{})
    assert all(not url.endswith('/chat/completions') for url,_ in calls)


def test_keyless_local_reader_does_not_change_authenticated_provider_requirement():
    calls=[]
    class Response:
        status_code=200
        def json(self):return {'choices':[{'finish_reason':'stop','message':{'content':'{}'}}]}
        def close(self):pass
    class Session:
        def post(self,*args,**kwargs):calls.append(kwargs);return Response()
    config=LLMProviderConfig(name='local',base_url='http://local.test/v1',requires_api_key=False)
    assert OpenAICompatibleClient(config,session_factory=Session)._complete_payload({})=='{}'
    assert 'Authorization' not in calls[0]['headers']
    with pytest.raises(RuntimeError,match='API Key'):
        OpenAICompatibleClient(replace(config,requires_api_key=True),session_factory=Session)._complete_payload({})


def test_settings_environment_applies_to_preparation(tmp_path,monkeypatch):
    from harness_ocr.runtime import load_harness_settings
    from harness_ocr.preparation import prepare
    from harness_ocr.ocr_tools import read_json,write_json
    settings=load_harness_settings();settings['three_model_verification']['max_seconds']=777
    path=tmp_path/'settings.json';write_json(path,settings)
    monkeypatch.setenv('HARNESS_OCR_SETTINGS',str(path))
    image=tmp_path/'image.png';Image.new('RGB',(100,100),'white').save(image)
    root=prepare([image],'commercial_insurance',output_root=tmp_path/'runs')
    assert read_json(root/'case.json')['settings']['three_model_verification']['max_seconds']==777
