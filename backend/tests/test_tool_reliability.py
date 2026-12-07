"""Offline failures and deadlines at the MCP tool boundary only."""
import hashlib
import io
import json
from pathlib import Path
import threading
import time

import numpy as np
import pytest
from PIL import Image

from test_integrated import Backend, case, read
from harness_ocr.image_transport import encode_image, ModelHTTPError, PREFIX
from harness_ocr.ocr_tools import OCRTools, ModelBackend, read_json
from harness_ocr.model_client import OpenAICompatibleClient
from harness_ocr.results import committed_result_or_none
from harness_ocr.tool_transport import before_deadline
from harness_ocr.documents.schemas import ModelField


def test_data_uri_cap_includes_base64_and_prefix_and_preserves_original(tmp_path):
    path = tmp_path/'noisy.png'
    Image.fromarray(np.random.default_rng(42).integers(0,256,(900,1200,3),dtype=np.uint8)).save(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    url, info = encode_image(path,max_uri_bytes=80_000,cache_dir=tmp_path/'cache')
    assert len(url.encode('ascii')) <= 80_000
    assert info['data_uri_bytes'] == len(url)
    assert info['encoded_quality'] < 85
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    again, cached = encode_image(path,max_uri_bytes=80_000,cache_dir=tmp_path/'cache')
    assert again == url and cached['cached']


def test_cache_separates_regions_parameters_and_source_content(tmp_path):
    path = tmp_path/'image.png'; Image.new('RGB',(100,100),'white').save(path)
    cache = tmp_path/'cache'
    for options in [{},{'quality':75},{'context':{'bbox_on_parent':[0,0,10,10]}},
                    {'context':{'bbox_on_parent':[0,0,20,20]}}, {'max_side':50}]:
        encode_image(path,cache_dir=cache,**options)
    Image.new('RGB',(100,100),'black').save(path)
    encode_image(path,cache_dir=cache)
    assert len(list(cache.glob('*.jpg'))) == 6


def test_image_cache_works_near_windows_path_limit(tmp_path, monkeypatch):
    source = tmp_path/'original.png'
    Image.new('RGB', (100, 100), 'white').save(source)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    # Final cache filenames fit under MAX_PATH; the former key+UUID temporary
    # filename did not. Simulate Windows' limit on every OS running this test.
    cache = tmp_path/('cache_'+'x'*max(1, 175-len(str(tmp_path.resolve()))-7))
    original_open = Path.open
    def limited_open(path, *args, **kwargs):
        if len(str(path.absolute())) >= 260:
            raise FileNotFoundError('simulated Windows MAX_PATH')
        return original_open(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', limited_open)
    first, info = encode_image(source, cache_dir=cache)
    second, cached = encode_image(source, cache_dir=cache)
    assert first == second and cached['cached'] and not info['cached']
    assert len(list(cache.glob('*.jpg'))) == len(list(cache.glob('*.json'))) == 1
    assert not list(cache.glob('*.tmp'))
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest


@pytest.mark.parametrize('status,body,retry',[
    (400,'Exceeded limit on max bytes per data-uri item : 20971520',True),
    (400,'String value length exceeds getMaxStringLength()',True),
    (413,'Payload too large',True), (400,'invalid image format',False),
    (400,'invalid parameter',False),(401,'image too large',False),
])
def test_only_explicit_size_errors_are_retryable(status,body,retry):
    assert ModelHTTPError(status,body).image_too_large is retry


@pytest.mark.parametrize('body,requests',[
    ('Exceeded limit on max bytes per data-uri item : 20971520',2),
    ('invalid parameter',1),('invalid authentication',1),
])
def test_real_retries_are_reserved_once_and_reduce_transport(tmp_path,monkeypatch,body,requests):
    root = case(tmp_path)
    settings = read_json(root/'case.json')['settings']
    tools = OCRTools(root,ModelBackend(settings))
    sizes = []
    def complete(client,payload):
        sizes.append((client.image_max_side,client.image_quality))
        if len(sizes) == 1:
            raise ModelHTTPError(400,body)
        return json.dumps(read('business_license').model_dump(mode='json'))
    monkeypatch.setattr(OpenAICompatibleClient,'_complete_payload',complete)
    if requests == 1:
        with pytest.raises(ValueError,match='HTTP 400'):
            tools.call('recognize_image',asset_id='page001',model='qwen')
    else:
        tools.call('recognize_image',asset_id='page001',model='qwen')
        assert sizes[1][0] < sizes[0][0] and sizes[1][1] < sizes[0][1]
    assert tools.budget()['model_calls'] == requests == len(sizes)
    assert (root/'tools.started.jsonl').is_file()


def test_timeout_stops_waiting_without_returning_late_output():
    released = threading.Event()
    started = time.monotonic()
    try:
        with pytest.raises(TimeoutError,match='recognition_deadline'):
            before_deadline(lambda: released.wait(2),time.monotonic()+.03)
        assert time.monotonic()-started < .5
    finally:
        released.set()


@pytest.mark.parametrize('cause',['time','model','tool'])
def test_programmatic_closing_preserves_draft_and_allows_validated_partial_commit(tmp_path,cause):
    root = case(tmp_path)
    tools = OCRTools(root,Backend('business_license',visual=lambda asset: read('business_license',
        [ModelField(key='company_name',label_original='名称',value_original='合成测试企业')])) )
    entry = tools.call('recognize_image',asset_id='page001',model='qwen')
    draft = read_json(root/'draft.json')
    assert draft['validated'] is False and draft['status'] == 'draft'
    assert draft['reading_ids'] == [entry['evidence_id']]
    assert all(f['status'] != 'accepted' for f in draft['fields'].values())
    assert committed_result_or_none(root) is None
    if cause == 'time':
        with tools.shared_budget.connect() as db:
            db.execute('UPDATE task SET started=?',(time.time()-781,))
    elif cause == 'model':
        for _ in range(60):tools.shared_budget.reserve('controller')
    else:
        tools.state['tool_calls'] = 156
    assert tools.budget()['phase'] == 'closing'
    before = tools.budget()['model_calls']
    with pytest.raises(ValueError,match='closing_phase'):
        tools.call('recognize_image',asset_id='page001',model='hunyuan_ocr')
    assert tools.budget()['model_calls'] == before
    result = tools.call('submit_document',evidence_ids=[entry['evidence_id']])
    assert result['status'] == 'committed'
    formal = committed_result_or_none(root)
    assert formal['business_result']['document']['document_status'] == 'incomplete'
    assert formal['business_result']['warnings']
    assert all(f['status'] != 'accepted' for f in formal['fields'].values())
    assert result['summary']['字段结果'][0]['名称']
    assert read_json(root/'draft.json')['validated'] is False


def test_malformed_reading_saves_raw_response_and_failure(tmp_path,monkeypatch):
    root = case(tmp_path)
    tools = OCRTools(root,ModelBackend(read_json(root/'case.json')['settings']))
    monkeypatch.setattr(OpenAICompatibleClient,'_complete_payload',lambda *a:'invalid json response')
    with pytest.raises(ValueError):
        tools.call('recognize_image',asset_id='page001',model='qwen')
    audit = (root/'requests.jsonl').read_text(encoding='utf-8')
    assert 'invalid json response' in audit
    assert json.loads((root/'tools.jsonl').read_text(encoding='utf-8'))['success'] is False
    assert committed_result_or_none(root) is None


def test_closing_does_not_bypass_evidence_inclusion_or_conflict_checks(tmp_path):
    root = case(tmp_path)
    tools = OCRTools(root,Backend('business_license',visual=lambda asset:read('business_license',
        [ModelField(key='company_name',label_original='名称',value_original='合成甲')])) )
    first = tools.call('recognize_image',asset_id='page001',model='qwen')['evidence_id']
    second = tools._record('recognition',{'asset_id':'page001','model':'qwen','input_mode':'image',
        'reading':read('business_license',[ModelField(key='company_name',label_original='名称',value_original='合成乙')]).model_dump(mode='json')})['evidence_id']
    with tools.shared_budget.connect() as db:
        db.execute('UPDATE task SET started=?',(time.time()-781,))
    with pytest.raises(ValueError,match='every structured reading'):
        tools.call('submit_document',evidence_ids=[first])
    with pytest.raises(ValueError,match='focused evidence'):
        tools.call('submit_document',evidence_ids=[first,second],
            decisions={'company_name':{'status':'accepted','value':'合成甲','evidence_ids':[first],'reason':'测试'}})
    assert committed_result_or_none(root) is None
    tools.call('submit_document',evidence_ids=[first,second])
    slot=next(f for f in committed_result_or_none(root)['business_result']['fixed_fields'] if f['key']=='company_name')
    assert slot['value_status']=='conflict' and slot['value_original']==''


def test_registration_tool_report_has_separate_business_sections(tmp_path):
    tools = OCRTools(case(tmp_path,'registration_certificate'),Backend('registration_certificate'))
    tools.call('recognize_image',asset_id='page001',model='qwen')
    draft=tools.get_draft()
    assert {'登记记录','同本核验','页面情况','负面信息','负面信息检索状态'} <= draft['summary'].keys()
    assert draft['validated'] is False
