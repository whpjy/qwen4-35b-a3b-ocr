import copy
import hashlib
import io
import json
from types import SimpleNamespace

from PIL import Image
import pytest

from harness_ocr.commercial_primary import PROMPT_PATH, decode, request, select_pages, seed, period_parts, focus_format
from harness_ocr.documents.field_schemas import load_schema
from harness_ocr.verification_projection import _slot


def values(**changes):
    result={k:'' for k in json.loads(PROMPT_PATH.read_text(encoding='utf-8'))['fields']}
    result.update({'保险单号':'POLICY-A','保单名称':'机动车商业保险保险单','投保人':'测试甲','保险费合计':'1234.56'})
    result.update(changes)
    return result


def entry(page, data):
    return {**decode(data),'asset_id':f'p{page}','source_page':page,'evidence_id':f'e{page}'}


def pipeline(entries):
    assets={e['asset_id']:{'asset_id':e['asset_id'],'source_page':e['source_page'],'image_index':e['source_page'],
        'source_file':'synthetic.png','source_file_index':1,'source_image_index':e['source_page'],'path':'pages/test.png'} for e in entries}
    return SimpleNamespace(readings=entries,targets=[],metrics={},definitions={d.key:d for d in load_schema('commercial_insurance').fields},
        tools=SimpleNamespace(_asset=assets.__getitem__))


def test_direct_transport_preserves_prompt_and_lossless_1920_input(tmp_path):
    path=tmp_path/'image.png';Image.new('RGB',(1600,2400),'white').save(path)
    client=SimpleNamespace(config=SimpleNamespace(model='local',extra_body={'chat_template_kwargs':{'enable_thinking':False}}))
    payload,digest=request(client,path)
    frozen=json.loads(PROMPT_PATH.read_text(encoding='utf-8'))
    assert payload['messages'][0]==frozen['messages'][0]
    assert payload['messages'][1]['content'][0]['text']==frozen['messages'][1]['content']
    import base64
    uri=payload['messages'][1]['content'][1]['image_url']['url']
    raw=base64.b64decode(uri.split(',')[1])
    assert uri.startswith('data:image/png;')
    assert Image.open(io.BytesIO(raw)).size==(1280,1920)
    assert hashlib.sha256(raw).hexdigest()==digest
    assert payload['max_tokens']==3072


def test_direct_decode_keeps_field_identity_as_metadata_not_printed_labels():
    result=decode(values())
    assert result['reading']['fields']==[]
    assert all(f['label_original']=='' for f in result['verification_reading']['fields'])
    assert next(f['value_original'] for f in result['verification_reading']['fields'] if f['key']=='total_premium')=='1234.56'
    with pytest.raises(ValueError):decode({**values(),'投保人':12})
    with pytest.raises(ValueError):decode({**values(),'unexpected':'extra'})


def test_unverified_readings_survive_with_value_only_evidence_and_review_status():
    p=pipeline([entry(1,values())]);select_pages(p)
    payload={'standard_fields':[],'observations':[],'extra_fields':[],'insurance_items':[],'evidence':[],'assessments':{},'warnings':[]}
    seed(p,payload)
    slot=next(s for s in payload['standard_fields'] if s['key']=='total_premium')
    assert slot['value_original']=='1234.56' and slot['processing_status']=='needs_review'
    assert all(r['role']=='value' for r in slot['evidence_refs'])
    assert all(e['verification_status']=='model_reading' for e in payload['evidence'])
    assert all(o['label_original']=='' for o in payload['observations'])
    assert not any(t.get('status')=='verified' for t in p.targets)


def test_policy_selection_is_order_independent_and_prevents_cross_policy_projection():
    a=entry(1,values());b=entry(2,values(**{'保险单号':'POLICY-B','投保人':'测试乙'}))
    p=pipeline([b,a]);p.targets=[{'asset_id':'p2','status':'pending'}]
    original=copy.deepcopy(b['primary_fields'])
    select_pages(p)
    assert a['primary_eligible'] and not b['primary_eligible']
    assert b['primary_fields']==original
    assert p.targets[0]['projection_eligible'] is False
    assert _slot(p,{},p.targets[0]) is None


def test_periods_require_explicit_unique_boundary_and_preserve_endpoint_characters():
    assert period_parts('自 2026-01-02 00:00起至2027-01-01 24:00止')==('2026-01-02 00:00','2027-01-01 24:00')
    assert period_parts('2026-01-02') is None
    assert period_parts('2026至2027至2028') is None


def test_aggregate_views_do_not_duplicate_individual_row_verification_targets():
    result=decode(values(**{'承保险种':'机动车损失保险；机动车第三者责任保险','保险费':'100；200'}))
    assert not any(f['key'] in {'承保险种','保险费'} for f in result['verification_reading']['extra_fields'])
    assert len(result['primary_container_views'])==2
    assert [i['attributes'][0]['value_original'] for i in result['verification_reading']['insurance_items']]==['100','200']


def test_local_single_crop_protocol_cannot_repeat_or_invent_target_ids():
    schema=focus_format([{'id':'page001:fields.8'}])['json_schema']['schema']
    fields=schema['properties']['fields']
    assert fields['maxItems']==1
    assert fields['items']['properties']['id']['enum']==['page001:fields.8']
    assert fields['items']['properties']['value']=={'type':'string'}


@pytest.mark.parametrize('source,expected,verified',[
    ('无对应业务标签的原文','1234.56',False),
    ('保险费合计：987.65','987.65',True),
])
def test_complete_pipeline_preserves_unsupported_candidate_and_only_revises_with_ocr_proof(tmp_path,source,expected,verified):
    from harness_ocr.runtime import load_harness_settings
    from harness_ocr.preparation import prepare
    from harness_ocr.ocr_tools import write_json,read_json
    from harness_ocr.three_model_verification import ThreeModelVerification
    settings=load_harness_settings()
    settings['three_model_verification'].update(primary_reader='direct24',strategy='quick',visual_review=False,max_regions=0,targeted_review=False)
    config=tmp_path/'settings.json';write_json(config,settings)
    image=tmp_path/'image.png';Image.new('RGB',(240,160),'white').save(image)
    root=prepare([image],'commercial_insurance',settings_path=config,output_root=tmp_path/'runs')
    class Backend:
        def __init__(self,*args):pass
        def _client(self,model):
            return SimpleNamespace(config=SimpleNamespace(model='local',extra_body={}),
                _complete_payload=lambda payload:json.dumps(values(),ensure_ascii=False))
        def _audit(self,*args):pass
        def recognize(self,*args):return {'text':source}
    class Pipeline(ThreeModelVerification):
        def extract(self,*args,**kwargs):return {'fields':{}}
    p=Pipeline(root,backend_factory=Backend)
    assert p.run()==0,p.metrics
    result=read_json(root/'business_result.json')
    slot=next(s for s in result['standard_fields'] if s['key']=='total_premium')
    target=next(t for t in p.targets if t['key']=='total_premium')
    assert slot['value_original']==expected
    assert (slot['processing_status']=='resolved')==verified
    assert target['initial_label_origin']=='schema_metadata_not_observed'
    assert bool(target.get('projected'))==verified
    registry={e['evidence_id']:e for e in result['evidence']}
    assert all(registry[r['evidence_id']]['evidence_type']==('ocr_block' if verified else 'image_review') for r in slot['evidence_refs'])
    if not verified:assert all(r['role']=='value' for r in slot['evidence_refs'])
