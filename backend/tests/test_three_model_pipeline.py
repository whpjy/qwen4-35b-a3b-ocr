import pytest
from PIL import Image
from harness_ocr.preparation import prepare
from harness_ocr.three_model_verification import ThreeModelVerification
from harness_ocr.ocr_tools import read_json

class Backend:
    def __init__(self, *args):
        pass

    def recognize(self, model, path, fields):
        if model == 'qwen':
            return {'reading': {'detected_document_type':'commercial_insurance', 'page_role':'policy',
                'fields':[{'key':'engine_number','label_original':'发动机号码','value_original':'ABC12X'}],
                'extra_fields':[{'key':'additional','label_original':'额外项目','value_original':'ABC123'}]},
                'fields': {'engine_number': {'value':'ABC12X'}}}
        return {'text':'发动机号码\nABC123', 'tokens':[
            {'text':'发动机号码','bbox':[10,20,80,40],'score':.99},
            {'text':'ABC123','bbox':[90,20,160,40],'score':.99}]}

class Pipeline(ThreeModelVerification):
    def independent_read(self, asset, deadline):
        return self.backend(asset, deadline).recognize('qwen', self.tools._path(asset['path']), self.case['fields'])
    def extract(self, asset, model, targets, deadline, image=False):
        return {'fields': {t['id']:{'id':t['id'],'label':'发动机号码','value':'ABC123',
                                   'quote':'发动机号码\nABC123'} for t in targets}}

def test_critical_character_error_requires_crop_and_projects_actual_source(tmp_path):
    image = tmp_path/'image.png'
    Image.new('RGB',(240,160),'white').save(image)
    root = prepare([image], 'commercial_insurance', output_root=tmp_path/'runs', reasoning='off')
    pipeline = Pipeline(root, backend_factory=Backend)
    assert pipeline.run() == 0, pipeline.metrics
    report = read_json(root/'verification.metrics.json')
    assert [s['stage'] for s in report['stages']] == [1,2,3,4]
    field = report['field_results'][0]
    assert field['initial_value'] == 'ABC12X'
    assert field['value'] == 'ABC123'
    assert field['changed_stage'] == 3
    payload = read_json(root/'business_result.json')
    actual = next(s for s in payload['standard_fields'] if s['key']=='engine_number')
    assert actual['value_original'] == 'ABC123'
    assert any(e['source_model']=='pp_ocr' and e['text'].endswith('ABC123') for e in payload['evidence'])
    projected=next(e for e in payload['evidence'] if e['evidence_id'].startswith('verified_') and e['text']=='ABC123')
    # Crop is resized 2x; evidence boxes are projected back onto the page.
    assert projected['bbox']==[45,18,80,28]

def test_noncritical_field_can_be_corrected_by_two_quoted_sources(tmp_path):
    class UsageBackend(Backend):
        def recognize(self, model, path, fields):
            if model == 'qwen':
                return {'reading':{'detected_document_type':'commercial_insurance','page_role':'policy',
                    'fields':[{'key':'usage_type','label_original':'使用性质','value_original':'营业货车'}]}}
            return {'text':'使用性质\n非营业货车','tokens':[]}
    class UsagePipeline(Pipeline):
        def extract(self, asset, model, targets, deadline, image=False):
            return {'fields':{t['id']:{'id':t['id'],'label':'使用性质','value':'非营业货车',
                'quote':'使用性质\n非营业货车'} for t in targets}}
    image = tmp_path/'image.png'
    Image.new('RGB',(240,160),'white').save(image)
    root = prepare([image], 'commercial_insurance', output_root=tmp_path/'runs', reasoning='off')
    pipeline = UsagePipeline(root, backend_factory=UsageBackend)
    assert pipeline.run() == 0
    field = read_json(root/'verification.metrics.json')['field_results'][0]
    assert field['changed_stage'] == 2
    assert field['value'] == '非营业货车'
    result = read_json(root/'business_result.json')
    assert next(f for f in result['standard_fields'] if f['key']=='usage_type')['value_original']=='非营业货车'

def test_workbench_defaults_to_commercial_quick_and_rejects_other_modes(tmp_path, monkeypatch):
    import io
    from harness_ocr.workbench import HarnessWorkbench
    manager = HarnessWorkbench(tmp_path/'sessions')
    monkeypatch.setattr(manager.executor, 'submit', lambda *args: None)
    stream = io.BytesIO()
    Image.new('RGB',(100,100),'white').save(stream,format='PNG')
    try:
        task = manager.create('commercial_insurance',None,[('test.png',stream.getvalue())])
        assert task['execution_mode']=='three_model_verification_quick'
        assert task['reasoning']=='off'
        case = read_json(manager._run_dir(manager._metadata(task['id']))/'case.json')
        assert case['execution_mode']=='three_model_verification_quick'
        with pytest.raises(ValueError):
            manager.create('commercial_insurance',None,[('test.png',stream.getvalue())],execution_mode='three_model_verification')
    finally:
        manager.shutdown()

def test_compact_value_only_rows_keep_label_origin_and_null_seal_is_not_text(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    image = tmp_path/'image.png'
    Image.new('RGB',(100,80),'white').save(image)
    root = prepare([image],'commercial_insurance',output_root=tmp_path/'runs',reasoning='off')
    pipeline = ThreeModelVerification(root)
    raw = {'type':'commercial_insurance','role':'policy','f':[[1,'机动车商业保险保险单'],[2,'TEST123']],
           'i':[],'x':[],'a':[],'seal':[True,None]}
    client = SimpleNamespace(build_general_vision_payload=lambda *a,**kw:{},
                             _complete_payload=lambda payload:json.dumps(raw),last_usage={})
    monkeypatch.setattr(pipeline,'backend',lambda *args:SimpleNamespace(_client=lambda model:client,_audit=lambda *args:None))
    asset = next(iter(pipeline.tools.state['assets'].values()))
    result = pipeline.independent_read(asset,pipeline.deadline)
    assert result['fields']['policy_number']['value']=='TEST123'
    assert result['schema_label_fields']==['policy_number']
    assert result['reading']['seal']=={'present':True,'text':''}


@pytest.mark.parametrize('explicit,observed,expected',[(True,True,True),(None,True,True),(False,True,None)])
def test_declared_native_boolean_is_not_cast_to_ocr_text(tmp_path,monkeypatch,explicit,observed,expected):
    import json
    from types import SimpleNamespace
    image=tmp_path/'image.png';Image.new('RGB',(100,80),'white').save(image)
    root=prepare([image],'commercial_insurance',output_root=tmp_path/'runs',reasoning='off')
    pipeline=ThreeModelVerification(root)
    raw={'type':'commercial_insurance','role':'policy','f':[[45,'是否存在保险公司印章',observed],[2,'TEST123']],
         'i':[],'x':[],'a':[],'seal':[explicit,'']}
    client=SimpleNamespace(build_general_vision_payload=lambda *a,**kw:{},_complete_payload=lambda payload:json.dumps(raw),last_usage={})
    monkeypatch.setattr(pipeline,'backend',lambda *args:SimpleNamespace(_client=lambda model:client,_audit=lambda *args:None))
    result=pipeline.independent_read(next(iter(pipeline.tools.state['assets'].values())),pipeline.deadline)
    assert [f['key'] for f in result['reading']['fields']]==['policy_number']
    assert result['reading']['seal']['present'] is expected
    if explicit is False:assert result['decoder_warnings']==['conflicting_native_boolean:seal.present']


def test_native_boolean_label_survives_wrong_ordinal_and_blank_clause_is_not_evidence(tmp_path,monkeypatch):
    import json
    from types import SimpleNamespace
    image=tmp_path/'image.png';Image.new('RGB',(100,80),'white').save(image)
    root=prepare([image],'commercial_insurance',output_root=tmp_path/'runs',reasoning='off')
    pipeline=ThreeModelVerification(root)
    raw={'type':'commercial_insurance','role':'policy','f':[[39,'是否存在保险公司印章',True],[2,'保险单号','TEST123']],
         'i':[],'x':[],'a':['  ','\n','实际条款原文'],'seal':[True,'']}
    client=SimpleNamespace(build_general_vision_payload=lambda *a,**kw:{},_complete_payload=lambda payload:json.dumps(raw),last_usage={})
    monkeypatch.setattr(pipeline,'backend',lambda *args:SimpleNamespace(_client=lambda model:client,_audit=lambda *args:None))
    result=pipeline.independent_read(next(iter(pipeline.tools.state['assets'].values())),pipeline.deadline)
    assert [f['key'] for f in result['reading']['fields']]==['policy_number']
    assert result['reading']['seal']['present'] is True
    assert [a['text'] for a in result['reading']['special_agreements']]==['实际条款原文']
    assert result['decoder_warnings']==['field_ordinal_label_mismatch:39:has_insurer_seal']


def test_unique_printed_label_recovers_reordered_ordinals_without_renaming_values(tmp_path,monkeypatch):
    import json
    from types import SimpleNamespace
    image=tmp_path/'image.png';Image.new('RGB',(100,80),'white').save(image)
    root=prepare([image],'commercial_insurance',output_root=tmp_path/'runs',reasoning='off')
    pipeline=ThreeModelVerification(root)
    raw={'type':'commercial_insurance','role':'policy','f':[[2,'发动机号码','AB15S0'],[22,'保险单号','POLICY012']],
         'i':[],'x':[],'a':[],'seal':[None,'']}
    client=SimpleNamespace(build_general_vision_payload=lambda *a,**kw:{},_complete_payload=lambda payload:json.dumps(raw),last_usage={})
    monkeypatch.setattr(pipeline,'backend',lambda *args:SimpleNamespace(_client=lambda model:client,_audit=lambda *args:None))
    result=pipeline.independent_read(next(iter(pipeline.tools.state['assets'].values())),pipeline.deadline)
    assert {f['key']:f['value_original'] for f in result['reading']['fields']}=={'engine_number':'AB15S0','policy_number':'POLICY012'}
    assert len(result['decoder_warnings'])==2


def test_a_boolean_in_an_ordinary_text_field_is_not_silently_stringified(tmp_path,monkeypatch):
    import json
    from types import SimpleNamespace
    image=tmp_path/'image.png';Image.new('RGB',(100,80),'white').save(image)
    root=prepare([image],'commercial_insurance',output_root=tmp_path/'runs',reasoning='off')
    pipeline=ThreeModelVerification(root)
    raw={'type':'commercial_insurance','role':'policy','f':[[2,'保险单号',True]],'i':[],'x':[],'a':[],'seal':[None,'']}
    client=SimpleNamespace(build_general_vision_payload=lambda *a,**kw:{},_complete_payload=lambda payload:json.dumps(raw),last_usage={})
    monkeypatch.setattr(pipeline,'backend',lambda *args:SimpleNamespace(_client=lambda model:client,_audit=lambda *args:None))
    with pytest.raises(ValueError):pipeline.independent_read(next(iter(pipeline.tools.state['assets'].values())),pipeline.deadline)


def test_generic_extra_field_correction_projects_separate_literal_fragments(tmp_path):
    class GenericBackend(Backend):
        def recognize(self, model, path, fields):
            if model=='qwen':
                return {'reading':{'detected_document_type':'commercial_insurance','page_role':'policy',
                    'fields':[], 'extra_fields':[{'key':'new_product','label_original':'产品规格',
                        'value_original':'青山AB12534多用途设备'}]}}
            return {'text':'产品规格\n青山AB12S34\n多用途设备','tokens':[
                {'text':'青山AB12S34','bbox':[90,10,180,30],'score':.98},
                {'text':'产品规格','bbox':[10,20,80,40],'score':.99},
                {'text':'多用途设备','bbox':[90,32,180,52],'score':.96}]}
    class GenericPipeline(Pipeline):
        def extract(self,asset,model,targets,deadline,image=False):
            return {'fields':{t['id']:{'id':t['id'],'label':'产品规格',
                'value':'青山AB12S34多用途设备','quote':'产品规格\n青山AB12S34\n多用途设备'} for t in targets}}
    image=tmp_path/'image.png';Image.new('RGB',(240,160),'white').save(image)
    root=prepare([image],'commercial_insurance',output_root=tmp_path/'runs',reasoning='off')
    pipeline=GenericPipeline(root,backend_factory=GenericBackend)
    assert pipeline.run()==0,pipeline.metrics
    result=read_json(root/'business_result.json');slot=result['extra_fields'][0]
    assert slot['value_original']=='青山AB12S34多用途设备'
    assert pipeline.targets[0]['changed_stage']==2
    registry={e['evidence_id']:e for e in result['evidence']}
    values=[registry[r['evidence_id']] for r in slot['evidence_refs'] if r['role']=='value']
    assert [e['text'] for e in values]==['青山AB12S34','多用途设备']
    assert [e['bbox'] for e in values]==[[90,10,180,30],[90,32,180,52]]
    for ref in slot['evidence_refs']:
        text=registry[ref['evidence_id']]['text'];span=ref['text_span']
        assert ref['text_exact']==text[span['start']:span['end']]
    assert read_json(root/'initial.business_result.json')['extra_fields'][0]['value_original']=='青山AB12534多用途设备'


def test_crop_priority_is_based_on_evidence_disagreement_for_arbitrary_keys(tmp_path):
    image=tmp_path/'image.png';Image.new('RGB',(240,160),'white').save(image)
    root=prepare([image],'commercial_insurance',output_root=tmp_path/'runs',reasoning='off')
    pipeline=ThreeModelVerification(root)
    pipeline.policy['max_regions']=1
    base={'status':'pending','label':'新字段','value':'OLD','initial_value':'OLD','asset_id':'page001','candidates':{}}
    pipeline.targets=[{**base,'id':'a','key':'a_new_field'},
        {**base,'id':'z','key':'z_new_field','candidates':{'pp_ocr':{'value':'NEW'}}}]
    visited=[]
    def crop(t):
        visited.append(t['key'])
        return pipeline.tools._asset('page001')
    pipeline.crop=crop;pipeline.parallel=lambda jobs,deadline:[]
    pipeline.third()
    assert visited==['z_new_field']


def test_unprojectable_correction_preserves_value_and_marks_review(tmp_path):
    class BrokenProof(Pipeline):
        def project(self,payload):
            for target in self.targets:
                if target.get('selected_evidence'):
                    target['selected_evidence']['fragments']=[]
            return super().project(payload)
    image=tmp_path/'image.png';Image.new('RGB',(240,160),'white').save(image)
    root=prepare([image],'commercial_insurance',output_root=tmp_path/'runs',reasoning='off')
    pipeline=BrokenProof(root,backend_factory=Backend)
    assert pipeline.run()==0
    target=pipeline.targets[0]
    assert target['value']=='ABC12X' and target['status']=='needs_review'
    assert 'changed_stage' not in target and 'passed_stage' not in target
    result=read_json(root/'business_result.json')
    field=next(f for f in result['standard_fields'] if f['key']=='engine_number')
    assert field['value_original']=='ABC12X' and field['processing_status']=='needs_review'
    assert pipeline.metrics['stages'][2]['changed']==0
