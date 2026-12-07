import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import pytest
from PIL import Image

from harness_ocr.preparation import prepare
from harness_ocr.ocr_tools import read_json, write_json
from harness_ocr.three_model_verification import ThreeModelVerification, QUICK_MODE
from harness_ocr.verification_quick import parallel_crops


@pytest.mark.parametrize('mode', ['three_model_verification', QUICK_MODE])
def test_declared_extension_field_can_be_cropped_in_both_verification_modes(tmp_path, mode):
    image=tmp_path/'image.png';Image.new('RGB',(240,160),'white').save(image)
    root=prepare([image],'commercial_insurance',output_root=tmp_path/'runs')
    case=read_json(root/'case.json');case['execution_mode']=mode
    write_json(root/'case.json',case)
    p=ThreeModelVerification(root)
    p.tools.case['verification_focus_fields']=['extension_label']
    result=p.tools.prepare_region('page001',[10,10,100,80],focus_field='extension_label')
    assert result['asset']['focus_field']=='extension_label'
    with pytest.raises(ValueError,match='focus_field'):
        p.tools.prepare_region('page001',[10,10,100,80],focus_field='not_enrolled')


def test_quick_mode_runs_full_pipeline_and_preserves_execution_identity(tmp_path):
    from test_verification_orchestration import Pipeline, SourceBackend
    image=tmp_path/'image.png';Image.new('RGB',(240,160),'white').save(image)
    root=prepare([image],'commercial_insurance',output_root=tmp_path/'runs')
    case=read_json(root/'case.json');case['execution_mode']=QUICK_MODE
    write_json(root/'case.json',case)
    p=Pipeline(root,backend_factory=SourceBackend)
    assert p.run()==0,p.metrics
    business=read_json(root/'business_result.json')
    assert next(f for f in business['standard_fields'] if f['key']=='engine_number')['value_original']=='NEW999'
    assert p.metrics['strategy']=='quick' and not p.metrics['errors']
    assert read_json(root/'result.json')['execution_mode']==QUICK_MODE
    assert read_json(root/'run.json')['execution_mode']==QUICK_MODE
    assert p.metrics['quick_crop_execution']['early_fields']


@pytest.mark.parametrize('supporting', ['pp_ocr', 'hunyuan_ocr'])
@pytest.mark.parametrize('quick', [False, True])
@pytest.mark.parametrize('other', ['', '发动机号码：DIFF999', '保险单号：ABC123'])
def test_one_source_support_requires_no_reliable_counterevidence(tmp_path, supporting, quick, other):
    image=tmp_path/'image.png';Image.new('RGB',(240,160),'white').save(image)
    root=prepare([image],'commercial_insurance',output_root=tmp_path/'runs')
    case=read_json(root/'case.json')
    if quick:case['execution_mode']=QUICK_MODE
    write_json(root/'case.json',case)
    class Backend:
        def __init__(self,*a):pass
        def recognize(self,model,path,fields):
            return {'text':'发动机号码：ABC123' if model==supporting else other}
    class Pipeline(ThreeModelVerification):
        def independent_read(self,asset,deadline):
            return {'reading':{'detected_document_type':'commercial_insurance','page_role':'policy',
                'fields':[{'key':'engine_number','label_original':'发动机号码','value_original':'ABC123'}]}}
    p=Pipeline(root,backend_factory=Backend)
    p.originals=list(p.tools.state['assets'].values());p.first()
    target=next(t for t in p.targets if t['key']=='engine_number')
    expected=quick and other!='发动机号码：DIFF999'
    assert (target['status']=='verified')==expected
    assert target['value']=='ABC123'
    if expected:
        assert target['passed_stage']==1
        assert target['selected_evidence']['source_model']==supporting
    if quick and other=='发动机号码：DIFF999':
        assert target['stage1_decision']['conflicting_sources']


def test_crop_can_stop_waiting_without_mutating_decision_on_late_response(tmp_path):
    release=threading.Event();barrier=threading.Barrier(3);received=[];errors=[]
    class Tools:
        state={'tool_calls':0}
        shared_budget=SimpleNamespace(reserve=lambda kind:None)
        def _save(self):pass
    p=SimpleNamespace(root=tmp_path,metrics={},log_lock=threading.Lock(),tools=Tools(),
        emit=lambda **kw:None, safe_error=lambda exc:str(exc),
        finish_call=lambda *a,**kw:errors.append(kw['error']) if kw.get('error') else None)
    def action(model):
        barrier.wait(timeout=3)
        if model=='qwen':
            assert release.wait(5)
            return {'value':'DIFFERENT'}
        return {'value':'MATCH'}
    jobs=[('recognize_image',{'target_id':'field','model':m},'crop',lambda m=m:action(m))
        for m in ['pp_ocr','hunyuan_ocr','qwen']]
    def receive(args,result):
        received.append((args['model'],result['value']))
        return len(received)>=2 and len({v for _,v in received})==1
    try:
        parallel_crops(p,jobs,time.time()+4,receive)
        assert not release.is_set() and len(received)==2
        assert p.metrics['quick_crop_execution']['early_fields']==['field']
        assert len(p.metrics['quick_crop_execution']['stopped_waiting'])==1
        assert not errors
    finally:release.set()
    for _ in range(100):
        if (tmp_path/'late_crop_results.jsonl').is_file():break
        time.sleep(.01)
    late=json.loads((tmp_path/'late_crop_results.jsonl').read_text())
    assert late['result']['value']=='DIFFERENT' and late['used_in_decision'] is False
    assert len(received)==2 and not errors


def test_early_crop_does_not_count_unreturned_original_candidate(tmp_path):
    # Exercise the real candidate resolver: one fresh PP crop and an old
    # Hunyuan original are insufficient for the quick early-completion path.
    image=tmp_path/'image.png';Image.new('RGB',(240,160),'white').save(image)
    root=prepare([image],'commercial_insurance',output_root=tmp_path/'runs')
    p=ThreeModelVerification(root)
    target={'key':'engine_number','initial_value':'ABC123','value':'ABC123',
        'candidates':{'hunyuan_ocr':{'value':'ABC123'}},'status':'pending',
        'id':'field','label':'发动机号码','aliases':[]}
    p.collect_candidates=lambda target,sources:{'pp_ocr':{'value':'ABC123','fragments':[]}}
    p.proof_usable=lambda target,proof:False
    assert p.resolve_crop(target,{'asset_id':'crop'},{'pp_ocr':{}},early=True) is False
    assert target['stage3']['candidates']=={'pp_ocr':'ABC123'}
