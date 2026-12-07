from types import SimpleNamespace
from harness_ocr.saved_verification import unique_sources, reconsider


def test_conflicting_saved_responses_cannot_be_cherry_picked():
    base={'model':'pp_ocr','asset_id':'crop','text':'原文甲','evidence_id':'one'}
    assert unique_sources([base,{**base,'evidence_id':'two'}])['pp_ocr']['text']=='原文甲'
    assert 'pp_ocr' not in unique_sources([base,{**base,'text':'原文乙'}])
    assert 'pp_ocr' not in unique_sources([base,{**base,'asset_id':'other_pixels'}])


def test_saved_reconsideration_requires_exact_crop_and_original_parent():
    target={'id':'field','key':'device_code','asset_id':'page1','status':'needs_review',
        'initial_value':'BAD','value':'BAD','stage3':{'asset_id':'crop'}}
    entry={'kind':'recognition','model':'pp_ocr','asset_id':'crop','target_id':'field','text':'GOOD'}
    calls=[]
    class Tools:
        state={'evidence':{'one':{}},'assets':{'crop':{}}}
        def _evidence(self,key):return entry
        def _asset(self,key):return {'parent_asset_id':'different_page','focus_field':'device_code'}
    p=SimpleNamespace(targets=[target],tools=Tools(),sources={},collect_candidates=lambda *a:{},
        source_consensus=lambda t:None,resolve_crop=lambda *a:calls.append(a))
    assert reconsider(p)==[] and calls==[]
    assert target['status']=='needs_review'


def test_saved_reconsideration_passes_original_evidence_through_normal_resolver():
    target={'id':'field','key':'device_code','asset_id':'page1','status':'needs_review',
        'initial_value':'BAD','value':'BAD','stage3':{'asset_id':'crop'}}
    entry={'kind':'recognition','model':'pp_ocr','asset_id':'crop','target_id':'field','text':'GOOD'}
    class Tools:
        state={'evidence':{'one':{}},'assets':{'crop':{}}}
        def _evidence(self,key):return entry
        def _asset(self,key):return {'parent_asset_id':'page1','focus_field':'device_code'}
    def resolve(t,crop,sources):
        assert sources['pp_ocr'] is entry
        t.update(status='verified',value='GOOD',passed_stage=3)
    p=SimpleNamespace(targets=[target],tools=Tools(),sources={},collect_candidates=lambda *a:{},
        source_consensus=lambda t:None,resolve_crop=resolve)
    assert reconsider(p)[0]['new_model_calls']==0
    assert target['value']=='GOOD'
