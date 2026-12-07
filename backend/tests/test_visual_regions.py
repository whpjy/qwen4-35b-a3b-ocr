import json
from types import SimpleNamespace
import numpy as np
from PIL import Image,ImageDraw
import pytest
from harness_ocr.visual_regions import (box_from_1000,color_evidence,confirmed_color,
    maximal_literal_reads,scoped_agreements)
from harness_ocr.preparation import prepare
from harness_ocr.ocr_tools import read_json
from harness_ocr.three_model_verification import ThreeModelVerification


def test_invalid_boxes_and_coordinate_scaling():
    assert box_from_1000([100,200,800,900],200,300)==[20,60,160,270]
    for box in [[0,0,0,1000],[0,0,1001,1000],[True,0,500,500],[0,0,float('nan'),400]]:
        assert box_from_1000(box,200,300) is None


def test_red_logo_is_not_a_red_stamp_and_color_uses_original_pixels(tmp_path):
    p=tmp_path/'image.png';image=Image.new('RGB',(200,200),'white')
    ImageDraw.Draw(image).rectangle([20,20,180,180],outline='red',width=6);image.save(p)
    evidence=color_evidence(p,[0,0,200,200])
    assert evidence['original_color'] and evidence['red_pixels']>20
    assert confirmed_color({'kind':'logo','belongs_to_issuer':True,'color':'red'},evidence) is None
    assert confirmed_color({'kind':'stamp','belongs_to_issuer':False,'color':'red'},evidence) is None
    assert confirmed_color({'kind':'stamp','belongs_to_issuer':True,'color':'red'},evidence) is True


def test_a_black_stamp_does_not_become_absent_or_red(tmp_path):
    p=tmp_path/'image.png';image=Image.new('RGB',(200,200),'white')
    ImageDraw.Draw(image).ellipse([20,20,180,180],outline='black',width=6);image.save(p)
    evidence=color_evidence(p,[0,0,200,200])
    assert confirmed_color({'kind':'stamp','belongs_to_issuer':True,'color':'other'},evidence) is False
    assert confirmed_color({'kind':'stamp','belongs_to_issuer':True,'color':'red'},evidence) is None


def test_read_consolidation_preserves_conflicting_entities_and_serial_numbers():
    raw=[{'text':'示例公司','issuer':'示例公司','asset_id':'r1'},
         {'text':'示例公司专用章1234','issuer':'示例公司','serial':'1234','asset_id':'r2'},
         {'text':'示例公司专用章123','issuer':'示例公司','serial':'123','asset_id':'r3'},
         {'text':'另一公司专用章','issuer':'另一公司','asset_id':'r4'}]
    selected=maximal_literal_reads(raw)
    assert [r['text'] for r in selected]==['示例公司专用章1234','示例公司专用章123','另一公司专用章']
    assert len(raw)==4


def test_attachment_full_text_is_kept_separately_without_truncating_policy_text():
    rows=[{'kind':'policy_text','text':'正文'*100},{'kind':'attachment','text':'附件'*100}]
    assert scoped_agreements(rows)=={'text':'正文'*100,'attachment_text':'附件'*100}


@pytest.mark.parametrize('kind,color,present,expected,prior_text,display_text',[
    ('stamp','red',True,'是','示例公司','示例公司专用章'),
    ('stamp','red',True,'是','示例公司省级分公司专用章','示例公司省级分公司专用章'),
    ('logo','red',False,'否','','')])
def test_visual_result_is_committed_with_color_refs_and_literal_text(tmp_path,kind,color,present,expected,prior_text,display_text):
    image=tmp_path/'image.png';pic=Image.new('RGB',(240,240),'white')
    ImageDraw.Draw(pic).rectangle([70,130,210,210],outline='red',width=8);pic.save(image)
    root=prepare([image],'commercial_insurance',output_root=tmp_path/'runs',reasoning='off')
    class Backend:
        def __init__(self,*args):pass
        def recognize(self,*args):return {'text':''}
        def _client(self,model):
            return SimpleNamespace(build_general_vision_payload=lambda *a,**k:{},_complete_payload=lambda p:json.dumps({
                'kind':kind,'belongs_to_issuer':kind=='stamp','color':color,'text':'示例公司专用章' if kind=='stamp' else '示例Logo',
                'issuer':'示例公司','purpose':'专用章','serial':''}))
        def _audit(self,*args):pass
    class Pipeline(ThreeModelVerification):
        def independent_read(self,*args):return {'reading':{'detected_document_type':'commercial_insurance',
            'page_role':'policy','fields':[],'seal':{'present':present,'text':prior_text}},
            'visual_regions':[{'bbox':[250,500,950,950],'kind':'stamp'}]}
        def extract(self,*args,**kwargs):return {'fields':{}}
    p=Pipeline(root,backend_factory=Backend)
    assert p.run()==0,p.metrics
    payload=read_json(root/'business_result.json');field=next(x for x in payload['extra_fields'] if x.get('key')=='has_red_insurer_seal')
    assert field['value_original']==expected
    registry={x['evidence_id']:x for x in payload['evidence']}
    for ref in field['evidence_refs']:
        span=ref['text_span'];assert ref['text_exact']==registry[ref['evidence_id']]['text'][span['start']:span['end']]
    if kind=='stamp':
        assert payload['seal_information']['text']==display_text
        assert payload['seal_information']['observations'][0]['text']==prior_text
        if display_text==prior_text:assert payload['seal_information']['focused_text_conflict']
        from harness_ocr.visual_review import restore_saved_color_evidence
        from copy import deepcopy
        replay=deepcopy(payload)
        replay['extra_fields']=[f for f in replay['extra_fields'] if f.get('key')!='has_red_insurer_seal']
        replay['assessments']['policy_identity_status']='mismatch'
        assert not restore_saved_color_evidence(p,replay,p.metrics)
        replay['assessments']['policy_identity_status']='single_number_observed'
        invalid=deepcopy(p.metrics)
        invalid['visual_review']['color_observations'][0]['evidence_refs'][0]['text_exact']='fabricated'
        assert not restore_saved_color_evidence(p,replay,invalid)
        assert restore_saved_color_evidence(p,replay,p.metrics)
        assert next(f for f in replay['extra_fields'] if f.get('key')=='has_red_insurer_seal')['value_original']=='是'


def test_region_without_page_context_cannot_promote_attachment_to_policy_body(tmp_path):
    image=tmp_path/'image.png';Image.new('RGB',(240,240),'white').save(image)
    root=prepare([image],'commercial_insurance',output_root=tmp_path/'runs',reasoning='off')
    class Backend:
        def __init__(self,*args):pass
        def recognize(self,*args):return {'text':''}
        def _client(self,model):
            return SimpleNamespace(build_general_vision_payload=lambda *a,**k:{},_complete_payload=lambda p:json.dumps({
                'kind':'policy_text','text':'附件完整原文','title':'附件标题'}))
        def _audit(self,*args):pass
    class Pipeline(ThreeModelVerification):
        def independent_read(self,*args):return {'reading':{'detected_document_type':'commercial_insurance',
            'page_role':'special_agreement_attachment','fields':[],'seal':{'present':False,'text':''}},
            'agreement_regions':[{'bbox':[100,100,900,900],'kind':'attachment'}]}
        def extract(self,*args,**kwargs):return {'fields':{}}
    p=Pipeline(root,backend_factory=Backend)
    assert p.run()==0,p.metrics
    section=read_json(root/'business_result.json')['special_agreements']
    assert section['text']==''
    assert section['attachment_text']=='附件完整原文'
