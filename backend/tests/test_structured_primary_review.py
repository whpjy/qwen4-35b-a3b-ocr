"""Long compound readings cannot hide an explicitly short, literal main value."""
from PIL import Image
from harness_ocr.preparation import prepare
from harness_ocr.documents.bridge import assemble
from harness_ocr.results import validate_business
from harness_ocr.structured_primary_review import review
from test_verification_orchestration import Pipeline,SourceBackend


RAW='TYPE42（尺寸:'+('1234567890'*6)+'）（版本）B3'


def setup(tmp_path,raw=RAW,ocr=None):
    class Backend(SourceBackend):
        def recognize(self,model,path,fields):
            if model=='qwen':return {'reading':{'detected_document_type':'commercial_insurance','page_role':'policy',
                'fields':[{'key':'brand_model','label_original':'厂牌型号','value_original':raw}]}}
            return {'text':'厂牌型号：'+(ocr.get(model,raw) if ocr else raw)}
    image=tmp_path/'image.png';Image.new('RGB',(160,120),'white').save(image)
    root=prepare([image],'commercial_insurance',output_root=tmp_path/'runs',reasoning='off')
    p=Pipeline(root,backend_factory=Backend);p.quick=True;p.originals=[p.tools._asset('page001')]
    p.first()
    payload=assemble(p.case,p.tools.state['assets'],p.readings).model_dump(mode='json')
    return p,payload


def test_any_short_primary_with_explicit_named_suffixes_is_reviewed_without_model_calls(tmp_path):
    p,b=setup(tmp_path);t=next(t for t in p.targets if t['key']=='brand_model')
    assert t['status']=='not_checked'
    before=p.tools.shared_budget.snapshot()['model_calls']
    changes=review(p,b)
    result=p.project(b)
    assert len(changes)==1 and changes[0]['primary']=='TYPE42'
    assert t['status']=='verified' and t['review_chars']==6
    assert p.tools.shared_budget.snapshot()['model_calls']==before
    slot=next(f for f in result['standard_fields'] if f['key']=='brand_model')
    assert slot['value_original']=='TYPE42'
    assert any(o['value_original']==RAW for o in result['observations'])
    assert t['literal_primary_projection']['attributes'][0]['value']=='1234567890'*6
    validate_business(result,'commercial_insurance')


def test_a_structural_view_does_not_claim_independent_agreement_when_sources_disagree(tmp_path):
    p,b=setup(tmp_path,ocr={'pp_ocr':'OTHER43','hunyuan_ocr':'OTHER44'})
    changes=review(p,b);result=p.project(b)
    t=next(t for t in p.targets if t['key']=='brand_model')
    assert changes[0]['verification_status']=='needs_review'
    assert t['status']=='needs_review' and not t.get('passed_stage')
    slot=next(f for f in result['standard_fields'] if f['key']=='brand_model')
    assert slot['value_original']=='TYPE42' and slot['processing_status']=='needs_review'
    registry={e['evidence_id']:e for e in result['evidence']}
    refs=[r for r in slot['evidence_refs'] if r['role']=='value']
    assert len(refs)==1
    r=refs[0];assert registry[r['evidence_id']]['text'][r['text_span']['start']:r['text_span']['end']]=='TYPE42'


def test_long_text_and_ordinary_annotations_are_not_truncated(tmp_path):
    p,b=setup(tmp_path);p.definitions['brand_model']=p.definitions['brand_model'].model_copy(update={'long_text':True})
    assert review(p,b)==[]
    assert next(f for f in b['standard_fields'] if f['key']=='brand_model')['value_original']==RAW
    other=tmp_path/'other';other.mkdir()
    p,b=setup(other,raw='TYPE42（普通注释）'+('完整原文'*20))
    assert review(p,b)==[]


def test_repeated_or_ambiguous_source_spans_are_left_for_review(tmp_path):
    p,b=setup(tmp_path)
    slot=next(f for f in b['standard_fields'] if f['key']=='brand_model')
    ref=next(r for r in slot['evidence_refs'] if r['role']=='value')
    slot['evidence_refs'].append(ref.copy())
    assert review(p,b)==[]
