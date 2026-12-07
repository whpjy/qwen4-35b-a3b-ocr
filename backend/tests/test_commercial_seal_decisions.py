"""Commercial seal confirmations must use visual seal evidence, never body fields."""
import json
import pytest
from test_integrated import case, Backend, first_round
from harness_ocr.ocr_tools import OCRTools, read_json
from harness_ocr.documents.bridge import assemble
from harness_ocr.documents.commercial_insurance import CommercialAnswer, SealReading
from harness_ocr.documents.schemas import ModelField
from harness_ocr.results import load_committed_result


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail('Seal linkage tests must not call external services')
    monkeypatch.setattr('requests.Session.request', blocked)


def reading(eid='visual', present=True, text='合成保险分公司保险专用章', page=1, mode='image', fields=None):
    answer=CommercialAnswer(detected_document_type='commercial_insurance',page_role='policy',
        fields=fields or [],seal=SealReading(present=present,text=text))
    return {'evidence_id':eid,'asset_id':f'page{page:03d}','input_mode':mode,'model':'qwen',
            'reading':answer.model_dump(mode='json')}


def decision(value, ids=None):
    return {'status':'accepted','value':value,'evidence_ids':['visual'] if ids is None else ids,
            'reason':'根据指定原图的独立印章读取确认'}


def run(root, entries, decisions):
    return assemble(read_json(root/'case.json'),read_json(root/'state.json')['assets'],entries,decisions)


def slots(result):
    return {f.key:f for f in result.standard_fields}


@pytest.mark.parametrize('key,value',[('has_insurer_seal',True),('insurer_seal_text','合成保险分公司保险专用章')])
def test_independent_visual_seal_can_be_confirmed(tmp_path,key,value):
    root=case(tmp_path,'commercial_insurance')
    result=run(root,[reading()],{key:decision(value)})
    field=slots(result)[key]
    assert field.value==value and field.processing_status=='resolved'
    evidence={e.evidence_id:e for e in result.evidence}
    assert field.evidence_refs
    assert all(evidence[r.evidence_id].source_run_id=='visual' for r in field.evidence_refs)
    assert all(evidence[r.evidence_id].evidence_type=='image_review' for r in field.evidence_refs)


def test_both_seal_fields_validate_and_commit_through_tools(tmp_path):
    def visual(asset):
        return CommercialAnswer(detected_document_type='commercial_insurance',page_role='policy',
            seal=SealReading(present=True,text='合成保险分公司保险专用章'))
    tools=OCRTools(case(tmp_path,'commercial_insurance'),Backend('commercial_insurance',visual))
    ids=first_round(tools)
    decisions={'has_insurer_seal':decision(True,[ids[-1]]),
               'insurer_seal_text':decision('合成保险分公司保险专用章',[ids[-1]])}
    tools.call('validate_document',evidence_ids=ids,decisions=decisions)
    tools.call('submit_document',evidence_ids=ids,decisions=decisions)
    data=load_committed_result(tools.run_dir)['business_result']
    actual={f['key']:f for f in data['standard_fields']}
    assert actual['has_insurer_seal']['value'] is True
    assert actual['insurer_seal_text']['value']=='合成保险分公司保险专用章'
    assert data['seal_information']['observations']


def test_visible_seal_with_unreadable_text_can_confirm_presence_only(tmp_path):
    root=case(tmp_path,'commercial_insurance')
    result=run(root,[reading(text='')],{'has_insurer_seal':decision(True)})
    assert slots(result)['has_insurer_seal'].value is True
    assert slots(result)['has_insurer_seal'].evidence_refs
    assert slots(result)['insurer_seal_text'].value_status=='unreadable'
    with pytest.raises(ValueError,match='seal'):
        run(root,[reading(text='')],{'insurer_seal_text':decision('臆造的保险公司名称')})


@pytest.mark.parametrize('key,value',[('has_insurer_seal',False),('insurer_seal_text','')])
def test_full_page_negative_visual_reading_can_confirm_absence(tmp_path,key,value):
    root=case(tmp_path,'commercial_insurance')
    result=run(root,[reading(present=False,text='')],{key:decision(value)})
    assert slots(result)['has_insurer_seal'].value is False
    assert slots(result)['insurer_seal_text'].value_status=='not_present'
    assert slots(result)['has_insurer_seal'].evidence_refs


@pytest.mark.parametrize('ids',[[],['unknown'],['body'],['visual','unknown']])
def test_seal_confirmation_requires_the_cited_visual_seal_reading(tmp_path,ids):
    root=case(tmp_path,'commercial_insurance')
    body=reading(eid='body',present=None,text='')
    with pytest.raises(ValueError,match='seal'):
        run(root,[reading(),body],{'has_insurer_seal':decision(True,ids)})


def test_ocr_text_and_body_fields_cannot_substitute_for_visual_seal(tmp_path):
    root=case(tmp_path,'commercial_insurance')
    body=[ModelField(key='has_insurer_seal',label_original='是否存在保险公司印章',value_original='true'),
          ModelField(key='insurer_seal_text',label_original='保险公司印章文字',value_original='合成保险分公司保险专用章')]
    for entry in [reading(mode='ocr'),reading(present=None,text='',fields=body)]:
        with pytest.raises(ValueError,match='seal'):
            run(root,[entry],{'has_insurer_seal':decision(True)})


def test_conflicting_presence_cannot_be_confirmed_or_erase_observations(tmp_path):
    root=case(tmp_path,'commercial_insurance')
    entries=[reading(),reading(eid='negative',present=False,text='')]
    result=run(root,entries,{})
    assert slots(result)['has_insurer_seal'].value_status=='conflict'
    assert len(result.seal_information['observations'])==2
    with pytest.raises(ValueError,match='seal'):
        run(root,entries,{'has_insurer_seal':decision(True)})


def test_partial_page_absence_cannot_be_confirmed(tmp_path):
    root=case(tmp_path,'commercial_insurance',files=2)
    with pytest.raises(ValueError,match='seal'):
        run(root,[reading(present=False,text='')],{'has_insurer_seal':decision(False)})


def test_fabricated_or_rewritten_seal_text_cannot_be_confirmed(tmp_path):
    root=case(tmp_path,'commercial_insurance')
    with pytest.raises(ValueError,match='seal'):
        run(root,[reading()],{'insurer_seal_text':decision('合成保险总公司保险专用章')})


def test_presence_requires_boolean_value(tmp_path):
    root=case(tmp_path,'commercial_insurance')
    with pytest.raises(ValueError,match='seal'):
        run(root,[reading()],{'has_insurer_seal':decision('true')})


def test_missing_decision_reason_is_rejected(tmp_path):
    root=case(tmp_path,'commercial_insurance');d=decision(True);d.pop('reason')
    with pytest.raises(ValueError,match='seal'):
        run(root,[reading()],{'has_insurer_seal':d})


def test_other_field_confirmation_still_uses_normal_field_evidence(tmp_path):
    root=case(tmp_path,'commercial_insurance')
    with pytest.raises(ValueError,match='Accepted decision lacks supported reading'):
        run(root,[reading()],{'insured_name':decision('臆造的被保险人')})
