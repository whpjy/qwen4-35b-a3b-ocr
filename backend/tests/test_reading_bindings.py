"""Structural repairs require literal labels/spans and never add model votes."""
import copy
import pytest
from harness_ocr.documents.field_schemas import FieldDefinition, load_schema
from harness_ocr.reading_bindings import repair_reading
from harness_ocr.verification_core import source_candidates, support


def test_unknown_printed_label_cannot_borrow_a_known_key_or_erase_valid_duplicate():
    definitions=[FieldDefinition(key='arbitrary', label='用途', ordinal=1)]
    reading={'fields':[{'key':'arbitrary','label_original':'用途','value_original':'运输'},
                       {'key':'arbitrary','label_original':'付款方式','value_original':'现金'}], 'extra_fields':[]}
    repairs=repair_reading(reading,definitions)
    assert reading['fields']==[{'key':'arbitrary','label_original':'用途','value_original':'运输'}]
    assert reading['extra_fields']==[{'key':'付款方式','label_original':'付款方式','value_original':'现金'}]
    assert repairs[0]['kind']=='unbound_printed_label'
    assert repair_reading(reading,definitions)==[]


def definition():
    return FieldDefinition(key='lower_bound',label='范围下限',ordinal=1,value_slices=[{
        'labels':['有效范围'],'pattern':r'从(?P<lower>\d+)至(?P<upper>\d+)止','group':'lower'}])


def test_declarative_composite_slicing_is_not_specific_to_dates_or_insurance():
    d=definition();reading={'fields':[], 'extra_fields':[
        {'key':'有效范围','label_original':'有效范围','value_original':'从120至890止'}]}
    repairs=repair_reading(reading,[d])
    assert reading['fields'][0]['value_original']=='120'
    assert reading['extra_fields'][0]['value_original']=='从120至890止'
    assert repairs[0]['span']==[1,4]
    assert repair_reading(reading,[d])==[]  # Complete source is already retained.


def target(d):
    return {'key':d.key,'label':d.label,'aliases':d.aliases,'value_slices':[s.model_dump() for s in d.value_slices]}


def test_sources_supply_only_their_own_endpoint_and_precise_character_offsets():
    d=definition();t=target(d);s={'text':'有效范围：从120至890止','asset_id':'page001'}
    proof=support(s,t,'120')
    assert proof
    assert ''.join(f['text'][f['start']:f['end']] for f in proof['fragments'] if f['role']=='value')=='120'
    assert support(s,t,'890') is None
    assert support(s,t,'从120至890止') is None
    assert [p['value'] for p in source_candidates(s,t)]==['120']
    assert not source_candidates({'text':'有效范围：从120至止'},t)


@pytest.mark.parametrize('raw',[
    '自 2026年6月24日14:18时起至2027年6月24日 24:00时止',
    '自2026-05-25 00:00起至2027-05-24 24:00止'])
def test_insurance_period_retains_actual_label_and_explicit_endpoints(raw):
    definitions=load_schema('commercial_insurance').fields
    reading={'fields':[{'key':'insurance_start_time','label_original':'保险期间','value_original':raw}], 'extra_fields':[]}
    repair_reading(reading,definitions)
    assert [f['key'] for f in reading['fields']]==['insurance_start_time','insurance_end_time']
    for f in reading['fields']:
        assert f['label_original']=='保险期间'
        assert f['value_original'] in raw
        d=next(d for d in definitions if d.key==f['key'])
        proof=support({'text':'保险期间：'+raw},target(d),f['value_original'])
        assert proof


def test_ambiguous_slice_rules_and_existing_ocr_references_do_not_gain_false_provenance():
    d=definition()
    other=d.value_slices[0].model_copy(update={'group':'upper'})
    ambiguous=d.model_copy(update={'value_slices':[*d.value_slices,other]})
    assert not source_candidates({'text':'有效范围：从120至890止'},target(ambiguous))
    reading={'fields':[{'key':'lower_bound','label_original':'有效范围','value_original':'从120至890止',
                         'evidence_refs':[{'evidence_id':'saved_original'}]}], 'extra_fields':[]}
    original=copy.deepcopy(reading)
    repair_reading(reading,[d])
    assert not reading['fields']
    assert reading['extra_fields'][0]['evidence_refs']==original['fields'][0]['evidence_refs']


def test_composite_can_touch_label_but_a_prose_mention_cannot():
    t=target(definition())
    assert support({'text':'有效范围从120至890止'},t,'120')
    assert not support({'text':'请将有效范围从120至890止'},t,'120')
    t['field_labels']=['有效范围从']
    assert support({'text':'有效范围从120至890止'},t,'120')


def test_unique_literal_heading_is_retained_and_bound_without_inventing_text():
    d=FieldDefinition(key='heading',label='材料标题',ordinal=1,extraction_mode='text_fragment',text_anchors=['证明文件'])
    reading={'fields':[],'extra_fields':[{'key':'证明文件（电子版）','label_original':'证明文件（电子版）','value_original':'证明文件（电子版）'}]}
    repair_reading(reading,[d])
    from harness_ocr.documents.labels import schema_compatible
    assert reading['fields'][0]['value_original']=='证明文件（电子版）'
    assert schema_compatible(reading['fields'][0]['label_original'],d)


def test_datetime_colons_do_not_turn_a_value_line_into_an_unknown_key():
    d=next(d for d in load_schema('commercial_insurance').fields if d.key=='insurance_start_time')
    raw='自2026年6月22日00:00时起至2027年6月21日24:00时止'
    assert support({'text':'保险期间\n'+raw},target(d),'2026年6月22日00:00时')


def test_complete_qwen_composite_and_one_independent_crop_can_agree_on_child(tmp_path):
    from PIL import Image
    from harness_ocr.preparation import prepare
    from harness_ocr.three_model_verification import ThreeModelVerification
    image=tmp_path/'source.png';Image.new('RGB',(100,100),'white').save(image)
    root=prepare([image],'commercial_insurance',output_root=tmp_path/'runs',reasoning='off')
    p=ThreeModelVerification(root)
    raw='自2026年6月22日00:00时起至2027年6月21日24:00时止'
    p.make_targets({'asset_id':'page001','reading':{'fields':[
        {'key':'insurance_start_time','label_original':'保险期间','value_original':raw}], 'extra_fields':[]}})
    t=next(t for t in p.targets if t['key']=='insurance_start_time')
    crop=p.tools._asset('page001')
    sources={'qwen':{'fields':{t['id']:{'value':raw}}},
             'hunyuan_ocr':{'text':'保险期间 '+raw,'model':'hunyuan_ocr','evidence_id':'saved', 'asset_id':'page001'}}
    p.resolve_crop(t,crop,sources,early=True)
    assert t['status']=='verified'
    assert t['value']=='2026年6月22日00:00时'
    assert set(t['stage3']['ranking'][0]['models'])=={'qwen','hunyuan_ocr'}
    assert t['stage3']['qwen_composite_source']['value']==raw
