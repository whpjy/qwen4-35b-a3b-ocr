from copy import deepcopy
import pytest
from harness_ocr.structured_projection import split_row_attributes


def payload(value='AB12S34（修订号：B2；包装：纸箱）'):
    text='规格 '+value;start=3
    return {'evidence':[{'evidence_id':'e1','text':text}],
        'insurance_items':[{'item_id':'row1','raw_text':text,'attributes':[{
            'observation_id':'a1','label_original':'规格','value_original':value,'issues':[],
            'processing_status':'needs_review','evidence_refs':[
                {'evidence_id':'e1','role':'label','text_span':{'start':0,'end':2}},
                {'evidence_id':'e1','role':'value','text_span':{'start':start,'end':len(text)}}]}]}]}


def test_any_named_component_is_split_with_exact_refs_and_raw_retained():
    p=payload();raw=p['insurance_items'][0]['raw_text'];changes=split_row_attributes(p)
    attrs=p['insurance_items'][0]['attributes']
    assert [(a['label_original'],a['value_original']) for a in attrs]==[('规格','AB12S34'),('修订号','B2'),('包装','纸箱')]
    assert p['insurance_items'][0]['raw_text']==raw and changes[0]['raw_value'] in raw
    assert all(a['processing_status']=='needs_review' for a in attrs)
    for attr in attrs:
        for ref in attr['evidence_refs']:
            span=ref['text_span']
            exact=p['evidence'][0]['text'][span['start']:span['end']]
            assert exact==(attr['label_original'] if ref['role']=='label' else attr['value_original'])
    before=deepcopy(p);assert not split_row_attributes(p);assert p==before


@pytest.mark.parametrize('value',['产品（第二版）','123（时间：12:30）','ABC（内容：残缺','123（元）'])
def test_qualifiers_or_ambiguous_structure_remain_unchanged(value):
    p=payload(value);old=deepcopy(p)
    assert not split_row_attributes(p) and p==old


def test_missing_quote_or_existing_conflicting_child_prevents_partial_split():
    p=payload();p['evidence'][0]['text']='unrelated';old=deepcopy(p)
    assert not split_row_attributes(p) and p==old
    p=payload();p['insurance_items'][0]['attributes'].append({'label_original':'修订号','value_original':'C3'})
    old=deepcopy(p);assert not split_row_attributes(p);assert p==old
