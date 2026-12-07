"""Compact model output must retain the native business/evidence contract."""
import json
import pytest

from harness_ocr.compact_reading import expand, prompt, input_blocks
from harness_ocr.documents.bridge import protocol
from harness_ocr.documents.schemas import Evidence
from test_integrated import KINDS, read, case, Backend, first_round
from harness_ocr.ocr_tools import OCRTools, ModelBackend, read_json
from harness_ocr.model_client import OpenAICompatibleClient
from harness_ocr.results import committed_result_or_none


def block(text='😀名称：合成企业'):
    return Evidence(evidence_id='b1',evidence_type='ocr_block',page_number=1,text=text,
        source_model='pp_ocr',source_run_id='e0001',reading_order=0,region_id='page001',asset_id='assets/page001.png',bbox=[0.,0.,100.,20.])


def test_exact_unicode_reference_expansion_and_minimal_input():
    b=block()
    expanded=expand({'fields':[{'key':'company_name','label_original':'名称','value_original':'合成企业',
        'evidence_refs':[{'b':'b1','r':'label','t':'名称'},{'b':'b1','r':'value','t':'合成企业'}]}]},[b],1)
    field=expanded['fields'][0]
    assert field['page_number']==1
    assert field['evidence_refs'][0]['text_span']=={'start':1,'end':3}
    assert field['evidence_refs'][1]['text_span']=={'start':4,'end':8}
    assert set(input_blocks([b])[0])=={'id','text','bbox'}


@pytest.mark.parametrize('text,quote',[('名称名称','名称'),('名称','不存在')])
def test_ambiguous_or_missing_quotes_cannot_acquire_valid_offsets(text,quote):
    result=expand({'evidence_refs':[{'b':'b1','r':'value','t':quote}]},[block(text)],1)
    assert result['evidence_refs'][0]['text_span']['start']>len(text)


def test_missing_label_is_recovered_only_by_unique_nonoverlapping_original_quote():
    data={'key':'company_name','label_original':'名称','value_original':'合成企业',
          'source_blocks':['b1']}
    result=expand(data,[block()],1)
    assert [r['role'] for r in result['evidence_refs']]==['label','value']
    result=expand(data,[block('名称 名称：合成企业')],1)
    assert result['evidence_refs'][0]['text_span']['start']>len(block('名称 名称：合成企业').text)


def test_compact_and_native_evidence_produce_identical_final_business_json(tmp_path):
    from harness_ocr.documents.bridge import assemble
    root=case(tmp_path);case_data=read_json(root/'case.json');state=read_json(root/'state.json')
    compact={'detected_document_type':'business_license','fields':[{'key':'company_name',
        'label_original':'名称','value_original':'合成企业',
        'source_blocks':['b1']} ]}
    native={'detected_document_type':'business_license','fields':[{'key':'company_name',
        'label_original':'名称','value_original':'合成企业','page_number':1,
        'evidence_refs':[{'evidence_id':'b1','role':r,'text_span':{'start':a,'end':b},'text_exact':q}
                         for r,a,b,q in [('label',1,3,'名称'),('value',4,8,'合成企业')]]}]}
    def result(data):
        return assemble(case_data,state['assets'],[{'evidence_id':'e0001','asset_id':'page001',
            'input_mode':'ocr','model':'pp_ocr','reading':protocol('business_license').model_validate(data).model_dump(mode='json'),
            'blocks':[block().model_dump(mode='json')]}]).model_dump(mode='json')
    assert result(expand(compact,[block()],1))==result(native)
    result=expand({'label_original':'名称','evidence_refs':[{'b':'b1','r':'value','t':'名称'}]},[block()],1)
    assert [r['role'] for r in result['evidence_refs']]==['value']


def test_source_blocks_multiline_values_keep_order_and_do_not_guess():
    blocks=[block('经营范围'),block('第一行'),block('第二行')]
    blocks=[b.model_copy(update={'evidence_id':f'b{i}'}) for i,b in enumerate(blocks)]
    data={'key':'business_scope','label_original':'经营范围','value_original':'第一行\n第二行','source_blocks':['b0','b1','b2']}
    result=expand(data,blocks,1)
    assert [r['text_exact'] for r in result['evidence_refs']]==['经营范围','第一行','第二行']
    result=expand({**data,'source_blocks':['b0','b2','b1']},blocks,1)
    assert result['evidence_refs'][-1]['text_span']['start']>len(blocks[0].text)


def test_duplicate_values_in_distinct_cited_blocks_are_unresolved():
    blocks=[block('名称 甲'),block('名称 甲').model_copy(update={'evidence_id':'b2'})]
    result=expand({'key':'company_name','label_original':'名称','value_original':'甲','source_blocks':['b1','b2']},blocks,1)
    assert all(r['text_span']['start']>len(blocks[0].text) for r in result['evidence_refs'])


def test_aggregate_layout_can_be_restored_but_never_changed_or_incomplete_content():
    blocks=[block('险种甲').model_copy(update={'evidence_id':'a'}),block('100.00').model_copy(update={'evidence_id':'b'})]
    refs=[{'b':'a','r':'value','t':'险种甲'},{'b':'b','r':'value','t':'100.00'}]
    assert expand({'raw_text':'险种甲 100.00','evidence_refs':refs},blocks,1)['raw_text']=='险种甲\n100.00'
    assert expand({'raw_text':'险种甲 1000.00','evidence_refs':refs},blocks,1)['raw_text']=='险种甲 1000.00'
    assert expand({'text':'险种甲 100.00 额外条款','evidence_refs':refs},blocks,1)['text']=='险种甲 100.00 额外条款'
    wrapped=[block('附加医疗').model_copy(update={'evidence_id':'a'}),block('保险').model_copy(update={'evidence_id':'b'})]
    result=expand({'name':'附加医疗保险','raw_text':'附加医疗保险',
        'evidence_refs':[{'b':'a','r':'value','t':'附加医疗'},{'b':'b','r':'value','t':'保险'}]},wrapped,1)
    assert result['name']=='附加医疗\n保险'
    assert result['name'] in result['raw_text']


@pytest.mark.parametrize('kind',KINDS)
def test_native_protocol_and_formal_commit_still_work(kind,tmp_path):
    data=read(kind).model_dump(mode='json')
    assert protocol(kind).model_validate(expand(data,[],1),strict=True).model_dump(mode='json')==data
    tools=OCRTools(case(tmp_path,kind),Backend(kind))
    ids=first_round(tools);tools.call('submit_document',evidence_ids=ids)
    assert committed_result_or_none(tools.run_dir) is not None
    instructions=prompt(kind,list(tools.fields))
    assert 'text_exact' not in instructions
    assert '"text_span"' not in instructions
    assert '逐字' in instructions


def test_new_wire_format_traverses_actual_model_backend_and_business_checks(tmp_path,monkeypatch):
    root=case(tmp_path)
    backend=ModelBackend(read_json(root/'case.json')['settings'])
    tools=OCRTools(root,backend)
    backend.context_asset=tools.state['assets']['page001']
    backend.document='business_license';backend.context_blocks=[block()]
    def complete(client,payload):
        supplied=json.loads(payload['messages'][1]['content'])
        assert 'ocr_text' not in supplied
        assert supplied['blocks'][0]['id']=='b1'
        assert 'source_run_id' not in payload['messages'][1]['content']
        return json.dumps({'detected_document_type':'business_license','fields':[{'key':'company_name','label_original':'名称','value_original':'合成企业',
            'source_blocks':['b1']}]},ensure_ascii=False)
    monkeypatch.setattr(OpenAICompatibleClient,'_complete_payload',complete)
    result=backend.extract(block().text,tools.fields)
    assert result['reading']['fields'][0]['evidence_refs'][0]['evidence_id']=='b1'
    assert result['reading']['fields'][0]['value_original']=='合成企业'


def test_visual_mode_does_not_reuse_previous_ocr_blocks(tmp_path,monkeypatch):
    root=case(tmp_path);backend=ModelBackend(read_json(root/'case.json')['settings'])
    backend.document='business_license';backend.context_asset=read_json(root/'state.json')['assets']['page001']
    backend.reading_blocks=[block()]
    monkeypatch.setattr(OpenAICompatibleClient,'_complete_payload',lambda *a:json.dumps(read('business_license').model_dump(mode='json')))
    backend.recognize('qwen',tmp_path/'p0.png',[])
    assert backend.reading_blocks==[]
