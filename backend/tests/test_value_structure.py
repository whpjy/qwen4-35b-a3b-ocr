import pytest
from harness_ocr.value_structure import analyze,primary
from harness_ocr.verification_core import eligible
from harness_ocr.verification_evidence import discover,extracted_proof,supported


@pytest.mark.parametrize('raw,expected',[
    ('RMB4456.00元（组成甲:4203.77元，组成乙:252.23元）','RMB4456.00元'),
    ('AB12S34（修订号：B2）','AB12S34'),
    ('示例制造公司（登记状态：有效；类型：企业）','示例制造公司'),
    ('甲型设备(部件数量:2)(包装:纸箱)','甲型设备'),
    ('主值（属性：甲）（版本）B2','主值'),
])
def test_primary_and_named_attributes_have_exact_original_spans(raw,expected):
    result=analyze(raw)
    assert result['primary']==expected and result['kind']=='primary_with_named_attributes'
    span=result['primary_span'];assert raw[span['start']:span['end']]==expected
    for attr in result['attributes']:
        for key in ['label','value']:
            span=attr[key+'_span'];assert raw[span['start']:span['end']]==attr[key]
    assert result['raw']==raw


@pytest.mark.parametrize('raw',[
    '示例制造公司（北京分公司）','产品AB123（第二版）','1.5（kg）','机动车商业保险单（电子保单）',
    '甲乙（100，200）','A（说明：缺失','A(说明:无效）','A（费用：1,234.56元）',
    'A（时间：12:30）','A（属性：甲）附加正文','（说明：内容）正文','A（未标注）(属性:甲)',
    '123与456','A（12:30）',
])
def test_no_guessing_for_ordinary_qualifiers_multiple_numbers_or_ambiguous_syntax(raw):
    assert primary(raw)==raw
    assert analyze(raw)['attributes']==[]


def test_limit_counts_complete_value_even_when_primary_is_short():
    raw='AB123（附注：'+('说明'*50)+'）'
    assert not eligible('arbitrary_field',raw,max_chars=50)
    assert not eligible('arbitrary_field',raw,long_text=True)
    assert eligible('arbitrary_field','字'*50)
    assert not eligible('arbitrary_field','字'*51)
    assert eligible('arbitrary_field','短条款',long_text=True)


def test_bounded_discovery_keeps_source_text_and_attribute_provenance():
    source='产品编号：AB12S34（修订号：B2，等级：甲）'
    target={'key':'new_key','label':'产品编号'}
    proof=discover(source,target)[0]
    assert proof['value']=='AB12S34'
    assert len(proof['value_structure']['attributes'])==2
    value=proof['fragments'][-1]
    assert value['text']==source
    assert value['text'][value['start']:value['end']]=='AB12S34'
    assert supported(source,target,'B2') is None
    assert not discover('其他字段：AB12S34（修订号：B2）',target)


def test_extracted_compound_value_requires_full_real_quote_before_splitting():
    source='产品编号：AB123（修订号：B2）';target={'key':'new_key','label':'产品编号'}
    candidate={'label':'产品编号','value':'AB123（修订号：B2）','quote':source}
    proof=extracted_proof(source,target,candidate)
    assert proof['value']=='AB123' and proof['model_value']==candidate['value']
    assert extracted_proof(source,target,{**candidate,'quote':source+'编造'}) is None
    assert extracted_proof(source,target,{**candidate,'value':'AB123（修订号：B3）'}) is None


def test_nested_attribute_names_do_not_truncate_the_parent_field_region():
    source='总值：123（组成甲：100，组成乙：23）（另一种写法）壹佰贰拾叁'
    target={'key':'new_key','label':'总值','field_labels':['总值','组成甲','组成乙']}
    proof=discover(source,target)[0]
    assert proof['value']=='123'
    assert len(proof['value_structure']['attributes'])==3
    assert supported(source,target,'100') is None
    wrapped=source.replace('总值：','总值\n')
    assert supported(wrapped,target,'123')


def test_wide_value_token_and_wrapped_tail_remain_one_bounded_value_column():
    source={'tokens':[
        {'text':'总值','bbox':[10,25,80,45]},
        {'text':'123（组成甲：100，组成乙：23）（另一种写法）壹佰贰','bbox':[120,10,1000,30]},
        {'text':'拾叁','bbox':[120,32,160,52]}]}
    proof=discover(source,{'key':'new_key','label':'总值'})[0]
    assert proof['value']=='123'
    assert proof['value_structure']['attributes'][-1]['value']=='壹佰贰拾叁'


def test_tightly_spaced_label_rows_do_not_join_adjacent_values_at_50_characters():
    source={'tokens':[
        {'text':'上一项目','bbox':[10,0,80,20]}, {'text':'PREVIOUS123','bbox':[110,1,200,19]},
        {'text':'产品规格','bbox':[10,21,80,41]}, {'text':'ABC123设备','bbox':[110,22,800,40]},
        {'text':'下一项目','bbox':[10,42,80,62]}, {'text':'NEXT456','bbox':[110,43,200,61]}]}
    target={'key':'arbitrary','label':'产品规格','field_labels':['上一项目','产品规格','下一项目']}
    assert [p['value'] for p in discover(source,target)]==['ABC123设备']


@pytest.mark.parametrize('source,label,value',[
    ('本证书产品编号为：AB12S34','产品编号','AB12S34'),
    ('该订单的购买单位是：示例公司','购买单位','示例公司'),
    ('此单据收件人为：张甲','收件人','张甲'),
    ('登记名称为：示例公司','登记名称','示例公司'),
])
def test_explicit_declarative_labels_keep_exact_key_and_value_spans(source,label,value):
    target={'key':'unseen_key','label':label}
    proof=discover(source,target)[0]
    assert proof['value']==value
    ref=proof['fragments'][0]
    assert ref['text'][ref['start']:ref['end']]==label
    assert proof['fragments'][-1]['text'][proof['fragments'][-1]['start']:proof['fragments'][-1]['end']]==value


@pytest.mark.parametrize('source',[
    '根据产品编号查询：AB123','本证书产品编号不是：AB123','本证书产品编号不为：AB123',
    '本证书应填写产品编号：AB123','他人的产品编号是：AB123','请将产品编号修改为：AB123',
    '该证书应填写产品编号为：AB123','本表请将产品编号为：AB123',
])
def test_paragraph_mentions_negation_and_instructions_do_not_become_field_labels(source):
    assert discover(source,{'key':'unseen_key','label':'产品编号'})==[]
