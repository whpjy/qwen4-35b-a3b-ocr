"""Boundary, layout and literal provenance checks, independent of field keys."""
import copy
import pytest
from harness_ocr.verification_evidence import contains, supported, extracted_proof, discover


def target(label='产品规格', **kwargs):
    return {'label': label, 'key': 'arbitrary_new_field', **kwargs}


def token(text, box, **kwargs):
    return {'text': text, 'bbox': box, 'score': .97, **kwargs}


@pytest.mark.parametrize('separator', ['\n', '\r\n', '\t', ' '])
def test_original_separator_is_not_an_identifier_suffix(separator):
    assert contains('AB12S34'+separator+'NEXT标签', 'AB12S34')
    assert not contains('AB12S34NEXT', 'AB12S34')
    assert not contains('0AB12S34', 'AB12S34')


@pytest.mark.parametrize('wrong', ['AB12534', 'AB12S3', 'B12S34', 'AB12S340'])
def test_similar_glyphs_and_substrings_are_not_corrected_by_normalization(wrong):
    assert not contains('AB12S34', wrong)


def test_newline_is_not_an_internal_join_without_layout():
    assert not contains('AB12\nS34', 'AB12S34')
    assert supported('产品规格\nAB12\nS34', target(), 'AB12S34') is None
    assert supported('产品规格\n\nAB12S34', target(), 'AB12S34') is None


def test_plain_text_fields_are_bounded_by_known_and_unknown_labels():
    t=target(field_labels=['产品规格', '存放位置'])
    assert supported('产品规格：AB12S34\nNEXT标签', t, 'AB12S34')
    for source in ['产品规格：AB12S34 存放位置：XY99',
                   '产品规格：AB12S34 未知字段：XY99',
                   '产品规格\n未知字段：XY99']:
        assert supported(source, t, 'XY99') is None
    assert supported('产品规格：非营业用途', t, '营业用途') is None


def test_unicode_offsets_reference_literal_source_text():
    source='产品规格：ＡＢ１２Ｓ３４'
    proof=supported(source, target(), 'AB12S34')
    ref=proof['fragments'][-1]
    assert ref['text'][ref['start']:ref['end']]=='ＡＢ１２Ｓ３４'
    assert proof['value_fragments']==['ＡＢ１２Ｓ３４']


def test_html_wraps_only_within_one_cell_and_respects_column_spans():
    source='<table><tr><td colspan="2">产品规格</td><td>青山AB12<br>多用途设备</td><td>未知项目</td><td>Z999</td></tr></table>'
    proof=supported(source, target(), '青山AB12多用途设备')
    assert proof and proof['quote_kind']=='html_cell'
    assert proof['fragments'][-1]['text']=='青山AB12\n多用途设备'
    assert proof['fragments'][-1]['column']==2
    assert supported(source,target(),'Z999') is None


@pytest.mark.parametrize('source', [
    '<table><tr><td>产品规格</td><td>AB12</td><td>S34</td></tr></table>',
    '<table><tr><td>产品规格</td><td></td></tr><tr><td>AB12S34</td></tr></table>',
    '<table><tr><td>产品规格</td></tr></table><table><tr><td>AB12S34</td></tr></table>',
    '<table><tr><td>产品规格<table><tr><td>AB12S34</td></tr></table></td></tr></table>',
])
def test_html_never_borrows_another_cell_row_or_table(source):
    assert supported(source,target(),'AB12S34') is None


def test_rowspan_does_not_turn_a_later_row_into_an_adjacent_value():
    source='<table><tr><td rowspan="2">其他</td><td>产品规格</td><td>AB12S34</td></tr><tr><td>产品规格</td><td>XY99</td></tr></table>'
    assert supported(source,target(),'AB12S34')
    assert supported(source,target(),'XY99')


def wrapped_source():
    # Deliberately interleave OCR reading order; the label is vertically centred
    # beside a three-line value. Values are in a different column from labels.
    return {'asset_id':'cropX','source_page':2,'tokens':[
        token('青山AB12S34',[100,10,260,30]),
        token('产品规格',[10,30,80,50]),
        token('多用途设备',[100,32,230,52]),
        token('乙型',[100,54,140,74]),
        token('证书编号',[10,86,80,106]),
        token('XY999',[100,86,170,106]),
        token('其他列',[340,30,400,50]),
        token('ZZ99',[430,30,500,50]),
    ]}


def test_geometry_reassembles_one_value_column_and_retains_each_original_fragment():
    source=wrapped_source(); before=copy.deepcopy(source)
    proof=supported(source,target(field_labels=['产品规格','证书编号','其他列']), '青山AB12S34多用途设备乙型')
    assert proof and proof['quote_kind']=='geometry'
    assert proof['value_fragments']==['青山AB12S34','多用途设备','乙型']
    assert [r['source_fragment_id'] for r in proof['fragments']]==['token:1','token:0','token:2','token:3']
    assert all(r['page']==2 and r['asset_id']=='cropX' for r in proof['fragments'])
    assert source==before


def test_geometry_never_borrows_next_field_or_distant_unknown_column():
    source=wrapped_source(); t=target(field_labels=['产品规格','证书编号'])
    assert supported(source,t,'ZZ99') is None
    assert supported(source,t,'XY999') is None
    assert supported(source,t,'青山AB12S34多用途设备乙型其他列ZZ99') is None


@pytest.mark.parametrize('override',[{'source_page':3},{'asset_id':'other_crop'}])
def test_geometry_never_joins_pages_or_assets(override):
    source={'asset_id':'p1','source_page':1,'tokens':[
        token('产品规格',[0,0,80,20]), token('AB12S34',[100,0,180,20],**override)]}
    assert supported(source,target(),'AB12S34') is None


def test_duplicate_records_and_missing_label_remain_unverified():
    assert supported('产品规格\nAB12S34\n产品规格\nAB12S34',target(),'AB12S34') is None
    assert supported('其他项目\nAB12S34',target(),'AB12S34') is None


def test_correct_value_does_not_excuse_fabricated_or_borrowed_quote():
    source='产品规格\nAB12S34\n备注：XY99'
    good={'label':'产品规格','value':'AB12S34','quote':'产品规格\nAB12S34'}
    assert extracted_proof(source,target(),good)
    assert extracted_proof(source,target(),{**good,'quote':'产品规格 AB12S34 这是猜测'}) is None
    assert extracted_proof(source,target(),{**good,'quote':'备注：XY99'}) is None
    assert extracted_proof(source,target(),{**good,'label':'备注'}) is None


def test_inline_quote_preserves_literal_punctuation():
    source='产品规格：AB12S34'
    proof=extracted_proof(source,target(),{'label':'产品规格','value':'AB12S34','quote':source})
    assert proof and proof['quote']==source


def test_composite_labels_use_explicit_delimiters_without_field_exceptions():
    t=target('产品编号')
    source='内部编码/产品编号\nAB12S34'
    assert supported(source,t,'AB12S34')
    assert extracted_proof(source,t,{'label':'内部编码/产品编号','value':'AB12S34','quote':source})
    assert supported('内部编码产品编号\nAB12S34',t,'AB12S34') is None


@pytest.mark.parametrize('label,source',[('名称','名称变更：AB12'),('name','namespace: AB12')])
def test_a_label_prefix_does_not_own_a_different_field(label,source):
    assert supported(source,target(label),'AB12') is None


def test_independent_discovery_stops_at_unknown_printed_label():
    source={'tokens':[token('产品规格：',[0,20,80,40]),token('AB12S34',[100,20,180,40]),
                      token('未知参数：',[0,55,80,75]),token('0',[100,55,120,75])]}
    assert [p['value'] for p in discover(source,target())]==['AB12S34']


def test_multiple_pairs_on_one_line_keep_exact_original_offsets():
    source='存放位置：东区 产品编号：AB12S34 使用状态：完好'
    t=target('产品编号',field_labels=['存放位置','产品编号','使用状态'])
    found=discover(source,t)
    assert len(found)==1 and found[0]['value']=='AB12S34'
    refs=found[0]['fragments']
    assert refs[0]['start']==source.index('产品编号')
    assert refs[1]['text'][refs[1]['start']:refs[1]['end']]=='AB12S34'
    assert supported(source,t,'东区') is None


def test_html_context_requires_the_named_row_and_header_column():
    source='<table><tr><th>项目</th><th>保障金额</th><th>费用</th></tr><tr><td>方案甲</td><td>10000</td><td>200</td></tr><tr><td>方案乙</td><td>50000</td><td>300</td></tr></table>'
    t=target('保障金额',context='方案乙')
    proof=supported(source,t,'50000')
    assert proof and proof['context_fragments'][0]['text']=='方案乙'
    assert [p['value'] for p in discover(source,t)]==['50000']
    assert supported(source,t,'10000') is None
    assert supported(source,t,'300') is None
    assert supported(source,target('保障金额',context='不存在的方案'),'50000') is None


def test_plain_text_does_not_guess_a_table_column_from_a_shared_number():
    assert not discover('方案乙 50000 300',target('保障金额',context='方案乙'))


def test_geometry_context_binds_row_and_column_without_borrowing_next_row():
    source={'tokens':[token('项目',[0,0,60,20]),token('保障金额',[100,0,180,20]),token('费用',[230,0,280,20]),
        token('方案甲',[0,40,60,60]),token('10000',[110,40,170,60]),token('200',[235,40,270,60]),
        token('方案乙',[0,80,60,100]),token('50000',[110,80,170,100]),token('300',[235,80,270,100])]}
    assert [p['value'] for p in discover(source,target('保障金额',context='方案乙'))]==['50000']
    assert supported(source,target('保障金额',context='方案乙'),'10000') is None


def test_shared_alias_cannot_turn_a_combined_value_into_a_component():
    t=target('起始时间',aliases=['有效期间'],shared_labels=['有效期间'])
    assert discover('有效期间：2026-01-01至2027-01-01',t)==[]


def test_shared_label_requires_a_nearby_declared_semantic_role():
    t=target('名称',semantic_role='seller',context_labels=['销货单位'],shared_labels=['名称'])
    proof=discover('销货单位\n名称：示例制造公司',t)[0]
    assert proof['role_context_verified'] and proof['semantic_role']=='seller'
    assert proof['context_fragments'][0]['text']=='销货单位'
    assert not discover('购买单位\n名称：示例制造公司',t)


def test_shared_suffix_labels_use_literal_schema_aliases():
    assert discover('甲方/乙方编号：AB123',target('甲方编号'))[0]['value']=='AB123'
    assert not discover('甲方/乙方编号：AB123',target('丙方编号'))


def test_header_units_and_title_qualifiers_are_not_independent_values():
    assert [p['value'] for p in discover('重量（千克）：1475.0',target('重量'))]==['1475.0']
    assert not discover('设备规格（第二版）',target('设备规格'))


def fragment_target(**kwargs):
    return target('文档名称', extraction_mode='text_fragment', text_anchors=['设备检验报告'], **kwargs)


def test_text_fragment_keeps_prefix_and_qualifier_as_one_complete_value():
    value='示例检测公司设备检验报告（副本）';t=fragment_target()
    proof=discover(value,t)[0]
    assert proof['value']==value and supported(value,t,value)
    assert supported(value,t,'设备检验报告') is None
    assert supported(value,t,'（副本）') is None
    assert extracted_proof(value,t,{'label':value,'value':value,'quote':value})
    assert extracted_proof(value,t,{'label':'设备检验报告','value':'（副本）','quote':value}) is None
    for ref in proof['fragments']:
        assert ref['text'][ref['start']:ref['end']]


def test_markdown_heading_markers_are_not_document_characters():
    source='# 示例检测公司设备检验报告（副本）'
    proof=discover(source,fragment_target())[0]
    assert proof['value']=='示例检测公司设备检验报告（副本）'
    ref=next(r for r in proof['fragments'] if r['role']=='value')
    assert ref['start']==2 and ref['text'][ref['start']:ref['end']]==proof['value']


def test_adjacent_geometry_joins_only_the_same_title_line():
    source={'tokens':[token('示例检测公司',[0,10,95,30]),token('设备检验报告',[100,10,295,30]),
                      token('（副本）',[300,10,360,30]),token('其他项目',[600,10,700,30]),
                      token('相邻行',[100,60,200,80])]}
    proof=discover(source,fragment_target(text_extent='line'))[0]
    assert proof['value']=='示例检测公司设备检验报告（副本）'
    assert proof['value_fragments']==['示例检测公司','设备检验报告','（副本）']


@pytest.mark.parametrize('source',[
    '<table><tr><td>设备检验报告</td><td>50000元</td></tr></table>',
    {'tokens':[token('设备检验报告',[10,20,120,40]),token('50000元',[125,20,190,40])]},
])
def test_cell_names_never_become_neighboring_values(source):
    t=fragment_target(text_extent='cell')
    assert discover(source,t)[0]['value']=='设备检验报告'
    assert supported(source,t,'50000元') is None
    assert extracted_proof(source,t,{'label':'设备检验报告','value':'50000元','quote':'设备检验报告\n50000元'}) is None


def test_merged_plain_row_requires_cell_boundaries_for_name_review():
    assert not discover('设备检验报告 50000元 200元',fragment_target(text_extent='cell'))


def test_explicit_name_label_and_fragment_have_one_independent_value_proof():
    source='<table><tr><td>文档名称</td><td>示例设备检验报告（副本）</td></tr></table>'
    assert len(discover(source,fragment_target()))==1
    assert supported(source,fragment_target(),'示例设备检验报告（副本）')


def test_repeated_title_or_paragraph_mention_is_not_unique_title_evidence():
    assert supported('设备检验报告\n设备检验报告',fragment_target(),'设备检验报告') is None
    assert not discover('请参照设备检验报告办理；不得替代原件。',fragment_target())


def test_a_longer_known_label_can_identify_a_different_field():
    t=target('合计',field_labels=['合计','合计（文字）'])
    assert not discover('合计（文字）：壹佰元',t)
    assert supported('合计（文字）：壹佰元',t,'壹佰元') is None
    assert not discover('合计：（文字）壹佰元',t)
    assert discover('合计：（文字）壹佰元',target('合计（文字）'))[0]['value']=='壹佰元'


def test_composite_abbreviation_is_a_label_not_a_fake_value():
    source={'tokens':[token('设备编码/SERIAL',[10,20,140,40]),token('AB12S345',[150,20,250,40])]}
    proof=discover(source,target('设备编码'))[0]
    assert proof['value']=='AB12S345'
    assert proof['label']=='设备编码/SERIAL'
    assert supported(source,target('设备编码'),'AB12S345')
    assert not supported(source,target('设备编码'),'/SERIAL')


@pytest.mark.parametrize('text',['本报告申请人：张甲','其他说明。该材料申请人：张甲'])
def test_explicit_prefixed_field_declaration_preserves_literal_offsets(text):
    proof=discover(text,target('申请人'))[0]
    assert proof['value']=='张甲'
    assert supported(text,target('申请人'),'张甲')
    for ref in proof['fragments']:
        assert ref['text'][ref['start']:ref['end']] in ['申请人','张甲']


@pytest.mark.parametrize('text',['请将本报告申请人：张甲','本报告不得申请人：张甲',
    '如需修改本报告申请人：张甲','此报告非申请人：张甲'])
def test_directive_or_negated_prefix_is_not_a_field_declaration(text):
    assert not discover(text,target('申请人'))
