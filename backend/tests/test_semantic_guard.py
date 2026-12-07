from types import SimpleNamespace
import pytest
from harness_ocr.semantic_guard import organization_shape,decision,guard_target


@pytest.mark.parametrize('text,expected',[
    ('示例科技股份有限公司','organization_entity'),
    ('示例有限公司西部分公司','organizational_unit'),
    ('东区支公司直属业务部','organizational_unit'),
    ('Example GmbH','organization_entity'),
    ('Example GmbH East Branch','organizational_unit'),
    ('某分公司科技有限公司','organization_entity'),
    ('北京分公司路18号','unknown'),
    ('示例商行','unknown'),
])
def test_structural_level_is_conservative_and_not_an_entity_lookup(text,expected):
    assert organization_shape(text)['level']==expected


def test_matching_text_from_two_sources_cannot_downgrade_declared_entity_scope():
    result=decision('organization_entity','示例科技有限公司','东区直属业务部')
    assert not result['allowed'] and result['reason']=='candidate_is_lower_level_unit'
    assert not decision('organization_entity','示例科技有限公司','示例科技有限公司东区分公司')['allowed']
    assert not decision('organization_entity','示例科技有限公司','示例科技')['allowed']


def test_entity_character_correction_and_missing_name_recovery_are_still_allowed():
    assert decision('organization_entity','示利科技有限公司','示例科技有限公司')['allowed']
    assert decision('organization_entity','','示例科技有限公司')['allowed']
    assert decision('organization_entity','示例商行','示例商行')['allowed']


def test_unit_field_retains_actual_unit_or_parent_without_inventing_missing_words():
    assert decision('organizational_unit','示例科技有限公司','东区直属业务部')['allowed']
    assert decision('organizational_unit','','示例科技有限公司')['allowed']
    assert decision('unrestricted','甲','东区直属业务部')['allowed']


def test_declaration_works_for_any_key_and_records_rejected_literal_once():
    pipeline=SimpleNamespace(definitions={'arbitrary_owner':SimpleNamespace(semantic_scope='organization_entity')})
    target={'key':'arbitrary_owner','initial_value':'示例科技有限公司'}
    for stage in [1,2,3]:assert not guard_target(pipeline,target,'东区业务部',stage)['allowed']
    assert len(target['semantic_rejections'])==1
    assert target['semantic_rejections'][0]['value']=='东区业务部'
