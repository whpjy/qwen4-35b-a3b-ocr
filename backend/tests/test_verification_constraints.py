from types import SimpleNamespace
import pytest
from harness_ocr.verification_constraints import proof_decision
from harness_ocr.documents.labels import canonical_identity
from harness_ocr.verification_projection import _refresh_identity


def pipeline(label='合计（小写）',**extra):
    return SimpleNamespace(definitions={'arbitrary':SimpleNamespace(label=label,contextual_aliases=[],context_labels=[],**extra)})


@pytest.mark.parametrize('label,value',[
    ('合计（大写）','壹仟元'),('合计','(人民币大写)：壹仟元'),('合计','（人民币大写）:壹仟元'),
    ('合计','人民币大写：壹仟元，小写：1000.00元')])
def test_explicit_qualifier_cannot_change_representation_even_when_two_sources_agree(label,value):
    t={'key':'arbitrary','label':'合计（小写）'}
    d=proof_decision(pipeline(),t,{'label':label,'value':value})
    assert not d['allowed'] and d['reason']=='explicit_label_qualifier_conflict'


def test_literal_numeric_values_and_ordinary_annotations_do_not_create_conflicts():
    for label,value in [('合计','1000'),('合计（小写）','1000元'),('合计','1000（备注：已收）')]:
        assert proof_decision(pipeline(),{'key':'arbitrary','label':'合计（小写）'},{'label':label,'value':value})['allowed']
    assert not proof_decision(pipeline('金额（不含税）'),{'key':'arbitrary','label':'金额（不含税）'},
        {'label':'金额（含税）','value':'1000'})['allowed']


def test_generic_alias_needs_declared_role_but_explicit_role_label_does_not():
    p=SimpleNamespace(definitions={'arbitrary':SimpleNamespace(label='收件人',contextual_aliases=['名称'],context_labels=['收件人'])})
    t={'key':'arbitrary','label':'收件人'}
    assert not proof_decision(p,t,{'label':'名称','value':'甲公司'})['allowed']
    assert proof_decision(p,t,{'label':'名称','value':'甲公司','role_context_verified':True})['allowed']
    assert proof_decision(p,t,{'label':'收件人','value':'张甲'})['allowed']


def test_composite_label_with_explicit_role_is_not_a_generic_alias():
    p=SimpleNamespace(definitions={'arbitrary':SimpleNamespace(label='收件人',aliases=['收件人姓名'],
        contextual_aliases=['名称'],context_labels=['收件人'])})
    assert proof_decision(p,{'key':'arbitrary','label':'收件人'},
        {'label':'收件人姓名/名称','value':'张甲'})['allowed']


def test_identity_equivalence_never_fuzzy_matches_characters_or_punctuation():
    assert canonical_identity('Ab １２３')==canonical_identity('AB123')
    for a,b in [('AB1','ABI'),('AB0','ABO'),('AB-123','AB123'),('AB123','AB1234')]:
        assert canonical_identity(a)!=canonical_identity(b)


@pytest.mark.parametrize('second_page,expected',[(False,'single_number_observed'),(True,'mismatch')])
def test_source_backed_revision_supersedes_same_page_only(second_page,expected):
    p={'assessments':{'policy_identity_status':'mismatch'},'warnings':['multiple_commercial_policy_numbers_detected'],
        'standard_fields':[{'key':'policy_number','processing_status':'resolved','source_observation_ids':['new'],
            'issues':['three_model_source_backed_verification','multiple_policy_numbers']}],
        'observations':[{'observation_id':'old','key':'policy_number','value_original':'P0129','value_status':'present','image_index':2 if second_page else 1},
            {'observation_id':'new','key':'policy_number','value_original':'P0123','value_status':'present','image_index':1}]}
    _refresh_identity(p)
    assert p['assessments']['policy_identity_status']==expected
    assert len(p['observations'])==2 and p['observations'][0]['value_original']=='P0129'


def test_unverified_revision_does_not_hide_original_identity_conflict():
    p={'assessments':{'policy_identity_status':'mismatch'},'warnings':[],
        'standard_fields':[{'key':'policy_number','processing_status':'needs_review','source_observation_ids':['new'],
            'issues':[]}],
        'observations':[{'observation_id':ident,'key':'policy_number','value_original':value,'value_status':'present','image_index':1}
            for ident,value in [('old','P0129'),('new','P0123')]]}
    _refresh_identity(p)
    assert p['assessments']['policy_identity_status']=='mismatch'
