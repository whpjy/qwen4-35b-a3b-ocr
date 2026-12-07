"""Entity components are role-grounded literal spans, not company lookup."""
from types import SimpleNamespace
from harness_ocr.documents.field_schemas import FieldDefinition
from harness_ocr.verification_core import source_candidates,support,candidate_proof
from harness_ocr.semantic_guard import guard_target
from harness_ocr.organization_components import model_component
from harness_ocr.verification_constraints import proof_decision


def target(**changes):
    return {'key':'recipient_entity','label':'收件机构','aliases':[], 'contextual_aliases':['公司名称'],
        'semantic_scope':'organization_entity','semantic_role':'recipient', 'context_labels':['收件方'],
        'context_direction':'surrounding','context_exclusions':['发件方'],
        'allow_entity_component':True,**changes}


def source(text):return {'text':text,'asset_id':'page001','source_page':1}


def test_arbitrary_role_and_field_extract_only_the_existing_entity_prefix():
    s=source('收件方\n公司名称：甲乙科技有限公司东城分公司')
    p=source_candidates(s,target())
    assert len(p)==1 and p[0]['value']=='甲乙科技有限公司'
    assert p[0]['entity_component']['source_value']=='甲乙科技有限公司东城分公司'
    assert ''.join(f['text'][f['start']:f['end']] for f in p[0]['fragments'] if f['role']=='value')==p[0]['value']
    assert support(s,target(),'甲乙科技有限公司')
    assert not support(s,target(),'甲乙技术有限公司')
    assert candidate_proof(s,target(),{'label':'公司名称','value':'甲乙科技有限公司',
        'quote':'公司名称：甲乙科技有限公司东城分公司'})


def test_role_may_be_printed_after_name_but_not_on_another_role():
    assert source_candidates(source('公司名称：甲乙科技有限公司东城分公司\n收件方'),target())[0]['value']=='甲乙科技有限公司'
    p=source_candidates(source('发件方\n公司名称：甲乙科技有限公司东城分公司\n收件方'),target())
    assert not p or not p[0].get('entity_component')


def test_ambiguous_or_unknown_organization_structure_is_not_truncated():
    for name in ['甲乙科技有限公司旗下丙丁有限公司东城分公司','甲乙科技东城分公司',
                 '甲乙科技有限公司/丙丁东城分公司']:
        p=source_candidates(source('收件方\n公司名称：'+name),target())
        assert not any(x.get('entity_component') for x in p)
    assert not any(p.get('entity_component') for p in source_candidates(
        source('公司名称：甲乙科技有限公司东城分公司'),target()))
    assert not any(p.get('entity_component') for p in source_candidates(
        source('收件方\n公司名称：甲乙科技有限公司东城分公司'),target(allow_entity_component=False)))


def test_declared_value_exclusion_cannot_be_overruled_by_source_agreement():
    d=FieldDefinition(key='recipient_entity',label='收件机构',ordinal=1,value_exclusions=['保险销售'])
    p=SimpleNamespace(definitions={d.key:d})
    verdict=guard_target(p,{'key':d.key,'initial_value':''},'甲乙保险销售有限公司',2)
    assert not verdict['allowed'] and verdict['reason']=='excluded_value_role_marker'


def test_model_unit_reading_is_split_only_when_the_same_literal_has_source_role_evidence():
    t=target();value='甲乙科技有限公司东城分公司'
    sources={'pp_ocr':source('收件方\n公司名称：'+value)}
    q={'value':value,'label':'公司名称'}
    result=model_component(t,q,sources)
    assert result['value']=='甲乙科技有限公司'
    assert result['entity_component_source']['value']==value
    assert model_component(t,{**q,'value':'甲乙科技有限公司西城分公司'},sources)['value'].endswith('西城分公司')
    assert model_component(t,q,{'pp_ocr':source('公司名称：'+value)})==q


def test_sales_company_cannot_erase_role_grounded_insurer_entity_in_final_output(tmp_path):
    from test_verification_orchestration import run,SourceBackend,field
    class Names(SourceBackend):
        def recognize(self,model,path,fields):
            if model=='qwen':return {'reading':{'detected_document_type':'commercial_insurance','page_role':'policy',
                'fields':[{'key':'insurance_company','label_original':'保险公司名称','value_original':'甲乙保险销售有限公司'}]}}
            return {'text':'保险人\n公司名称：丙丁财产保险有限公司东城分公司'}
    p,b=run(tmp_path,backend=Names)
    assert field(b,'insurance_company')['value_original']=='丙丁财产保险有限公司'
    assert field(b,'insurer_branch_name')['value_original']=='丙丁财产保险有限公司东城分公司'
    assert any(o['value_original']=='甲乙保险销售有限公司' and
        'outside_declared_value_role' in o['issues'] for o in b['observations'])


def test_declared_role_exclusions_also_preserve_non_insurance_contract(tmp_path):
    from PIL import Image
    from harness_ocr.preparation import prepare
    from test_verification_orchestration import Pipeline,SourceBackend
    from harness_ocr.ocr_tools import read_json
    class Names(SourceBackend):
        def recognize(self,model,path,fields):
            if model=='qwen':return {'reading':{'detected_document_type':'business_license',
                'fields':[{'key':'company_name','label_original':'名称','value_original':'代理企业'}]}}
            return {'text':''}
    image=tmp_path/'image.png';Image.new('RGB',(200,100),'white').save(image)
    root=prepare([image],'business_license',output_root=tmp_path/'runs',reasoning='off')
    p=Pipeline(root,backend_factory=Names)
    p.definitions['company_name']=p.definitions['company_name'].model_copy(update={'value_exclusions':['代理']})
    assert p.run()==0,p.metrics
    b=read_json(root/'business_result.json')
    assert next(f for f in b['fixed_fields'] if f['key']=='company_name')['value_original']==''
    assert any(f['value_original']=='代理企业' for f in b['fields'])


def test_component_does_not_overwrite_an_explicit_but_different_initial_legal_name():
    d=FieldDefinition(key='recipient_entity',label='收件机构',ordinal=1,allow_entity_component=True)
    p=SimpleNamespace(definitions={d.key:d})
    proof={'label':'收件机构','value':'甲乙科技有限公司','entity_component':{'source_value':'甲乙科技有限公司东城分公司'}}
    for initial in ['甲乙技术有限公司','甲乙技术有限公司西城分公司']:
        assert not proof_decision(p,{'key':d.key,'initial_value':initial},proof)['allowed']
    assert proof_decision(p,{'key':d.key,'initial_value':''},proof)['allowed']
