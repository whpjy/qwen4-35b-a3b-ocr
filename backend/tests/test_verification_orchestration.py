from types import SimpleNamespace
import pytest
from PIL import Image
from harness_ocr.preparation import prepare
from harness_ocr.ocr_tools import read_json
from harness_ocr.three_model_verification import ThreeModelVerification
from harness_ocr.documents.labels import schema_compatible


class SourceBackend:
    def __init__(self,*args):pass
    def recognize(self,model,path,fields):
        crop=path.name.startswith('region')
        if model=='qwen':
            return {'reading':{'detected_document_type':'commercial_insurance','page_role':'policy',
                    'fields':[{'key':'engine_number','label_original':'发动机号','value_original':'BAD100'}]}}
        value='NEW999' if crop else 'OLD101' if model=='pp_ocr' else 'OLD102'
        return {'text':'发动机号：'+value,'tokens':[
            {'text':'发动机号：','bbox':[10,20,80,40],'score':.99},
            {'text':value,'bbox':[100,20,180,40],'score':.99}]}


class Pipeline(ThreeModelVerification):
    def independent_read(self,asset,deadline):
        return self.backend(asset,deadline).recognize('qwen',self.tools._path(asset['path']),self.case['fields'])
    def extract(self,asset,model,targets,deadline,image=False):
        assert image,'Complete independent source values should avoid text extraction'
        return {'fields':{t['id']:{'id':t['id'],'label':t['label'],'value':'BAD200','quote':'发动机号 BAD200'} for t in targets}}


def run(tmp_path,pipeline=Pipeline,backend=SourceBackend,pages=1):
    images=[]
    for i in range(pages):
        image=tmp_path/f'image{i}.png';Image.new('RGB',(240,160),'white').save(image);images.append(image)
    root=prepare(images,'commercial_insurance',output_root=tmp_path/'runs',reasoning='off')
    p=pipeline(root,backend_factory=backend)
    assert p.run()==0,p.metrics
    return p,read_json(root/'business_result.json')


def field(payload,key='engine_number'):
    return next(f for f in payload['standard_fields'] if f['key']==key)


def test_crop_ocr_can_outvote_qwen_with_value_absent_from_all_qwen_candidates(tmp_path):
    p,b=run(tmp_path)
    assert field(b)['value_original']=='NEW999'
    t=next(t for t in p.targets if t['key']=='engine_number')
    assert t['changed_stage']==3
    assert t['stage3']['candidates']=={'qwen':'BAD200','pp_ocr':'NEW999','hunyuan_ocr':'NEW999'}
    assert {c['value'] for c in t['candidates'].values()}=={'OLD101','OLD102'}


def test_missing_qwen_field_is_recovered_from_two_label_bound_ocr_sources(tmp_path):
    class Missing(SourceBackend):
        def recognize(self,model,path,fields):
            if model=='qwen':return {'reading':{'detected_document_type':'commercial_insurance','page_role':'policy','fields':[]}}
            return {'text':'发动机号：NEW999'}
    p,b=run(tmp_path,backend=Missing)
    assert field(b)['value_original']=='NEW999'
    t=next(t for t in p.targets if t['key']=='engine_number')
    assert t['missing_initial'] and t['initial_value']=='' and t['projected']
    assert field(read_json(p.root/'initial.business_result.json'))['value_original']==''
    assert field(b)['source_observation_ids']


def test_two_ocr_unit_names_cannot_overwrite_entity_but_remain_valid_for_unit_field(tmp_path):
    class Hierarchy(SourceBackend):
        def recognize(self,model,path,fields):
            if model=='qwen':return {'reading':{'detected_document_type':'commercial_insurance','page_role':'policy',
                'fields':[{'key':'insurance_company','label_original':'保险公司名称','value_original':'示例科技有限公司'},
                    {'key':'insurer_branch_name','label_original':'承保机构','value_original':'东区直属业务部'}]}}
            return {'text':'保险人\n公司名称：东区直属业务部'}
    class NoGuess(Pipeline):
        def extract(self,*args,**kwargs):return {'fields':{}}
    p,b=run(tmp_path,pipeline=NoGuess,backend=Hierarchy)
    assert field(b,'insurance_company')['value_original']=='示例科技有限公司'
    assert field(b,'insurance_company')['processing_status']=='needs_review'
    assert field(b,'insurer_branch_name')['value_original']=='东区直属业务部'
    rejected=next(t for t in p.targets if t['key']=='insurance_company')['semantic_rejections']
    assert rejected and rejected[0]['value']=='东区直属业务部'
    assert not p.metrics['errors']


def test_entity_scope_guard_also_applies_to_business_license_schema_field(tmp_path):
    image=tmp_path/'image.png';Image.new('RGB',(240,160),'white').save(image)
    root=prepare([image],'business_license',output_root=tmp_path/'runs',reasoning='off')
    class Names(SourceBackend):
        def recognize(self,model,path,fields):
            if model=='qwen':return {'reading':{'detected_document_type':'business_license',
                'fields':[{'key':'company_name','label_original':'名称','value_original':'示例科技有限公司'}]}}
            return {'text':'名称：东区营业部'}
    class Declared(Pipeline):
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw)
            self.definitions['company_name']=self.definitions['company_name'].model_copy(update={'semantic_scope':'organization_entity'})
        def extract(self,*a,**kw):return {'fields':{}}
    p=Declared(root,backend_factory=Names)
    assert p.run()==0,p.metrics
    b=read_json(root/'business_result.json')
    assert next(f for f in b['fixed_fields'] if f['key']=='company_name')['value_original']=='示例科技有限公司'
    assert next(t for t in p.targets if t['key']=='company_name')['semantic_rejections']


def test_ambiguous_name_alias_cannot_turn_intermediary_into_insured(tmp_path):
    class Names(SourceBackend):
        def recognize(self,model,path,fields):
            if model=='qwen':return {'reading':{'detected_document_type':'commercial_insurance','page_role':'policy',
                'fields':[{'key':'insured_name','label_original':'被保险人','value_original':'张甲'}]}}
            return {'text':'中介渠道\n名称：示例保险代理公司'}
    class Conservative(Pipeline):
        def extract(self,*a,**kw):return {'fields':{}}
    p,b=run(tmp_path,pipeline=Conservative,backend=Names)
    assert field(b,'insured_name')['value_original']=='张甲'
    t=next(t for t in p.targets if t['key']=='insured_name')
    assert t['status']=='needs_review' and t['constraint_rejections']


def test_split_uppercase_qualifier_does_not_overwrite_numeric_amount(tmp_path):
    class Amounts(SourceBackend):
        def recognize(self,model,path,fields):
            if model=='qwen':return {'reading':{'detected_document_type':'commercial_insurance','page_role':'policy',
                'fields':[{'key':'total_premium','label_original':'保费合计（小写）','value_original':'1000.00'}]}}
            return {'text':'保险费合计\n(人民币大写)：壹仟元','tokens':[
                {'text':'保险费合计','bbox':[5,20,75,40]},
                {'text':'(人民币大写)：壹仟元','bbox':[85,20,230,40]}]}
    class Conservative(Pipeline):
        def extract(self,*a,**kw):return {'fields':{}}
    p,b=run(tmp_path,pipeline=Conservative,backend=Amounts)
    assert field(b,'total_premium')['value_original']=='1000.00'
    assert next(t for t in p.targets if t['key']=='total_premium')['constraint_rejections']


@pytest.mark.parametrize('second,policy_mismatch,restored',[
    ('示例公司有限公司东区分公司',False,True),
    ('其他公司有限公司',False,False),
    ('示例公司有限公司东区分公司',True,False)])
def test_only_unique_in_scope_observation_survives_cross_page_merge(tmp_path,second,policy_mismatch,restored):
    class Companies(SourceBackend):
        def recognize(self,model,path,fields):
            if model!='qwen':return {'text':''}
            first=path.name=='page001.png'
            return {'reading':{'detected_document_type':'commercial_insurance','page_role':'policy',
                'fields':[{'key':'insurance_company','label_original':'保险公司名称',
                    'value_original':'示例公司有限公司' if first else second},
                    {'key':'policy_number','label_original':'保险单号','value_original':'POL123' if first or not policy_mismatch else 'POL456'}]}}
    class Conservative(Pipeline):
        def extract(self,*a,**kw):return {'fields':{}}
    p,b=run(tmp_path,pipeline=Conservative,backend=Companies,pages=2)
    slot=field(b,'insurance_company')
    assert slot['value_original']==('示例公司有限公司' if restored else '')
    assert slot['processing_status']!='resolved'
    originals=[o for o in b['observations'] if o.get('key')=='insurance_company']
    assert len(originals)==2 and {o['value_original'] for o in originals}=={'示例公司有限公司',second}
    if restored:assert p.metrics['scope_restorations'][0]['verification_status']=='model_reading_not_independent_consensus'


def test_whitespace_in_same_identity_does_not_manufacture_a_cross_page_mismatch(tmp_path):
    class Companies(SourceBackend):
        def recognize(self,model,path,fields):
            if model!='qwen':return {'text':''}
            first=path.name=='page001.png'
            return {'reading':{'detected_document_type':'commercial_insurance','page_role':'policy',
                'fields':[{'key':'insurance_company','label_original':'保险公司名称','value_original':
                    '示例公司有限公司' if first else '示例公司有限公司东区分公司'},
                    {'key':'policy_number','label_original':'保险单号','value_original':'POL123' if first else 'Pol １２３'}]}}
    class Conservative(Pipeline):
        def extract(self,*a,**kw):return {'fields':{}}
    p,b=run(tmp_path,pipeline=Conservative,backend=Companies,pages=2)
    assert b['assessments']['policy_identity_status']=='single_number_observed'
    assert field(b,'insurance_company')['value_original']=='示例公司有限公司'
    assert {o['value_original'] for o in b['observations'] if o.get('key')=='policy_number'}=={'POL123','Pol １２３'}


@pytest.mark.parametrize('initial,actual',[
    ('云H·2N567','云H-2N567'),('豫A-*','豫*-*'),('暂未上牌','暂未上牌')])
def test_plate_consensus_preserves_literal_separator_mask_or_state(tmp_path,initial,actual):
    class Plates(SourceBackend):
        def recognize(self,model,path,fields):
            if model=='qwen':return {'reading':{'detected_document_type':'commercial_insurance','page_role':'policy',
                'fields':[{'key':'license_plate','label_original':'号牌号码','value_original':initial}]}}
            return {'text':'号牌号码：'+actual}
    p,b=run(tmp_path,backend=Plates)
    assert field(b,'license_plate')['value_original']==actual
    assert field(b,'license_plate')['processing_status']=='resolved'
    t=next(t for t in p.targets if t['key']=='license_plate')
    assert t['status']=='verified'
    assert t['literal_assessment']['business_validity']=='not_assessed'
    assert actual in ''.join(e['text'] for e in b['evidence'])


@pytest.mark.parametrize('other,expected',[
    ('粤:44002610017986052','暂未上牌'),('云H2N567','')])
def test_cross_page_unrelated_code_cannot_erase_plate_but_valid_conflict_remains(tmp_path,other,expected):
    class Plates(SourceBackend):
        def recognize(self,model,path,fields):
            first=path.name=='page001.png';value='暂未上牌' if first else other
            if model=='qwen':return {'reading':{'detected_document_type':'commercial_insurance','page_role':'policy',
                'fields':[{'key':'license_plate','label_original':'号牌号码','value_original':value}]}}
            return {'text':'号牌号码：'+value} if first or expected=='' else {'text':'备案编号：'+other}
    p,b=run(tmp_path,backend=Plates,pages=2)
    slot=field(b,'license_plate')
    assert slot['value_original']==expected
    assert any(o['value_original']==other for o in b['observations'] if o.get('key')=='license_plate')
    if not expected:assert slot['processing_status']=='needs_review'
    else:
        assert slot['processing_status']=='resolved'
        assert any('outside_declared_literal_profile' in o['issues'] for o in b['observations'] if o.get('value_original')==other)


def test_verified_unchanged_value_is_written_when_business_slot_was_empty(tmp_path):
    class Correct(SourceBackend):
        def recognize(self,model,path,fields):
            if model=='qwen':return {'reading':{'detected_document_type':'commercial_insurance','page_role':'policy',
                'fields':[{'key':'engine_number','label_original':'发动机号','value_original':'NEW999'}]}}
            return {'text':'发动机号：NEW999'}
    class EmptySlot(Pipeline):
        def project(self,payload):
            field(payload).update(value_original='',value=None,processing_status='not_extracted',value_status='unresolved')
            return super().project(payload)
    p,b=run(tmp_path,pipeline=EmptySlot,backend=Correct)
    assert field(b)['value_original']=='NEW999' and field(b)['processing_status']=='resolved'
    assert 'changed_stage' not in p.targets[0] and p.targets[0]['projected']


def test_verified_values_on_different_pages_do_not_overwrite_a_conflict(tmp_path):
    class TwoPages(SourceBackend):
        def recognize(self,model,path,fields):
            value='AAA111' if path.name=='page001.png' else 'BBB222'
            if model=='qwen':return {'reading':{'detected_document_type':'commercial_insurance','page_role':'policy',
                'fields':[{'key':'engine_number','label_original':'发动机号','value_original':value}]}}
            return {'text':'发动机号：'+value}
    p,b=run(tmp_path,backend=TwoPages,pages=2)
    assert field(b)['value_original']=='' and field(b)['processing_status']=='needs_review'
    assert all(t['status']=='needs_review' for t in p.targets if t['key']=='engine_number')


def test_two_pages_can_resolve_old_conflict_only_when_both_have_verified_agreement(tmp_path):
    class TwoPages(SourceBackend):
        def recognize(self,model,path,fields):
            if model=='qwen':return {'reading':{'detected_document_type':'commercial_insurance','page_role':'policy',
                'fields':[{'key':'usage_type','label_original':'使用性质','value_original':'旧甲' if path.name=='page001.png' else '旧乙'}]}}
            return {'text':'使用性质：新值'}
    p,b=run(tmp_path,backend=TwoPages,pages=2)
    slot=field(b,'usage_type')
    assert slot['value_original']=='新值' and slot['processing_status']=='resolved'
    assert len(slot['source_observation_ids'])==2


@pytest.mark.parametrize('kind,key,label',[('business_license','company_name','名称'),
    ('vehicle_certificate','manufacturer_name','车辆制造企业名称'),('vehicle_invoice','seller_name','销货单位名称')])
def test_recovery_is_not_limited_to_commercial_insurance(tmp_path,kind,key,label):
    from harness_ocr.documents.field_schemas import load_schema
    if key not in {d.key for d in load_schema(kind).fields}:
        pytest.fail('Test must use a real schema key')
    class DifferentDocument(SourceBackend):
        def recognize(self,model,path,fields):
            if model=='qwen':return {'reading':{'detected_document_type':kind,'fields':[]}}
            return {'text':label+'：示例制造公司'}
    image=tmp_path/'image.png';Image.new('RGB',(240,160),'white').save(image)
    root=prepare([image],kind,output_root=tmp_path/'runs',reasoning='off')
    pipeline=Pipeline(root,backend_factory=DifferentDocument)
    assert pipeline.run()==0,pipeline.metrics
    payload=read_json(root/'business_result.json');slot=next(f for f in payload['fixed_fields'] if f['key']==key)
    assert slot['value_original']=='示例制造公司' and slot['source_field_ids']


def test_unsupported_row_context_never_triggers_futile_extraction_or_crops(tmp_path):
    class Row(SourceBackend):
        def recognize(self,model,path,fields):
            if model=='qwen':return {'reading':{'detected_document_type':'commercial_insurance','page_role':'policy','fields':[],
                'insurance_items':[{'name':'方案甲','category':'service','raw_text':'方案甲 保障金额 50000',
                    'attributes':[{'key':'保障金额','label_original':'保障金额','value_original':'50000'}]}]}}
            return {'text':'方案甲 50000 200'}
    p,b=run(tmp_path,backend=Row)
    attribute=next(t for t in p.targets if t['key']=='保障金额')
    assert attribute['status']=='needs_review'
    assert not attribute.get('stage3')
    assert any(t['path'].endswith('.name.0') for t in p.targets)
    assert b['insurance_items'][0]['attributes'][0]['processing_status']=='needs_review'


def test_explicit_table_context_can_correct_an_attribute_without_extra_calls(tmp_path):
    class Row(SourceBackend):
        def recognize(self,model,path,fields):
            if model=='qwen':return {'reading':{'detected_document_type':'commercial_insurance','page_role':'policy','fields':[],
                'insurance_items':[{'name':'方案甲','category':'service','raw_text':'方案甲 保障金额 5000',
                    'attributes':[{'key':'保障金额','label_original':'保障金额','value_original':'5000'}]}]}}
            return {'text':'<table><tr><td>项目</td><td>保障金额</td><td>费用</td></tr><tr><td>方案甲</td><td>50000</td><td>200</td></tr></table>'}
    p,b=run(tmp_path,backend=Row)
    assert p.targets[0]['passed_stage']==2 and p.targets[0]['projected']
    assert b['insurance_items'][0]['attributes'][0]['value_original']=='50000'
    assert p.targets[0]['selected_evidence']['context_fragments']


def test_compound_label_matching_rejects_ambiguity_between_distinct_schema_fields():
    a=SimpleNamespace(key='a',label='甲方编号',aliases=[])
    b=SimpleNamespace(key='b',label='乙方编号',aliases=[])
    assert schema_compatible('甲方/其他编号',a,SimpleNamespace(fields=[a]))
    assert not schema_compatible('甲方/乙方编号',a,SimpleNamespace(fields=[a,b]))


def test_compound_main_value_is_verified_without_field_name_specific_rules(tmp_path):
    raw='AB123（修订号：B2，等级：甲）'
    class Compound(SourceBackend):
        def recognize(self,model,path,fields):
            if model=='qwen':return {'reading':{'detected_document_type':'commercial_insurance','page_role':'policy',
                'fields':[],'extra_fields':[{'key':'arbitrary_custom_field','label_original':'产品编号','value_original':raw}]}}
            return {'text':'产品编号：'+raw}
    p,b=run(tmp_path,backend=Compound)
    slot=b['extra_fields'][0]
    assert slot['value_original']=='AB123'
    t=p.targets[0]
    assert t['changed_stage']==1 and t['passed_stage']==1
    assert t['selected_evidence']['value_structure']['raw']==raw
    assert read_json(p.root/'initial.business_result.json')['extra_fields'][0]['value_original']==raw


def test_missing_field_in_a_declarative_sentence_is_recovered_generically(tmp_path):
    class Sentence(SourceBackend):
        def recognize(self,model,path,fields):
            if model=='qwen':return {'reading':{'detected_document_type':'commercial_insurance','page_role':'policy','fields':[]}}
            return {'text':'本单据投保人为：张甲'}
    p,b=run(tmp_path,backend=Sentence)
    slot=field(b,'policyholder_name')
    assert slot['value_original']=='张甲'
    t=next(t for t in p.targets if t['key']=='policyholder_name')
    assert t['missing_initial'] and t['passed_stage']==2 and t['projected']


def test_shared_insurer_role_recovers_issuer_without_inventing_a_branch(tmp_path):
    class Issuer(SourceBackend):
        def recognize(self,model,path,fields):
            if model=='qwen':return {'reading':{'detected_document_type':'commercial_insurance','page_role':'policy','fields':[]}}
            return {'text':'保险人\n保险人名称：示例保险机构'}
    p,b=run(tmp_path,backend=Issuer)
    assert field(b,'insurer_branch_name')['value_original']=='示例保险机构'
    assert field(b,'insurance_company')['value_original']=='示例保险机构'


def test_arbitrary_extra_values_at_50_and_51_have_distinct_review_outcomes(tmp_path):
    class Arbitrary(SourceBackend):
        def recognize(self,model,path,fields):
            if model=='qwen':return {'reading':{'detected_document_type':'commercial_insurance','page_role':'policy','fields':[],
                'extra_fields':[{'key':'brand_new_key','label_original':'自定义说明','value_original':'甲'*50},
                                {'key':'other_new_key','label_original':'超长说明','value_original':'乙'*51}]}}
            return {'text':'自定义说明：'+'甲'*50+'\n超长说明：'+'乙'*51}
    p,b=run(tmp_path,backend=Arbitrary)
    short=next(t for t in p.targets if t['key']=='brand_new_key')
    long=next(t for t in p.targets if t['key']=='other_new_key')
    assert short['status']=='verified' and short['projected']
    assert long['status']=='not_checked' and long['reason']=='value_exceeds_character_limit'
    assert short['review_chars']==50 and long['review_chars']==51


def test_short_native_agreement_is_corrected_with_literal_refs(tmp_path):
    class Clause(SourceBackend):
        def recognize(self,model,path,fields):
            if model=='qwen':return {'reading':{'detected_document_type':'commercial_insurance','page_role':'policy','fields':[],
                'special_agreements':[{'title':'特别约定','text':'车辆限营业使用'}]}}
            return {'text':'特别约定：车辆限非营业使用'}
    p,b=run(tmp_path,backend=Clause)
    t=next(t for t in p.targets if t['key']=='agreement_text')
    assert t['status']=='verified' and t['changed_stage']==2 and t['projected']
    assert b['special_agreements']['text']=='车辆限非营业使用'
    assert read_json(p.root/'initial.business_result.json')['special_agreements']['text']=='车辆限营业使用'
    fragment=b['special_agreements']['fragments'][0]
    registry={e['evidence_id']:e for e in b['evidence']}
    for ref in fragment['evidence_refs']:
        span=ref['text_span'];assert ref['text_exact']==registry[ref['evidence_id']]['text'][span['start']:span['end']]


def test_seal_text_is_enrolled_and_written_without_inventing_presence(tmp_path):
    class Seal(SourceBackend):
        def recognize(self,model,path,fields):
            if model=='qwen':return {'reading':{'detected_document_type':'commercial_insurance','page_role':'policy','fields':[],
                'seal':{'present':None,'text':'示例旧机构'}}}
            return {'text':'保险公司印章文字：示例新机构'}
    p,b=run(tmp_path,backend=Seal)
    t=next(t for t in p.targets if t['path'].startswith('seal.text'))
    assert t['status']=='verified' and t['projected']
    assert b['seal_information']['text']=='示例新机构'
    assert field(b,'insurer_seal_text')['value_original']=='示例新机构'
    assert field(b,'has_insurer_seal')['value'] is None


def test_native_short_values_with_no_bound_source_stay_reviewable(tmp_path):
    class Unbound(SourceBackend):
        def recognize(self,model,path,fields):
            if model=='qwen':return {'reading':{'detected_document_type':'commercial_insurance','page_role':'policy','fields':[],
                'seal':{'present':True,'text':'示例机构'}}}
            return {'text':'公司名称：示例机构'}
    class NoExtract(Pipeline):
        def extract(self,*args,**kwargs):return {'fields':{}}
    p,b=run(tmp_path,pipeline=NoExtract,backend=Unbound)
    t=next(t for t in p.targets if t['path'].startswith('seal.text'))
    assert t['status']=='needs_review' and not t.get('projected')
    assert field(b,'insurer_seal_text')['processing_status']=='needs_review'


def test_short_value_is_reviewed_even_with_long_text_schema_metadata(tmp_path):
    class Metadata(Pipeline):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.definitions['engine_number']=self.definitions['engine_number'].model_copy(update={'long_text':True})
    class Match(SourceBackend):
        def recognize(self,model,path,fields):
            if model=='qwen':return {'reading':{'detected_document_type':'commercial_insurance','page_role':'policy',
                'fields':[{'key':'engine_number','label_original':'发动机号','value_original':'AB123'}]}}
            return {'text':'发动机号：AB123'}
    p,b=run(tmp_path,pipeline=Metadata,backend=Match)
    assert p.targets[0]['status']=='verified' and p.targets[0]['projected']


def test_long_native_texts_are_preserved_without_becoming_review_failures(tmp_path):
    text='字'*51
    class Long(SourceBackend):
        def recognize(self,model,path,fields):
            if model=='qwen':return {'reading':{'detected_document_type':'commercial_insurance','page_role':'policy','fields':[],
                'seal':{'present':True,'text':text},'special_agreements':[{'title':'特别约定','text':text}]}}
            return {'text':''}
    p,b=run(tmp_path,backend=Long)
    assert all(t['status']=='not_checked' for t in p.targets)
    initial=read_json(p.root/'initial.business_result.json')
    assert b['special_agreements']['text']==initial['special_agreements']['text']
    assert b['special_agreements']['fragments']==initial['special_agreements']['fragments']
    assert b['seal_information']==initial['seal_information']
    assert 'three_model_verification_unresolved' not in b['special_agreements']['fragments'][0]['issues']


def test_all_short_fields_are_enrolled_when_crop_budget_is_zero(tmp_path):
    class Budgeted(Pipeline):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs);self.policy['max_regions']=0
        def extract(self,*args,**kwargs):return {'fields':{}}
    class Unknowns(SourceBackend):
        def recognize(self,model,path,fields):
            if model=='qwen':return {'reading':{'detected_document_type':'commercial_insurance','page_role':'policy','fields':[],
                'extra_fields':[{'key':f'custom_{i}','label_original':f'自定义项{i}','value_original':f'值{i}'} for i in range(12)]}}
            return {'text':''}
    p,b=run(tmp_path,pipeline=Budgeted,backend=Unknowns)
    assert len(p.targets)==12 and all(t['status']=='needs_review' for t in p.targets)
    assert p.metrics['review_scope']['eligible_fields']==12
    assert p.metrics['verification_counts']['not_checked']==0


def test_duplicate_standard_and_native_text_share_one_evidenced_owner(tmp_path):
    class Duplicate(SourceBackend):
        def recognize(self,model,path,fields):
            if model=='qwen':return {'reading':{'detected_document_type':'commercial_insurance','page_role':'policy',
                'fields':[{'key':'insurer_seal_text','label_original':'保险公司印章文字','value_original':'示例旧机构'}],
                'seal':{'present':None,'text':'示例旧机构'}}}
            return {'text':'保险公司印章文字：示例新机构'}
    p,b=run(tmp_path,backend=Duplicate)
    assert len(p.targets)==2 and all(t['projected'] for t in p.targets)
    assert len(p._native_review_slots)==1
    assert b['seal_information']['text']==field(b,'insurer_seal_text')['value_original']=='示例新机构'


def test_exhausted_real_region_budget_keeps_application_complete(tmp_path):
    class Limited(Pipeline):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.tools.limits['max_regions_per_field']=0
    p,b=run(tmp_path,pipeline=Limited)
    t=next(t for t in p.targets if t['key']=='engine_number')
    assert t['status']=='needs_review' and not t.get('projected')
    assert field(b)['value_original']=='BAD100'
    assert p.metrics['resource_limits'][0]['target_id']==t['id']
    assert not p.metrics['errors']


def test_one_budget_exhausted_field_does_not_abort_other_local_reviews(tmp_path):
    from harness_ocr.ocr_tools import RegionBudgetExceeded
    image=tmp_path/'image.png';Image.new('RGB',(240,160),'white').save(image)
    root=prepare([image],'commercial_insurance',output_root=tmp_path/'runs',reasoning='off')
    p=ThreeModelVerification(root)
    base={'status':'pending','label':'自定义字段','initial_value':'ABC123','value':'ABC123',
          'asset_id':'page001','candidates':{},'history':[]}
    p.targets=[{**base,'id':'a','key':'a'},{**base,'id':'b','key':'b'}]
    visited=[];jobs_seen=[]
    def crop(t):
        visited.append(t['id'])
        if t['id']=='a':raise RegionBudgetExceeded('Asset budget exhausted')
        return p.tools._asset('page001')
    p.crop=crop
    p.parallel=lambda jobs,deadline:jobs_seen.extend(jobs) or []
    p.third()
    assert visited==['a','b'] and len(jobs_seen)==3
    assert all(t['status']=='needs_review' for t in p.targets)


def test_invalid_crop_arguments_are_not_hidden_as_resource_limits(tmp_path):
    class Broken(Pipeline):
        def crop(self,target):raise ValueError('bbox is outside the selected asset')
    image=tmp_path/'image.png';Image.new('RGB',(240,160),'white').save(image)
    root=prepare([image],'commercial_insurance',output_root=tmp_path/'runs',reasoning='off')
    p=Broken(root,backend_factory=SourceBackend)
    assert p.run()==1 and 'bbox is outside' in p.metrics['error']


def test_title_contract_recovers_an_omitted_unlabeled_name(tmp_path):
    value='示例机构机动车商业保险保险单（电子保单）'
    class MissingTitle(SourceBackend):
        def recognize(self,model,path,fields):
            if model=='qwen':return {'reading':{'detected_document_type':'commercial_insurance','page_role':'policy','fields':[]}}
            return {'text':value}
    p,b=run(tmp_path,backend=MissingTitle)
    assert field(b,'policy_type')['value_original']==value
    t=next(t for t in p.targets if t['key']=='policy_type')
    assert t['missing_initial'] and t['projected']


def test_correct_full_title_never_becomes_its_parenthetical_suffix(tmp_path):
    value='机动车商业保险保险单（电子保单）'
    class Title(SourceBackend):
        def recognize(self,model,path,fields):
            if model=='qwen':return {'reading':{'detected_document_type':'commercial_insurance','page_role':'policy',
                'fields':[{'key':'policy_type','label_original':'保单名称','value_original':value}]}}
            return {'text':value}
    p,b=run(tmp_path,backend=Title)
    assert field(b,'policy_type')['value_original']==value
    assert p.targets[0]['passed_stage']==1 and not p.targets[0].get('changed_stage')


def test_unrelated_heading_cannot_conflict_with_a_verified_anchored_title(tmp_path):
    title='机动车商业保险保险单（电子保单）'
    class Pages(SourceBackend):
        def recognize(self,model,path,fields):
            value=title if path.name=='page001.png' else '示例公司保险条款（2020版）'
            if model=='qwen':return {'reading':{'detected_document_type':'commercial_insurance',
                'page_role':'policy' if path.name=='page001.png' else 'unknown',
                'fields':[{'key':'policy_type','label_original':'保单名称','value_original':value}]}}
            return {'text':value}
    p,b=run(tmp_path,backend=Pages,pages=2)
    assert field(b,'policy_type')['value_original']==title
    rejected=[o for o in b['observations'] if o.get('key')=='policy_type' and '条款' in o['value_original']]
    assert rejected and 'outside_declared_fragment_scope' in rejected[0]['issues']


def test_shortened_name_expands_only_from_complete_source_fragments(tmp_path):
    value='示例机构机动车商业保险保险单（电子保单）'
    class Full(SourceBackend):
        def recognize(self,model,path,fields):
            if model=='qwen':return {'reading':{'detected_document_type':'commercial_insurance','page_role':'policy',
                'fields':[{'key':'policy_type','label_original':'保单名称','value_original':'机动车商业保险保险单'}]}}
            return {'text':value}
    p,b=run(tmp_path,backend=Full)
    assert field(b,'policy_type')['value_original']==value
    assert p.targets[0]['changed_stage']==2


def test_table_name_keeps_its_role_while_amount_remains_an_attribute(tmp_path):
    class Table(SourceBackend):
        def recognize(self,model,path,fields):
            if model=='qwen':return {'reading':{'detected_document_type':'commercial_insurance','page_role':'policy','fields':[],
                'insurance_items':[{'name':'设备检验报告','category':'service','raw_text':'设备检验报告 保障金额 50000',
                    'attributes':[{'key':'保障金额','label_original':'保障金额','value_original':'50000'}]}]}}
            return {'text':'<table><tr><td>名称</td><td>保障金额</td></tr><tr><td>设备检验报告</td><td>50000</td></tr></table>'}
    p,b=run(tmp_path,backend=Table)
    assert b['insurance_items'][0]['name']=='设备检验报告'
    assert b['insurance_items'][0]['attributes'][0]['value_original']=='50000'
    t=next(t for t in p.targets if t.get('native_binding',{}).get('kind')=='item_name')
    assert t['status']=='verified' and not t.get('changed_stage')
