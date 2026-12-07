import pytest
from harness_ocr.verification_core import source_candidates, support


def target():
    # Arbitrary field/role names: the matching mechanism has no insurance branch.
    return {'key':'dispatch_unit','label':'签发单位','aliases':['公司名称'],
        'semantic_role':'issuer','shared_labels':['公司名称'],
        'context_label_groups':[['单位地址'],['核验服务电话','查验服务电话']],
        'context_exclusions':['申请人','代理机构'],'field_labels':['公司名称','单位地址','核验服务电话']}


@pytest.mark.parametrize('geometry',[False,True])
def test_declared_adjacent_label_groups_ground_role_and_keep_context_refs(geometry):
    source={'asset_id':'region001','source_page':1,'text':'公司名称：示例机构\n单位地址：东区\n核验服务电话：12345'}
    if geometry:
        source['tokens']=[{'text':s,'bbox':[10,20+i*25,250,40+i*25]} for i,s in enumerate(source['text'].splitlines())]
    proofs=source_candidates(source,target())
    assert len(proofs)==1
    proof=proofs[0]
    assert proof['value']=='示例机构' and proof['role_context_verified']
    assert proof['role_context_basis']=='declared_local_label_groups'
    assert len(proof['context_fragments'])==2
    assert all(r['text'][r['start']:r['end']] in ['单位地址','核验服务电话'] for r in proof['context_fragments'])


@pytest.mark.parametrize('text',[
    '公司名称：示例机构\n单位地址：东区',
    '公司名称：示例机构\n普通电话：12345\n单位地址：东区',
    '代理机构：示例代理\n公司名称：示例机构\n单位地址：东区\n核验服务电话：12345',
    '公司名称：示例机构\n'+('无关说明\n'*10)+'单位地址：东区\n核验服务电话：12345',
    '公司名称：示例机构\n单位地址：东区\n单位地址：西区\n核验服务电话：12345',
])
def test_missing_conflicting_or_distant_context_never_confirms_role(text):
    assert source_candidates({'asset_id':'page001','source_page':1,'text':text},target())==[]


def test_context_from_other_column_does_not_bind_shared_label():
    source={'asset_id':'page001','source_page':1,'tokens':[
        {'text':'公司名称：示例机构','bbox':[10,20,250,40]},
        {'text':'单位地址：东区','bbox':[600,45,850,65]},
        {'text':'核验服务电话：12345','bbox':[600,70,850,90]}]}
    assert source_candidates(source,target())==[]


def test_groups_are_opt_in_and_cannot_invent_value_from_neighbour():
    source={'asset_id':'page001','source_page':1,'text':'公司名称：示例机构\n单位地址：东区\n核验服务电话：12345'}
    t=target();t.pop('context_label_groups')
    assert source_candidates(source,t)==[]
    assert support(source,target(),'不同机构') is None


def test_crop_consensus_with_local_role_context_corrects_wrong_initial_value(tmp_path):
    from PIL import Image
    from harness_ocr.preparation import prepare
    from harness_ocr.three_model_verification import ThreeModelVerification, QUICK_MODE
    from harness_ocr.ocr_tools import read_json, write_json
    from test_verification_orchestration import SourceBackend, Pipeline
    class Backend(SourceBackend):
        def recognize(self,model,path,fields):
            if model=='qwen':
                return {'reading':{'detected_document_type':'commercial_insurance','page_role':'policy',
                    'fields':[{'key':'insurer_branch_name','label_original':'承保机构','value_original':'示例科技有限公司东区分公司'}]}}
            text='公司名称：示例科技有限公司西区分公司\n公司地址：西区\n报案及服务电话：12345'
            return {'text':text,'tokens':[{'text':s,'bbox':[10,20+i*25,230,40+i*25],'score':.99}
                for i,s in enumerate(text.splitlines())]}
    class Bound(Pipeline):
        def extract(self,asset,model,targets,deadline,image=False):
            return {'fields':{t['id']:{'id':t['id'],'label':'公司名称',
                'value':'示例科技有限公司西区分公司','quote':'公司名称：示例科技有限公司西区分公司'} for t in targets}}
    image=tmp_path/'image.png';Image.new('RGB',(300,180),'white').save(image)
    root=prepare([image],'commercial_insurance',output_root=tmp_path/'runs')
    case=read_json(root/'case.json');case['execution_mode']=QUICK_MODE;write_json(root/'case.json',case)
    p=Bound(root,backend_factory=Backend);assert p.run()==0,p.metrics
    result=read_json(root/'business_result.json')
    slot=next(f for f in result['standard_fields'] if f['key']=='insurer_branch_name')
    assert slot['value_original']=='示例科技有限公司西区分公司'
    assert slot['processing_status']=='resolved'
    t=next(t for t in p.targets if t['key']=='insurer_branch_name')
    assert t['selected_evidence']['role_context_basis']=='declared_local_label_groups'
    assert any(ref['role']=='label' for ref in slot['evidence_refs'])
