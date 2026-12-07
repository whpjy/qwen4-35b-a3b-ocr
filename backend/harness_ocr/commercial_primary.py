"""Preserve direct reader candidates; independent evidence alone may verify them.

The direct protocol does not report printed labels. Schema names below are
metadata, never OCR label observations or additional independent votes.
"""
import base64
import copy
import hashlib
import io
import json
from pathlib import Path
import re

from PIL import Image, ImageOps

from .documents.field_schemas import load_schema
from .documents.labels import canonical_identity
from .documents.registration import source_metadata

PROMPT_PATH = Path(__file__).resolve().parents[2] / 'config/commercial_direct24_prompt.json'
DIRECT_KEYS = {
    '保单名称':'policy_type', '保险公司名称':'insurance_company', '保险单号':'policy_number',
    '被保险人':'insured_name', '车架号':'vin', '发动机号码':'engine_number',
    '使用性质':'usage_type', '机动车种类':'vehicle_type', '保险费合计':'total_premium',
    '号牌号码':'license_plate', '保险人公司名称':'insurer_branch_name',
    '被保险人证件号码':'insured_identity_number', '厂牌型号':'brand_model', '投保人':'policyholder_name',
}


def enabled(pipeline):
    return pipeline.case['document']=='commercial_insurance' and pipeline.policy.get('primary_reader')=='direct24'


def image_bytes(path):
    # This is the same lossless transport used by the paired direct experiment.
    with Image.open(path) as source:
        image=ImageOps.exif_transpose(source).convert('RGB')
        image.thumbnail((1920,1920),Image.Resampling.LANCZOS)
        output=io.BytesIO();image.save(output,format='PNG')
    return output.getvalue()


def request(client,path):
    config=json.loads(PROMPT_PATH.read_text(encoding='utf-8'))
    raw=image_bytes(path)
    messages=copy.deepcopy(config['messages'])
    messages[1]['content']=[{'type':'text','text':messages[1]['content']},
        {'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(raw).decode('ascii')}}]
    payload={'model':client.config.model,'messages':messages,'temperature':0,'max_tokens':3072,
        'response_format':{'type':'json_object'},'stream':False}
    payload.update(client.config.extra_body)
    return payload,hashlib.sha256(raw).hexdigest()


def period_parts(value):
    """Only split explicit printed endpoints; never infer dates or times."""
    if value.count('至')!=1:return None
    left,right=value.split('至')
    left=re.sub(r'^\s*自\s*','',left).strip()
    left=re.sub(r'\s*起\s*$','',left).strip()
    right=re.sub(r'\s*止\s*$','',right).strip()
    return (left,right) if left and right and re.search(r'\d',left) and re.search(r'\d',right) else None


def focus_format(targets):
    """Constrain requested identities/count, leaving all recognized text free."""
    observation={'type':'object','properties':{'id':{'type':'string','enum':[t['id'] for t in targets]},
        **{key:{'type':'string'} for key in ['label','value','quote']}},
        'required':['id','label','value','quote'],'additionalProperties':False}
    return {'type':'json_schema','json_schema':{'name':'bounded_source_candidates','strict':True,'schema':{
        'type':'object','properties':{'fields':{'type':'array','items':observation,'maxItems':len(targets)}},
        'required':['fields'],'additionalProperties':False}}}


def decode(data):
    config=json.loads(PROMPT_PATH.read_text(encoding='utf-8'))
    if not isinstance(data,dict) or set(data)!=set(config['fields']):
        raise ValueError('Direct commercial response requires exactly the declared 24 fields')
    if any(not isinstance(v,str) for v in data.values()):
        raise ValueError('Direct commercial fields must be strings')
    definitions={d.key:d for d in load_schema('commercial_insurance').fields}
    fields=[{'key':key,'label_original':'','value_original':data[label]} for label,key in DIRECT_KEYS.items() if data[label]]
    parts=period_parts(data['保险期间'])
    if parts:
        fields.extend({'key':key,'label_original':'','value_original':value} for key,value in
                      zip(('insurance_start_time','insurance_end_time'),parts))
    title=data['保单名称']
    policy=bool(data['保险单号'] or '商业' in title)
    reading={'detected_document_type':'commercial_insurance' if policy else 'unknown',
        'page_role':'policy' if policy else 'unknown','fields':[],'insurance_items':[], 'extra_fields':[],
        'special_agreements':[{'text':data['特别约定'],'kind':'policy_text'}] if data['特别约定'] else [],
        'special_agreements_status':'present' if data['特别约定'] else 'unknown',
        'seal':{'present':True if data['保险人签章'] or data['是否红章']=='是' else None,'text':data['保险人签章']}}
    review=copy.deepcopy(reading);review['fields']=fields
    for label in ('是否红章','车船费合计','车船当年应缴金额'):
        if data[label]:review['extra_fields'].append({'key':label,'label_original':label,'value_original':data[label]})
    names=[v.strip() for v in re.split('[；;]',data['承保险种']) if v.strip()]
    premiums=[v.strip() for v in re.split('[；;]',data['保险费'])]
    for i,name in enumerate(names):
        attrs=[]
        if len(premiums)==len(names) and premiums[i]:
            attrs.append({'key':'insurance_premium','label_original':'保险费','value_original':premiums[i]})
        review['insurance_items'].append({'name':name,'category':'unknown','raw_text':name,'attributes':attrs})
    for label,part in [('机动车损失保险','损失保险'),('机动车第三责任保险','第三者责任保险')]:
        if not data[label]:continue
        matches=[name for name in names if part in name and not name.startswith('附加')]
        name=matches[0] if len(matches)==1 else ('机动车第三者责任保险' if part=='第三者责任保险' else label)
        item=next((i for i in review['insurance_items'] if i['name']==name),None)
        if item is None:
            item={'name':name,'category':'main','raw_text':data[label],'attributes':[]}
            review['insurance_items'].append(item)
        item['attributes'].append({'key':'insurance_amount','label_original':'保险金额/责任限额','value_original':data[label]})
    containers=[{'key':label,'label_original':label,'value_original':data[label]}
                for label in ('承保险种','保险费') if data[label]]
    return {'reading':reading,'verification_reading':review,'primary_fields':dict(data),'primary_container_views':containers,
        'schema_label_fields':list(definitions),'wire_format':'direct24_candidates_v1',
        'visual_regions':[],'agreement_regions':[],'decoder_warnings':[]}


def select_pages(pipeline):
    """Same first-policy selection as direct mode; conflicting policies stay separate."""
    entries=sorted(pipeline.readings,key=lambda e:e['source_page'])
    primary=next((e for e in entries if e.get('primary_fields',{}).get('保险单号') or
                  '商业' in e.get('primary_fields',{}).get('保单名称','')),None)
    selected=[];excluded=[]
    for entry in entries:
        data=entry.get('primary_fields',{})
        allowed=primary is not None
        if primary:
            for label in ('保险单号','车架号'):
                a,b=primary['primary_fields'][label],data.get(label,'')
                if a and b and canonical_identity(a)!=canonical_identity(b):allowed=False
        entry['primary_eligible']=allowed
        (selected if allowed else excluded).append(entry['asset_id'])
    for target in pipeline.targets:
        if target['asset_id'] in excluded:
            target.update(status='not_checked',projection_eligible=False,reason='different_or_unidentified_policy')
    pipeline.metrics['primary_selection']={'selected':selected,'excluded':excluded,
        'primary_asset_id':primary['asset_id'] if primary else None}


def assembly_readings(pipeline):
    readings=[];seal_texts=set()
    for entry in sorted(pipeline.readings,key=lambda e:e['source_page']):
        if not entry.get('primary_eligible'):continue
        entry=copy.deepcopy(entry)
        text=entry['reading']['seal']['text'];identity=canonical_identity(text)
        if identity in seal_texts:entry['reading']['seal']['text']=''
        if text:seal_texts.add(identity)
        readings.append(entry)
    return readings


def seed(pipeline,payload):
    """Retain direct values as reviewable candidates with value-only visual evidence."""
    definitions=pipeline.definitions
    merged={};conflicts=[];count=0
    for entry in sorted(pipeline.readings,key=lambda e:e['source_page']):
        if not entry.get('primary_eligible'):continue
        asset=pipeline.tools._asset(entry['asset_id']);meta=source_metadata(asset)
        review=entry['verification_reading']
        def observation(key,value,label=''):
            nonlocal count
            count+=1;ident=f'primary_{entry["evidence_id"]}_{count}'
            payload['evidence'].append({'evidence_id':ident,'evidence_type':'image_review','page_number':asset['source_page'],
                'text':value,'source_model':'qwen','source_run_id':entry['evidence_id'],'reading_order':count,
                'region_id':asset['asset_id'],'asset_id':asset['path'],'verification_status':'model_reading'})
            refs=[{'evidence_id':ident,'role':'value','text_span':{'start':0,'end':len(value)},'text_exact':value}]
            return {'observation_id':ident,'key':key,'label_original':label,'value_original':value,'value_status':'present',
                'processing_status':'needs_review','evidence_refs':refs,'issues':['primary_model_candidate_not_independent_consensus',
                    'field_identity_is_schema_metadata'],**meta}
        for field in review['fields']:
            key,value=field['key'],field['value_original'];d=definitions[key]
            observed=observation(key,value);payload['observations'].append(observed)
            if key in merged:
                if canonical_identity(merged[key])!=canonical_identity(value):conflicts.append({'key':key,'page':asset['source_page']})
                continue
            merged[key]=value
            slot=next((s for s in payload['standard_fields'] if s['key']==key),None)
            if slot is None:
                slot={'key':key,'label':d.label,'ordinal':d.ordinal,'group_id':d.group_id,'core':False}
                payload['standard_fields'].append(slot)
            slot.update(value=value,value_original=value,value_normalized=None,value_status='present',processing_status='needs_review',
                evidence_refs=observed['evidence_refs'],source_observation_ids=[observed['observation_id']],issues=list(observed['issues']))
        for extra in [*review['extra_fields'],*entry.get('primary_container_views',[])]:
            key,value=extra['key'],extra['value_original']
            old=next((e for e in payload['extra_fields'] if e.get('key')==key),None)
            if old:
                if key=='是否红章' and value=='是':
                    payload['extra_fields'].remove(old)
                else:continue
            payload['extra_fields'].append(observation(key,value,extra['label_original']))
        for item in review['insurance_items']:
            if any(i['name']==item['name'] for i in payload['insurance_items']):continue
            observed=[observation(attr['key'],attr['value_original']) for attr in item['attributes']]
            payload['insurance_items'].append({'item_id':f'primary_item_{entry["evidence_id"]}_{len(payload["insurance_items"])}',
                'name':item['name'],'category':item['category'],
                'raw_text':item['raw_text'],'attributes':observed,'evidence_refs':[r for o in observed for r in o['evidence_refs']],
                'issues':['primary_item_name_requires_source_verification'],**meta})
    payload['assessments']['primary_reading']={'protocol':'direct24_candidates_v1','retained_standard_fields':len(merged),
        'conflicts':conflicts,'notice':'Candidate values are retained. Schema field names are not observed printed labels.'}
    payload['warnings']=sorted(set(payload['warnings'])|{'primary_candidates_require_independent_verification'})
    return payload
