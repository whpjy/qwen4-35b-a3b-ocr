"""Commercial-policy facts, dynamic rows and explicit customer-rule assessment."""
from decimal import Decimal,InvalidOperation
import re
import time
from typing import Literal
from pydantic import Field
from .schemas import StrictModel,ModelField,EvidenceRef,TextSpan,DocumentInfo,Evidence
from .field_schemas import FieldDefinition,FieldGroup
from .evidence import assemble_field,canonical_label,chunk_rows,geometric_rows,merge_long_text_parts,referenced_text
from .fixed_fields import fixed_slots
from .validation import validate_fields
from .registration import checked_refs,visual_evidence,source_metadata
from .labels import canonical_identity,compatible,schema_compatible

CORE_KEYS={'insured_name','insurance_start_time','insurance_end_time','vin','engine_number',
           'total_premium','has_insurer_seal','insurer_seal_text'}
SEAL_KEYS={'has_insurer_seal','insurer_seal_text'}


class BusinessReading(ModelField):
    key: str = ''


class InsuranceItemReading(StrictModel):
    name: str
    raw_text: str
    category: Literal['main','additional','service','unknown'] = 'unknown'
    attributes: list[BusinessReading] = Field(default_factory=list)
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)


class AgreementReading(StrictModel):
    title: str = '特别约定'
    text: str
    kind: Literal['policy_text','attachment','reference_only'] = 'policy_text'
    attachment_reference: str = ''
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)


class SealReading(StrictModel):
    present: bool | None = None
    text: str = ''


class CommercialAnswer(StrictModel):
    detected_document_type: Literal['commercial_insurance','unknown','other']
    page_role: Literal['policy','special_agreement_attachment','unknown'] = 'unknown'
    attachment_title: str = ''
    fields: list[ModelField] = Field(default_factory=list)
    insurance_items: list[InsuranceItemReading] = Field(default_factory=list)
    extra_fields: list[BusinessReading] = Field(default_factory=list)
    special_agreements: list[AgreementReading] = Field(default_factory=list)
    special_agreements_status: Literal['present','absent','unknown'] = 'unknown'
    seal: SealReading = Field(default_factory=SealReading)


class PolicyObservation(StrictModel):
    observation_id: str
    key: str | None = None
    label_original: str
    value_original: str
    value_status: str
    processing_status: Literal['resolved','needs_review']
    evidence_refs: list[EvidenceRef]
    source_file: str
    source_file_index: int
    source_image_index: int
    image_index: int
    issues: list[str] = Field(default_factory=list)


class PolicyField(StrictModel):
    key: str
    label: str
    ordinal: int
    group_id: str | None
    core: bool
    value: str | bool | None
    value_original: str = ''
    value_normalized: str | None = None
    value_status: str
    processing_status: str
    source_observation_ids: list[str]
    evidence_refs: list[EvidenceRef]
    issues: list[str] = Field(default_factory=list)


class InsuranceItem(StrictModel):
    item_id: str
    name: str
    category: Literal['main','additional','service','unknown']
    raw_text: str
    attributes: list[PolicyObservation]
    evidence_refs: list[EvidenceRef]
    source_file: str
    source_file_index: int
    source_image_index: int
    image_index: int
    issues: list[str] = Field(default_factory=list)


class AgreementFragment(StrictModel):
    title: str
    text: str
    kind: Literal['policy_text','attachment','reference_only']
    attachment_reference: str
    evidence_refs: list[EvidenceRef]
    source_file: str
    source_file_index: int
    source_image_index: int
    image_index: int
    issues: list[str] = Field(default_factory=list)


class SealObservation(StrictModel):
    present: bool | None
    text: str
    source_file: str
    source_file_index: int
    source_image_index: int
    image_index: int
    evidence_refs: list[EvidenceRef]
    verification_status: Literal['model_reading'] = 'model_reading'


class CommercialInsuranceResult(StrictModel):
    schema_version: Literal['2.2'] = '2.2'
    task_id: str
    filename: str
    material_schema_id: str
    document: DocumentInfo
    standard_dictionary_size: Literal[46] = 46
    standard_fields: list[PolicyField]
    field_groups: list[FieldGroup]
    insurance_items: list[InsuranceItem]
    extra_fields: list[PolicyObservation]
    observations: list[PolicyObservation]
    special_agreements: dict[str,object]
    seal_information: dict[str,object]
    assessments: dict[str,object]
    evidence: list[Evidence]
    model_runs: list[dict[str,object]]
    warnings: list[str]


def excluded_label(label):
    return bool(re.search(r'二维码|QR\s*code',label,re.I))


def grounded(reading,info,run_id,model,blocks,images,evidence,definition=None,schema=None):
    """Return one immutable-source observation; never manufacture OCR references."""
    registry={b.evidence_id:b for b in evidence}
    label=reading.label_original
    if not label or excluded_label(label): raise ValueError('Invalid or excluded label')
    if reading.value_status in {'not_present','uncertain'}: raise ValueError('Not an observed business field')
    if reading.evidence_refs:
        refs=checked_refs(reading.evidence_refs,registry,info['image_index'])
        if any(r.evidence_id not in {b.evidence_id for b in blocks} for r in refs):
            raise ValueError('Reference not supplied in this OCR chunk')
    else:
        if not images: raise ValueError('Visual evidence requires page image')
        text=label+'\n'+reading.value_original
        ref=visual_evidence(text,info,run_id,model,evidence,'policy_field')
        refs=[ref.model_copy(update={'role':'label','text_span':type(ref.text_span)(start=0,end=len(label))})]
        if reading.value_original:
            refs.append(ref.model_copy(update={'text_span':type(ref.text_span)(start=len(label)+1,end=len(text))}))
        registry={b.evidence_id:b for b in evidence}
    item=reading.model_copy(update={'evidence_refs':refs})
    if definition is None:
        definition=FieldDefinition(key=reading.key or 'unmapped',label=label,ordinal=1,long_text='约定' in label or '备注' in label)
    from ..reading_bindings import label_allowed
    contextual=bool(label_allowed(label,definition) and not schema_compatible(label,definition,schema))
    effective=definition.model_copy(update={'aliases':[*definition.aliases,label]}) if contextual else definition
    field=assemble_field(item,registry,effective,'',schema=schema)
    if contextual:
        # A declared generic label may preserve the model's observed value,
        # but does not by itself prove the business role. Verification must
        # still obtain the separately checked role context before acceptance.
        field.extraction_status='uncertain'
        field.validation_issues.append('requires_role_context_review')
    if reading.value_status in {'blank','unreadable'} and not images:
        field.extraction_status='uncertain';field.validation_issues.append('requires_image_review')
    return field


def raw_evidence(raw,refs,info,run_id,model,blocks,images,evidence,suffix):
    if not raw.strip(): raise ValueError('Empty original text')
    registry={b.evidence_id:b for b in evidence}
    if refs:
        refs=checked_refs(refs,registry,info['image_index'])
        if any(r.evidence_id not in {b.evidence_id for b in blocks} for r in refs): raise ValueError('Unprovided raw source')
        if '\n'.join(referenced_text(r,registry) for r in refs)!=raw: raise ValueError('Raw text differs from evidence')
    elif images:
        refs=[visual_evidence(raw,info,run_id,model,evidence,suffix)]
    else: raise ValueError('Original text has no evidence')
    return refs


def amount(raw):
    text=raw.replace(',','').replace('，','').strip()
    text=re.sub(r'^(?:人民币|RMB|CNY|[¥￥])\s*','',text,flags=re.I)
    match=re.fullmatch(r'(-?\d+(?:\.\d+)?)\s*(万)?\s*元?',text)
    if not match: return None
    try:
        value=Decimal(match.group(1))*(10000 if match.group(2) else 1)
        return value if value.is_finite() else None
    except InvalidOperation: return None


def coverage_assessment(items,standard=None,*,incomplete=False,mixed=False):
    from .rules import load_commercial_insurance_standard
    try: standard=standard or load_commercial_insurance_standard()
    except Exception:
        return {'status':'not_configured','reason':'customer_standard_unavailable','rules':[]}
    if not standard.customer_standard_configured:
        return {'status':'not_configured','reason':'customer_required_coverages_and_minimum_limits_not_configured','rules':[]}
    results=[]
    for rule in standard.required_coverages:
        matched=[item for item in items if any(alias in item.name for alias in rule.aliases)]
        values=[];uncertain=False
        for item in matched:
            limits=[a for a in item.attributes if canonical_label(a.label_original) in {
                '保险金额','责任限额','保险金额/责任限额','保额','赔偿限额'}]
            if (item.issues or any(marker in item.raw_text for marker in standard.shared_limit_markers)
                or len(limits)!=1 or any(a.processing_status!='resolved' or a.value_status!='present' for a in limits)):
                uncertain=True;continue
            limit=amount(limits[0].value_original)
            if limit is None: uncertain=True
            else: values.append(limit)
        if mixed:
            status='pending_review';reason='multiple_policy_numbers'
        elif not matched:
            status='pending_review' if incomplete else 'non_compliant';reason='required_coverage_not_observed'
        elif uncertain or not values or len(set(values))!=1:
            status='pending_review';reason='unreliable_conflicting_or_shared_limit'
        else:
            status='compliant' if values[0]>=rule.minimum_amount else 'non_compliant';reason='customer_configured_minimum'
        results.append({'coverage':rule.name,'status':status,'reason':reason,'minimum_amount':str(rule.minimum_amount),
                        'source_item_ids':[i.item_id for i in matched]})
    status='non_compliant' if any(r['status']=='non_compliant' for r in results) else 'pending_review' if incomplete or mixed or any(r['status']=='pending_review' for r in results) else 'compliant'
    return {'status':status,'standard_name':standard.name,'standard_version':standard.version,'rules':results}




def assemble_result(task,filename,schema,infos,fields,observations,extras,items,agreements,seals,page_checks,evidence,ocr_runs,runs,warnings):
    registry={e.evidence_id:e for e in evidence}
    fields=merge_long_text_parts(fields,registry)
    validate_fields(fields)
    slots=fixed_slots(schema,fields,registry=registry)
    policy_numbers={canonical_identity(f.value_original) for f in fields if f.canonical_key=='policy_number' and f.value_status=='present' and canonical_identity(f.value_original)}
    mixed=len(policy_numbers)>1
    type_confirmed=any(p['type']=='commercial_insurance' and p['role']=='policy' for p in page_checks)
    processed={p['image_index'] for p in page_checks}
    incomplete=(not type_confirmed or len(processed)<len(infos) or any(r['status']!='success' for r in ocr_runs) or
                any('unprocessed' in w or 'budget' in w or 'invalid_' in w or 'review_skipped' in w or 'Error' in w for w in warnings))
    visual_pages={p['image_index'] for p in page_checks if p['visual']}
    presence_values={s.present for s in seals if s.present is not None}
    seal_conflict=any(len({s.present for s in seals if s.image_index==index and s.present is not None})>1 for index in visual_pages) or any(s.present is False and s.text for s in seals)
    present=None if seal_conflict else True if True in presence_values else False if len({s.image_index for s in seals if s.present is False})==len(infos) else None
    texts=list(dict.fromkeys(s.text for s in seals if s.text))
    seal_text='\n'.join(texts)
    standard=[]
    for slot in slots:
        if slot.key in SEAL_KEYS: continue
        if slot.key not in CORE_KEYS and slot.value_status in {None,'not_present'}: continue
        observations_for_key=[o for o in observations if o.key==slot.key]
        value=slot.value_original if slot.value_status not in {None,'conflict'} else None
        issues=list(slot.issues)
        state=slot.processing_status
        if mixed: state='needs_review';issues.append('multiple_policy_numbers')
        standard.append(PolicyField(key=slot.key,label=slot.label,ordinal=slot.ordinal,group_id=slot.group_id,core=slot.key in CORE_KEYS,
            value=value,value_original=slot.value_original,value_normalized=slot.value_normalized,
            value_status=slot.value_status or 'unresolved',processing_status=state,
            source_observation_ids=[o.observation_id for o in observations_for_key],evidence_refs=slot.evidence_refs,issues=issues))
    for key,value,raw in [('has_insurer_seal',present,''),('insurer_seal_text',seal_text if texts or present is False else None,seal_text)]:
        d=next(d for d in schema.fields if d.key==key)
        resolved=(value is not None and not seal_conflict)
        standard.append(PolicyField(key=key,label=d.label,ordinal=d.ordinal,group_id=d.group_id,core=True,value=value,
            value_original=raw,value_status='conflict' if seal_conflict else 'not_present' if key=='insurer_seal_text' and present is False else 'present' if resolved else 'unreadable' if present else 'unresolved',
            processing_status='resolved' if resolved else 'needs_review' if seal_conflict or present else 'not_extracted',
            source_observation_ids=[],evidence_refs=[r for s in seals for r in s.evidence_refs],
            issues=['conflicting_seal_readings'] if seal_conflict else []))
    standard.sort(key=lambda f:f.ordinal)
    references=[f for f in agreements if f.kind=='reference_only' or f.attachment_reference or re.search(r'详见.*附件|另附|见附件',f.text)]
    attachments=[f for f in agreements if f.kind=='attachment' and not f.issues]
    has_agreement=True if agreements else False if len({p['image_index'] for p in page_checks if p['visual'] and p['agreements_status']=='absent'})==len(infos) else None
    attachment_state='incomplete' if references and not attachments else 'pending_review' if references else 'not_required'
    # With explicit reference/title correspondence and one policy, attached
    # text can establish the referenced attachment's presence; not from count.
    if references and attachments and not mixed:
        names=[f.attachment_reference for f in references]
        if all(name and any(name in a.title or name in a.text for a in attachments) for name in names): attachment_state='complete'
    if mixed: attachment_state='pending_review'
    if references and attachment_state!='complete': warnings.append('special_agreement_attachment_incomplete_or_unverified')
    assessment=coverage_assessment(items,incomplete=incomplete,mixed=mixed)
    core_missing=[f.key for f in standard if f.core and f.processing_status!='resolved']
    period={f.key:f for f in standard}
    period_status='not_checked'
    start=period.get('insurance_start_time');end=period.get('insurance_end_time')
    if start and end and start.processing_status==end.processing_status=='resolved':
        # Local import avoids the existing material-helper import cycle.
        from .compulsory_insurance import parse_time,CN
        a,ap=parse_time(start.value_original);b,bp=parse_time(end.value_original)
        if a is not None and b is not None:
            if ap!='time' or bp!='time':
                a=a.astimezone(CN).date()
                b=b.astimezone(CN).date()
            if a<b: period_status='consistent'
            elif a>b or ap==bp=='time': period_status='inconsistent'
    if mixed: warnings.append('multiple_commercial_policy_numbers_detected')
    premium_status='not_checked'
    amounts=[]
    for key in ('total_premium','premium_excluding_tax','vat_amount'):
        slot=period.get(key)
        amounts.append(amount(slot.value_original) if slot and slot.processing_status=='resolved' and slot.value_status=='present' else None)
    if all(value is not None for value in amounts):
        premium_status='consistent' if abs(amounts[0]-amounts[1]-amounts[2])<=Decimal('0.01') else 'inconsistent'
    if period_status=='inconsistent': warnings.append('insurance_period_inconsistent')
    if premium_status=='inconsistent': warnings.append('premium_tax_inconsistent')
    if any(i.issues or any(a.processing_status!='resolved' for a in i.attributes) for i in items):
        warnings.append('insurance_items_require_review')
    if any(o.processing_status!='resolved' for o in extras): warnings.append('extra_fields_require_review')
    status='incomplete' if incomplete else 'completed_with_warnings' if warnings or core_missing or mixed else 'completed'
    return CommercialInsuranceResult(task_id=task,filename=filename,material_schema_id=schema.schema_id,
        document=DocumentInfo(document_type='commercial_insurance',page_count=len(infos),document_status=status,pages=infos),
        standard_fields=standard,field_groups=schema.groups,insurance_items=items,extra_fields=extras,observations=observations,
        special_agreements={'present':has_agreement,'text':'\n'.join(f.text for f in agreements),'fragments':[f.model_dump(mode='json') for f in agreements],
            'attachment_status':attachment_state,'content_completeness':'incomplete' if attachment_state=='incomplete' else 'not_proven'},
        seal_information={'present':present,'text':seal_text,'status':'conflict' if seal_conflict else 'read' if present and texts else 'unreadable' if present else 'not_found_in_supplied_pages' if present is False else 'unknown',
            'observations':[s.model_dump(mode='json') for s in seals],'recognition_source':'qwen_image_review','verification_status':'model_reading'},
        assessments={'coverage_standard':assessment,'core_unresolved_keys':core_missing,
            'policy_identity_status':'mismatch' if mixed else 'single_number_observed' if policy_numbers else 'insufficient_evidence',
            'insurance_period':{'status':period_status},'premium_tax_consistency':{'status':premium_status},
            'extraction_audit':{'standard_output_count':len(standard),'core_output_count':len(CORE_KEYS),
                'insurance_item_count':len(items),'extra_field_count':len(extras),
                'unresolved_core_keys':core_missing,'coverage_status':'incomplete' if incomplete else 'not_proven'},
            'page_completeness':'not_proven'},
        evidence=evidence,model_runs=[*ocr_runs,*runs],warnings=sorted(set(warnings)))
