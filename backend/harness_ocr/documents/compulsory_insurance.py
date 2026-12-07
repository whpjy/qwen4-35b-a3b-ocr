"""Compulsory motor policies over the existing V2 providers and evidence checks."""
from datetime import datetime, timedelta, timezone, date
from decimal import Decimal
import json
import re
import time
from typing import Literal
from pydantic import Field, model_validator
from .schemas import StrictModel, ModelField, EvidenceRef, FieldResult
from .schemas_fixed import FixedField
from .field_schemas import FieldGroup
from .fixed_fields import fixed_slots
from .evidence import canonical_label, chunk_rows, geometric_rows, merge_long_text_parts, referenced_text
from .validation import validate_fields
from .commercial_insurance import grounded, raw_evidence, amount, SealReading
from .registration import visual_evidence

CN = timezone(timedelta(hours=8))
LIMIT_KEYS = ('liability_death_disability_limit','no_liability_death_disability_limit',
    'liability_medical_limit','no_liability_medical_limit','liability_property_limit','no_liability_property_limit')


def parse_time(raw):
    """Keep original precision; 24:00 is next-day midnight, never 24:01."""
    text=raw.strip()
    match=re.fullmatch(r'(\d{4})[-年/.](\d{1,2})[-月/.](\d{1,2})日?(?:[ T]*([0-9]{1,2})(?:[:时]([0-9]{1,2}))?(?:[:分]([0-9]{1,2}))?[秒分时]?)?',text)
    if match:
        y,m,d,h,minute,second=match.groups()
        try:
            day=datetime(int(y),int(m),int(d),tzinfo=CN)
            if h is None: return day,'date'
            hour=int(h);minute=int(minute or 0);second=int(second or 0)
            if hour==24:
                return (day+timedelta(days=1),'time') if minute==second==0 else (None,None)
            return day.replace(hour=hour,minute=minute,second=second),'time'
        except ValueError: return None,None
    try:
        value=datetime.fromisoformat(text.replace('Z','+00:00'))
        if 'T' not in text and ' ' not in text: return None,None
        return value.replace(tzinfo=CN) if value.tzinfo is None else value,'time'
    except ValueError: return None,None


class LiabilityStandard(StrictModel):
    name: str = Field(min_length=1)
    effective_from: str
    effective_to: str | None
    applicability_basis: Literal['insurance_start_time','verification_time']
    comparison: Literal['exact','minimum']
    limits: dict[str,str]

    @model_validator(mode='after')
    def valid(self):
        start=date.fromisoformat(self.effective_from)
        if self.effective_to and date.fromisoformat(self.effective_to)<start: raise ValueError('Reversed standard dates')
        if set(self.limits)!=set(LIMIT_KEYS): raise ValueError('Configure all six liability limits')
        if any(amount(v) is None or amount(v)<0 for v in self.limits.values()): raise ValueError('Invalid configured limit')
        return self


def validate_options(verification_time,standards):
    if verification_time is not None:
        value=datetime.fromisoformat(verification_time.replace('Z','+00:00'))
        if value.tzinfo is None or ('T' not in verification_time and ' ' not in verification_time):
            raise ValueError('verification_time requires an explicit time and UTC offset')
    return [LiabilityStandard.model_validate(s,strict=True) for s in (standards or [])]


class CompulsoryReading(ModelField):
    context_text: str = ''
    context_refs: list[EvidenceRef] = Field(default_factory=list)


class PolicyRegion(StrictModel):
    detected_document_type: Literal['compulsory_insurance','commercial_insurance','accident_insurance','unknown','other']
    kind: Literal['policy','continuation','terms','mark','other'] = 'policy'
    region_key: str = 'full_page'
    region_bbox: list[float] | None = Field(default=None,min_length=4,max_length=4)
    type_text: str = ''
    type_refs: list[EvidenceRef] = Field(default_factory=list)
    policy_reference: str = ''
    reference_refs: list[EvidenceRef] = Field(default_factory=list)
    fields: list[CompulsoryReading] = Field(default_factory=list)
    seal: SealReading = Field(default_factory=SealReading)


class CompulsoryAnswer(StrictModel):
    regions: list[PolicyRegion] = Field(default_factory=list)


class CompulsoryField(FixedField):
    # Competing readings live inside the affected field, not a second output module.
    candidates: list[FieldResult] = Field(default_factory=list)


class CompulsoryGroup(FieldGroup):
    fields: list[CompulsoryField]


class CompulsoryPolicy(StrictModel):
    field_groups: list[CompulsoryGroup]
    assessments: dict[str,object]


class CompulsoryResult(StrictModel):
    schema_version: Literal['2.2'] = '2.2'
    task_id: str
    policies: list[CompulsoryPolicy]
    assessments: dict[str,object]

    def public(self,include_evidence):
        result=self.model_copy(deep=True)
        if not include_evidence:
            for policy in result.policies:
                for group in policy.field_groups:
                    for field in group.fields:
                        field.evidence_refs=[];field.corroborating_evidence_refs=[]
                        for candidate in field.candidates:
                            candidate.evidence_refs=[];candidate.corroborating_evidence_refs=[]
        return result


def _is_compulsory(text):
    text=re.sub(r'\s+','',text)
    if re.search(r'条款|标志|投保单',text): return False
    return bool(re.search(r'机动车交通事故责任强制保险(?:保险)?(?:单|电子保单|保单)|交强险(?:保险)?(?:单|保单|续页)',text))


def _number(text):
    value=re.sub(r'\s+','',text)
    return value if re.fullmatch(r'[A-Za-z0-9-]{4,}',value) else ''


def _inside(refs,box,registry):
    if not box: return False
    x0,y0,x1,y1=box
    return all(registry[r.evidence_id].bbox is not None and
        x0<=(registry[r.evidence_id].bbox[0]+registry[r.evidence_id].bbox[2])/2<=x1 and
        y0<=(registry[r.evidence_id].bbox[1]+registry[r.evidence_id].bbox[3])/2<=y1 for r in refs)


def _read_field(reading,definition,schema,info,run,model,blocks,images,evidence):
    """Reuse exact label/value checks; a table header needs independent evidence."""
    if reading.value_status=='not_present':
        if not images or reading.label_original or reading.value_original or reading.evidence_refs:
            raise ValueError('Absence requires an empty image-reviewed claim')
        if reading.reviewed_page_numbers!=[info['image_index']]: raise ValueError('Wrong reviewed page')
        if any(canonical_label(b.text).startswith(canonical_label(label)) for b in blocks for label in [definition.label,*definition.aliases]):
            raise ValueError('OCR contradicts absence')
        return FieldResult(field_id='',canonical_key=reading.key,label_original='',value_original='',value_status='not_present',
            extraction_status='supported',page_numbers=[info['image_index']])
    uncertain=reading.value_status=='uncertain'
    if uncertain:
        if not reading.value_original: raise ValueError('No observed reading')
        reading=reading.model_copy(update={'value_status':'present'})
    table_label=canonical_label(reading.label_original)
    expected={'death':'死亡伤残赔偿限额','medical':'医疗费用赔偿限额','property':'财产损失赔偿限额'}
    table=reading.key in LIMIT_KEYS and table_label in expected.values()
    if table:
        correct=next(label for word,label in expected.items() if word in reading.key)
        if table_label!=correct: raise ValueError('Wrong liability row')
        context=re.sub(r'\s+','',reading.context_text)
        no_fault=bool(re.search(r'无责|无责任',context))
        with_fault=bool(re.search(r'有责|有责任',context))
        if no_fault==with_fault or no_fault!=reading.key.startswith('no_liability_'):
            raise ValueError('Liability column is unverified')
        refs=raw_evidence(reading.context_text,reading.context_refs,info,run,model,blocks,images,evidence,'liability_header')
        definition=definition.model_copy(update={'aliases':[*definition.aliases,reading.label_original]})
    field=grounded(reading,info,run,model,blocks,images,evidence,definition,schema)
    if table:
        registry={e.evidence_id:e for e in evidence}
        values=[registry[r.evidence_id] for r in field.evidence_refs if r.role=='value']
        headers=[registry[r.evidence_id] for r in refs]
        if not images and not all(any(h.bbox and v.bbox and h.bbox[1]<=v.bbox[1] and
            min(h.bbox[2],v.bbox[2])>max(h.bbox[0],v.bbox[0]) for h in headers) for v in values):
            field.extraction_status='uncertain';field.validation_issues.append('liability_column_geometry_unverified')
        for value_ref in (r for r in field.evidence_refs if r.role=='value'):
            for header_ref in refs:
                if header_ref.evidence_id!=value_ref.evidence_id: continue
                between=registry[value_ref.evidence_id].text[header_ref.text_span.end:value_ref.text_span.start]
                opposite=r'有责|有责任' if no_fault else r'无责|无责任'
                if header_ref.text_span.end>value_ref.text_span.start or re.search(opposite,between):
                    field.extraction_status='uncertain';field.validation_issues.append('liability_column_order_unverified')
        field.corroborating_evidence_refs.extend(refs)
    if uncertain or reading.value_status=='unreadable':
        field.extraction_status='uncertain';field.validation_issues.append('reading_requires_review')
    return field


def _validate_policy_fields(fields):
    validate_fields(fields)
    aliases={'signing_date':'issue_date','registration_date':'initial_registration_date',
        'approved_load':'rated_load_mass','curb_weight':'curb_mass'}
    money_keys={*LIMIT_KEYS,'total_premium','premium_excluding_tax','vat_amount','relief_fund_amount',
        'current_vehicle_vessel_tax','previous_tax_arrears','tax_late_fee','total_vehicle_vessel_tax'}
    for field in fields:
        if field.value_status!='present': continue
        key=field.canonical_key
        if key in aliases:
            checked=field.model_copy(deep=True,update={'canonical_key':aliases[key]})
            validate_fields([checked]);field.value_normalized=checked.value_normalized
            field.extraction_status=checked.extraction_status
            field.validation_issues=list(dict.fromkeys(issue.replace(aliases[key],key) for issue in checked.validation_issues))
        invalid=False
        if key in money_keys:
            parsed=amount(field.value_original)
            invalid=parsed is None or parsed<0
            if not invalid: field.value_normalized=format(parsed,'f')
        elif key in {'insurance_start_time','insurance_end_time'}:
            parsed,precision=parse_time(field.value_original)
            invalid=parsed is None
            if parsed: field.value_normalized=parsed.isoformat() if precision=='time' else parsed.date().isoformat()
        if invalid:
            field.extraction_status='uncertain'
            field.validation_issues=list(dict.fromkeys([*field.validation_issues,f'{key}_format_unverified']))


def _checks(slots,seal_values,verification_time,standards,partial):
    by={s.key:s for s in slots}
    def trusted(key):
        f=by[key]
        return f.value_original if f.processing_status=='resolved' and f.value_status=='present' else None
    def number(key):
        raw=trusted(key);return amount(raw) if raw is not None else None
    start,sp=parse_time(trusted('insurance_start_time') or '')
    end,ep=parse_time(trusted('insurance_end_time') or '')
    reference=None
    if verification_time: reference=datetime.fromisoformat(verification_time.replace('Z','+00:00'))
    period='pending_review'
    if start and end:
        if start>end or (start==end and sp==ep=='time'): period='inconsistent'
        elif start<end: period='consistent'
    validity={'status':'not_configured','reason':'verification_time_not_supplied'}
    if reference:
        state='pending_review'
        if period=='consistent' and sp==ep=='time':
            state='not_yet_effective' if reference<start else 'expired' if reference>=end else 'valid'
        validity={'status':state,'verification_time':verification_time,'policy_timezone':'Asia/Shanghai','end_boundary':'exclusive'}
    def sum_check(total,parts):
        values=[number(k) for k in [total,*parts]]
        if any(v is None for v in values): return {'status':'not_checked','reason':'missing_unreliable_or_conflicting_amount'}
        return {'status':'consistent' if abs(values[0]-sum(values[1:],Decimal(0)))<=Decimal('0.01') else 'inconsistent'}
    missing=[k for k in LIMIT_KEYS if number(k) is None]
    limits={'status':'not_configured'}
    if standards:
        applicable=[]
        for s in standards:
            basis=start if s.applicability_basis=='insurance_start_time' else reference
            if basis and date.fromisoformat(s.effective_from)<=basis.astimezone(CN).date() and (
                not s.effective_to or basis.astimezone(CN).date()<=date.fromisoformat(s.effective_to)):
                applicable.append(s)
        if len(applicable)!=1: limits={'status':'pending_review','reason':'no_unique_applicable_standard'}
        elif missing: limits={'status':'pending_review','reason':'unreliable_or_incomplete_limits','standard':applicable[0].name}
        else:
            s=applicable[0]
            ok=all(number(k)==amount(s.limits[k]) if s.comparison=='exact' else number(k)>=amount(s.limits[k]) for k in LIMIT_KEYS)
            limits={'status':'compliant' if ok else 'non_compliant','standard':s.name,'applicability_basis':s.applicability_basis}
    present=None
    if any(s.present is True for s in seal_values): present=True
    elif seal_values and all(s.present is False for s in seal_values): present=False
    seal_text=trusted('insurer_seal')
    names=[trusted('insurer_name'),trusted('insurance_company')]
    matched=[]
    def normalize(raw): return re.sub(r'[\s\W_]','',raw)
    for name in names:
        if name and seal_text and len(normalize(name))>=4 and normalize(name) in normalize(seal_text): matched.append(name)
    required_name=trusted('insurer_name') or trusted('insurance_company')
    organization_ok=present is True and required_name is not None and required_name in matched
    seal_check={'status':'consistent' if organization_ok else 'pending_review','matched_names':matched,
                'reason':'literal_name_supported' if organization_ok else 'insufficient_evidence_for_organization_match'}
    agreement=by['special_agreements']
    agreement_text=trusted('special_agreements')
    explicit_none=agreement_text is not None and bool(re.fullmatch(r'(?:无(?:其他)?特别约定|无|不适用)[。.]?',re.sub(r'\s+','',agreement_text)))
    has_agreement=False if explicit_none else True if agreement_text else False if agreement.processing_status=='resolved' and agreement.value_status in {'not_present','blank','dash'} else None
    checks={'is_compulsory_policy':{'status':'confirmed','value':True},
        'insurance_period':{'status':period,'policy_timezone':'Asia/Shanghai'},'policy_validity':validity,
        'liability_limits_completeness':{'status':'incomplete' if missing else 'complete','unresolved_keys':missing},
        'liability_standard':limits,
        'premium_tax_consistency':sum_check('total_premium',['premium_excluding_tax','vat_amount']),
        'vehicle_vessel_tax_consistency':sum_check('total_vehicle_vessel_tax',['current_vehicle_vessel_tax','previous_tax_arrears','tax_late_fee']),
        'insurer_seal_presence':{'value':present,'status':'model_reading' if present is not None else 'pending_review'},
        'seal_organization_consistency':seal_check,'special_agreements_presence':{'value':has_agreement,
            'content_status':'explicit_none' if explicit_none else 'attachment_required_or_unverified' if agreement_text and re.search(r'详见.*附件|另附|见附件',agreement_text) else 'not_proven'},
        'processing':{'status':'incomplete' if partial else 'completed_with_warnings' if any(s.processing_status=='needs_review' for s in slots) else 'completed',
            'unresolved_keys':[s.key for s in slots if s.processing_status!='resolved'],'page_completeness':'not_proven'}}
    if checks['processing']['status']=='completed' and any(checks[key]['status']=='inconsistent' for key in
            ('insurance_period','premium_tax_consistency','vehicle_vessel_tax_consistency')):
        checks['processing']['status']='completed_with_warnings'
    return checks
