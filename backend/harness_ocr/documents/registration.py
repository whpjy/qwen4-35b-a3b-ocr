"""Registration-specific records/pages/rules over the shared OCR/Qwen pipeline."""
from datetime import date
import json
import re
import time
from typing import Literal
from pydantic import Field
from .schemas import StrictModel, ModelField, Evidence, EvidenceRef, TextSpan, FieldResult, DocumentInfo
from .schemas_fixed import FixedExtractionResult
from .evidence import assemble_field, ground_quote, referenced_text
from .fixed_fields import fixed_slots, fixed_audit
from .validation import validate_fields

RecordType=Literal['transfer','change','mortgage','mortgage_release','pledge','pledge_release',
                   'seizure','seizure_release','deregistration','other']
PageStatus=Literal['present','blank','missing','unreadable','ocr_failed']


class PageReading(StrictModel):
    actual_page_number: int | None = Field(default=None,ge=1)
    status: Literal['present','blank','unreadable'] = 'unreadable'
    page_label: str = ''
    certificate_number: str = ''
    number_status: Literal['present','not_printed','unreadable','unknown'] = 'unknown'
    number_refs: list[EvidenceRef] = Field(default_factory=list)
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)


class RecordReading(StrictModel):
    record_type: RecordType
    original_name: str
    business_fields: dict[str,str] = Field(default_factory=dict)
    registration_date: str = ''
    raw_text: str
    actual_page_number: int | None = Field(default=None,ge=1)
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)


class RegistrationAnswer(StrictModel):
    detected_document_type: Literal['registration_certificate','unknown','other']
    fields: list[ModelField] = Field(default_factory=list)
    pages: list[PageReading] = Field(default_factory=list)
    registration_records: list[RecordReading] = Field(default_factory=list)


class RegistrationRecord(StrictModel):
    record_id: str
    record_type: RecordType
    original_name: str
    business_fields: dict[str,str]
    business_field_refs: dict[str,list[EvidenceRef]]
    registration_date: str
    date_original: str
    raw_text: str
    source_file: str
    source_file_index: int
    source_image_index: int
    image_index: int
    actual_page_number: int | None
    evidence_refs: list[EvidenceRef]
    certificate_group_id: str
    needs_review: bool = True
    issues: list[str] = Field(default_factory=list)


class RegistrationPage(StrictModel):
    source_file: str | None = None
    source_file_index: int | None = None
    source_image_index: int | None = None
    image_index: int | None = None
    actual_page_number: int | None
    status: PageStatus
    visual_status: Literal['present','blank','unreadable'] | None = None
    ocr_status: Literal['success','failed','not_applicable'] = 'not_applicable'
    certificate_number: str = ''
    number_status: Literal['present','not_printed','unreadable','unknown'] = 'unknown'
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)
    number_refs: list[EvidenceRef] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)


class SameBookCheck(StrictModel):
    status: Literal['consistent','mismatch','partial_verified','insufficient_evidence','pending_review']
    compared_numbers: list[str]
    verified_image_indices: list[int]
    unverified_image_indices: list[int]
    merged_as_same_certificate: bool
    reasons: list[str]


class RegistrationResult(FixedExtractionResult):
    source_fields: list[FieldResult]
    registration_records: list[RegistrationRecord]
    registration_pages: list[RegistrationPage]
    same_book_check: SameBookCheck
    transfer_dates: list[str]
    negative_information: list[dict[str,object]]
    negative_information_status: Literal['found','not_found_in_supplied_materials','inconclusive']
    completeness_status: Literal['not_proven'] = 'not_proven'
    validation_notes: list[str]


def normalized_date(raw):
    match=re.fullmatch(r'\s*(\d{4})[-年/.](\d{1,2})[-月/.](\d{1,2})日?\s*',raw)
    if match:
        try: return date(*(int(x) for x in match.groups())).isoformat()
        except ValueError: pass
    return ''


def normalize_record_type(name):
    # Order matters: release before registration. Never trust a model enum over
    # explicit original event wording, and never infer commercial-use changes.
    text=re.sub(r'\s+','',name)
    for words,kind in [(['解除质押','解除质押备案'],'pledge_release'),(['解除抵押'],'mortgage_release'),
        (['解除查封','解封'],'seizure_release'),(['转让登记','转移登记'],'transfer'),
        (['变更登记'],'change'),(['抵押登记'],'mortgage'),(['质押备案','质押登记'],'pledge'),
        (['查封'],'seizure'),(['注销'],'deregistration')]:
        if any(word in text for word in words): return kind
    return 'other'


def source_metadata(info):
    return {key:info[key] for key in ('source_file','source_file_index','source_image_index','image_index')}


def checked_refs(refs,registry,image_index):
    output=[]
    for ref in refs:
        ref=ground_quote(ref,registry)
        if ref.evidence_id not in registry or registry[ref.evidence_id].page_number!=image_index:
            raise ValueError('Reference belongs to another input image')
        referenced_text(ref,registry)
        output.append(ref)
    return output


def visual_evidence(text,info,run_id,model,evidence,suffix):
    identity=f"reg_{run_id}_{info['image_index']}_{suffix}_{len(evidence)}"
    block=Evidence(evidence_id=identity,evidence_type='image_review',page_number=info['image_index'],
        text=text,source_model=model,source_run_id=run_id,reading_order=len(evidence),
        region_id=f"p{info['image_index']}_full_page",asset_id=info['asset_id'])
    evidence.append(block)
    return EvidenceRef(evidence_id=identity,role='value',text_span=TextSpan(start=0,end=len(text)))


def same_book(pages,infos):
    numbers=sorted({p.certificate_number for p in pages if p.number_status=='present' and p.certificate_number})
    verified=[];unverified=[];pending=False
    for info in infos:
        rows=[p for p in pages if p.image_index==info['image_index']]
        if rows and all(p.actual_page_number is not None and p.status in {'present','blank'} and
                p.number_status in {'present','not_printed'} and not p.issues for p in rows):
            verified.append(info['image_index'])
        else:
            unverified.append(info['image_index'])
        pending=pending or any(p.issues for p in rows)
    if len(numbers)>1:
        status='mismatch';reasons=['Conflicting independently read certificate numbers; cross-image aggregation blocked']
    elif pending:
        status='pending_review';reasons=['Page or number evidence requires review']
    elif not numbers:
        status='insufficient_evidence';reasons=['No independently readable certificate number; normal unnumbered pages are not a mismatch']
    elif unverified:
        status='partial_verified';reasons=['Numbers agree only on the verified subset of supplied images']
    else:
        status='consistent';reasons=['All supplied image readings are verified; numbered pages agree, unnumbered pages excluded from comparison']
    return SameBookCheck(status=status,compared_numbers=numbers,verified_image_indices=verified,
        unverified_image_indices=unverified,merged_as_same_certificate=status=='consistent',reasons=reasons)




def missing_page_gaps(readings,check,*,max_missing_pages=40,validation_notes=None):
    """Infer bounded gaps only; an unseen beginning/end is not a missing page."""
    groups=[readings] if check.status=='consistent' else [
        [p for p in readings if p.image_index==image] for image in {p.image_index for p in readings}]
    missing=[]
    for pages in groups:
        # An unidentified or failed page may be the apparent gap itself.
        if any(p.actual_page_number is None or p.status in {'unreadable','ocr_failed'} or p.issues for p in pages):
            continue
        anchors={p.actual_page_number:p for p in pages if p.status in {'present','blank'} and p.evidence_refs}
        numbers=sorted(anchors)
        for left,right in zip(numbers,numbers[1:]):
            if len(missing)+right-left-1>max_missing_pages:
                if validation_notes is not None:
                    validation_notes.append(f'Page continuity gap {left}-{right} exceeds inferred-page budget; manual review required')
                continue
            # Labels are source evidence; inferred pages are explicitly not
            # observed and never acquire fabricated original page text.
            for number in range(left+1,right):
                missing.append(RegistrationPage(actual_page_number=number,status='missing',
                    evidence_refs=[*anchors[left].evidence_refs,*anchors[right].evidence_refs],
                    issues=[f'not_observed_between_verified_pages:{left}-{right}',
                            'internal_gap_may_be_unuploaded_requires_review']))
    return missing


def aggregate_registration(task_id,filename,schema,infos,readings,records,observations,evidence,ocr_runs,model_runs,warnings,confirmed,*,max_missing_pages=40):
    """Only document-level rules; do not fuse records from conflicting books."""
    registry={b.evidence_id:b for b in evidence}
    # Duplicate printed page numbers can mean repeated uploads or different books.
    for image in {p.image_index for p in readings}:
        rows=[p for p in readings if p.image_index==image and p.actual_page_number is not None]
        for p in rows:
            if sum(q.actual_page_number==p.actual_page_number for q in rows)>1:
                p.issues.append('duplicate_printed_page_in_image')
    check=same_book(readings,infos)
    isolated=check.status=='mismatch'
    if isolated:
        warnings.append('certificate_number_mismatch_records_isolated_by_source')
    for record in records:
        record.certificate_group_id='verified_certificate' if check.status=='consistent' else f'image_{record.image_index}'
    selected=[] if isolated else [f.model_copy(deep=True) for f in observations]
    if not isolated:
        for p in readings:
            if p.certificate_number:
                selected.append(FieldResult(field_id='',canonical_key='certificate_number',label_original='机动车登记证书编号',
                    value_original=p.certificate_number,value_status='present',extraction_status='uncertain' if p.issues else 'supported',
                    evidence_refs=p.number_refs,page_numbers=[p.image_index],validation_issues=list(p.issues)))
    dates=sorted({r.registration_date for r in records if r.record_type=='transfer' and r.registration_date and not r.issues}) if check.status=='consistent' else []
    if dates:
        selected.append(FieldResult(field_id='',canonical_key='transfer_dates',label_original='过户日期',
            value_original=json.dumps(dates,ensure_ascii=False),value_status='present',extraction_status='supported',
            evidence_refs=[ref for r in records if r.record_type=='transfer' for ref in r.evidence_refs],page_numbers=sorted({r.image_index for r in records if r.record_type=='transfer'})))
    # Current plate/color may be derived only from dated, source-grounded records
    # when all supplied images belong to the verified same certificate.
    if check.status=='consistent':
        for key in ('license_plate','vehicle_color'):
            updates=[r for r in records if key in r.business_fields and r.business_fields[key] and r.registration_date and not r.issues]
            if updates:
                latest=max(r.registration_date for r in updates);current=[r for r in updates if r.registration_date==latest]
                selected=[f for f in selected if f.canonical_key!=key]
                for r in current:
                    selected.append(FieldResult(field_id='',canonical_key=key,label_original=next(d.label for d in schema.fields if d.key==key),
                        value_original=r.business_fields[key],value_status='present',extraction_status='supported',
                        evidence_refs=r.business_field_refs[key],page_numbers=[r.image_index]))
    for i,f in enumerate(selected,1): f.field_id=f'field_{i}'
    warnings.extend(validate_fields(selected))
    slots=fixed_slots(schema,selected,registry=registry)
    if isolated:
        for f in slots:
            f.value_original='';f.value_status='conflict';f.processing_status='needs_review';f.issues=['cross_book_aggregation_blocked']
    else:
        # With unverified images, present values remain provisional, not silently
        # attributed to a single book.
        if check.status!='consistent':
            for f in slots:
                if f.processing_status=='resolved':
                    f.processing_status='needs_review';f.issues.append('same_book_not_fully_verified')
    gap_notes=[]
    inventory=[*readings,*missing_page_gaps(readings,check,max_missing_pages=max_missing_pages,validation_notes=gap_notes)]
    negatives=[]
    for r in records:
        text=re.sub(r'\s+','',r.raw_text)
        kinds=[]
        if ('营转非' in text and not re.search(r'(未|无|不涉及)营转非|营转非[:：]?(否|无|未|不)',text)) or re.search(r'营运(?:变更为|转为|转|→)非营运',text):
            kinds.append('commercial_to_noncommercial')
        if '解除查封' in text or r.record_type=='seizure_release': kinds.append('seizure_release')
        elif '查封' in text or r.record_type=='seizure': kinds.append('seizure')
        for kind in kinds:
            negatives.append({'type':kind,'record_id':r.record_id,'original_text':r.raw_text,
                'registration_date':r.registration_date,'status':'release_record' if kind=='seizure_release' else 'observed_record_current_status_not_proven',
                **{k:getattr(r,k) for k in ('source_file','source_file_index','source_image_index','image_index','actual_page_number','certificate_group_id')},
                'needs_review':True,'issues':list(r.issues),
                'evidence_refs':[ref.model_dump(mode='json') for ref in r.evidence_refs]})
    issues=[issue for p in readings for issue in p.issues]
    incomplete=bool(issues) or bool(gap_notes) or len(confirmed)<len(infos) or any(r['status']!='success' for r in ocr_runs) or any(
        p.status=='unreadable' for p in readings)
    audit=fixed_audit(slots)
    notes=list(check.reasons)+['Missing pages are not blank pages and do not impose a complete-upload requirement',
        'No observed negative event is not evidence that the vehicle has no negative history',
        'Page and visual readings are model evidence, not independent human verification']
    notes.extend(sorted(set(issues)))
    notes.extend(gap_notes)
    if any(r.issues for r in records): warnings.append('registration_records_require_review')
    status='incomplete' if incomplete else 'completed_with_warnings'
    return RegistrationResult(task_id=task_id,filename=filename,material_schema_id=schema.schema_id,
        document=DocumentInfo(document_type=schema.document_type,page_count=len(infos),pages=infos,document_status=status),
        fixed_fields=slots,field_groups=schema.groups,fixed_field_audit=audit,fields=selected,evidence=evidence,source_fields=observations,
        warnings=sorted(set(warnings)),model_runs=[*ocr_runs,*model_runs],registration_records=records,
        registration_pages=inventory,same_book_check=check,transfer_dates=dates,negative_information=negatives,
        # No bounded gap does not prove that later registration pages were
        # supplied. Keep the existing conservative negative-history judgment.
        negative_information_status='found' if negatives else 'inconclusive',
        validation_notes=notes)
