"""Assemble fixed positions by the validated model key, without remapping."""
import re
from .schemas_fixed import FixedValue, FixedField, FixedAudit

def observed_status(field):
    if field.value_original and re.fullmatch(r"[\s\-—–－﹣]+",field.value_original):
        return "dash"
    return field.value_status

def _value(definition, candidates, incomplete, registry):
    out = FixedValue(key=definition.key, label=definition.label,
                     processing_status="incomplete" if incomplete else "not_extracted")
    if not candidates:
        out.issues = ["no_supported_observation"]
        return out
    out.source_field_ids = [f.field_id for f in candidates]
    for attribute in ("evidence_refs", "corroborating_evidence_refs"):
        refs = []
        for f in candidates:
            for ref in getattr(f, attribute):
                if ref not in refs:
                    refs.append(ref)
        setattr(out, attribute, refs)
    # Only independent, supported image readings can resolve an OCR processing
    # placeholder. They must never erase a distinct nonempty OCR reading.
    confirmed=[f for f in candidates if f.extraction_status=='supported' and
        not f.validation_issues and f.evidence_refs and all(
            registry.get(r.evidence_id) is not None and registry[r.evidence_id].evidence_type=='image_review'
            for r in f.evidence_refs)]
    resolvable={'requires_image_review','association_geometry_unverified'}
    active=[]
    issues=set()
    uncertain=False
    for field in candidates:
        pending=set(field.validation_issues)
        relevant=[c for c in confirmed if c.page_numbers==field.page_numbers]
        same=any((observed_status(c),c.value_original)==(observed_status(field),field.value_original) for c in relevant)
        placeholder=(field.value_status=='unreadable' and not field.value_original
            and pending and pending<=resolvable and bool(relevant))
        if placeholder:
            continue
        if same:
            pending-=resolvable
        active.append(field)
        issues.update(pending)
        if field.extraction_status!='supported' and not (same and not pending):
            uncertain=True
    identities = {(observed_status(f), f.value_original) for f in active}
    if len(identities) != 1:
        # All observations remain in fields and source_field_ids. Do not select
        # one value or turn a conflicting reading into an absent/blank field.
        out.processing_status = "needs_review"
        out.value_status = "conflict"
        out.issues = sorted(issues | {"conflicting_observations"})
        return out
    out.value_status, out.value_original = next(iter(identities))
    normalized = {f.value_normalized for f in active}
    if len(normalized) == 1:
        out.value_normalized = next(iter(normalized))
    if uncertain:
        issues.add("uncertain_observation")
    if incomplete:
        issues.add("source_processing_incomplete")
    out.processing_status = "needs_review" if issues else "resolved"
    out.issues = sorted(issues)
    return out



def fixed_slots(schema, fields, incomplete=False, *, registry=None):
    slots=[]
    for d in schema.fields:
        candidates=[f for f in fields if f.canonical_key==d.key]
        value=_value(d,candidates,False,registry or {})
        if not candidates and incomplete:
            value.processing_status="incomplete"
        slots.append(FixedField(**value.model_dump(),ordinal=d.ordinal,group_id=d.group_id,
            field_type="composite" if d.components else "long_text" if d.long_text else "text"))
    return slots

def fixed_audit(slots):
    missing=[f.key for f in slots if f.processing_status in {"not_extracted","incomplete"}]
    review=[f.key for f in slots if f.processing_status=="needs_review"]
    for f in slots:
        f.review_required=f.processing_status!="resolved"
    return FixedAudit(expected_count=len(slots),output_count=len(slots),
        resolved_count=sum(f.processing_status=="resolved" for f in slots),missing_keys=missing,review_keys=review,
        extraction_status="incomplete" if missing else "needs_review" if review else "resolved")
