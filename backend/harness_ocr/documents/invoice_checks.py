"""Decimal-only invoice checks. Never calculate a replacement field value."""
from decimal import Decimal, InvalidOperation, localcontext, ROUND_HALF_UP
import re

MONEY_KEYS={"total_amount","vat_amount","amount_excluding_tax"}


def money(raw):
    text=raw.strip().replace("￥","¥")
    text=re.sub(r"^¥\s*|\s*元$","",text).strip()
    if not re.fullmatch(r"-?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d{1,2})?",text):
        return None
    try:
        return Decimal(text.replace(",",""))
    except InvalidOperation:
        return None


def validate_invoice(result):
    slots={f.key:f for f in result.fixed_fields}
    notes=[]
    parsed={}
    for key in MONEY_KEYS:
        f=slots[key]
        if not reliable(f):
            continue
        value=money(f.value_original)
        if value is None:
            f.processing_status="needs_review"
            f.issues.append("invoice_money_format_unverified")
        else:
            f.value_normalized=format(value,"f")
            parsed[key]=value
    if MONEY_KEYS <= parsed.keys():
        with localcontext() as context:
            context.prec=max(40,max(len(v.as_tuple().digits) for v in parsed.values())+8)
            consistent=abs(parsed["amount_excluding_tax"]+parsed["vat_amount"]-parsed["total_amount"])<=Decimal("0.01")
        notes.append({"rule":"net_plus_vat_equals_total","status":"consistent" if consistent else "inconsistent",
                      "source_field_ids":[i for k in MONEY_KEYS for i in slots[k].source_field_ids],
                      "does_not_verify_individual_amounts":True})
        if not consistent:
            for k in MONEY_KEYS:
                slots[k].processing_status="needs_review"
                slots[k].issues.append("invoice_amounts_inconsistent")
    else:
        notes.append({"rule":"net_plus_vat_equals_total","status":"not_checked","reason":"missing_or_unreliable_amount"})
    rate=slots["vat_rate"]
    if reliable(rate):
        match=re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*[%％]\s*",rate.value_original)
        if match and Decimal(match.group(1))<=100:
            rate.value_normalized=format(Decimal(match.group(1))/100,"f")
            if {"amount_excluding_tax","vat_amount"}<=parsed.keys() and all(
                    reliable(slots[key]) for key in ('amount_excluding_tax','vat_amount')):
                with localcontext() as context:
                    context.prec=max(40,max(len(v.as_tuple().digits) for v in parsed.values())+len(match.group(1))+8)
                    expected=(parsed["amount_excluding_tax"]*Decimal(rate.value_normalized)).quantize(Decimal("0.01"),rounding=ROUND_HALF_UP)
                    consistent=abs(expected-parsed["vat_amount"])<=Decimal("0.01")
                notes.append({"rule":"vat_rate_consistency","status":"consistent" if consistent else "inconsistent"})
                if not consistent:
                    for f in (rate,slots["vat_amount"]):
                        f.processing_status="needs_review"
                        f.issues.append("invoice_rate_amount_inconsistent")
            else:
                notes.append({"rule":"vat_rate_consistency","status":"not_checked","reason":"missing_or_unreliable_amount"})
        elif rate.value_original.strip() not in {"免税","不征税","***"}:
            rate.processing_status="needs_review"
            rate.issues.append("invoice_rate_format_unverified")
            notes.append({"rule":"vat_rate_consistency","status":"not_checked","reason":"invalid_rate"})
        else:
            notes.append({"rule":"vat_rate_consistency","status":"not_checked","reason":"non_numeric_rate"})
    else:
        notes.append({"rule":"vat_rate_consistency","status":"not_checked","reason":"missing_or_unreliable_rate"})
    result.derived_fields.extend(notes)
    review=[f.key for f in result.fixed_fields if f.processing_status=="needs_review"]
    result.fixed_field_audit.review_keys=review
    result.fixed_field_audit.resolved_count=sum(f.processing_status=="resolved" for f in result.fixed_fields)
    if review:
        if result.fixed_field_audit.extraction_status!="incomplete":
            result.fixed_field_audit.extraction_status="needs_review"
        result.warnings=sorted(set(result.warnings)|{"invoice_validation_requires_review"})
    return result


def reliable(field):
    return (field.value_status=='present' and field.processing_status=='resolved'
            and not field.review_required and not field.issues)
