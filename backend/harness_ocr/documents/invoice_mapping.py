"""Validate invoice key/region pairs; never reassign model keys."""
import re
from .evidence import canonical_label

SCALAR_KEYS={"total_amount","total_amount_uppercase","vat_amount","vat_rate","amount_excluding_tax",
    "invoice_code","invoice_number","machine_number","engine_number","vin","certificate_number",
    "import_certificate_number","commodity_inspection_number","tax_payment_certificate_number"}


def scalar_pair_crosses_field(field,registry,schema):
    if field.canonical_key not in SCALAR_KEYS:
        return False
    labels=[r for r in field.evidence_refs if r.role=="label"]
    for value in (r for r in field.evidence_refs if r.role=="value"):
        vb=registry[value.evidence_id]
        for label in labels:
            lb=registry[label.evidence_id]
            if lb.page_number!=vb.page_number:
                return True
            if label.evidence_id==value.evidence_id and label.text_span.end<=value.text_span.start:
                between=canonical_label(lb.text[label.text_span.end:value.text_span.start])
                if any(canonical_label(s) in between for d in schema.fields if d.key!=field.canonical_key
                       for s in [d.label,*d.aliases]):
                    return True
            elif lb.bbox and vb.bbox:
                cy=lambda b:(b.bbox[1]+b.bbox[3])/2
                if abs(cy(lb)-cy(vb))>2*max(lb.bbox[3]-lb.bbox[1],vb.bbox[3]-vb.bbox[1],1):
                    return True
    return False


def _anchor_y(registry, page, labels):
    ys=[]
    for b in registry.values():
        text=canonical_label(b.text)
        raw_label=canonical_label(re.split(r"[:：]",b.text,maxsplit=1)[0])
        matches=any(raw_label==canonical_label(s) or
                    (len(canonical_label(s))>4 and text.startswith(canonical_label(s))) for s in labels)
        if b.page_number==page and b.bbox and matches:
            ys.append((b.bbox[1]+b.bbox[3])/2)
    return ys


def section_role(refs,registry,ref_role="label"):
    labels=[registry[r.evidence_id] for r in refs if r.role==ref_role and r.evidence_id in registry]
    if not labels or any(b.bbox is None or b.evidence_type!="ocr_block" for b in labels):
        return None
    roles=set()
    for b in labels:
        y=(b.bbox[1]+b.bbox[3])/2
        tolerance=max(1,(b.bbox[3]-b.bbox[1])/2)
        buyers=_anchor_y(registry,b.page_number,["购买方名称"])
        vehicles=_anchor_y(registry,b.page_number,["车辆类型"])
        sellers=_anchor_y(registry,b.page_number,["销货单位名称","销货单位"])
        authorities=_anchor_y(registry,b.page_number,["主管税务机关名称"])
        if len(sellers)==1 and y>=sellers[0]-tolerance and (not authorities or y<min(authorities)-tolerance):
            roles.add("seller")
        elif len(buyers)==1 and len(vehicles)==1 and buyers[0]-tolerance<=y<vehicles[0]-tolerance:
            roles.add("buyer")
        elif len(authorities)==1 and y>=authorities[0]-tolerance:
            roles.add("authority")
        else:
            return None
    return next(iter(roles)) if len(roles)==1 else None



def validate_invoice_field(field,registry,schema):
    issues=[]
    if field.canonical_key=='seal_company_name':
        values=[r for r in field.evidence_refs if r.role=='value']
        if not values or any(registry[r.evidence_id].evidence_type!='image_review' for r in values):
            issues.append('invoice_seal_requires_image_review')
    if scalar_pair_crosses_field(field,registry,schema):
        issues.append("invoice_label_value_cross_field")
    expected=("buyer" if field.canonical_key.startswith("buyer_") else
              "seller" if field.canonical_key.startswith("seller_") else
              "authority" if field.canonical_key.startswith("tax_authority_") else None)
    label=canonical_label(field.label_original)
    generic=label in {"纳税人识别号","地址","电话","开户银行","账号"}
    for role in ("label","value"):
        actual=section_role(field.evidence_refs,registry,role)
        if expected and ((actual is not None and actual!=expected) or (generic and actual is None)):
            issues.append("invoice_role_unverified")
    if issues:
        field.extraction_status="uncertain"
        field.validation_issues.extend(sorted(set(issues)))
