"""OCR blocks, bounded chunks and exact source references."""
import hashlib
import re
from .schemas import Evidence, FieldResult
from .labels import canonical_label, schema_compatible

def make_blocks(result, page: int, run_id: str, asset_id: str) -> list[Evidence]:
    tokens = result.tokens or tuple({"text": s} for s in result.text.splitlines() if s.strip())
    blocks = []
    for index, token in enumerate(tokens):
        text = str(token.get("text", ""))
        if not text:
            continue
        box = token.get("bbox")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            box = None
        identity = f"{run_id}:{page}:{index}:{text}"
        blocks.append(Evidence(evidence_id="ev_" + hashlib.sha256(identity.encode()).hexdigest()[:20],
            evidence_type="ocr_block", page_number=page, text=text, source_model="PP-OCRv6_medium",
            source_run_id=run_id, bbox=[float(x) for x in box] if box else None,
            ocr_score=float(token["score"]) if token.get("score") is not None else None,
            reading_order=index, region_id=f"p{page}_full_page", asset_id=asset_id))
    return blocks


def geometric_rows(blocks: list[Evidence]) -> list[list[Evidence]]:
    rows: list[list[Evidence]] = []
    for page in sorted({b.page_number for b in blocks}):
        positioned = sorted((b for b in blocks if b.page_number == page and b.bbox is not None),
                            key=lambda b: ((b.bbox[1] + b.bbox[3]) / 2, b.bbox[0]))
        for b in positioned:
            cy = (b.bbox[1] + b.bbox[3]) / 2
            row = rows[-1] if rows and rows[-1][0].page_number == page and rows[-1][0].bbox else []
            first = row[0] if row else None
            if first and abs(cy - (first.bbox[1] + first.bbox[3]) / 2) <= max(3, min(
                    b.bbox[3] - b.bbox[1], first.bbox[3] - first.bbox[1]) * .5):
                row.append(b)
                row.sort(key=lambda x: x.bbox[0])
            else:
                rows.append([b])
        rows.extend([b] for b in blocks if b.page_number == page and b.bbox is None)
    return rows


def chunk_rows(rows: list[list[Evidence]], limit: int, max_rows: int = 16) -> list[list[Evidence]]:
    chunks, current, row_count = [], [], 0
    for row in rows:
        if current and (sum(len(b.text) for b in current + row) > limit or row_count >= max_rows or
                        current[0].page_number != row[0].page_number):
            chunks.append(current)
            current = []
            row_count = 0
        current.extend(row)
        row_count += 1
    if current:
        chunks.append(current)
    return chunks


def referenced_text(ref, registry: dict[str, Evidence]) -> str:
    evidence = registry.get(ref.evidence_id)
    if evidence is None or ref.text_span.end > len(evidence.text):
        raise ValueError("Unknown evidence or out-of-range Unicode span")
    text = evidence.text[ref.text_span.start:ref.text_span.end]
    if ref.text_exact is not None and text != ref.text_exact:
        raise ValueError("Exact quote and span disagree")
    return text


def ground_quote(ref, registry):
    """Resolve a UNIQUE verbatim quote to codepoint offsets; never fuzzy match."""
    evidence = registry.get(ref.evidence_id)
    if evidence is None or not ref.text_exact:
        return ref
    quote = ref.text_exact
    start = evidence.text.find(quote)
    if start < 0 or evidence.text.find(quote, start + 1) >= 0:
        return ref
    return ref.model_copy(update={"text_span": type(ref.text_span)(start=start, end=start + len(quote))})



def assemble_field(item, registry, definition, field_id, *, schema=None):
    refs=[ground_quote(r,registry) for r in item.evidence_refs]
    labels=[referenced_text(r,registry) for r in refs if r.role=="label"]
    values=[referenced_text(r,registry) for r in refs if r.role=="value"]
    label="".join(labels)
    allowed={canonical_label(s) for s in [definition.label,*definition.aliases]}
    title=definition.key=="invoice_type" and not labels and values==["机动车销售统一发票"]
    if title:
        label="机动车销售统一发票"
    if (not labels and not title) or canonical_label(label)!=canonical_label(item.label_original):
        raise ValueError("Label must match its source quote")
    # The model supplies the schema key. This check validates it; it never
    # maps an arbitrary discovered label to another key.
    generic_buyer=definition.key=="buyer_taxpayer_id" and canonical_label(label)=="纳税人识别号"
    if not schema_compatible(label,definition,schema) and not generic_buyer and not title:
        raise ValueError("Label does not support the requested schema key")
    for i,a in enumerate(refs):
        for b in refs[i+1:]:
            if a.evidence_id==b.evidence_id and max(a.text_span.start,b.text_span.start)<min(a.text_span.end,b.text_span.end):
                raise ValueError("Overlapping evidence spans")
    value=("\n" if definition.long_text else " ").join(values)
    if item.value_status in {"present","dash"} and not values:
        raise ValueError("A value requires source evidence")
    if item.value_status in {"blank","unreadable"} and values:
        raise ValueError("Empty state cannot discard source text")
    if value!=item.value_original:
        raise ValueError("Reported value must equal assembled source text")
    field=FieldResult(field_id=field_id,canonical_key=definition.key,label_original=label,
        value_original=value,value_fragments=values,field_type="long_text" if definition.long_text else "text",
        extraction_status="supported",value_status=item.value_status,evidence_refs=refs,
        page_numbers=sorted({registry[r.evidence_id].page_number for r in refs}))
    validate_association(field,registry,definition,schema)
    return field


def validate_association(field,registry,definition,schema):
    """A verbatim quote is necessary, but does not prove label/value pairing."""
    labels=[r for r in field.evidence_refs if r.role=='label']
    values=[r for r in field.evidence_refs if r.role=='value']
    issues=set()
    other_labels={canonical_label(label) for d in schema.fields if d.key!=definition.key
                  for label in [d.label,*d.aliases]} if schema else set()
    for value in values:
        vb=registry[value.evidence_id]
        if vb.evidence_type!='ocr_block':
            continue  # Full-page visual evidence has no invented local boxes.
        nearby=[r for r in labels if registry[r.evidence_id].page_number==vb.page_number]
        if not nearby:
            if labels: issues.add('association_cross_page')
            continue
        # Each fragment must have a supporting label, not necessarily every
        # label in a wrapped/multi-line label quote.
        supported=False
        failures=set()
        for label in nearby:
            lb=registry[label.evidence_id]
            if label.evidence_id==value.evidence_id:
                if value.text_span.start<label.text_span.end:
                    failures.add('association_spatial_mismatch');continue
                between=canonical_label(lb.text[label.text_span.end:value.text_span.start])
                if any(other and other in between for other in other_labels):
                    failures.add('association_intervening_label');continue
                supported=True;break
            if not lb.bbox or not vb.bbox:
                failures.add('association_geometry_unverified');continue
            lx0,ly0,lx1,ly1=lb.bbox;vx0,vy0,vx1,vy1=vb.bbox
            height=max(ly1-ly0,vy1-vy0,1.)
            same_row=abs((ly0+ly1-vy0-vy1)/2)<=height
            below=vy0>=ly1-height*.25 and min(lx1,vx1)>max(lx0,vx0)
            plausible=(same_row and vx0>=lx1-height*.5) or below
            if definition.long_text:
                plausible=vy0>=ly0-height  # Same-page continuation below its label.
            elif below and vy0-ly1>height*2:
                plausible=False
            if not plausible:
                failures.add('association_spatial_mismatch');continue
            crossed=False
            for block in registry.values():
                if block.evidence_id in {lb.evidence_id,vb.evidence_id} or block.page_number!=vb.page_number or not block.bbox:
                    continue
                text=canonical_label(block.text)
                if not any(other and text.startswith(other) for other in other_labels):
                    continue
                bx0,by0,bx1,by1=block.bbox
                if (same_row and abs((by0+by1-ly0-ly1)/2)<=height and lx1<=bx0<vx0) or (
                        below and ly1<=by0<vy0 and min(bx1,vx1)>max(bx0,vx0)):
                    crossed=True;break
            if crossed:
                failures.add('association_intervening_label');continue
            supported=True;break
        if not supported: issues.update(failures)
    if issues:
        field.extraction_status='uncertain'
        field.validation_issues=sorted(set(field.validation_issues)|issues)


def merge_long_text_parts(fields,registry):
    """Join continuations only when they quote the same original label."""
    groups={};result=[]
    for field in fields:
        labels=tuple((r.evidence_id,r.text_span.start,r.text_span.end) for r in field.evidence_refs if r.role=="label")
        if field.field_type!="long_text" or field.value_status!="present" or not labels:
            result.append(field);continue
        key=(field.canonical_key,labels)
        if key not in groups:
            groups[key]=field;result.append(field);continue
        target=groups[key]
        refs=[r for r in target.evidence_refs if r.role=="value"]
        refs.extend(r for r in field.evidence_refs if r.role=="value")
        unique={(r.evidence_id,r.text_span.start,r.text_span.end):r for r in refs}
        ordered=sorted(unique.values(),key=lambda r:(registry[r.evidence_id].page_number,registry[r.evidence_id].reading_order,r.text_span.start))
        merged=[]
        for ref in ordered:
            if merged and merged[-1].evidence_id==ref.evidence_id and ref.text_span.start<=merged[-1].text_span.end:
                previous=merged[-1]
                merged[-1]=previous.model_copy(update={"text_span":type(ref.text_span)(start=previous.text_span.start,end=max(previous.text_span.end,ref.text_span.end)),"text_exact":None})
            else: merged.append(ref)
        target.evidence_refs=[r for r in target.evidence_refs if r.role=="label"]+merged
        target.value_fragments=[referenced_text(r,registry) for r in merged]
        target.value_original="\n".join(target.value_fragments)
        target.validation_issues=sorted(set(target.validation_issues+field.validation_issues))
        if field.extraction_status!="supported": target.extraction_status="uncertain"
    return result
