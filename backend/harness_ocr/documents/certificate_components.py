"""Split only explicit certificate component orders; preserve source spans/raw."""
import re
from .schemas import EvidenceRef, TextSpan
from .schemas_fixed import FixedValue

COMPOSITES = {"displacement_power", "overall_dimensions", "cargo_inner_dimensions",
              "track_width_front_rear", "axle_load"}


def component_order(key, label):
    label = re.sub(r"\s+", "", label)
    if key == "displacement_power" and re.search(r"排量(?:和|/|、)功率", label):
        return [("displacement", "排量"), ("power", "功率")]
    if key in {"overall_dimensions", "cargo_inner_dimensions"} and re.search(r"长[×xX*/、]宽[×xX*/、]高", label):
        return [("length", "长"), ("width", "宽"), ("height", "高")]
    if key == "track_width_front_rear" and re.search(r"前[/、]后", label):
        return [("front", "前轮距"), ("rear", "后轮距")]
    if key == "axle_load":
        axes = re.findall(r"(\d+)轴", label)
        if axes and len(set(axes)) == len(axes) and all(int(n)>0 for n in axes):
            return [(f"axle_{int(n)}", f"第{int(n)}轴") for n in axes]
    return []


def value_spans(field, registry):
    """Map each assembled character back to an immutable evidence codepoint."""
    text, positions = "", []
    separator = "\n" if field.field_type == "long_text" else " "
    for r in field.evidence_refs:
        if r.role != "value":
            continue
        e = registry.get(r.evidence_id)
        if e is None or r.text_span.end > len(e.text):
            return "", []
        if positions:
            text += separator
            positions.extend([None]*len(separator))
        text += e.text[r.text_span.start:r.text_span.end]
        positions.extend((r.evidence_id,i) for i in range(r.text_span.start,r.text_span.end))
    return (text, positions) if text == field.value_original else ("", [])


def mapped_refs(positions, start, end, role):
    chosen = positions[start:end]
    if not chosen or any(p is None for p in chosen):
        return []
    refs = []
    for identity, index in chosen:
        if refs and refs[-1].evidence_id == identity and refs[-1].text_span.end == index:
            refs[-1] = refs[-1].model_copy(update={"text_span":TextSpan(start=refs[-1].text_span.start,end=index+1)})
        else:
            refs.append(EvidenceRef(evidence_id=identity,role=role,text_span=TextSpan(start=index,end=index+1)))
    return refs


def parse_components(key, label, text):
    order = component_order(key,label)
    # Explicit inline labels also establish order even when the parent label
    # merely says 外廓尺寸. Never infer it from the count/size of the numbers.
    if key in {"overall_dimensions", "cargo_inner_dimensions"}:
        inline = re.fullmatch(
            r"\s*(?P<l0>长)\s*[:：]?\s*(?P<v0>\d+(?:\.\d+)?)\s*(?:mm)?\s*[×xX*/、]?\s*"
            r"(?P<l1>宽)\s*[:：]?\s*(?P<v1>\d+(?:\.\d+)?)\s*(?:mm)?\s*[×xX*/、]?\s*"
            r"(?P<l2>高)\s*[:：]?\s*(?P<v2>\d+(?:\.\d+)?)\s*(?:mm)?\s*", text)
        if inline:
            return [(k,l,inline.span(f"v{i}"),inline.span(f"l{i}")) for i,(k,l) in
                    enumerate([("length","长"),("width","宽"),("height","高")])]
    if len(order) < 2:
        return []
    units = [r"(?:ml|毫升)",r"(?:kw|千瓦)"] if key == "displacement_power" else [r"(?:mm|kg|毫米|千克)"]*len(order)
    parts = [rf"(?P<v{i}>\d+(?:\.\d+)?)(?:\s*{unit})?" for i,unit in enumerate(units)]
    pattern = r"\s*" + r"(?:\s*[×xX*/、]\s*|\s+)".join(parts) + r"\s*"
    match = re.fullmatch(pattern,text,flags=re.IGNORECASE)
    return [(k,l,match.span(f"v{i}"),None) for i,(k,l) in enumerate(order)] if match else []


def attach_components(result):
    registry = {e.evidence_id:e for e in result.evidence}
    observations = {f.field_id:f for f in result.fields}
    for slot in result.fixed_fields:
        if slot.key not in COMPOSITES:
            continue
        slot.field_type = "composite"
        # Do not reuse same-page-only child matching for certificate tuples:
        # each parsed value must lie inside its actual parent value evidence.
        slot.components = []
        if slot.value_status != "present":
            continue
        for identity in slot.source_field_ids:
            field = observations[identity]
            text, positions = value_spans(field,registry)
            parsed = parse_components(slot.key,field.label_original,text)
            children = []
            for key,label,(start,end),label_span in parsed:
                refs = mapped_refs(positions,start,end,"value")
                labels = (mapped_refs(positions,*label_span,"label") if label_span else
                          [r for r in field.evidence_refs if r.role=="label"])
                if not refs or not labels:
                    children = []
                    break
                children.append(FixedValue(key=key,label=label,processing_status=slot.processing_status,
                    value_status="present",value_original=text[start:end],source_field_ids=[identity],
                    evidence_refs=[*labels,*refs],issues=["component_from_explicit_label_order"]))
            if children:
                slot.components = children
                break
    return result
