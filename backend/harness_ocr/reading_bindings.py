"""Schema-bound readings and exact composite spans, shared across documents.

These repairs change structure, never characters or independent source votes.
Unknown labels retain their values as extra observations rather than acquiring
the meaning of an unrelated model-supplied field number.
"""
import copy
import re
from .documents.labels import compatible,schema_compatible,canonical_identity


def slice_match(label, value, rules):
    matches = []
    for rule in rules:
        rule = rule.model_dump() if hasattr(rule, 'model_dump') else rule
        if not compatible(label, rule['labels']):
            continue
        match = re.fullmatch(rule['pattern'], value)
        if match and match.group(rule['group']) and match.group(rule['group']).strip():
            a, b = match.span(rule['group'])
            while a < b and value[a].isspace(): a += 1
            while b > a and value[b-1].isspace(): b -= 1
            matches.append((a, b))
    unique = set(matches)
    return next(iter(unique)) if len(unique) == 1 else None


def label_allowed(label, definition):
    from .verification_core import ALIASES
    return (compatible(label, [definition.label, *definition.aliases,
                *definition.contextual_aliases, *ALIASES.get(definition.key, [])]) or
            any(compatible(label, rule.labels) for rule in definition.value_slices) or
            definition.extraction_mode == 'text_fragment' and
            any(anchor in label for anchor in definition.text_anchors))


def repair_reading(reading, definitions):
    """Repair fixed-field bindings, preserving unknown observations and audit."""
    if 'fields' not in reading:return []
    fields, extras, repairs = [], [], []
    supports_extras = 'extra_fields' in reading
    definitions = list(definitions)
    by_key = {d.key: d for d in definitions}
    existing = {(f.get('key'), f.get('label_original'), f.get('value_original'))
                for f in reading.get('fields', [])}
    for group in ('fields', 'extra_fields'):
        for field in reading.get(group, []):
            label, value = field.get('label_original', ''), field.get('value_original', '')
            slices = [(d, span) for d in definitions if isinstance(value, str)
                      and (span := slice_match(label, value, d.value_slices)) is not None]
            if slices:
                # Keep the complete source separately. Child fields retain the
                # printed label and verbatim substrings; no synthetic labels.
                extras.append({**field, 'key': label})
                for d, (a, b) in slices:
                    child = {**field, 'key': d.key, 'value_original': value[a:b]}
                    # Existing OCR refs cover the whole composite. Do not lend
                    # them to a substring without precise ref slicing.
                    if field.get('evidence_refs'):
                        continue
                    fields.append(child)
                    if (d.key, label, value[a:b]) not in existing:
                        repairs.append({'kind': 'explicit_composite_span', 'key': d.key,
                            'label': label, 'source_value': value, 'span': [a, b], 'value': value[a:b]})
                continue
            definition = by_key.get(field.get('key'))
            if group=='extra_fields' and label:
                owners=[d for d in definitions if not d.native_target and
                        schema_compatible(label,d) and (d.extraction_mode!='text_fragment' or
                        any(canonical_identity(a) in canonical_identity(value) for a in d.text_anchors))]
                if len(owners)==1:
                    owner=owners[0]
                    competing=[f for f in reading.get('fields',[]) if f.get('key')==owner.key
                               and f.get('value_original') and
                               canonical_identity(f['value_original'])!=canonical_identity(value)]
                    if competing:
                        extras.append(copy.deepcopy(field))
                        repairs.append({'kind':'extra_fixed_value_conflict_retained','key':owner.key,
                            'label':label,'value':value,'competing_values':[f['value_original'] for f in competing]})
                    else:
                        fields.append({**field,'key':owner.key})
                        repairs.append({'kind':'unique_extra_label_binding','key':owner.key,'label':label,'value':value})
                    continue
            if group == 'fields' and definition and label and not label_allowed(label, definition):
                owners = [d for d in definitions if compatible(label, [d.label, *d.aliases])]
                if len(owners) == 1:
                    fields.append({**field, 'key': owners[0].key})
                    repairs.append({'kind': 'unique_printed_label_binding', 'from_key': definition.key,
                                    'key': owners[0].key, 'label': label, 'value': value})
                else:
                    extras.append({**field, 'key': label})
                    repairs.append({'kind': 'unbound_printed_label', 'from_key': definition.key,
                                    'label': label, 'value': value})
            else:
                (fields if group == 'fields' else extras).append(copy.deepcopy(field))
    def dedup(items):
        seen = set(); result = []
        for f in items:
            identity = (f.get('key'), f.get('label_original'), f.get('value_original'))
            if identity not in seen:
                seen.add(identity); result.append(f)
        return result
    reading['fields'] = dedup(fields if supports_extras else [*fields, *extras])
    if supports_extras:reading['extra_fields'] = dedup(extras)
    return repairs


def slice_region(region, target):
    """Restrict a bounded OCR region to a declared named capture with offsets."""
    rules = target.get('value_slices', [])
    if not any(compatible(region['label'], r['labels']) for r in rules):
        return region
    sep = '' if region['kind'] == 'geometry' else '\n'
    raw = sep.join(f.text[a:b] for f, a, b in region['parts'])
    span = slice_match(region['label'], raw, rules)
    if span is None:
        return None  # An incomplete/ambiguous composite is not an endpoint.
    start, end = span; position = 0; parts = []
    for f, a, b in region['parts']:
        left, right = max(start-position, 0), min(end-position, b-a)
        if left < right:
            parts.append((f, a+left, a+right))
        position += b-a+len(sep)
    return {**region, 'parts': parts} if parts else None


def slice_model_candidate(target, candidate):
    """A focused model may still return a complete composite for one child."""
    value = candidate.get('value')
    if not isinstance(value, str):return candidate
    spans = {span for rule in target.get('value_slices', []) for label in rule['labels']
             if (span := slice_match(label, value, [rule])) is not None}
    if len(spans) != 1:return candidate
    a, b = spans.pop()
    return {**candidate, 'value': value[a:b],
            'composite_source': {'value': value, 'span': [a, b]}}
