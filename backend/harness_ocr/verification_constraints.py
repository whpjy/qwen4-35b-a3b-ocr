"""Declared contextual aliases and literal label qualifiers, for every field."""
import re
from .documents.labels import compatible


def representation(text):
    # Qualifiers are explicit text, not inferred from the numeric magnitude.
    # Conflicting/ambiguous labels do not supply a reliable representation.
    out={}
    for axis,options in [('letter_case',('大写','小写')),
                         ('tax_basis',('不含税','含税'))]:
        found={x for x in options if x in text}
        if axis=='tax_basis' and '不含税' in found:found.discard('含税')
        if len(found)==1:out[axis]=next(iter(found))
    return out


def proof_decision(pipeline,target,proof,value=None):
    if not proof:return {'allowed':False,'reason':'missing_source_proof'}
    definition=pipeline.definitions.get(target['key'])
    if proof.get('entity_component') and definition:
        from .semantic_guard import ROOT,organization_shape
        from .verification_core import norm
        initial=target.get('initial_value','')
        roots=list(ROOT.finditer(norm(initial)))
        excluded=any(norm(x) in norm(initial) for x in getattr(definition,'value_exclusions',[]) if norm(x))
        if not excluded and len(roots)==1 and organization_shape(initial)['level'] in {'organization_entity','organizational_unit'}:
            expected=norm(initial)[:roots[0].end()]
            if norm(proof.get('value','') if value is None else value)!=expected:
                return {'allowed':False,'reason':'derived_component_conflicts_with_explicit_initial_entity'}
    if definition and getattr(definition, 'key', None):
        from .reading_bindings import label_allowed
        if not label_allowed(proof.get('label', ''), definition):
            return {'allowed': False, 'reason': 'printed_label_schema_key_mismatch',
                    'label': proof.get('label', '')}
    profile=getattr(definition,'value_profile','') if definition else target.get('value_profile','')
    if profile:
        from .literal_profiles import assess
        literal=assess(target['key'],proof.get('value','') if value is None else value,profile)
        if not literal['ocr_candidate_allowed']:
            return {'allowed':False,'reason':'outside_declared_literal_profile','literal_assessment':literal}
    contextual=getattr(definition,'contextual_aliases',[]) if definition else target.get('contextual_aliases',[])
    explicit=bool(definition and compatible(proof.get('label',''),[definition.label,*getattr(definition,'aliases',[])]))
    if contextual and not explicit and compatible(proof.get('label',''),contextual) and not proof.get('role_context_verified'):
        return {'allowed':False,'reason':'generic_alias_without_declared_role_context',
                'label':proof.get('label',''),'context_labels':getattr(definition,'context_labels',[])}
    # A split OCR token can put a label's qualifier at the beginning of its
    # supposed value, e.g. "Total" | "(in words): ...". Treat this as label
    # evidence for rejection; never strip it and silently reuse the remainder.
    value=proof.get('value','') if value is None else value
    prefix=re.match(r'^\s*(?:[（(][^()（）\n]{1,30}[)）]|[^:：()（）\n]{1,30})\s*[:：]',value)
    observed=proof.get('label','')+(prefix.group() if prefix else '')
    wanted=representation(target.get('label',''))
    if not wanted and definition:wanted=representation(definition.label)
    actual=representation(observed)
    conflicts={axis:{'expected':v,'observed':actual[axis]} for axis,v in wanted.items()
               if axis in actual and v!=actual[axis]}
    return {'allowed':not conflicts,'reason':'explicit_label_qualifier_conflict' if conflicts else '',
            'label':proof.get('label',''),'qualifier_conflicts':conflicts}


def guard_proof(pipeline,target,proof,stage,value=None):
    definition=pipeline.definitions.get(target['key'])
    if proof and definition and getattr(definition,'contextual_aliases',[]) and not proof.get('role_context_verified'):
        # Old stored proofs predate the role metadata. Recheck the actual
        # recorded source, never infer context from the value or target key.
        eid=proof.get('evidence_id')
        tools=getattr(pipeline,'tools',None)
        if eid and tools and eid in tools.state.get('evidence',{}):
            from .verification_evidence import attach_role_context
            source=tools._evidence(eid)
            checked=attach_role_context(source,{**target,'semantic_role':definition.semantic_role,
                'context_labels':definition.context_labels,
                'context_label_groups':definition.context_label_groups,
                'context_exclusions':definition.context_exclusions,'context_direction':definition.context_direction},proof)
            if checked.get('role_context_verified'):proof.update(checked)
    result=proof_decision(pipeline,target,proof,value)
    if not result['allowed']:
        row={**result,'stage':stage,'value':value if value is not None else (proof or {}).get('value','')}
        rejected=target.setdefault('constraint_rejections',[])
        if not any(r['reason']==row['reason'] and r['value']==row['value'] for r in rejected):rejected.append(row)
    return result
