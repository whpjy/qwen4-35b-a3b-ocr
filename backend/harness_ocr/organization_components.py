"""Literal legal-form component of a role-grounded organizational unit.

No company dictionaries or name completion: the complete parent string must
already be printed inside one bounded source value, with exact source spans.
"""
import copy
import re
from .semantic_guard import ROOT, organization_shape
from .verification_evidence import _compact_offsets, normalized


def component(target, proof):
    if not proof or not target.get('allow_entity_component') or target.get('semantic_scope')!='organization_entity':
        return proof
    if not proof.get('role_context_verified'):
        return proof
    raw=proof['value'];text,offsets=_compact_offsets(raw)
    if organization_shape(raw)['level']!='organizational_unit':return proof
    roots=list(ROOT.finditer(text))
    # Multiple legal-form names may be subsidiaries, joint signatories or
    # embedded organizations. Their hierarchy cannot be inferred by truncation.
    # Overlapping suffix alternatives are a single match in ROOT.
    if len(roots)!=1:return proof
    end=roots[0].end()
    if not 2<=end<len(text) or re.search(r'[;；:：/|、\n]',raw[:offsets[end-1]+1]):return proof
    suffix=text[end:]
    if not re.fullmatch(r'[A-Z0-9\u4e00-\u9fff（）()·.\-]{1,40}',suffix):return proof
    fragments=[f for f in proof.get('fragments',[]) if f.get('role')=='value']
    joined=''.join(f['text'][f['start']:f['end']] for f in fragments)
    if normalized(joined)!=normalized(raw):return proof
    _,source_offsets=_compact_offsets(joined)
    boundary=source_offsets[end-1]+1
    position=0;parts=[]
    for f in fragments:
        length=f['end']-f['start'];take=min(length,max(0,boundary-position))
        if take:parts.append({**f,'end':f['start']+take})
        position+=length
    value=''.join(f['text'][f['start']:f['end']] for f in parts)
    if organization_shape(value)['level']!='organization_entity':return proof
    return {**copy.deepcopy(proof),'value':value,
        'fragments':[f for f in proof['fragments'] if f.get('role')!='value']+parts,
        'value_fragments':[f['text'][f['start']:f['end']] for f in parts],
        'entity_component':{'source_value':raw,'component_value':value,
            'basis':'explicit_legal_form_with_role_context','source_span':[0,boundary]}}


def model_component(target,candidate,sources):
    """Align a model's full unit reading only to an exact role-grounded span."""
    value=candidate.get('value')
    if not target.get('allow_entity_component') or not isinstance(value,str):return candidate
    from .verification_core import source_candidates
    matches={normalized(p['value']):p['value'] for model in ['pp_ocr','hunyuan_ocr']
        for p in source_candidates(sources.get(model,{}),target) if p.get('entity_component')
        and normalized(p['entity_component']['source_value'])==normalized(value)}
    if len(matches)!=1:return candidate
    prefix=next(iter(matches));text,offsets=_compact_offsets(value)
    if not text.startswith(prefix):return candidate
    end=offsets[len(prefix)-1]+1
    return {**candidate,'value':value[:end],
        'entity_component_source':{'value':value,'span':[0,end],'basis':'same_role_grounded_unit_literal'}}
