"""Field-independent context windows and risk-ranked bounded review."""
import re
from .verification_core import norm,value_norm,field_aliases,format_ok
from .verification_evidence import _label_span


def risk(target,targets):
    value=target.get('initial_value','');candidates=target.get('candidates',{})
    code_like=bool(re.search(r'[A-Z0-9]{6}',norm(value))) and any(c.isdigit() for c in value)
    invalid=bool(value and code_like and not format_ok(target['key'],value,target.get('value_profile','')))
    duplicates=bool(value) and any(t is not target and t.get('asset_id')==target.get('asset_id') and
        t['key']!=target['key'] and norm(t.get('initial_value',''))==norm(value) for t in targets)
    unsupported=bool(candidates) and all(value_norm(c['value'], target)!=value_norm(value, target) for c in candidates.values())
    role_collision=duplicates and not any(target.get('stage1_support',{}).values())
    missing=not norm(value) and bool(candidates)
    reasons=[name for name,on in [('invalid_format',invalid),('role_value_collision',role_collision),
        ('source_disagreement',unsupported),('missing_with_evidence',missing)] if on]
    tier=0 if invalid else 1 if unsupported else 2 if role_collision else 3 if missing else 4
    return {'tier':tier,'reasons':reasons,'code_like':code_like}


def priority(target,targets):
    r=risk(target,targets);candidates=target.get('candidates',{})
    return (r['tier'],not bool(candidates),-len(candidates),not r['code_like'],
            target.get('self_label_value',False),target['id'])


def context_window(target,source,width,height):
    tokens=[t for t in source.get('tokens',[]) if t.get('bbox') and t.get('text')]
    aliases=[target['context']] if target.get('context') else field_aliases(target)
    hits=[t for t in tokens if any(norm(t['text'])==norm(a) if target.get('context')
        else _label_span(t['text'],a) is not None for a in aliases if a)]
    # Prefer a label already grounded by a unique candidate, never a matching
    # value elsewhere on the page. Paragraph mentions are not coordinate anchors.
    proven={tuple(f['bbox']) for c in target.get('candidates',{}).values() for f in c.get('fragments',[])
        if f.get('role')=='label' and f.get('bbox')}
    grounded=[t for t in hits if tuple(t['bbox']) in proven]
    if grounded:hits=grounded
    boxes={tuple(t['bbox']):t for t in hits}
    if len(boxes)!=1:return None
    anchor=next(iter(boxes.values()));x0,y0,x1,y1=anchor['bbox'];h=max(8,y1-y0);cy=(y0+y1)/2
    # Preserve the label, its full row, and neighbouring rows for role/column
    # context. This region is for reading; evidence matching still enforces
    # exact label/value boundaries and never joins neighbouring fields.
    neighbours=[t for t in tokens if abs((t['bbox'][1]+t['bbox'][3])/2-cy)<=h*2]
    top=min([y0,*[t['bbox'][1] for t in neighbours]])-h*.6
    bottom=max([y1,*[t['bbox'][3] for t in neighbours]])+h*1.6
    return {'bbox':[0,max(0,top),width,min(height,bottom)],'anchor_bbox':list(anchor['bbox']),
        'anchor_text':anchor['text'],'strategy':'label_with_neighbouring_rows','candidate_anchor':bool(grounded)}
