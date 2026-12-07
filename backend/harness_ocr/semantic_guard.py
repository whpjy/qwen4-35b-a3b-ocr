"""Conservative declared-scope checks, independent of document/field IDs.

These are structural text signals, not legal-entity verification. Unknown
names are not completed or changed; explicit lower-level units cannot replace
an organization identity merely because multiple OCR sources agree on them.
"""
import re
from .verification_core import norm


ROOT=re.compile(r'股份有限公司|有限责任公司|有限公司|股份公司|有限合伙|(?:CO\.?[,]?LTD\.?|LIMITED|GMBH|INC\.?|LLC)(?=$|[^A-Z])')
UNIT=re.compile(r'分公司|支公司|分行|支行|营业部|业务部|事业部|办事处|代表处|分局|支局|分院|分校|教研室|科室|(?:BRANCH|DIVISION|DEPARTMENT|OFFICE)(?=$|[^A-Z])')


def organization_shape(value):
    text=norm(value).rstrip('，,。;；:：')
    roots=list(ROOT.finditer(text));units=list(UNIT.finditer(text))
    last_root=max((m.end() for m in roots),default=0)
    last_unit=max((m.end() for m in units if m.end()==len(text)),default=0)
    if last_unit>last_root:
        return {'level':'organizational_unit','marker':text[max((m.start() for m in units if m.end()==last_unit),default=0):last_unit]}
    if roots and last_root==len(text):return {'level':'organization_entity','marker':roots[-1].group()}
    return {'level':'unknown','marker':''}


def decision(scope,initial,value):
    candidate=organization_shape(value) if scope!='unrestricted' else {'level':'not_checked','marker':''}
    before=organization_shape(initial) if scope!='unrestricted' else {'level':'not_checked','marker':''}
    reason=''
    if scope=='organization_entity':
        if candidate['level']=='organizational_unit':reason='candidate_is_lower_level_unit'
        elif before['level']=='organization_entity' and candidate['level']=='unknown' and norm(initial)!=norm(value):
            reason='replacement_loses_explicit_entity_structure'
    return {'allowed':not reason,'scope':scope,'initial_shape':before,'candidate_shape':candidate,'reason':reason}


def guard_target(pipeline,target,value,stage):
    definition=pipeline.definitions.get(target['key'])
    scope=getattr(definition,'semantic_scope','unrestricted')
    result=decision(scope,target.get('initial_value',''),value)
    exclusions=getattr(definition,'value_exclusions',[]) if definition else target.get('value_exclusions',[])
    excluded=[part for part in exclusions if norm(part) and norm(part) in norm(value)]
    if excluded:result.update(allowed=False,reason='excluded_value_role_marker',excluded_markers=excluded)
    if not result['allowed']:
        entry={'value':value,'stage':stage,**result}
        rejected=target.setdefault('semantic_rejections',[])
        if not any(r['value']==value and r['reason']==result['reason'] for r in rejected):rejected.append(entry)
    return result
