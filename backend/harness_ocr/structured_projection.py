"""Lossless decomposition of explicit parent/child values in dynamic rows."""
import copy
from .value_structure import analyze


def split_row_attributes(payload):
    registry={e['evidence_id']:e for e in payload.get('evidence',[])}
    changes=[]
    for item in payload.get('insurance_items',[]):
        additions=[]
        original=list(item['attributes'])
        for attr in original:
            raw=attr['value_original'];structure=analyze(raw)
            if not structure['attributes'] or raw not in item.get('raw_text',''):continue
            refs=[r for r in attr.get('evidence_refs',[]) if r.get('role')=='value']
            # Exact single source span only. Multi-fragment reconstructions
            # require a full source-offset map and are deliberately left raw.
            if len(refs)!=1:continue
            source=refs[0];evidence=registry.get(source['evidence_id']);span=source.get('text_span')
            if not evidence or not span or evidence['text'][span['start']:span['end']]!=raw:continue
            children=structure['attributes']
            # A separately supplied/conflicting child stays visible; do not
            # silently pick one or create a duplicate label with a new value.
            if any(a['label']==x['label_original'] for a in children for x in original if x is not attr):continue
            def ref(part,role):
                a=span['start']+part['start'];b=span['start']+part['end']
                return {'evidence_id':source['evidence_id'],'role':role,'text_span':{'start':a,'end':b},
                        'text_exact':evidence['text'][a:b]}
            attr['value_original']=structure['primary']
            attr['evidence_refs']=[r for r in attr['evidence_refs'] if r.get('role')!='value']+[ref(structure['primary_span'],'value')]
            attr['issues'].append('explicit_named_attributes_decomposed_raw_retained_in_row')
            for i,child in enumerate(children):
                row=copy.deepcopy(attr)
                row.update(observation_id=attr['observation_id']+'_component_'+str(i),key=None,
                    label_original=child['label'],value_original=child['value'],processing_status='needs_review',
                    evidence_refs=[ref(child['label_span'],'label'),ref(child['value_span'],'value')],
                    issues=['literal_named_component_not_independently_verified'])
                additions.append(row)
            changes.append({'item_id':item['item_id'],'observation_id':attr['observation_id'],
                'raw_value':raw,'primary':structure['primary'],'components':children,
                'original_evidence_refs':refs,'verification_notice':'Structure only; source status is not upgraded.'})
        item['attributes'].extend(additions)
    return changes
