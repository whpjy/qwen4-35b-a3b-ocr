"""One bounded image reread per page for unresolved, source-grounded fields."""
import copy
import time
from .verification_core import eligible,norm,value_norm,support,field_aliases,IDENTIFIERS
from .documents.labels import compatible
from .reading_bindings import slice_model_candidate


def reason(target):
    if target.get('status') not in {'pending','needs_review'} or not target.get('schema_field'):
        return ''
    if target.get('context') or target.get('native_binding') or target.get('self_label_value'):
        return ''
    candidates=target.get('candidates',{})
    values={value_norm(p['value'], target) for p in candidates.values() if p.get('value')}
    if len(values)>1:return 'conflicting_source_values'
    if values and not target.get('initial_value'):return 'missing_with_bounded_source'
    if target.get('missing_initial'):return 'missing_with_observed_source_label'
    if values and value_norm(target.get('initial_value',''), target) not in values:return 'initial_source_disagreement'
    if values and not target.get('stage3'):return 'source_without_crop_anchor'
    return ''


def run(pipeline):
    if not pipeline.policy.get('targeted_review',False):return
    limit=max(0,min(12,int(pipeline.policy.get('targeted_review_max_fields',6))))
    if not limit:return
    groups={};skipped=[]
    for target in pipeline.targets:
        trigger=reason(target)
        if not trigger:continue
        if target.get('initial_value') and not eligible(target['key'],target['initial_value'],
                max_chars=pipeline.policy.get('max_short_chars',50)):continue
        groups.setdefault(target['asset_id'],[]).append((target,trigger))
    if not groups:return
    started=time.monotonic();deadline=pipeline.deadline_for(pipeline.policy.get('targeted_review_seconds',12))
    if deadline-time.time()<2:return
    jobs=[];selected={};outcomes=[]
    remaining=pipeline.tools.shared_budget.snapshot()['model_calls_remaining']
    for asset_id,rows in groups.items():
        if len(jobs)>=remaining:
            skipped.extend({'target_id':t['id'],'reason':'model_call_budget'} for t,_ in rows)
            continue
        available=pipeline.sources.get(asset_id,{})
        if not any(available.get(m) for m in ['pp_ocr','hunyuan_ocr']):continue
        rows.sort(key=lambda row:pipeline.review_priority(row[0]))
        picked=rows[:limit];skipped.extend({'target_id':t['id'],'reason':'page_field_limit'} for t,_ in rows[limit:])
        selected[asset_id]=picked
        asset=pipeline.tools._asset(asset_id);targets=[t for t,_ in picked]
        jobs.append(('targeted_image_review',{'asset_id':asset_id,'model':'qwen'},
            'three_model_targeted_review',
            lambda asset=asset,targets=targets:pipeline.extract(asset,'qwen',targets,deadline,image=True)))
    audit={'max_calls_per_page':1,'max_fields_per_page':limit,'selected':[
        {'target_id':t['id'],'key':t['key'],'trigger':why} for rows in selected.values() for t,why in rows],
        'skipped':skipped,'outcomes':outcomes,'notice':'Fresh Qwen replaces its prior vote; it never counts as an extra model.'}
    pipeline.metrics['targeted_review']=audit
    if not jobs:
        audit.update(elapsed_seconds=0.,accepted_fields=0)
        return
    for args,result in pipeline.parallel(jobs,deadline):
        entry=pipeline.tools._record('focused_review',{**result,**args,'input_mode':'image',
            'target_ids':[t['id'] for t,_ in selected[args['asset_id']]],'new_independent_models':0})
        sources=pipeline.sources[args['asset_id']]
        for target,trigger in selected[args['asset_id']]:
            candidate=slice_model_candidate(target,result.get('fields',{}).get(target['id'],{}))
            from .organization_components import model_component
            candidate=model_component(target,candidate,sources)
            value=candidate.get('value','')
            row={'target_id':target['id'],'trigger':trigger,'evidence_id':entry['evidence_id'],'accepted':False}
            outcomes.append(row)
            if not eligible(target['key'],value,max_chars=pipeline.policy.get('max_short_chars',50)):
                row['reason']='missing_or_over_length';continue
            if not compatible(candidate.get('label',''),field_aliases(target)):
                row['reason']='printed_label_schema_mismatch';continue
            # Reuse this field's own crop, never an unrelated crop or another
            # Qwen sample as an additional vote. Fresh full-page Qwen replaces
            # old Qwen; the independent OCR source must own an exact crop span.
            saved=target.get('stage3',{});crop_id=saved.get('asset_id')
            crop=pipeline.tools.state['assets'].get(crop_id,{})
            if crop.get('parent_asset_id')==target['asset_id'] and crop.get('focus_field')==target['key']:
                from .saved_verification import unique_sources
                local=unique_sources(e for eid in pipeline.tools.state['evidence']
                    if (e:=pipeline.tools._evidence(eid)).get('kind')=='recognition'
                    and e.get('target_id')==target['id'] and e.get('asset_id')==crop_id
                    and e.get('model') in ['pp_ocr','hunyuan_ocr'])
                if local:
                    baseline=copy.deepcopy(saved)
                    pipeline.resolve_crop(target,crop,{**local,'qwen':{'fields':{target['id']:candidate},
                        'asset_id':target['asset_id'],'evidence_id':entry['evidence_id']}},early=True)
                    attempt=copy.deepcopy(target.get('stage3',{}))
                    row['local_attempt']=attempt
                    if target['status']=='verified':
                        target['selected_evidence']['targeted_review_evidence_id']=entry['evidence_id']
                        target['targeted_review_local_baseline']=baseline
                        row.update(value=target['value'],accepted=True,reason='fresh_qwen_and_own_local_ocr')
                        target.setdefault('targeted_reviews',[]).append(row.copy())
                        continue
                    target['stage3']=baseline
            if target['key'] in IDENTIFIERS and target.get('initial_value') and value_norm(value, target)!=value_norm(target['initial_value'], target):
                row['reason']='identifier_change_requires_local_evidence';continue
            # Sources remain independent; no candidate values are supplied to
            # this reread. All corroboration still comes from bounded OCR.
            proofs={m:support(sources.get(m,{}),target,value) for m in ['pp_ocr','hunyuan_ocr']}
            proofs={m:p for m,p in proofs.items() if pipeline.proof_usable(target,p)}
            current=pipeline.collect_candidates(target,sources)
            conflicts=[m for m,p in current.items() if m not in proofs and value_norm(p['value'], target)!=value_norm(value, target)]
            row.update(value=value,supporting_models=list(proofs),conflicting_models=conflicts)
            allowed=bool(proofs) and not conflicts if pipeline.quick else len(proofs)==2
            if not allowed:
                row['reason']='insufficient_or_conflicting_independent_source';continue
            model=next(iter(proofs));proof={**proofs[model],'evidence_id':sources[model]['evidence_id'],
                'source_model':model,'targeted_review_evidence_id':entry['evidence_id']}
            pipeline.accept(target,value,3,'一次整页定向补读与独立 OCR 字段原文一致，角色及冲突校验通过',proof)
            row['accepted']=target['status']=='verified'
            row['reason']='source_backed_targeted_review' if row['accepted'] else 'field_constraints_rejected'
            target.setdefault('targeted_reviews',[]).append(row.copy())
    audit['elapsed_seconds']=round(time.monotonic()-started,3)
    audit['accepted_fields']=sum(r['accepted'] for r in outcomes)
