"""Review short primary spans embedded in explicit, longer compound readings.

Full readings remain immutable observations. This pass never calls models,
changes characters, or claims independent agreement for a structural split.
"""
import time
from .value_structure import analyze
from .verification_core import eligible,norm,support


def proposals(pipeline,payload):
    registry={e['evidence_id']:e for e in payload.get('evidence',[])}
    limit=pipeline.policy.get('max_short_chars',50)
    found=[]
    for slot in pipeline.slots(payload):
        raw=slot.get('value_original','');definition=pipeline.definitions.get(slot['key'])
        if not definition or definition.long_text or definition.extraction_mode!='labeled_value':continue
        if eligible(slot['key'],raw,max_chars=limit):continue
        structure=analyze(raw)
        if not structure['attributes'] or not eligible(slot['key'],structure['primary'],max_chars=limit):continue
        targets=[t for t in pipeline.targets if t['key']==slot['key'] and t.get('initial_value')==raw
                 and t.get('status')=='not_checked' and t.get('reason')=='value_exceeds_character_limit']
        if len(targets)!=1:continue
        refs=[r for r in slot.get('evidence_refs',[]) if r.get('role')=='value']
        if len(refs)!=1:continue
        ref=refs[0];evidence=registry.get(ref['evidence_id']);span=ref.get('text_span')
        if not evidence or not span or evidence.get('text','')[span['start']:span['end']]!=raw:continue
        page=pipeline.tools._asset(targets[0]['asset_id'])['source_page']
        if evidence.get('page_number')!=page:continue
        found.append((slot,targets[0],structure,ref,evidence))
    return found


def review(pipeline,payload):
    tick=time.monotonic();audit=[]
    for slot,target,structure,ref,evidence in proposals(pipeline,payload):
        raw=slot['value_original'];primary=structure['primary'];span=structure['primary_span']
        from .semantic_guard import guard_target
        if not guard_target(pipeline,target,primary,'structured_primary_view')['allowed']:continue
        a,b=ref['text_span']['start']+span['start'],ref['text_span']['start']+span['end']
        # This is a literal structural view of the same initial observation,
        # with all original text still present in observations/evidence.
        slot.update(value_original=primary,value_normalized=None,processing_status='needs_review')
        if 'value' in slot:slot['value']=primary
        if 'review_required' in slot:slot['review_required']=True
        slot['evidence_refs']=[r for r in slot['evidence_refs'] if r.get('role')!='value']+[
            {**ref,'text_span':{'start':a,'end':b},'text_exact':evidence['text'][a:b]}]
        slot.setdefault('issues',[]).append('explicit_primary_span_requires_independent_review')
        target.update(status='needs_review',value=primary,review_chars=len(norm(primary)),
            review_length_basis='explicit_primary_span_after_lossless_named_attributes',
            reason='显式组合值的主值已按原文边界拆分，继续检查独立来源')
        target['literal_primary_projection']={'raw':raw,'primary':primary,
            'primary_span':span,'attributes':structure['attributes']}
        sources=pipeline.sources.get(target['asset_id'],{})
        if not sources:
            from .saved_verification import unique_sources
            sources=unique_sources(e for eid in pipeline.tools.state['evidence']
                if (e:=pipeline.tools._evidence(eid)).get('kind')=='recognition'
                and e.get('asset_id')==target['asset_id'] and not e.get('target_id'))
            pipeline.sources[target['asset_id']]=sources
        candidate_target={**target,'initial_value':primary}
        candidates=pipeline.collect_candidates(candidate_target,sources)
        target['candidates']=candidates
        proofs={m:support(sources.get(m,{}),candidate_target,primary) for m in ['pp_ocr','hunyuan_ocr']}
        proofs={m:p for m,p in proofs.items() if pipeline.proof_usable(candidate_target,p)}
        conflicts=[m for m,p in candidates.items() if m not in proofs and norm(p['value'])!=norm(primary)]
        allowed=bool(proofs) and not conflicts if pipeline.quick else len(proofs)==2
        if allowed:
            model=next(iter(proofs));proof={**proofs[model],'evidence_id':sources[model]['evidence_id'],
                'source_model':model,'value_structure':structure}
            pipeline.accept(target,primary,1,'原始组合读数的短主值与独立 OCR 原文一致；完整原文及子属性保留',proof)
        row={'target_id':target['id'],'raw_value':raw,'primary':primary,'attributes':structure['attributes'],
            'original_evidence_refs':[ref],'supporting_models':list(proofs),'conflicting_models':conflicts,
            'verification_status':target['status'],'new_model_calls':0}
        audit.append(row)
    if audit:
        pipeline.metrics['structured_primary_reviews']=audit
        pipeline.metrics['structured_primary_review_seconds']=round(time.monotonic()-tick,5)
    return audit
