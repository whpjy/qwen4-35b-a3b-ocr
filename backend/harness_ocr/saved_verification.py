"""Re-evaluate immutable saved source evidence without making model requests."""
import json


def unique_sources(entries):
    grouped={}
    for entry in entries:
        model=entry.get('model')
        if model not in {'pp_ocr','hunyuan_ocr','qwen'}:continue
        # Conflicting saved responses are ambiguous, never pick the most
        # convenient sample or combine crops from different pixel inputs.
        signature=json.dumps({k:entry.get(k) for k in ['asset_id','text','tokens','fields','reading']},sort_keys=True)
        grouped.setdefault(model,{})[signature]=entry
    return {model:next(iter(rows.values())) for model,rows in grouped.items() if len(rows)==1}


def reconsider(pipeline):
    entries=[pipeline.tools._evidence(key) for key in pipeline.tools.state['evidence']]
    entries=[e for e in entries if e.get('kind')=='recognition']
    changed=[]
    for target in pipeline.targets:
        if target['status'] in {'verified','not_checked'}:continue
        previous_status=target['status'];target['status']='pending'
        sources=unique_sources(e for e in entries if e.get('asset_id')==target['asset_id'] and not e.get('target_id'))
        pipeline.sources[target['asset_id']]=sources
        target['candidates']=pipeline.collect_candidates(target,sources)
        pipeline.source_consensus(target)
        if target['status']!='verified':
            saved=target.get('stage3',{});crop_id=saved.get('asset_id')
            if crop_id and crop_id in pipeline.tools.state['assets']:
                crop=pipeline.tools._asset(crop_id)
                if crop.get('parent_asset_id')==target['asset_id'] and crop.get('focus_field')==target['key']:
                    local=unique_sources(e for e in entries if e.get('target_id')==target['id'] and e.get('asset_id')==crop_id)
                    if local:pipeline.resolve_crop(target,crop,local)
        if target['status']=='verified':
            changed.append({'target_id':target['id'],'value':target['value'],'stage':target['passed_stage'],
                'basis':'saved_raw_source_evidence_rechecked','new_model_calls':0})
        else:target['status']=previous_status
    return changed
