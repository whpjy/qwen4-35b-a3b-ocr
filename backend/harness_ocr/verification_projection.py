"""Project verified fields by source identity, retaining literal OCR provenance."""
from collections import defaultdict
from .verification_core import norm, value_norm


def _review(target,reason):
    target.update(status='needs_review',reason=reason,value=target['initial_value'])
    target.pop('passed_stage',None);target.pop('changed_stage',None)


def _slot(pipeline,payload,target):
    if target.get('projection_eligible') is False:return None
    if target.get('native_binding'):
        if target['status'] == 'not_checked':
            return None
        from .verification_scope import native_slot
        return native_slot(pipeline,payload,target)
    page=pipeline.tools._asset(target['asset_id'])['source_page']
    if target.get('context'):
        items=[item for item in payload.get('insurance_items',[]) if item.get('image_index')==page
               and norm(item['name'])==norm(target['context'])]
        candidates=[a for item in items for a in item['attributes']
                    if a.get('key')==target['key'] or norm(a.get('label_original',''))==norm(target['label'])]
    elif target['path'].startswith('extra_fields.'):
        candidates=[a for a in payload.get('extra_fields',[]) if a.get('image_index')==page and
                    (a.get('key')==target['key'] or norm(a.get('label_original',''))==norm(target['label']))]
    else:
        candidates=[s for s in pipeline.slots(payload) if s['key']==target['key']]
        if (not candidates and target['status']=='verified' and 'standard_fields' in payload
                and target['key'] in pipeline.definitions):
            definition=pipeline.definitions[target['key']]
            slot={'key':definition.key,'label':definition.label,'ordinal':definition.ordinal,
                  'group_id':definition.group_id,'core':False,'value':None,'value_original':'',
                  'value_normalized':None,'value_status':'unresolved','processing_status':'not_extracted',
                  'source_observation_ids':[],'evidence_refs':[],'issues':['no_supported_observation']}
            payload['standard_fields'].append(slot);candidates=[slot]
        if len(candidates)>1:
            registry={e['evidence_id']:e for e in payload.get('evidence',[])}
            candidates=[s for s in candidates if any(registry.get(r['evidence_id'],{}).get('page_number')==page
                        for r in s.get('evidence_refs',[]))]
    if len(candidates)>1:
        exact=[s for s in candidates if value_norm(s.get('value_original',''), target)==value_norm(target['initial_value'], target)]
        if len(exact)==1:candidates=exact
    return candidates[0] if len(candidates)==1 else None


def project(pipeline,payload):
    from .structured_primary_review import review as review_primary_spans
    review_primary_spans(pipeline,payload)
    pipeline._native_review_slots = {}
    _refresh_identity(payload)
    from .semantic_guard import guard_target
    for t in pipeline.targets:
        if t['status']=='verified':
            verdict=guard_target(pipeline,t,t['value'],'projection')
            if not verdict['allowed']:
                _review(t,'候选不符合字段声明的机构层级，保留初读及原始证据待复核')
            else:
                from .verification_constraints import guard_proof
                if not guard_proof(pipeline,t,t.get('selected_evidence'),'projection',t['value'])['allowed']:
                    _review(t,'候选标签缺少角色证据或限定词冲突，未覆盖初读')
    # Explicit fragment anchors define what this field can contain. A label
    # supplied by a model does not turn a different heading into that field.
    def outside_fragment(key,value):
        d=pipeline.definitions.get(key)
        return bool(d and d.extraction_mode=='text_fragment' and d.text_anchors and value and
                    not any(norm(a) in norm(value) for a in d.text_anchors))
    def outside_profile(key,value):
        d=pipeline.definitions.get(key)
        if not d or not getattr(d,'value_profile','') or not value:return False
        from .literal_profiles import assess
        return not assess(key,value,d.value_profile)['ocr_candidate_allowed']
    def outside_value_role(key,value):
        d=pipeline.definitions.get(key)
        return bool(d and value and any(norm(part) in norm(value) for part in d.value_exclusions if norm(part)))
    ignored=set()
    for o in payload.get('observations',[]):
        definition=pipeline.definitions.get(o.get('key'))
        from .semantic_guard import decision
        scope_invalid=bool(definition and not decision(getattr(definition,'semantic_scope','unrestricted'),
            '',o.get('value_original',''))['allowed'])
        profile_invalid=outside_profile(o.get('key'),o.get('value_original',''))
        role_invalid=outside_value_role(o.get('key'),o.get('value_original',''))
        if outside_fragment(o.get('key'),o.get('value_original','')) or scope_invalid or profile_invalid or role_invalid:
            ignored.add(o['observation_id'])
            o['processing_status']='needs_review'
            o.setdefault('issues',[]).append('outside_declared_value_role' if role_invalid else 'outside_declared_literal_profile' if profile_invalid else
                'outside_declared_semantic_scope' if scope_invalid else 'outside_declared_fragment_scope')
            pipeline.metrics.setdefault('scope_ignored_observations',[]).append(o['observation_id'])
    # A semantically different observation cannot erase the only compatible
    # literal observation. Restore the original model reading, with its exact
    # references, as NEEDS REVIEW; this supplies no independent OCR vote.
    from .semantic_guard import organization_shape
    for slot in pipeline.slots(payload):
        definition=pipeline.definitions.get(slot['key'])
        if outside_value_role(slot['key'],slot.get('value_original','')):
            slot.update(value_original='',value_normalized=None,
                value_status='unresolved' if 'standard_fields' in payload else None,processing_status='needs_review')
            if 'value' in slot:slot['value']=None
            slot.setdefault('issues',[]).append('excluded_value_role_requires_review')
        entity_scope=bool(definition and getattr(definition,'semantic_scope','unrestricted')=='organization_entity')
        fragment_scope=bool(definition and definition.extraction_mode=='text_fragment' and definition.text_anchors)
        literal_scope=bool(definition and getattr(definition,'value_profile',''))
        if not entity_scope and not fragment_scope and not literal_scope:continue
        observations=[o for o in payload.get('observations',[]) if o.get('key')==slot['key'] and o.get('value_original')]
        invalid_observations=[o for o in observations if o['observation_id'] in ignored]
        valid=[o for o in observations if o['observation_id'] not in ignored]
        values={value_norm(o['value_original'], {'key':slot['key'], 'value_profile':definition.value_profile}) for o in valid}
        if (slot.get('value_original') or not invalid_observations or len(values)!=1 or
                payload.get('assessments',{}).get('policy_identity_status')=='mismatch'):continue
        chosen=next((o for o in valid if o.get('evidence_refs') and
                     (not entity_scope or organization_shape(o['value_original'])['level']=='organization_entity')),None)
        if chosen is None:continue
        slot.update(value_original=chosen['value_original'],value=None,value_normalized=None,
            value_status='present',processing_status='needs_review',evidence_refs=chosen['evidence_refs'],
            source_observation_ids=[o['observation_id'] for o in valid])
        slot['issues'].append('unique_in_scope_model_reading_restored_requires_review')
        pipeline.metrics.setdefault('scope_restorations',[]).append({'key':slot['key'],
            'value':chosen['value_original'],'source_observation_ids':slot['source_observation_ids'],
            'ignored_observations':[o['observation_id'] for o in invalid_observations],
            'verification_status':'model_reading_not_independent_consensus'})
    invalid={t['id'] for t in pipeline.targets if outside_fragment(t['key'],t['value']) or outside_profile(t['key'],t['value']) or outside_value_role(t['key'],t['value'])}
    for t in pipeline.targets:
        if t['id'] in invalid:_review(t,'原文不符合字段声明的文字区域或内容范围，保留观察但不参与该字段归并')
    bindings={t['id']:None if t['id'] in invalid else _slot(pipeline,payload,t) for t in pipeline.targets}
    grouped=defaultdict(list)
    for t in pipeline.targets:
        if bindings[t['id']] is not None:grouped[id(bindings[t['id']])].append(t)
    for targets in grouped.values():
        verified=[t for t in targets if t['status']=='verified']
        if len({value_norm(t['value'], t) for t in verified})>1:
            for target in verified:_review(target,'同一业务位置存在多个已核验值，保留跨页/记录冲突')
    written=set()
    for i,target in enumerate(pipeline.targets):
        slot=bindings[target['id']]
        if slot is None:
            if target['status']=='verified':_review(target,'无法唯一绑定原页业务字段，未覆盖其他记录')
            continue
        # An unresolved observation on another page is not erased by one
        # accepted page. Keep competing records visible until scope is proved.
        page=pipeline.tools._asset(target['asset_id'])['source_page']
        verified_pages={pipeline.tools._asset(t['asset_id'])['source_page'] for t in grouped[id(slot)]
                        if t['status']=='verified' and value_norm(t['value'], t)==value_norm(target['value'], target)}
        other=[o for o in payload.get('observations',[]) if o.get('key')==target['key']
               and o.get('observation_id') not in ignored
               and o.get('image_index')!=page and o.get('value_original')
               and o.get('image_index') not in verified_pages
               and value_norm(o['value_original'], target)!=value_norm(target['value'], target)]
        if target['status']=='verified' and other:
            _review(target,'其他页存在不同原文观察，保留记录归属冲突')
        if target['status']!='verified':
            if target['status']=='needs_review' or target.get('initial_label_origin'):
                slot['processing_status']='needs_review'
                if 'review_required' in slot:slot['review_required']=True
                slot.setdefault('issues',[]).append('three_model_verification_unresolved')
            continue
        proof=target.get('selected_evidence') or {}
        fragments=proof.get('fragments',[])
        parts=[f['text'][f['start']:f['end']] for f in fragments if f['role']=='value']
        if not fragments or value_norm(''.join(parts), target)!=value_norm(target['value'], target):
            _review(target,'核验值缺少精确原文引用，未覆盖业务值')
            slot['processing_status']='needs_review'
            if 'review_required' in slot:slot['review_required']=True
            slot.setdefault('issues',[]).append('three_model_verification_unresolved')
            continue
        asset=pipeline.tools._asset(proof.get('source_asset_id') or target['asset_id'])
        matrix=asset.get('source_from_asset',[[1,0,0],[0,1,0],[0,0,1]])
        eid=f'verified_{i}';refs=[]
        for j,fragment in enumerate([*fragments,*proof.get('context_fragments',[])]):
            ident=eid+'_'+str(j);box=fragment.get('bbox')
            if box:
                points=[(matrix[0][0]*x+matrix[0][1]*y+matrix[0][2],matrix[1][0]*x+matrix[1][1]*y+matrix[1][2])
                        for x,y in [(box[0],box[1]),(box[0],box[3]),(box[2],box[1]),(box[2],box[3])]]
                box=[min(x for x,y in points),min(y for x,y in points),max(x for x,y in points),max(y for x,y in points)]
            payload['evidence'].append({'evidence_id':ident,'evidence_type':'ocr_block','page_number':asset['source_page'],
                'text':fragment['text'],'source_model':proof.get('source_model','ocr'),'source_run_id':proof['evidence_id'],
                'reading_order':j,'region_id':asset['asset_id'],'asset_id':asset['path'],'bbox':box,'ocr_score':fragment.get('score')})
            if j<len(fragments):refs.append({'evidence_id':ident,'role':fragment['role'],
                'text_span':{'start':fragment['start'],'end':fragment['end']},'text_exact':fragment['text'][fragment['start']:fragment['end']]})
        previous_refs=slot.get('evidence_refs',[]) if id(slot) in written else []
        slot.update(value_original=target['value'],evidence_refs=[*previous_refs,*refs],processing_status='resolved',value_status='present')
        if 'value' in slot:slot['value']=target['value']
        if 'value_normalized' in slot:slot['value_normalized']=None
        if 'review_required' in slot:slot['review_required']=False
        slot['issues']=[s for s in slot.get('issues',[]) if s not in {'no_supported_observation','three_model_verification_unresolved'}]
        slot['issues'].append('three_model_source_backed_verification')
        definition=pipeline.definitions.get(target['key'])
        if definition and getattr(definition,'value_profile',''):
            from .literal_profiles import assess
            target['literal_assessment']=assess(target['key'],target['value'],definition.value_profile)
            slot['issues'].append('ocr_literal_verified_business_validity_not_assessed')
        original=next(a for a in pipeline.originals if a['source_page']==page)
        if 'source_observation_ids' in slot:
            from .documents.registration import source_metadata
            observation={'observation_id':eid,'key':target['key'],'label_original':proof['label'],'value_original':target['value'],
                'value_status':'present','processing_status':'resolved','evidence_refs':refs,'issues':['source_backed_revision'],**source_metadata(original)}
            payload['observations'].append(observation)
            slot['source_observation_ids']=[*(slot['source_observation_ids'] if id(slot) in written else []),eid]
        elif 'source_field_ids' in slot and 'fields' in payload:
            payload['fields'].append({'field_id':eid,'canonical_key':target['key'],'label_original':proof['label'],
                'value_original':target['value'],'value_fragments':parts,'value_normalized':None,'field_type':'text',
                'extraction_status':'supported','value_status':'present','evidence_refs':refs,'corroborating_evidence_refs':[],
                'page_numbers':[page],'review_required':False,'validation_issues':[]})
            slot['source_field_ids']=[*(slot['source_field_ids'] if id(slot) in written else []),eid]
        elif 'observation_id' in slot:
            slot.update(observation_id=eid,label_original=proof['label'])
        target['projected']=True
        written.add(id(slot))
    from .verification_scope import sync_native_slots
    sync_native_slots(pipeline,payload)
    from .structured_projection import split_row_attributes
    pipeline.metrics['structured_value_decompositions']=split_row_attributes(payload)
    _refresh(payload)
    return payload


def _refresh_identity(payload):
    checks=payload.get('assessments',{})
    if 'policy_identity_status' not in checks:return
    from .documents.labels import canonical_identity
    observed=[o for o in payload.get('observations',[]) if o.get('key')=='policy_number'
        and o.get('value_status')=='present' and o.get('value_original')]
    active={ident for slot in payload.get('standard_fields',[]) if slot['key']=='policy_number'
        and slot.get('processing_status')=='resolved' and 'three_model_source_backed_verification' in slot.get('issues',[])
        for ident in slot.get('source_observation_ids',[])}
    # A source-backed revision on the SAME page supersedes its old reading
    # for identity comparison, while both observations remain in the audit.
    # It does not supersede a different page's unresolved/different identity.
    revisions={o['image_index'] for o in observed if o['observation_id'] in active}
    effective=[o for o in observed if o['image_index'] not in revisions or o['observation_id'] in active]
    numbers={canonical_identity(o['value_original']) for o in effective}
    checks['policy_identity_status']='mismatch' if len(numbers)>1 else 'single_number_observed' if numbers else 'insufficient_evidence'
    if len(numbers)<=1:
        payload['warnings']=[w for w in payload['warnings'] if w!='multiple_commercial_policy_numbers_detected']
        for slot in payload.get('standard_fields',[]):
            slot['issues']=[i for i in slot['issues'] if i!='multiple_policy_numbers']


def _refresh(payload):
    """Recompute deterministic checks whose inputs changed after assembly."""
    if 'standard_fields' not in payload:
        if 'extraction_audit' in payload and 'fixed_fields' in payload:
            from .documents.fixed_fields import fixed_audit
            from .documents.schemas_fixed import FixedField
            payload['extraction_audit']=fixed_audit([FixedField.model_validate(s) for s in payload['fixed_fields']]).model_dump(mode='json')
        return
    from .documents.commercial_insurance import amount, coverage_assessment, InsuranceItem
    _refresh_identity(payload)
    from .documents.compulsory_insurance import parse_time,CN
    from decimal import Decimal
    fields={s['key']:s for s in payload['standard_fields']};checks=payload['assessments']
    unresolved=[s['key'] for s in fields.values() if s['core'] and s['processing_status']!='resolved']
    checks['core_unresolved_keys']=unresolved
    checks['extraction_audit']['standard_output_count']=len(fields)
    checks['extraction_audit']['unresolved_core_keys']=unresolved
    def resolved(key):
        s=fields.get(key,{})
        return s.get('value_original') if s.get('processing_status')=='resolved' and s.get('value_status')=='present' else None
    period='not_checked';a=resolved('insurance_start_time');b=resolved('insurance_end_time')
    if a and b:
        a,ap=parse_time(a);b,bp=parse_time(b)
        if a is not None and b is not None:
            if ap!='time' or bp!='time':a=a.astimezone(CN).date();b=b.astimezone(CN).date()
            if a<b:period='consistent'
            elif a>b or ap==bp=='time':period='inconsistent'
    amounts=[amount(v) if (v:=resolved(key)) else None for key in ['total_premium','premium_excluding_tax','vat_amount']]
    premium='not_checked'
    if all(v is not None for v in amounts):premium='consistent' if abs(amounts[0]-amounts[1]-amounts[2])<=Decimal('0.01') else 'inconsistent'
    checks['insurance_period']={'status':period};checks['premium_tax_consistency']={'status':premium}
    mixed=checks.get('policy_identity_status')=='mismatch'
    checks['coverage_standard']=coverage_assessment([InsuranceItem.model_validate(i) for i in payload['insurance_items']],
        incomplete=payload['document']['document_status']=='incomplete',mixed=mixed)
    warnings=set(payload['warnings'])-{'insurance_period_inconsistent','premium_tax_inconsistent'}
    if period=='inconsistent':warnings.add('insurance_period_inconsistent')
    if premium=='inconsistent':warnings.add('premium_tax_inconsistent')
    if any(s['processing_status']=='needs_review' for s in fields.values()):warnings.add('three_model_fields_require_review')
    payload['warnings']=sorted(warnings)
    payload['standard_fields'].sort(key=lambda s:s['ordinal'])
    if warnings and payload['document']['document_status']=='completed':payload['document']['document_status']='completed_with_warnings'
