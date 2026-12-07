"""Enumerate textual business values without a field-name eligibility list.

Protocol adapters identify containers, never which business labels deserve
review. Metadata, page IDs and boolean visual judgments are not OCR strings.
"""


def reading_groups(reading, document):
    yield 'fields', reading.get('fields', []), {}
    yield 'extra_fields', reading.get('extra_fields', []), {}
    for i, region in enumerate(reading.get('regions', [])):
        if region.get('detected_document_type') == document and region.get('kind') in {'policy', 'continuation'}:
            yield f'regions.{i}.fields', region.get('fields', []), {}
            if region.get('seal', {}).get('text'):
                yield f'regions.{i}.seal', [_text('insurer_seal', '印章文字', region['seal']['text'])], {
                    'native_binding': {'kind': 'region_seal', 'region_index': i}}
    for i, item in enumerate(reading.get('insurance_items', [])):
        yield f'insurance_items.{i}.attributes', item.get('attributes', []), {'context': item['name']}
        yield f'insurance_items.{i}.name', [_text('row_name', item['name'], item['name'])], {
            'extraction_mode': 'text_fragment', 'text_anchors': [item['name']], 'text_extent': 'cell',
            'native_binding': {'kind': 'item_name', 'name': item['name']}}
    for i, fragment in enumerate(reading.get('special_agreements', [])):
        yield f'special_agreements.{i}', [_text('agreement_text', fragment.get('title') or '特别约定', fragment.get('text', ''))], {
            'native_binding': {'kind': 'agreement_text', 'title': fragment.get('title', '特别约定')}}
    seal = reading.get('seal') or {}
    if seal.get('text'):
        yield 'seal.text', [_text('insurer_seal_text', '保险公司印章文字', seal['text'])], {
            'native_binding': {'kind': 'seal_text'}}
    for i, record in enumerate(reading.get('registration_records', [])):
        for key, value in record.get('business_fields', {}).items():
            yield f'registration_records.{i}.business_fields.{key}', [_text(key, key, value)], {
                'context': record['original_name'],
                'native_binding': {'kind': 'record_field', 'name': record['original_name'], 'field': key}}


def _text(key, label, value):
    return {'key': key, 'label_original': label, 'value_original': value}


def native_slot(pipeline, payload, target):
    binding = target['native_binding']; kind = binding['kind']
    page = pipeline.tools._asset(target['asset_id'])['source_page']
    if kind == 'item_name':
        candidates = [x for x in payload.get('insurance_items', []) if x['image_index'] == page and x['name'] == binding['name']]
        prop = 'name'
    elif kind == 'agreement_text':
        candidates = [x for x in payload.get('special_agreements', {}).get('fragments', [])
                      if x['image_index'] == page and x['title'] == binding['title'] and x['text'] == target['initial_value']]
        prop = 'text'
    elif kind == 'seal_text':
        candidates = [x for x in payload.get('seal_information', {}).get('observations', [])
                      if x['image_index'] == page and x['text'] == target['initial_value']]
        prop = 'text'
    elif kind == 'record_field':
        candidates = [x for x in payload.get('registration_records', [])
                      if x['image_index'] == page and x['original_name'] == binding['name']
                      and x['business_fields'].get(binding['field']) == target['initial_value']]
        prop = 'business_fields'
    elif kind == 'region_seal':
        registry = {e['evidence_id']: e for e in payload.get('evidence', [])}
        candidates = [s for s in pipeline.slots(payload) if s['key'] == target['key']
                      and s.get('value_original') == target['initial_value'] and any(
                          registry.get(ref['evidence_id'], {}).get('page_number') == page
                          for ref in s.get('evidence_refs', []))]
        return candidates[0] if len(candidates) == 1 else None
    else:
        # Region/record identity must be proved before binding a fixed slot.
        # Keep an enrolled value unresolved instead of overwriting another policy.
        return None
    if len(candidates) != 1:
        return None
    owner = candidates[0]
    identity = (id(owner), prop, binding.get('field'))
    if identity not in pipeline._native_review_slots:
        slot = {'value_original': target['initial_value'], 'evidence_refs': [],
                'processing_status': 'needs_review', 'issues': []}
        pipeline._native_review_slots[identity] = (slot, owner, prop, binding)
    return pipeline._native_review_slots[identity][0]


def sync_native_slots(pipeline, payload):
    for slot, owner, prop, binding in pipeline._native_review_slots.values():
        if slot['processing_status'] != 'resolved':
            if 'issues' in owner and 'three_model_verification_unresolved' not in owner['issues']:
                owner['issues'].append('three_model_verification_unresolved')
            continue
        if prop == 'business_fields':
            owner[prop][binding['field']] = slot['value_original']
            owner['business_field_refs'][binding['field']] = slot['evidence_refs']
        else:
            owner[prop] = slot['value_original']
            owner['evidence_refs'] = slot['evidence_refs']
    agreements = payload.get('special_agreements')
    if agreements and agreements.get('fragments') and any(
            b['kind'] == 'agreement_text' for _, _, _, b in pipeline._native_review_slots.values()):
        agreements['text'] = '\n'.join(x['text'] for x in agreements['fragments'])
    # Seal text is textual evidence only. Never derive presence or color from it.
    seal = payload.get('seal_information')
    reviewed = [s for s, _, _, b in pipeline._native_review_slots.values() if b['kind'] == 'seal_text']
    if seal and seal.get('observations') and reviewed:
        from .verification_core import norm
        observations = seal['observations']
        values = list(dict.fromkeys(x['text'] for x in observations if x['text']))
        if any(s['processing_status'] == 'resolved' for s in reviewed):
            seal['text'] = '\n'.join(values)
        slot = next((s for s in payload.get('standard_fields', []) if s['key'] == 'insurer_seal_text'), None)
        if slot is not None:
            if reviewed:
                resolved = (len(reviewed) == len(observations) and
                            all(s['processing_status'] == 'resolved' for s in reviewed) and
                            len({norm(v) for v in values}) == 1)
                slot.update(value_original=seal['text'], value=seal['text'] if resolved else None,
                    processing_status='resolved' if resolved else 'needs_review',
                    evidence_refs=[ref for x in observations for ref in x['evidence_refs']])
