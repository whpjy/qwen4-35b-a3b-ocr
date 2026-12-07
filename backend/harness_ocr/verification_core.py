"""Pure character verification. Scores are evidence ranks, not probabilities."""
import re
import unicodedata

IDENTIFIERS = {'policy_number', 'vin', 'engine_number', 'insured_identity_number',
               'application_confirmation_code', 'certificate_number', '统一社会信用代码'}
ALIASES = {
    'insured_name': ['名称', '姓名/名称'],
    'insured_identity_type': ['证件类型'], 'insured_identity_number': ['证件号码'],
    'insured_phone': ['联系电话', '联系方式'], 'insured_address': ['地址', '住址'],
    'initial_registration_date': ['登记日期'], 'rated_passenger_capacity': ['核定载客'],
    'insurance_start_time': ['保险期间'], 'insurance_end_time': ['保险期间'],
    'insurance_company': ['公司名称'], 'insurer_branch_name': ['公司名称'],
    'insurer_service_phone': ['服务电话'],
    'premium_excluding_tax': ['不含税保险费总计', '不含税保险费总'],
    'total_premium_uppercase': ['保险费合计（人民币大写）'],
    'sales_region': ['限在'],
    'policy_type': ['机动车商业保险保险单', '新能源汽车商业保险保险单'],
}

def norm(value):
    return re.sub(r'\s+', '', unicodedata.normalize('NFKC', str(value))).upper()

def value_norm(value, target):
    """Compare literal codes without erasing case; labels still use norm."""
    text = re.sub(r'\s+', '', unicodedata.normalize('NFKC', str(value)))
    from .literal_profiles import profile_for
    return text if profile_for(target.get('key', ''), target.get('value_profile', '')) == 'case_sensitive_code' else text.upper()

def contains(text, value):
    from .verification_evidence import contains as bounded_contains
    return bounded_contains(text, value)


def field_aliases(target):
    from .documents.labels import expanded_aliases
    return list(expanded_aliases(tuple(dict.fromkeys([target['label'], *target.get('aliases', []), *target.get('contextual_aliases', []), *ALIASES.get(target['key'], []),
        *[label for rule in target.get('value_slices', []) for label in rule['labels']]]))))

def support(source, target, value):
    from .verification_evidence import supported, attach_role_context
    proof=attach_role_context(source, target, supported(source, {**target, 'match_labels': field_aliases(target)}, value))
    if target.get('allow_entity_component'):
        matches=[p for p in source_candidates(source,target) if norm(p['value'])==norm(value)]
        if len(matches)==1:return matches[0]
    return proof


def source_candidates(source, target):
    from .verification_evidence import discover, attach_role_context
    proofs=[attach_role_context(source,target,p) for p in discover(source, {**target, 'match_labels': field_aliases(target)})]
    if target.get('allow_entity_component'):
        from .organization_components import component
        proofs=[component(target,p) for p in proofs]
    return proofs


def candidate_proof(source, target, candidate):
    from .verification_evidence import extracted_proof, attach_role_context
    proof=attach_role_context(source,target,extracted_proof(source, {**target, 'match_labels': field_aliases(target)}, candidate))
    if proof is None and target.get('allow_entity_component') and isinstance(candidate,dict):
        from .documents.labels import compatible
        value,label,quote=(candidate.get(k,'') for k in ['value','label','quote'])
        if all(isinstance(v,str) and v.strip() for v in [value,label,quote]) and compatible(label,field_aliases(target)):
            proof=support(source,target,value)
            if proof and norm(quote) not in norm(proof['quote']):proof=None
    return proof


def valid_candidate(source, target, candidate):
    return candidate_proof(source, target, candidate) is not None


def eligible(key, value, long_text=False, max_chars=50):
    # Field metadata describes meaning, not eligibility. Count the complete
    # observed value, including qualifiers and named attributes, before splitting.
    # Keep the old signature for callers; neither key nor long_text is a gate.
    return isinstance(value, str) and 0 < len(norm(value)) <= max_chars


def replacement_allowed(target, value):
    """Independent agreement cannot justify destroying a text's original span."""
    if target.get('extraction_mode') != 'text_fragment' and not target.get('self_label_value'):
        return True
    old, new = norm(target.get('initial_value', '')), norm(value)
    if not new or re.fullmatch(r'\([^()]*\)', new):
        return False
    return not (old and new != old and new in old)

def format_ok(key, value, profile=''):
    from .literal_profiles import assess
    return assess(key,value,profile)['ocr_candidate_allowed']

def choose(key, candidates, pp_score=None, profile=''):
    """One vote per OCR source, two sources minimum, explicit winning margin."""
    groups = {}
    for model, value in candidates.items():
        if value and format_ok(key, value,profile):
            group = groups.setdefault(value_norm(value, {'key':key,'value_profile':profile}), {'value': value, 'models': []})
            group['models'].append(model)
    ranking = []
    for group in groups.values():
        bonus = .2 * max(0, min(1, pp_score or 0)) if 'pp_ocr' in group['models'] else 0
        ranking.append({**group, 'score': len(group['models']) + bonus})
    ranking.sort(key=lambda row: row['score'], reverse=True)
    if not ranking:
        return None, ranking
    best = ranking[0]
    margin = best['score'] - (ranking[1]['score'] if len(ranking) > 1 else 0)
    return (best['value'] if len(best['models']) >= 2 and margin >= .5 else None), ranking
