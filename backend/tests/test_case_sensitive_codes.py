"""Case differences in verification codes are independent OCR disagreements."""
import pytest
from harness_ocr.verification_core import choose, support, valid_candidate
from test_verification_orchestration import Pipeline, SourceBackend, run, field

KEY = 'policy_verification_code'
LABEL = '保单验真码'
LOWER = 'pcguTmGTymNTkdQPhb'
UPPER = 'pcguTmGTYmNTkdQPhb'


def test_source_proof_and_votes_preserve_code_case():
    target = {'key': KEY, 'label': LABEL}
    source = LABEL + '：' + UPPER
    assert support(source, target, LOWER) is None
    assert support(source, target, UPPER)['value_fragments'] == [UPPER]
    assert not valid_candidate(source, target, {'label': LABEL, 'value': LOWER, 'quote': source})
    assert choose(KEY, {'pp_ocr': UPPER, 'qwen': LOWER}, .999)[0] is None
    assert choose(KEY, {'pp_ocr': UPPER, 'qwen': LOWER, 'hunyuan_ocr': UPPER})[0] == UPPER
    # The profile is reusable for other case-sensitive codes.
    assert choose('other_code', {'pp_ocr': UPPER, 'qwen': LOWER}, profile='case_sensitive_code')[0] is None
    assert choose('vin', {'pp_ocr': 'lnkacbee2tw573014', 'qwen': 'LNKACBEE2TW573014'})[0]


@pytest.mark.parametrize('focused_value,expected_status', [(UPPER, 'verified'), (LOWER, 'needs_review')])
def test_hunyuan_timeout_cannot_accept_case_disagreement_without_review(tmp_path, focused_value, expected_status):
    class CodeBackend(SourceBackend):
        def recognize(self, model, path, fields):
            if model == 'hunyuan_ocr':
                raise TimeoutError('recognition_deadline: injected timeout')
            if model == 'qwen':
                return {'reading': {'detected_document_type': 'commercial_insurance', 'page_role': 'policy',
                    'fields': [{'key': KEY, 'label_original': LABEL, 'value_original': LOWER}]}}
            return {'text': LABEL + '：' + UPPER, 'tokens': [
                {'text': LABEL + '：', 'bbox': [10, 20, 80, 40], 'score': .99},
                {'text': UPPER, 'bbox': [100, 20, 230, 40], 'score': .99}]}

    class CodePipeline(Pipeline):
        def extract(self, asset, model, targets, deadline, image=False):
            return {'fields': {t['id']: {'label': LABEL, 'value': focused_value,
                'quote': LABEL + '：' + focused_value} for t in targets}} if image else {'fields': {}}

    p, business = run(tmp_path, pipeline=CodePipeline, backend=CodeBackend)
    t = next(t for t in p.targets if t['key'] == KEY)
    assert t['status'] == expected_status
    assert not t['stage1_support']['pp_ocr']
    assert t['review_risk']['reasons'] == ['source_disagreement']
    if expected_status == 'verified':
        assert t['passed_stage'] == t['changed_stage'] == 3
        assert field(business, KEY)['value_original'] == UPPER
        assert field(business, KEY)['processing_status'] == 'resolved'
    else:
        assert not t.get('passed_stage')
        assert field(business, KEY)['processing_status'] == 'needs_review'
