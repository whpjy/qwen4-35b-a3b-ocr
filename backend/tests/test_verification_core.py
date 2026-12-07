from harness_ocr.verification_core import contains, support, valid_candidate, eligible, choose

def target(key='engine_number', label='发动机号码'):
    return {'key': key, 'label': label, 'aliases': ['发动机号']}

def test_substrings_do_not_validate_incorrect_identifiers():
    assert not contains('发动机号 26126845', '126845')
    assert not contains('VIN LSVAF60C0NN029974', 'LSVAF60C0NN02997')
    assert contains('发动机号： 24KG25C65267', '24KG25C65267')
    assert not contains('发动机号 24KG25C65267', '24KG25C85267')
    assert not contains('使用性质：非营业货车', '营业货车')

def test_global_occurrence_is_not_field_support():
    text = '发动机号\nABC123\n其他\n其他\n其他\n其他\n车架号\nXYZ987'
    assert support(text, target(), 'XYZ987') is None
    assert support(text, target(), 'ABC123') is not None

def test_extracted_quotes_must_be_real_and_label_bound():
    body = '发动机号\nABC123'
    assert valid_candidate(body, target(), {'label':'发动机号','value':'ABC123','quote':body})
    assert not valid_candidate(body, target(), {'label':'发动机号','value':'ABC124','quote':'发动机号 ABC124'})
    assert not valid_candidate(body, target(), {'label':'车架号','value':'ABC123','quote':body})

def test_every_text_key_uses_the_same_complete_value_limit():
    assert eligible('policy_number', 'PDAA202653310000038946')
    assert not eligible('special_agreements', '长'*51)
    assert eligible('brand_model', '长'*30)
    assert eligible('brand_model', '长'*50)
    assert not eligible('brand_model', '长'*51)
    assert not eligible('brand_model', '长'*31,max_chars=30)
    assert not eligible('brand_model', '长'*21, max_chars=20)
    assert eligible('insurer_seal_text', '保险章')
    assert eligible('new_field_never_in_a_dictionary', '字'*50)
    assert not eligible('policy_number', 'A'*51)
    assert not eligible('name', '')

def test_high_pp_confidence_cannot_force_three_way_conflict():
    value, ranking = choose('engine_number', {'pp_ocr':'ABC1','hunyuan_ocr':'ABC2','qwen':'ABC3'}, .999)
    assert value is None and len(ranking) == 3
    value, _ = choose('engine_number', {'pp_ocr':'ABC1','hunyuan_ocr':'ABC1','qwen':'ABC3'}, .99)
    assert value == 'ABC1'

def test_repeated_extractor_does_not_count_as_independent_vote():
    assert choose('vin', {'pp_ocr':'LSVAF60C0ND29974','hunyuan_ocr':'LSVAF60C0ND29974','qwen':'LSVAF60C0ND29974'}, .999)[0] is None

def test_absent_or_long_values_are_not_implicitly_verified():
    assert not eligible('engine_number', '')
    assert eligible('special_agreements', '短条款', long_text=True)
    assert not eligible('special_agreements', '字'*51, long_text=True)
    assert not eligible('arbitrary', ' \n\t ')
    assert not eligible('arbitrary', True)
