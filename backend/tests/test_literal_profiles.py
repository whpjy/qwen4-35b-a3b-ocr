import pytest
from harness_ocr.literal_profiles import assess
from harness_ocr.verification_core import choose,format_ok,norm


@pytest.mark.parametrize('value,form',[
    ('云H-2N567','plate_text'),('贵E·9N059','plate_text'),('粤BD12345','plate_text'),
    ('豫*-*','masked_text'),('豫A-*','masked_text'),('粤B12***','masked_text'),
    ('粤A-*新','masked_state_text'),('粤A*新','masked_state_text'),
    ('浙B12***未登记','masked_state_text'),
    ('暂未上牌','registration_state'),('未登记','registration_state'),('新车','registration_state')])
def test_real_plate_literals_can_participate_without_asserting_business_validity(value,form):
    result=assess('license_plate',value)
    assert result['ocr_candidate_allowed'] and result['literal_form']==form
    assert result['business_validity']=='not_assessed'
    assert format_ok('license_plate',value)
    assert choose('license_plate',{'qwen':value,'pp_ocr':value,'hunyuan_ocr':value})[0]==value


@pytest.mark.parametrize('value',['粤:44002610017986052','AB123','云HH-1234567','备注：云H2N567','云H2N56789','云H/2N567'])
def test_unrelated_codes_and_wrong_shapes_are_not_relaxed_into_candidates(value):
    assert not assess('license_plate',value)['ocr_candidate_allowed']
    assert choose('license_plate',{'qwen':value,'pp_ocr':value,'hunyuan_ocr':value})[0] is None


def test_separator_mask_and_alphanumeric_are_exact_not_fuzzy_votes():
    assert norm('云H·2N567')!=norm('云H-2N567')
    assert choose('license_plate',{'qwen':'云H·2N567','pp_ocr':'云H-2N567','hunyuan_ocr':'云H-2N567'})[0]=='云H-2N567'
    assert choose('license_plate',{'qwen':'豫A-*','pp_ocr':'豫*-*','hunyuan_ocr':'豫*-*'})[0]=='豫*-*'
    assert choose('license_plate',{'qwen':'云HSN567','pp_ocr':'云H5N567','hunyuan_ocr':'云H2N567'})[0] is None
    assert choose('license_plate',{'qwen':'云H-2N567'})[0] is None


def test_declared_profile_works_for_an_arbitrary_key_without_loosening_vin():
    assert choose('new_vehicle_mark',{'pp_ocr':'豫*-*','hunyuan_ocr':'豫*-*'},profile='vehicle_plate')[0]=='豫*-*'
    assert not format_ok('vin','LNKFCA4GXSWS535404')
    assert not format_ok('vin','暂未上牌')


def test_masked_state_literals_preserve_every_character_and_require_independent_agreement():
    assert assess('new_field','粤A-*新',profile='vehicle_plate')['registration_number_present'] is False
    assert choose('new_field',{'qwen':'粤A*新','pp_ocr':'粤A-*新','hunyuan_ocr':'粤A-*新'},
        profile='vehicle_plate')[0]=='粤A-*新'
    assert choose('license_plate',{'qwen':'粤A*新','pp_ocr':'粤A-*新'})[0] is None
    for invalid in ['粤A-*备注','粤A-*新能源','粤A-*新车地址','粤A12345新']:
        assert not format_ok('license_plate',invalid)
