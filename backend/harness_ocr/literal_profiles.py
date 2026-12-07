"""OCR literal forms are separate from business/registration validity."""
import re
import unicodedata


def profile_for(key,declared=''):
    return declared or {'license_plate':'vehicle_plate','vin':'vin','车辆识别代号':'vin',
                       'policy_verification_code':'case_sensitive_code'}.get(key,'')


def assess(key,value,profile=''):
    kind=profile_for(key,profile)
    text=''.join(unicodedata.normalize('NFKC',str(value)).split()).upper()
    form='text' if text else 'empty'
    allowed=bool(text)
    if kind=='vin':
        allowed=re.fullmatch(r'[A-HJ-NPR-Z0-9]{17}',text) is not None
        form='identifier' if allowed else 'unrecognized_literal'
    elif kind=='vehicle_plate':
        separator=r'[-·•‧]?'
        complete=bool(re.fullmatch(r'[\u4e00-\u9fff][A-Z]'+separator+r'[A-Z0-9]{5,6}',text))
        # Some documents print a masked/temporary mark followed by a short
        # registration-state suffix. Preserve that complete literal (including
        # every separator), rather than rewriting it into a registered plate.
        masked=bool('*' in text and re.fullmatch(r'[\u4e00-\u9fff][A-Z*]'+separator+r'[A-Z0-9*]{1,6}',text))
        annotated=bool(re.fullmatch(r'[\u4e00-\u9fff][A-Z*]'+separator+r'[A-Z0-9*]{1,6}(?:新|新车|未上牌|未登记)',text) and '*' in text)
        state=bool(re.fullmatch(r'(?:(?:暂|尚)?未(?:上牌|登记|注册)|新车|无号牌|未取得号牌)',text))
        form='plate_text' if complete else 'masked_state_text' if annotated else 'masked_text' if masked else 'registration_state' if state else 'unrecognized_literal'
        allowed=complete or masked or annotated or state
    return {'profile':kind,'literal_form':form,'ocr_candidate_allowed':allowed,
        'business_validity':'not_assessed','original_value_preserved':True,
        'registration_number_present':True if kind=='vehicle_plate' and form=='plate_text' else
            False if kind=='vehicle_plate' and form in {'masked_text','masked_state_text','registration_state'} else None}
