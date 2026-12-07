"""Reuse material rules without invoking the old recognition controller."""
import json
from pathlib import Path
import pytest
from harness_ocr.documents.field_schemas import load_schema
from harness_ocr.documents.compulsory_insurance import parse_time,LIMIT_KEYS,validate_options
from harness_ocr.documents.certificate_components import parse_components
from harness_ocr.documents.invoice_checks import money
from harness_ocr.documents.registration import RegistrationPage,SameBookCheck,missing_page_gaps,normalize_record_type
from harness_ocr.documents.schemas import EvidenceRef,TextSpan
from harness_ocr.results import validate_business
from test_integrated import case,Backend,first_round
from harness_ocr.ocr_tools import OCRTools

@pytest.mark.parametrize('kind,counts',[
    ('business_license',[]),('vehicle_certificate',[7,8,10,6,4]),('vehicle_invoice',[5,2,8,6,7,2,4]),
    ('registration_certificate',[]),('commercial_insurance',[9,10,12,8,7]),('compulsory_insurance',[8,5,12,14,17])])
def test_groups_match_business_baseline(kind,counts):
    s=load_schema(kind)
    assert [sum(f.group_id==g.group_id for f in s.fields) for g in s.groups]==counts
    assert [f.ordinal for f in s.fields]==list(range(1,len(s.fields)+1))
    assert not any(f.key in {'qr_code','qrcode'} for f in s.fields)

@pytest.mark.parametrize('raw,expected',[
    ('2025年12月31日24时','2026-01-01T00:00:00+08:00'),('2025-12-31 24:00','2026-01-01T00:00:00+08:00'),
    ('2025年1月1日0时0分','2025-01-01T00:00:00+08:00'),('2025-12-31 24:01',None),('2025-02-30 00:00',None)])
def test_shared_time_parser(raw,expected):
    result,precision=parse_time(raw)
    assert (result.isoformat() if result else None)==expected

@pytest.mark.parametrize('key,label,text,count',[
    ('overall_dimensions','外廓尺寸','4460×1825×1620',0),
    ('overall_dimensions','外廓尺寸','长4460 宽1825 高1620',3),
    ('track_width_front_rear','轮距（前/后）','1500/1510',2)])
def test_components_only_with_explicit_order(key,label,text,count):assert len(parse_components(key,label,text))==count

@pytest.mark.parametrize('raw,expected',[('￥100.00','100.00'),('100,000.00','100000.00'),('免税',None),('1,0',None)])
def test_invoice_amount_parser_does_not_guess(raw,expected):
    result=money(raw);assert (str(result) if result is not None else None)==expected

@pytest.mark.parametrize('pages,expected',[([1,2],[]),([7,8],[]),([1,2,5,6],[3,4]),([10,12],[11])])
def test_registration_only_bounded_missing_pages(pages,expected):
    ref=EvidenceRef(evidence_id='synthetic',role='value',text_span=TextSpan(start=0,end=1))
    readings=[RegistrationPage(image_index=1,actual_page_number=p,status='present',number_status='present',evidence_refs=[ref]) for p in pages]
    check=SameBookCheck(status='consistent',compared_numbers=['1'],verified_image_indices=[1],unverified_image_indices=[],merged_as_same_certificate=True,reasons=[])
    assert [p.actual_page_number for p in missing_page_gaps(readings,check)]==expected

@pytest.mark.parametrize('name,expected',[('转移登记','transfer'),('抵押登记','mortgage'),('解除抵押','mortgage_release'),('解除质押备案','pledge_release'),('查封','seizure'),('解除查封','seizure_release')])
def test_registration_event_semantics(name,expected):assert normalize_record_type(name)==expected

def test_configured_limits_require_all_six_values():
    with pytest.raises(ValueError):validate_options(None,[{'name':'incomplete'}])
    with pytest.raises(ValueError):validate_options('2025-01-01',None)

def test_published_result_cannot_omit_a_fixed_field(tmp_path):
    tools=OCRTools(case(tmp_path),backend=Backend('business_license'));ids=first_round(tools)
    tools.call('submit_document',evidence_ids=ids)
    data=json.loads((tools.run_dir/'business_result.json').read_text(encoding='utf-8'));data['fixed_fields'].pop()
    with pytest.raises(ValueError):validate_business(data,'business_license')
