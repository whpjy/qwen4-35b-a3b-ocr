__test__ = False
"""Offline acceptance of the Harness-controlled six-material integration."""
import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from PIL import Image
from fastapi.testclient import TestClient
from harness_ocr.preparation import prepare
from harness_ocr.ocr_tools import OCRTools, ModelBackend
from harness_ocr.profiles import load_profiles
from harness_ocr.documents.bridge import protocol, flat_fields, assemble
from harness_ocr.documents.field_schemas import load_schema
from harness_ocr.documents.schemas import ModelField
from harness_ocr.documents.registration import RegistrationAnswer, PageReading, RecordReading
from harness_ocr.documents.commercial_insurance import CommercialAnswer, InsuranceItemReading, BusinessReading, SealReading
from harness_ocr.documents.compulsory_insurance import CompulsoryAnswer, PolicyRegion, CompulsoryReading
from harness_ocr.results import load_committed_result, validate_business
from harness_ocr.budget import Budget
from harness_ocr.preprocessing import prepare_inputs
KINDS = list(load_profiles().profiles)

@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr('requests.Session.request', lambda *a, **kw: pytest.fail('External model calls forbidden'))

def png():
    buffer = io.BytesIO()
    Image.new('RGB', (100, 100), 'white').save(buffer, format='PNG')
    return buffer.getvalue()

def case(tmp_path, kind='business_license', files=1):
    paths = []
    for i in range(files):
        p = tmp_path / f'p{i}.png'
        p.write_bytes(png())
        paths.append(p)
    return prepare(paths, kind, output_root=tmp_path / 'runs')

def read(kind, fields=None, page=1):
    if kind == 'commercial_insurance':
        return CommercialAnswer(detected_document_type=kind, page_role='policy', fields=fields or [])
    if kind == 'registration_certificate':
        return RegistrationAnswer(detected_document_type=kind, fields=fields or [], pages=[PageReading(actual_page_number=(page - 1) * 2 + i, page_label=f'第{(page - 1) * 2 + i}页', status='present', certificate_number='210012345678', number_status='present') for i in [1, 2]])
    if kind == 'compulsory_insurance':
        return CompulsoryAnswer(regions=[PolicyRegion(detected_document_type=kind, type_text='机动车交通事故责任强制保险单', fields=[CompulsoryReading(key='policy_number', label_original='保险单号', value_original='COMP001')])])
    return protocol(kind)(detected_document_type=kind, fields=fields or [])

class Backend:

    def __init__(self, kind, visual=None):
        self.kind = kind
        self.visual = visual

    def secrets(self):
        return []

    def recognize(self, model, path, fields):
        if model != 'qwen':
            return {'text': '合成测试文字', 'tokens': [{'text': '合成测试文字', 'bbox': [0.0, 0.0, 80.0, 20.0]}]}
        data = (self.visual(self.context_asset) if self.visual else read(self.kind, page=self.context_asset['source_page'])).model_dump(mode='json')
        return {'reading': data, 'fields': flat_fields(self.kind, data)}

    def extract(self, text, fields):
        data = protocol(self.kind).model_validate({'regions': []} if self.kind == 'compulsory_insurance' else {'detected_document_type': self.kind, 'fields': []}).model_dump(mode='json')
        return {'reading': data, 'fields': flat_fields(self.kind, data)}

def first_round(tools):
    native = []
    for item in tools.case['inputs']:
        page = []
        for model in ['pp_ocr', 'hunyuan_ocr', 'qwen']:
            result = tools.call('recognize_image', asset_id=item['asset_id'], model=model)
            if model != 'qwen':
                result = tools.call('extract_candidates', evidence_id=result['evidence_id'])
            native.append(result['evidence_id'])
            page.append(result['evidence_id'])
        tools.call('compare_candidates', evidence_ids=page)
    return native
