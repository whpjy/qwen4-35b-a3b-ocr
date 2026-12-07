"""The commercial deployment must not expose legacy pages or methods."""
import json
import pytest
from fastapi.testclient import TestClient
from harness_ocr.app import create_app
from harness_ocr import workbench
from test_integrated import png


@pytest.fixture
def commercial_client(monkeypatch, tmp_path):
    import harness_ocr.app as app_module
    dist = tmp_path / 'frontend/dist'
    dist.mkdir(parents=True)
    (dist / 'index.html').write_text('commercial-only-ui', encoding='utf-8')
    monkeypatch.setattr(app_module, 'ROOT', tmp_path)
    monkeypatch.setattr(workbench, 'check_ocr_ready', lambda: None)
    service = workbench.HarnessWorkbench(tmp_path / 'sessions', commercial_only=True)
    monkeypatch.setattr(workbench, 'manager', lambda request: service)
    monkeypatch.setattr(service, '_execute', lambda session_id: service._update(session_id, status='completed'))
    with TestClient(create_app(commercial_only=True)) as client:
        yield client, service
    service.shutdown()


def test_only_commercial_page_and_options(commercial_client):
    client, _ = commercial_client
    assert client.get('/').text == 'commercial-only-ui'
    assert client.get('/commercial-insurance').status_code == 200
    for path in ['/harness', '/redoc', '/openapi.json']:
        assert client.get(path).status_code == 404
    assert client.post('/api/v2.2/documents/extract', json={}).status_code in {404, 405}
    options = client.get('/api/v1/ocr/options').json()
    assert options['available']
    assert [d['key'] for d in options['documents']] == ['commercial_insurance']


def test_local_api_guide_explains_actual_async_protocol(commercial_client):
    client, _ = commercial_client
    response = client.get('/api-docs')
    assert response.status_code == 200
    assert response.headers['content-type'].startswith('text/html')
    for text in ['three_model_verification_quick', 'commercial_insurance', 'multipart/form-data',
                 'business_result', 'standard_fields', 'output_status', 'partial', '/downloads/result', 'requests.post']:
        assert text in response.text
    assert 'cdn.jsdelivr' not in response.text
    assert client.get('/docs').url.path == '/api-docs'
    assert 'harness' not in response.text.lower()


@pytest.mark.parametrize('document,mode', [('business_license', 'three_model_verification_quick'),
    ('commercial_insurance', 'harness'), ('commercial_insurance', 'fast'), ('commercial_insurance', 'three_model_verification')])
def test_other_materials_and_methods_are_rejected(commercial_client, document, mode):
    client, service = commercial_client
    response = client.post('/api/v1/ocr/sessions', data={'document': document, 'execution_mode': mode}, files={'files': ('test.png', png(), 'image/png')})
    assert response.status_code == 400
    assert service.sessions() == []


def test_quick_upload_prepares_case_without_harness_artifacts(commercial_client):
    client, service = commercial_client
    response = client.post('/api/v1/ocr/sessions', data={'document': 'commercial_insurance', 'execution_mode': 'three_model_verification_quick'}, files={'files': ('test.png', png(), 'image/png')})
    assert response.status_code == 200, response.text
    root = service._run_dir(service._metadata(response.json()['id']))
    assert not (root / 'harness.overlay.yml').exists()
    assert 'upstream' not in json.loads((root / 'run.json').read_text(encoding='utf-8'))
    assert json.loads((root / 'case.json').read_text(encoding='utf-8'))['execution_mode'] == 'three_model_verification_quick'


def test_commercial_links_use_only_ocr_prefix(commercial_client):
    client, _ = commercial_client
    assert client.get('/api/v1/harness/sessions').status_code == 404
    assert client.get('/api/v1/harness/options').status_code == 404
    response = client.post('/api/v1/ocr/sessions', data={'document': 'commercial_insurance',
        'execution_mode': 'three_model_verification_quick'}, files={'files': ('test.png', png(), 'image/png')})
    assert response.status_code == 200
    detail = client.get('/api/v1/ocr/sessions/' + response.json()['id']).json()
    for item in [*detail['assets'], *detail['uploads']]:
        assert item['url'].startswith('/api/v1/ocr/sessions/')
        assert client.get(item['url']).status_code == 200
    assert client.post('/api/v1/ocr/sessions/' + response.json()['id'] + '/cancel').status_code == 200
    assert 'harness' not in client.get('/api/health').text.lower()
