"""The extracted checkout is runnable without its former parent project."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from fastapi.testclient import TestClient
import pytest

from harness_ocr.app import create_app
from harness_ocr.config import load_multimodal_config
from harness_ocr.runtime import ROOT, check_ocr_ready, load_harness_settings


def test_default_settings_are_deployed_local_hybrid():
    settings = load_harness_settings()
    assert settings['models']['qwen'] == 'qwen4_local_35b_a3b'
    policy = settings['three_model_verification']
    assert (policy['primary_reader'], policy['strategy']) == ('direct24', 'quick')
    assert policy['fallback_on_hunyuan_timeout'] is True
    provider = load_multimodal_config().get_provider(settings['models']['qwen'])
    assert (provider.model, provider.context_window, provider.max_concurrency) == ('Qwen4-35B-A3B', 8192, 1)
    assert not provider.requires_api_key


def test_current_internal_services_do_not_require_keys(monkeypatch):
    for name in ('HUNYUAN_OCR_API_KEY', 'HUNYUAN_API_KEY', 'QWEN_API_KEY'):
        monkeypatch.delenv(name, raising=False)
    providers = load_multimodal_config()
    settings = load_harness_settings()
    for role in ('qwen', 'hunyuan_ocr'):
        provider = providers.get_provider(settings['models'][role])
        assert not provider.requires_api_key
        assert not provider.resolve_api_key()
    check_ocr_ready()


def test_all_application_entries_are_commercial_only():
    with pytest.raises(ValueError):
        create_app(commercial_only=False)
    with TestClient(create_app()) as client:
        assert client.get('/api/health').json()['application'] == 'commercial-insurance-ocr'
        assert client.get('/api-docs').status_code == 200
        for path in ['/harness', '/api/v1/harness/options', '/openapi.json']:
            assert client.get(path).status_code == 404


@pytest.mark.parametrize('script', ['serve.py', 'recognize.py'])
def test_cli_help_runs_from_outside_checkout(script, tmp_path):
    result = subprocess.run([sys.executable, str(ROOT / 'scripts' / script), '--help'],
                            cwd=tmp_path, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert 'usage:' in result.stdout


def test_recognition_core_is_unchanged_after_line_ending_normalization():
    manifest = json.loads((ROOT / 'docs/source-manifest.json').read_text(encoding='utf-8'))
    for name in ['three_model_verification.py', 'commercial_primary.py', 'verification_core.py',
                 'verification_projection.py', 'reader_repetition.py', 'local_capacity.py',
                 'literal_profiles.py', 'visual_review.py']:
        key = f'backend/harness_ocr/{name}'
        expected = manifest['files'][key]
        assert expected['unchanged'], key
        normalized = (ROOT / key).read_bytes().replace(b'\r\n', b'\n')
        assert hashlib.sha256(normalized).hexdigest() == expected['source_lf_sha256']
