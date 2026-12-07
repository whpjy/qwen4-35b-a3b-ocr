"""Offline regressions: generic verifier fixtures and deployed commercial defaults."""
from pathlib import Path
from urllib.parse import urlparse
import pytest
import requests

@pytest.fixture(autouse=True)
def isolated_settings_and_network(monkeypatch, request):
    root = Path(__file__).resolve().parents[2]
    production = {'test_commercial_primary', 'test_commercial_deployment', 'test_standalone'}
    name = request.module.__name__.rsplit('.', 1)[-1]
    config = root / 'config/models.example.yaml' if name in production else Path(__file__).parent / 'fixtures/models.yaml'
    monkeypatch.setenv('HARNESS_OCR_CONFIG', str(config))
    settings = root / 'config/settings.json' if name in production else Path(__file__).parent / 'fixtures/verification_standard.json'
    monkeypatch.setenv('HARNESS_OCR_SETTINGS', str(settings))
    original_request = requests.Session.request
    def offline_request(session, method, url, *args, **kwargs):
        # Transport regressions start their own loopback HTTP server.
        if urlparse(url).hostname in {'127.0.0.1', 'localhost', '::1'}:
            return original_request(session, method, url, *args, **kwargs)
        pytest.fail('Unexpected external model request')
    monkeypatch.setattr('requests.Session.request', offline_request)
