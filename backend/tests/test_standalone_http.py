"""Exercise real API/CLI subprocesses with three loopback model services."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time

from PIL import Image
import requests
import yaml

from harness_ocr.runtime import ROOT, _terminate_tree


def test_upload_queue_subprocess_download_and_cli_are_self_contained(tmp_path):
    fields = json.loads((ROOT / 'config/commercial_direct24_prompt.json').read_text(encoding='utf-8'))['fields']
    primary = {key: '' for key in fields}
    primary.update({'保单名称': '机动车商业保险保险单', '保险费合计': '1234.56'})
    source_text = '机动车商业保险保险单\n保险费合计：1234.56'
    calls = []

    class Models(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            calls.append(self.path)
            if self.path.endswith('/apply-template'):
                body = {'prompt': 'synthetic prompt'}
            elif self.path.endswith('/tokenize'):
                body = {'tokens': [1, 2, 3]}
            elif self.path == '/layout-parsing':
                body = {'errorCode': 0, 'result': {'ocrResults': [{'prunedResult': {
                    'rec_texts': source_text.splitlines(), 'rec_boxes': [[10, 10, 280, 30], [10, 40, 280, 70]],
                    'rec_scores': [0.99, 0.99]}}]}}
            elif self.path in {'/qwen/chat/completions', '/hunyuan/chat/completions'}:
                text = source_text if self.path.startswith('/hunyuan') else json.dumps(
                    primary if payload.get('max_tokens') == 3072 else {'fields': []}, ensure_ascii=False)
                body = {'choices': [{'message': {'content': text}, 'finish_reason': 'stop'}],
                        'usage': {'prompt_tokens': 3, 'completion_tokens': 8}}
            else:
                self.send_error(404)
                return
            raw = json.dumps(body, ensure_ascii=False).encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    models = ThreadingHTTPServer(('127.0.0.1', 0), Models)
    threading.Thread(target=lambda: models.serve_forever(poll_interval=.02), daemon=True).start()
    config = yaml.safe_load((ROOT / 'config/models.example.yaml').read_text(encoding='utf-8'))
    model_url = f'http://127.0.0.1:{models.server_port}'
    for name, suffix in [('qwen4_local_35b_a3b', '/qwen'), ('hunyuan_ocr', '/hunyuan'), ('pp_ocrv6', '')]:
        provider = config['providers'][name]
        provider['base_url'] = model_url + suffix
        if provider['kind'] == 'vision':
            provider['requires_api_key'] = False
            provider.pop('api_key_env', None)
    config_path = tmp_path / 'models.yaml'
    config_path.write_text(yaml.safe_dump(config), encoding='utf-8')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    address = f'http://127.0.0.1:{port}'
    environment = {**os.environ, 'HARNESS_OCR_CONFIG': str(config_path),
                   'HARNESS_OCR_SETTINGS': str(ROOT / 'config/settings.json'), 'PYTHONUTF8': '1',
                   'PYTHONPATH': str(ROOT / 'backend')}
    image = tmp_path / 'synthetic.png'
    Image.new('RGB', (300, 180), 'white').save(image)
    process = None
    try:
        with (tmp_path / 'api.log').open('wb') as log:
            process = subprocess.Popen([sys.executable, str(ROOT / 'scripts/serve.py'), '--port', str(port)],
                                       cwd=tmp_path, env=environment, stdout=log, stderr=log,
                                       creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
                                       start_new_session=os.name != 'nt')
            deadline = time.monotonic() + 30
            while True:
                assert process.poll() is None, (tmp_path / 'api.log').read_text(encoding='utf-8')
                try:
                    response = requests.get(address + '/api/health', timeout=1)
                    if response.status_code == 200:
                        break
                except requests.RequestException:
                    pass
                assert time.monotonic() < deadline, 'API startup timed out'
                time.sleep(.1)
            assert response.json()['status'] == 'ok'
            assert requests.get(address + '/api-docs', timeout=3).status_code == 200
            options = requests.get(address + '/api/v1/ocr/options', timeout=3).json()
            assert options['available'] and len(options['documents']) == 1
            if (ROOT / 'frontend/dist/index.html').is_file():
                assert requests.get(address + '/', timeout=3).status_code == 200
            response = requests.post(address + '/api/v1/ocr/sessions',
                                     files={'files': ('synthetic.png', image.read_bytes(), 'image/png')}, timeout=10)
            assert response.status_code == 200, response.text
            task = response.json()
            assert task['execution_mode'] == 'three_model_verification_quick'
            task_url = address + '/api/v1/ocr/sessions/' + task['id']
            deadline = time.monotonic() + 45
            while True:
                detail = requests.get(task_url, timeout=3).json()
                if detail['status'] in {'completed', 'failed', 'cancelled', 'interrupted'}:
                    break
                assert time.monotonic() < deadline, 'Recognition subprocess timed out'
                time.sleep(.1)
            assert detail['status'] == 'completed', detail
            assert detail['verification']['output_status'] == 'complete', detail['verification']
            result = requests.get(task_url + '/downloads/result', timeout=3).json()
            premium = next(f for f in result['standard_fields'] if f['key'] == 'total_premium')
            assert premium['value_original'] == '1234.56' and premium['processing_status'] == 'resolved'
            assert {'/layout-parsing', '/qwen/chat/completions', '/hunyuan/chat/completions'} <= set(calls)
            cli = subprocess.run([sys.executable, str(ROOT / 'scripts/recognize.py'), str(image),
                                  '--output-root', str(tmp_path / 'cli')], cwd=tmp_path, env=environment,
                                 capture_output=True, text=True, encoding='utf-8', timeout=45)
            assert cli.returncode == 0, cli.stderr + cli.stdout
            assert len(list((tmp_path / 'cli').glob('*/business_result.json'))) == 1
    finally:
        if process is not None:
            _terminate_tree(process)
        models.shutdown()
        models.server_close()
