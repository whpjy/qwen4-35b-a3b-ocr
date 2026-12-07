"""Provider readiness, standalone paths and recognition process lifecycle."""
from __future__ import annotations
import json
import os
from pathlib import Path
import signal
import subprocess
from .config import load_config, load_multimodal_config

ROOT = Path(__file__).resolve().parents[2]

def settings_path() -> Path:
    return Path(os.environ.get('HARNESS_OCR_SETTINGS', str(ROOT / 'config/settings.json'))).expanduser().resolve()


def load_harness_settings() -> dict:
    return json.loads(settings_path().read_text(encoding='utf-8'))

def check_ocr_ready() -> None:
    """The deterministic verification method needs Python and OCR providers only."""
    settings = load_harness_settings()
    vision = load_multimodal_config()
    for model in ('qwen', 'hunyuan_ocr'):
        provider = vision.get_provider(settings['models'][model])
        if provider.requires_api_key and not provider.resolve_api_key():
            raise ValueError(f'请在本地配置或环境变量中设置 {model} 的 API Key')
    load_config().get_provider(settings['models']['pp_ocr'])


def _terminate_tree(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    if os.name == 'nt':
        subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'], capture_output=True)
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.wait()
