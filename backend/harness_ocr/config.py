"""The three OCR connections, independent of the original platform config."""
from __future__ import annotations
from dataclasses import dataclass, field, fields
import os
from pathlib import Path
from typing import Any
import yaml

ROOT = Path(__file__).resolve().parents[2]
ConfigError = ValueError

def config_path() -> Path:
    configured = os.getenv('HARNESS_OCR_CONFIG')
    if configured:
        return Path(configured).expanduser().resolve()
    local = ROOT / 'config/models.local.yaml'
    return local if local.is_file() else ROOT / 'config/models.example.yaml'

@dataclass(frozen=True)
class LLMProviderConfig:
    name: str
    base_url: str
    model: str = ''
    endpoint: str = '/chat/completions'
    api_key: str = field(default='', repr=False)
    api_key_env: str = ''
    enabled: bool = True
    timeout: float = 120
    max_attempts: int = 1
    temperature: float = 0
    extra_body: dict[str, Any] = field(default_factory=dict)
    input_mode: str = 'vision'
    vision_content_order: str = 'images_first'
    vision_max_image_side: int | None = None
    requires_api_key: bool = True
    max_concurrency: int | None = None
    context_window: int | None = None
    max_output_tokens: int | None = None

    @property
    def service_url(self) -> str:
        return self.base_url.rstrip('/') + self.endpoint

    def resolve_api_key(self) -> str:
        return os.getenv(self.api_key_env, '').strip() or self.api_key

@dataclass(frozen=True)
class ProviderConfig:
    name: str
    base_url: str
    endpoint: str = '/ocr'
    type: str = 'pp_ocrv6'
    health_endpoint: str = '/health'
    enabled: bool = True
    timeout: float = 120
    retries: int = 0
    concurrency: int = 1
    supports_pdf: bool = False
    max_image_side: int | None = None

    @property
    def service_url(self) -> str:
        return self.base_url.rstrip('/') + self.endpoint

@dataclass
class ModelConfig:
    providers: dict[str, Any]

    def get_provider(self, name: str):
        if name not in self.providers or not self.providers[name].enabled:
            raise ValueError(f'模型未配置或未启用：{name}')
        return self.providers[name]

def _load(kind: str) -> ModelConfig:
    path = config_path()
    raw = yaml.safe_load(path.read_text(encoding='utf-8'))
    if not isinstance(raw, dict) or not isinstance(raw.get('providers'), dict):
        raise ValueError('模型配置必须包含 providers 对象')
    cls = LLMProviderConfig if kind == 'vision' else ProviderConfig
    allowed = {f.name for f in fields(cls)}
    providers = {}
    for name, item in raw['providers'].items():
        if not isinstance(item, dict) or item.get('kind') != kind:
            continue
        args = {k: v for k, v in item.items() if k in allowed}
        args['name'] = name
        provider = cls(**args)
        if not provider.base_url.startswith(('http://', 'https://')):
            raise ValueError(f'模型服务地址必须是 HTTP URL：{name}')
        if not provider.endpoint.startswith('/') or provider.timeout <= 0:
            raise ValueError(f'模型 endpoint 或 timeout 无效：{name}')
        max_side = provider.max_image_side if kind == 'pp_ocr' else provider.vision_max_image_side
        if max_side is not None and max_side < 1:
            raise ValueError(f'模型图片边长无效：{name}')
        if kind == 'vision':
            if not isinstance(provider.requires_api_key, bool):
                raise ValueError(f'模型鉴权开关必须为布尔值：{name}')
            for key in ('max_concurrency', 'context_window', 'max_output_tokens'):
                value = getattr(provider, key)
                if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                    raise ValueError(f'模型 {key} 必须为正整数：{name}')
            if (provider.context_window and provider.max_output_tokens
                    and provider.max_output_tokens >= provider.context_window):
                raise ValueError(f'模型输出预算必须小于上下文：{name}')
        providers[name] = provider
    return ModelConfig(providers)

def load_multimodal_config() -> ModelConfig:
    return _load('vision')

def load_config() -> ModelConfig:
    return _load('pp_ocr')
