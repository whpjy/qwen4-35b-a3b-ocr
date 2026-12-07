"""Bounded local reader transport; never trim prompts or evidence to fit."""
import base64
from contextlib import contextmanager
import io
import math
import threading
import time

from PIL import Image

_lock = threading.Lock()
_gates = {}


@contextmanager
def request_slot(client):
    limit = client.config.max_concurrency
    if limit is None:
        yield
        return
    identity = (client.config.service_url, client.config.model, limit)
    with _lock:
        gate = _gates.setdefault(identity, threading.BoundedSemaphore(limit))
    deadline = getattr(client, 'deadline', time.monotonic() + client.config.timeout)
    start = time.monotonic()
    acquired = False
    while not acquired:
        remaining = deadline-time.monotonic()
        if remaining <= 0 or client._cancelled.is_set():
            raise TimeoutError('recognition_deadline: local reader queue expired before submission')
        acquired = gate.acquire(timeout=min(.1, remaining))
    try:
        if client._cancelled.is_set() or time.monotonic() >= deadline:
            raise TimeoutError('recognition_deadline: queued reader was cancelled before submission')
        observer = getattr(client, 'capacity_observer', None)
        if observer:
            observer({'queue_seconds': round(time.monotonic()-start, 4), 'max_concurrency': limit})
        yield
    finally:
        gate.release()


def plan_context(client, payload, headers):
    """llama.cpp renders/tokenizes the full prompt; image token bound is conservative.

    Only output allowance may shrink. Overlong evidence fails explicitly rather
    than truncating OCR text, fields, images or special-agreement instructions.
    """
    window = client.config.context_window
    maximum = client.config.max_output_tokens
    key = 'max_completion_tokens' if 'max_completion_tokens' in payload else 'max_tokens'
    planned = dict(payload)
    if maximum:
        planned[key] = min(payload.get(key, maximum), maximum)
    if not window:
        return planned
    deadline = getattr(client, 'deadline', time.monotonic()+client.config.timeout)
    def post(endpoint, data):
        remaining = deadline-time.monotonic()
        if remaining <= 0 or client._cancelled.is_set():
            raise TimeoutError('recognition_deadline: local context planning expired')
        response = client.get_session().post(client.config.base_url.rstrip('/').removesuffix('/v1')+endpoint,
            headers=headers, json=data, timeout=(min(3, remaining), min(15, remaining)))
        try:
            response.raise_for_status()
            return response.json()
        finally:
            response.close()
    # Do not send image data to the template/tokenizer endpoints: placeholders
    # occupy the correct message positions and image tokens are budgeted below.
    messages, image_tokens = [], 0
    for message in payload['messages']:
        value = dict(message)
        if isinstance(value.get('content'), list):
            parts = []
            for part in value['content']:
                if part.get('type') == 'image_url':
                    uri = part['image_url']['url']
                    if not uri.startswith('data:image/'):
                        raise ValueError('Local context budgeting requires a bounded data URI image')
                    with Image.open(io.BytesIO(base64.b64decode(uri.split(',',1)[1], validate=True))) as image:
                        image_tokens += math.ceil(image.width/32)*math.ceil(image.height/32)+128
                    parts.append('[image]')
                elif part.get('type') == 'text':
                    parts.append(part['text'])
                else:
                    raise ValueError('Unsupported multimodal part in local context planner')
            value['content'] = '\n'.join(parts)
        messages.append(value)
    rendered = post('/apply-template', {'messages': messages, 'add_generation_prompt': True,
        'chat_template_kwargs': payload.get('chat_template_kwargs', {})})['prompt']
    text_tokens = len(post('/tokenize', {'content': rendered, 'add_special': False})['tokens'])
    available = window-text_tokens-image_tokens-256
    if available < 256:
        raise ValueError(f'local_context_exhausted: context={window}, text={text_tokens}, images_upper_bound={image_tokens}; no evidence was truncated')
    planned[key] = min(planned.get(key, maximum or 4096), available)
    client.context_output_capacity = available
    observer = getattr(client, 'capacity_observer', None)
    if observer:
        observer({'context_window': window, 'text_tokens': text_tokens, 'image_tokens_upper_bound': image_tokens,
                  'safety_tokens': 256, 'max_tokens': planned[key]})
    return planned
