"""Small OpenAI-compatible reader client; no platform extraction pipelines."""
from __future__ import annotations
import json, re, threading, time
from collections.abc import Callable
from pathlib import Path
from typing import Any
import requests
from .config import LLMProviderConfig
JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)

class ReaderCompletionError(ValueError):
    def __init__(self,finish_reason):
        self.finish_reason=finish_reason
        super().__init__('Reader completion truncated or unfinished: '+str(finish_reason))

def _repair_truncated_final_json_string(raw: str) -> dict[str, Any] | None:
    """Repair only an object whose final string value ended before ``\"}``."""

    candidates = [raw]
    start = raw.find("{")
    if start > 0:
        candidates.append(raw[start:])

    for candidate in candidates:
        try:
            json.loads(candidate)
        except json.JSONDecodeError as exc:
            if not exc.msg.startswith("Unterminated string"):
                continue
        else:
            continue

        try:
            repaired = json.loads(candidate + '\"}')
        except json.JSONDecodeError:
            continue
        if isinstance(repaired, dict):
            return repaired
    return None

def parse_json_value(
    text: str,
    *,
    repair_truncated_final_string: bool = False,
) -> Any:
    """Accept plain/fenced JSON or explanatory text around a JSON value."""

    raw = text.strip()
    fence_match = JSON_FENCE_RE.search(raw)
    if fence_match:
        raw = fence_match.group(1).strip()
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        start = raw.find("{")
        end = raw.rfind("}")
        if start < 0 or end <= start:
            if repair_truncated_final_string:
                repaired = _repair_truncated_final_json_string(raw)
                if repaired is not None:
                    return repaired
            raise
        try:
            value = json.loads(raw[start : end + 1])
        except json.JSONDecodeError:
            if repair_truncated_final_string:
                repaired = _repair_truncated_final_json_string(raw)
                if repaired is not None:
                    return repaired
            raise
    return value

def parse_streaming_content(response: requests.Response, observer=None, usage_observer=None,
                            completion_observer=None, repetition_guard=False) -> str:
    """Collect final answer content from an OpenAI-compatible SSE response."""

    content_parts: list[str] = []
    finish_reason = None
    total=0;next_check=4000;guard=None
    try:
        for raw_line in response.iter_lines(decode_unicode=True):
            if isinstance(raw_line, bytes):
                line = raw_line.decode("utf-8")
            else:
                line = raw_line or ""
            line = line.strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get('usage') and usage_observer:
                usage_observer(chunk['usage'])
            choices = chunk.get("choices") or []
            if not choices:
                continue
            if choices[0].get('finish_reason') is not None:
                finish_reason = choices[0]['finish_reason']
            delta = choices[0].get("delta") or {}
            content = delta.get("content")
            if content:
                content_parts.append(str(content));total+=len(str(content))
                if observer:
                    observer(str(content))
                if repetition_guard and total>=next_check:
                    from .reader_repetition import tail_repetition, ReaderRepetitionError
                    guard=tail_repetition(''.join(content_parts)[-8192:])
                    next_check=total+1000
                    if guard:
                        raise ReaderRepetitionError('reader_repetition_detected: generated tail repeats; partial OCR was rejected')
        if repetition_guard and guard is None:
            from .reader_repetition import tail_repetition, ReaderRepetitionError
            guard=tail_repetition(''.join(content_parts)[-8192:])
            if guard:raise ReaderRepetitionError('reader_repetition_detected: generated tail repeats; partial OCR was rejected')
    except Exception:
        if completion_observer:
            completion_observer({'finish_reason':'repetition_detected' if guard else 'stream_interrupted',
                'received_finish_reason':finish_reason,'content':''.join(content_parts),'repetition':guard})
        raise
    content = "".join(content_parts)
    if completion_observer:
        completion_observer({'finish_reason':finish_reason,'content':content})
    if finish_reason != 'stop':
        raise ReaderCompletionError(finish_reason)
    if not content.strip():
        raise RuntimeError("模型流式响应未返回最终 content")
    return content

class OpenAICompatibleClient:
    def __init__(
        self,
        config: LLMProviderConfig,
        *,
        session_factory: Callable[[], requests.Session] = requests.Session,
    ) -> None:
        self.config = config
        self._session_factory = session_factory
        self._thread_local = threading.local()

    def _image_part(self, image_path: Path) -> dict[str, Any]:
        """Encode a bounded request copy, preserving the full-resolution asset."""
        from .image_transport import encode_image
        url, info = encode_image(
            image_path, max_side=getattr(self, 'image_max_side', None) or self.config.vision_max_image_side or 2560,
            quality=getattr(self, 'image_quality', 85),
            max_uri_bytes=getattr(self, 'image_max_uri_bytes', 8*1024*1024),
            cache_dir=getattr(self, 'image_cache_dir', None),
            context=getattr(self, 'image_context', None))
        self.image_transport = info
        return {'type': 'image_url', 'image_url': {'url': url}}

    def get_session(self) -> requests.Session:
        session = getattr(self._thread_local, "session", None)
        if session is None:
            session = self._session_factory()
            self._thread_local.session = session
        return session

    def build_general_vision_payload(
        self,
        image_paths: list[Path],
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> dict[str, Any]:
        """Build a free-form image-to-text request without JSON constraints."""

        if self.config.input_mode != "vision":
            raise ValueError(f"Provider {self.config.name} 不是多模态模型")
        if not image_paths:
            raise ValueError("图片识别至少需要一张图片")
        image_parts: list[dict[str, Any]] = []
        for image_path in image_paths:
            image_parts.append(self._image_part(image_path))
        text_part = {"type": "text", "text": user_prompt}
        content = (
            [text_part, *image_parts]
            if self.config.vision_content_order == "text_first"
            else [*image_parts, text_part]
        )
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
            "temperature": self.config.temperature,
        }
        payload.update(self.config.extra_body)
        return payload

    def _complete_payload(self, payload: dict[str, Any]) -> str:
        from .tool_transport import before_deadline
        from .reader_recovery import failure_kind,expanded_output
        self._cancelled=threading.Event();self._active_response=None
        retries=getattr(self,'recovery_attempts',0)
        for attempt in range(retries+1):
            try:
                if hasattr(self,'deadline'):
                    return before_deadline(lambda:self._execute_payload(payload),self.deadline,on_timeout=self._cancel_request)
                return self._execute_payload(payload)
            except Exception as exc:
                kind=failure_kind(exc)
                cap=min(self.config.max_output_tokens or 16384, getattr(self,'context_output_capacity',16384))
                current=dict(payload)
                if hasattr(self,'context_output_capacity'):
                    key='max_completion_tokens' if 'max_completion_tokens' in current else 'max_tokens'
                    current[key]=min(current.get(key,self.config.max_output_tokens or 4096),cap)
                updated=expanded_output(current, cap=cap) if kind=='output_limit' else payload
                remaining=getattr(self,'deadline',time.monotonic())-time.monotonic()
                recover=(attempt<retries and updated is not None and remaining>=getattr(self,'retry_min_seconds',6)
                         and kind in {'output_limit','connect_timeout','transient_http'} and hasattr(self,'retry_reservation'))
                if getattr(self,'recovery_observer',None):
                    self.recovery_observer({'attempt':attempt+1,'failure_kind':kind,'retry_planned':recover,
                        'remaining_seconds':max(0,round(remaining,3))})
                if not recover:raise
                self.retry_reservation()
                payload=updated

    def _cancel_request(self):
        self._cancelled.set()
        response=getattr(self,'_active_response',None)
        if response is not None:
            # Response.close may wait for a socket lock. Cleanup must not
            # extend the caller's deadline or imply server-side cancellation.
            threading.Thread(target=response.close,daemon=True).start()

    def _execute_payload(self, payload: dict[str, Any]) -> str:
        """Execute one request and return its final assistant content."""

        from .local_capacity import request_slot
        with request_slot(self):
            return self._execute_in_slot(payload)

    def _execute_in_slot(self, payload: dict[str, Any]) -> str:

        api_key = self.config.resolve_api_key()
        if not api_key and self.config.requires_api_key:
            raise RuntimeError(
                f"LLM Provider {self.config.name} 缺少 API Key，请配置 "
                f"{self.config.api_key_env or 'llm.yaml api_key'}"
            )
        headers = {
            "Content-Type": "application/json",
        }
        if api_key:
            headers['Authorization'] = f'Bearer {api_key}'
        from .local_capacity import plan_context
        payload = plan_context(self, payload, headers)
        last_error: Exception | None = None
        for attempt in range(1, self.config.max_attempts + 1):
            response = None
            try:
                remaining=getattr(self,'deadline',time.monotonic()+self.config.timeout)-time.monotonic()
                if remaining<=0:raise TimeoutError('recognition_deadline: no request time remaining')
                response = self.get_session().post(
                    self.config.service_url,
                    headers=headers,
                    json=payload,
                    timeout=(min(getattr(self,'connect_timeout',3),remaining),min(self.config.timeout,remaining)),
                    stream=bool(payload.get("stream")),
                )
                self._active_response=response
                if getattr(self,'_cancelled',threading.Event()).is_set():
                    raise TimeoutError('recognition_deadline: late response discarded')
                if response.status_code >= 400:
                    from .image_transport import ModelHTTPError
                    error = ModelHTTPError(response.status_code, response.text[:2000])
                    response.close()
                    raise error
                # Some compatible providers ignore stream=True and explicitly
                # return application/json. Validate that complete envelope;
                # never mistake an empty/unfinished SSE stream for valid JSON.
                json_response='application/json' in getattr(response,'headers',{}).get('Content-Type','').lower()
                if payload.get("stream") and not json_response:
                    try:
                        response.encoding='utf-8'
                        self.last_usage={}
                        def observe(text):
                            if getattr(self,'_cancelled',threading.Event()).is_set():
                                raise TimeoutError('recognition_deadline: stream stopped')
                            if getattr(self,'stream_observer',None):self.stream_observer(text)
                        def completed(data):
                            self.last_completion={k:v for k,v in data.items() if k!='content'}
                            self.last_completion.update(usage=self.last_usage,content_characters=len(data['content']))
                            if getattr(self,'response_observer',None):
                                self.response_observer({**self.last_completion,'content':data['content']})
                        content = parse_streaming_content(response, observe,
                            lambda usage: setattr(self, 'last_usage', usage),completed,
                            getattr(self,'repetition_guard',False))
                    finally:
                        response.close()
                else:
                    body = response.json()
                    self.last_usage = body.get('usage', {})
                    content = body["choices"][0]["message"].get("content") or ""
                    reason=body['choices'][0].get('finish_reason')
                    guard=None
                    if getattr(self,'repetition_guard',False):
                        from .reader_repetition import tail_repetition
                        guard=tail_repetition(content)
                    self.last_completion={'finish_reason':'repetition_detected' if guard else reason,
                        'usage':self.last_usage,'content_characters':len(content)}
                    if guard:self.last_completion.update(received_finish_reason=reason,repetition=guard)
                    if getattr(self,'response_observer',None):self.response_observer({**self.last_completion,'content':content})
                    if guard:
                        from .reader_repetition import ReaderRepetitionError
                        raise ReaderRepetitionError('reader_repetition_detected: partial OCR was rejected')
                    if reason!='stop':raise ReaderCompletionError(reason)
                if not content.strip():
                    raise RuntimeError("模型返回空内容")
                return content
            except Exception as exc:  # noqa: BLE001 - preserve request retries.
                last_error = exc
                from .image_transport import ModelHTTPError
                if isinstance(exc, ModelHTTPError):
                    raise
                if attempt >= self.config.max_attempts:
                    break
                time.sleep(min(2**attempt, 10))
            finally:
                if response is not None:
                    response.close()
                self._active_response=None
        raise RuntimeError(f"模型调用失败：{last_error}") from last_error
