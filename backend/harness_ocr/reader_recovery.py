"""Bounded reader recovery; every additional request reserves its own budget."""
import requests


def failure_kind(exc):
    from .model_client import ReaderCompletionError
    from .reader_repetition import ReaderRepetitionError
    from .image_transport import ModelHTTPError
    seen=set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc,ReaderRepetitionError):return 'repetition_detected'
        if isinstance(exc,ReaderCompletionError):
            return 'output_limit' if exc.finish_reason=='length' else 'unfinished_response'
        if isinstance(exc,requests.ConnectTimeout):return 'connect_timeout'
        if isinstance(exc,requests.ReadTimeout):return 'read_timeout'
        if isinstance(exc,requests.HTTPError):
            status=getattr(getattr(exc,'response',None),'status_code',None)
            return 'transient_http' if status in {408,429,500,502,503,504} else 'http_error'
        if isinstance(exc,TimeoutError):return 'request_deadline'
        if isinstance(exc,ModelHTTPError):return 'transient_http' if exc.status in {408,429,500,502,503,504} else 'http_error'
        exc=exc.__cause__ or exc.__context__
    return 'other'


def expanded_output(payload,cap=16384):
    key='max_completion_tokens' if 'max_completion_tokens' in payload else 'max_tokens'
    current=payload.get(key,4096)
    if not isinstance(current,int) or current>=cap:return None
    return {**payload,key:min(cap,max(8192,current*2))}
