"""Timeout failover keeps two independent readers and literal field proof."""
import pytest
from test_verification_orchestration import Pipeline,SourceBackend,run,field


class TimeoutBackend(SourceBackend):
    def recognize(self,model,path,fields):
        if model=='hunyuan_ocr':raise TimeoutError('recognition_deadline: injected Hunyuan timeout')
        if model=='qwen':return {'reading':{'detected_document_type':'commercial_insurance','page_role':'policy',
            'fields':[{'key':'engine_number','label_original':'发动机号','value_original':'OLD101'}]}}
        return {'text':'发动机号：OLD101','tokens':[{'text':'发动机号：','bbox':[10,20,80,40],'score':.99},
            {'text':'OLD101','bbox':[100,20,180,40],'score':.99}]}


def test_standard_mode_can_fall_back_when_hunyuan_times_out(tmp_path):
    p,b=run(tmp_path,backend=TimeoutBackend)
    t=next(t for t in p.targets if t['key']=='engine_number')
    assert not p.quick and t['passed_stage']==1
    assert t['verification_mode']=='pp_ocr_and_qwen_fallback'
    assert field(b)['value_original']=='OLD101'
    assert p.metrics['output_status']=='partial'
    assert p.metrics['source_fallback']['timeout_events']


def test_disagreement_requires_crop_and_never_schedules_hunyuan_again(tmp_path):
    class Different(TimeoutBackend):
        def recognize(self,model,path,fields):
            if model=='pp_ocr':
                result=super().recognize(model,path,fields)
                result['text']=result['text'].replace('OLD101','NEW999')
                result['tokens'][1]['text']='NEW999'
                return result
            return super().recognize(model,path,fields)
    class Focus(Pipeline):
        def extract(self,asset,model,targets,deadline,image=False):
            return {'fields':{t['id']:{'value':'NEW999','label':'发动机号','quote':'发动机号：NEW999'} for t in targets}} if image else {'fields':{}}
    p,b=run(tmp_path,pipeline=Focus,backend=Different)
    t=next(t for t in p.targets if t['key']=='engine_number')
    assert t['passed_stage']==3 and t['changed_stage']==3
    assert field(b)['value_original']=='NEW999'
    assert set(t['stage3']['candidates'])=={'qwen','pp_ocr'}
    assert len(p.metrics['source_fallback']['timeout_events'])==1
    assert p.metrics['source_fallback']['skipped_hunyuan_crops']


def test_single_pp_reading_does_not_resolve_conflicting_field(tmp_path):
    class NoFocusedResult(Pipeline):
        def extract(self,*a,**kw):return {'fields':{}}
    p,b=run(tmp_path,pipeline=NoFocusedResult,backend=SourceDisagreement)
    t=next(t for t in p.targets if t['key']=='engine_number')
    assert t['status']=='needs_review' and not t.get('passed_stage')
    assert field(b)['value_original']=='OLD101'


class SourceDisagreement(TimeoutBackend):
    def recognize(self,model,path,fields):
        result=super().recognize(model,path,fields)
        if model=='pp_ocr':
            result['text']=result['text'].replace('OLD101','NEW999')
            result['tokens'][1]['text']='NEW999'
        return result


def test_non_timeout_failure_does_not_silently_weaken_standard_mode(tmp_path):
    class Invalid(TimeoutBackend):
        def recognize(self,model,path,fields):
            if model=='hunyuan_ocr':raise ValueError('invalid response')
            return super().recognize(model,path,fields)
    class NoCrop(Pipeline):
        def crop(self,t):return None
    p,b=run(tmp_path,pipeline=NoCrop,backend=Invalid)
    t=next(t for t in p.targets if t['key']=='engine_number')
    assert t['status']=='needs_review' and not p.hunyuan_timeout_pages
    assert 'source_fallback' not in p.metrics


def test_fallback_switch_can_be_disabled(tmp_path):
    class Disabled(Pipeline):
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw);self.policy['fallback_on_hunyuan_timeout']=False
        def crop(self,t):return None
    p,b=run(tmp_path,pipeline=Disabled,backend=TimeoutBackend)
    assert not p.hunyuan_timeout_pages
    assert next(t for t in p.targets if t['key']=='engine_number')['status']=='needs_review'


def test_repetition_failure_uses_explicit_two_reader_fallback_and_keeps_partial_status(tmp_path):
    from harness_ocr.reader_repetition import ReaderRepetitionError
    class Repeated(TimeoutBackend):
        def recognize(self,model,path,fields):
            if model=='hunyuan_ocr':raise ReaderRepetitionError('reader_repetition_detected: injected loop')
            return super().recognize(model,path,fields)
    p,b=run(tmp_path,backend=Repeated)
    t=next(t for t in p.targets if t['key']=='engine_number')
    assert t['status']=='verified' and t['verification_mode']=='pp_ocr_and_qwen_fallback'
    assert p.metrics['source_fallback']['repetition_events'] and not p.metrics['source_fallback']['timeout_events']
    assert p.metrics['source_fallback']['reason']=='hunyuan_repetition'
    assert p.metrics['output_status']=='partial' and field(b)['value_original']=='OLD101'


def test_repetition_fallback_switch_does_not_allow_single_source_acceptance(tmp_path):
    from harness_ocr.reader_repetition import ReaderRepetitionError
    class Repeated(SourceDisagreement):
        def recognize(self,model,path,fields):
            if model=='hunyuan_ocr':raise ReaderRepetitionError('reader_repetition_detected: injected loop')
            return super().recognize(model,path,fields)
    class NoCrop(Pipeline):
        def extract(self,*args,**kwargs):return {'fields':{}}
        def crop(self,t):return None
    p,b=run(tmp_path,pipeline=NoCrop,backend=Repeated)
    assert next(t for t in p.targets if t['key']=='engine_number')['status']=='needs_review'
    assert field(b)['value_original']=='OLD101' and field(b)['processing_status']=='needs_review'
