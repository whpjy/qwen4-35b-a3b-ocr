"""Bounded deterministic pipeline; the official Harness loop remains unchanged."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import replace
import json
from pathlib import Path
import threading
import time
import uuid
from collections import deque

from .budget import Budget
from .documents.bridge import assemble, blocks_for
from .fast_reading import decode, fast_prompt, visible_lines, block_aliases
from .ocr_tools import OCRTools, ModelBackend, read_json, write_json
from .results import validate_business

CRITICAL = {'policy_number', 'insured_name', 'insured_identity_number', 'vin', 'engine_number',
            'insurance_start_time', 'insurance_end_time', 'total_premium', 'license_plate',
            '统一社会信用代码', '车辆识别代号', 'certificate_number'}


class FastPipeline:
    def __init__(self, root, backend_factory=ModelBackend):
        self.root = Path(root)
        self.tools = OCRTools(self.root)
        self.case = self.tools.case
        self.factory = backend_factory
        policy = self.case['settings'].get('fast', {})
        self.deadline = self.case.get('started_at', time.time()) + policy.get('max_seconds', 60)
        self.ocr_seconds = policy.get('ocr_seconds', 10)
        self.review_seconds = policy.get('review_seconds', 10)
        self.started = time.monotonic()
        self.metrics = {'execution_mode': 'fast', 'stages': [], 'errors': [],
                        'notice': 'One fused reading is not three independent votes.'}
        self.log_lock = threading.Lock()
        self.step = 0

    def emit(self, **event):
        with self.log_lock, (self.root/'harness.events.jsonl').open('a', encoding='utf-8') as out:
            out.write(json.dumps(event, ensure_ascii=False)+'\n')

    def safe_error(self, exc):
        message = f'{type(exc).__name__}: {exc}'
        for secret in self.tools.backend.secrets():
            if secret:
                message = message.replace(secret, '[REDACTED]')
        return message[:1400]

    def backend(self, asset, deadline):
        backend = self.factory(self.case['settings'], self.case.get('field_rules', ''))
        backend.document = self.case['document']
        backend.run_dir = self.root
        backend.context_asset = asset
        backend.context_original_sha256 = self.tools._original_hash(asset)
        backend.remaining_seconds = max(.01, deadline-time.time())
        backend.request_seconds = lambda: max(0, deadline-time.time())
        # Image payload retries are explicit new reservations, never uncounted.
        backend.retry_reservation = lambda: self.tools.shared_budget.reserve('fast_reader_retry')
        return backend

    def parallel(self, jobs, deadline):
        """Workers own backend clients; only this thread changes evidence/state."""
        jobs=list(jobs)
        if {a.get('model') for n,a,_,_ in jobs if n=='recognize_image'}>={'qwen','pp_ocr','hunyuan_ocr'}:
            # Start all three routes, then drain queued OCR before allowing
            # slow vision requests to occupy every slot on multi-page input.
            head=[];tail=[];seen=set()
            for job in jobs:
                model=job[1].get('model')
                if model not in seen:head.append(job);seen.add(model)
                else:tail.append(job)
            jobs=head+[j for j in tail if j[1].get('model')!='qwen']+[j for j in tail if j[1].get('model')=='qwen']
        pool = ThreadPoolExecutor(max_workers=min(6, max(1, len(jobs))))
        futures = {};pending=deque(jobs);queued_at=time.time()
        outputs = []
        try:
            while pending or futures:
                while pending and len(futures)<6 and time.time()<deadline:
                    active=[meta[1].get('model') for meta in futures.values()]
                    families={job[1].get('model') for job in pending}
                    eligible=next((j for j in pending if active.count(j[1].get('model'))<
                        6-len(families-{j[1].get('model')})),None)
                    if eligible is None:break
                    pending.remove(eligible);pending.appendleft(eligible)
                    name,args,kind,action=pending.popleft()
                    try:self.tools.shared_budget.reserve(kind)
                    except ValueError as exc:
                        if 'budget' not in str(exc).lower():raise
                        self.metrics.setdefault('skipped_requests',[]).append({'arguments':args,'reason':str(exc)})
                        continue
                    call_id='fast_'+uuid.uuid4().hex;started=time.time()
                    self.tools.state['tool_calls']+=1
                    self.emit(type='tool_call',callId=call_id,tool=name,input=args)
                    futures[pool.submit(action)]=(name,args,call_id,started)
                    self.metrics.setdefault('request_queue',[]).append({'call_id':call_id,
                        'arguments':args,'queue_wait_seconds':round(started-queued_at,4)})
                remaining = deadline-time.time()
                if remaining <= 0 or not futures:
                    break
                ready, _ = wait(futures, timeout=remaining, return_when=FIRST_COMPLETED)
                for future in ready:
                    name, args, call_id, started = futures.pop(future)
                    try:
                        value = future.result()
                        outputs.append((args, value))
                        self.finish_call(name, args, call_id, started, value=value)
                    except Exception as exc:
                        self.finish_call(name, args, call_id, started, error=self.safe_error(exc))
            for future, (name, args, call_id, started) in futures.items():
                if future.done():
                    try:
                        value=future.result();outputs.append((args,value))
                        self.finish_call(name,args,call_id,started,value=value)
                    except Exception as exc:self.finish_call(name,args,call_id,started,error=self.safe_error(exc))
                    continue
                future.cancel()
                self.finish_call(name, args, call_id, started, error='recognition_deadline: stage deadline reached')
            self.metrics.setdefault('skipped_requests',[]).extend({'arguments':args,'reason':'stage_deadline_before_submission'}
                for _,args,_,_ in pending)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
            self.tools._save()
        return outputs

    def finish_call(self, name, args, call_id, started, value=None, error=None):
        # The evidence file is authoritative; keep online events short.
        summary = {'asset_id': args.get('asset_id'), 'model': args.get('model'),
                   'saved': True} if error is None else {'error': error}
        self.emit(type='tool_result', callId=call_id, status='error' if error else 'completed', result=summary)
        event = {'time': started, 'tool': name, 'arguments': args, 'success': error is None,
                 'elapsed_seconds': round(time.time()-started, 4)}
        if error:
            event['error'] = error
            self.metrics['errors'].append({'stage': name, 'arguments': args, 'error': error})
        with (self.root/'tools.jsonl').open('a', encoding='utf-8') as out:
            out.write(json.dumps(event, ensure_ascii=False)+'\n')

    def stage(self, text):
        self.step += 1
        self.emit(type='status', phase='step_start', turn=1, step=self.step)
        self.emit(type='text', text=text)
        self.metrics['stages'].append({'name': text, 'at_seconds': round(time.monotonic()-self.started, 3)})

    def fused_read(self, asset, blocks, deadline):
        backend = self.backend(asset, deadline)
        client = backend._client('qwen')
        config = client.config
        client.config = replace(config, extra_body={**config.extra_body, 'enable_thinking': False})
        aliases = {real: alias for alias, real in block_aliases(blocks).items()}
        message = json.dumps({'source_page': asset['source_page'], 'blocks':
            [{'id': aliases[b.evidence_id], 't': b.text} for b in blocks],
            'sources': {'p': 'PP-OCR', 'h': 'HunyuanOCR'}}, ensure_ascii=False, separators=(',', ':'))
        payload = client.build_general_vision_payload([self.tools._path(asset['path'])],
            system_prompt=fast_prompt(self.case['document'], self.case['fields']), user_prompt=message)
        backend._audit('image_transport', client.image_transport)
        payload['stream'] = True
        payload['stream_options'] = {'include_usage': True}
        first_token = []
        def observe(content):
            if not first_token:
                first_token.append(time.time())
                self.emit(type='notice', text='结构化模型开始返回，正在生成字段和完整险种。')
            with (self.root/(asset['asset_id']+'.wire.partial.txt')).open('a', encoding='utf-8') as out:
                out.write(content)
        client.stream_observer = observe
        raw = client._complete_payload(payload)
        backend._audit('raw_response', {'model': 'qwen_fused', 'content': raw})
        result = decode(raw, self.case['document'], blocks, asset['source_page'])
        result['usage'] = getattr(client, 'last_usage', {})
        return result

    @staticmethod
    def slots(payload):
        if 'policies' in payload:
            return [f for p in payload['policies'] for g in p['field_groups'] for f in g['fields']]
        return payload.get('standard_fields', payload.get('fixed_fields', []))

    def crosscheck(self, payload, sources):
        """OCR support is an audit, never an independent correctness vote."""
        from .ocr_tools import compact
        registry = {e['evidence_id']: e for e in payload.get('evidence', [])}
        page_text = {}
        for asset_id, page_sources in sources.items():
            page = self.tools._asset(asset_id)['source_page']
            page_text[page] = {s['model']: compact('\n'.join(visible_lines(s['text']))) for s in page_sources}
        report = []
        for slot in self.slots(payload):
            key, value = slot['key'], slot.get('value_original', '')
            if not value and slot.get('value_status') == 'blank':
                slot['processing_status'] = 'needs_review'
                if 'fast_blank_label_requires_review' not in slot.setdefault('issues', []):
                    slot['issues'].append('fast_blank_label_requires_review')
            if key in {'has_insurer_seal', 'insurer_seal_text'} or not value:
                continue
            pages = {registry[r['evidence_id']]['page_number'] for r in slot.get('evidence_refs', [])
                     if r['evidence_id'] in registry}
            supported = [model for model in ('pp_ocr', 'hunyuan_ocr') if pages and all(
                compact(value) in page_text.get(page, {}).get(model, '') for page in pages)]
            report.append({'key': key, 'ocr_support': supported})
            title_incomplete = key == 'policy_type' and self.case['document'] == 'commercial_insurance' and '商业保险' not in value
            plate_unusual = key == 'license_plate' and not any('\u4e00' <= ch <= '\u9fff' for ch in value)
            missing_role = key == 'policyholder_name' and not any('投保人' in body for page in pages for body in page_text.get(page, {}).values())
            if len(supported) < 2 or title_incomplete or plate_unusual or missing_role:
                slot['processing_status'] = 'needs_review'
                issue = ('fast_role_label_not_observed' if missing_role else 'fast_incomplete_policy_title' if title_incomplete else 'fast_unusual_plate_format'
                         if plate_unusual else 'fast_independent_ocr_support_incomplete')
                if issue not in slot.setdefault('issues', []):
                    slot['issues'].append(issue)
                if 'review_required' in slot:
                    slot['review_required'] = True
        self.metrics['field_ocr_support'] = report
        self.metrics['critical_field_support'] = [r for r in report if r['key'] in CRITICAL]
        return report

    @staticmethod
    def refine_seal(payload):
        """Keep full observed text instead of duplicating an exact shorter read.

        Only same-page, literal containment is allowed. All original observations
        and evidence remain available. Different names are explicit conflicts.
        """
        seal = payload.get('seal_information', {})
        if not seal.get('present') or seal.get('status') == 'conflict':
            return
        by_page = {}
        for observation in seal.get('observations', []):
            if observation.get('text'):
                by_page.setdefault(observation['image_index'], []).append(observation['text'])
        selected, conflict = [], False
        for values in by_page.values():
            longest = max(values, key=len)
            if all(value in longest for value in values):
                selected.append(longest)
            else:
                selected.extend(dict.fromkeys(values))
                conflict = True
        text = '\n'.join(dict.fromkeys(selected))
        slot = next((s for s in payload.get('standard_fields', []) if s['key'] == 'insurer_seal_text'), None)
        if slot is None:
            return
        seal['text'] = text
        slot['value_original'] = text
        slot['value'] = None if conflict else text
        if conflict:
            slot['processing_status'] = 'needs_review'
            slot['issues'].append('fast_conflicting_seal_text')
            seal['status'] = 'conflict'

    def focused_read(self, asset, key, deadline):
        from .documents.bridge import protocol, flat_fields
        from .model_client import parse_json_value
        from .documents.field_schemas import load_schema
        definition = next(d for d in load_schema(self.case['document']).fields if d.key == key)
        backend = self.backend(asset, deadline)
        client = backend._client('qwen')
        instruction = ('仅复读当前裁剪图中指定字段，逐字保留，不能猜补，不能用常识补全遮挡文字。只返回紧凑JSON：'
            '{"detected_document_type":"'+self.case['document']+'","fields":['
            '{"key":"'+key+'","label_original":"票面实际标签","value_original":"票面原文"}]}'
            '。不输出OCR引用、分析、无关字段、险种或特别约定。'
            '若为印章字段，不输出fields，改为seal:{"present":true或false或null,"text":"实际完整印章文字"}。'
            '只保留实际可读文字，未知用空字符串。当前目标：'+definition.label)
        payload = client.build_general_vision_payload([self.tools._path(asset['path'])], system_prompt=instruction,
            user_prompt='只读取目标字段 '+key)
        raw = client._complete_payload(payload)
        backend._audit('raw_response', {'model': 'qwen_focus', 'content': raw})
        incoming = parse_json_value(raw)
        if set(incoming) - {'detected_document_type', 'fields', 'seal'}:
            raise ValueError('Focused response contained unrelated sections')
        reading = protocol(self.case['document']).model_validate(incoming, strict=True).model_dump(mode='json')
        if any(f['key'] != key for f in reading.get('fields', [])):
            raise ValueError('Focused response contained unrelated fields')
        return {'reading': reading, 'fields': flat_fields(self.case['document'], reading), 'raw_response': raw}

    def review(self, payload, readings, sources):
        from .documents.field_schemas import load_schema
        report = self.crosscheck(payload, sources)
        keys = [s['key'] for s in self.slots(payload) if s['processing_status'] == 'needs_review']
        priority = ['policy_type', 'insurer_address', 'insured_identity_number']
        keys.sort(key=lambda k: priority.index(k) if k in priority else len(priority))
        raw_text = '\n'.join(s['text'] for ss in sources.values() for s in ss)
        seal = payload.get('seal_information', {})
        if seal.get('present') and '电子保单专用章' in raw_text and '电子保单专用章' not in seal.get('text', ''):
            keys.insert(0, 'insurer_seal_text')
        if not keys or self.deadline-time.time() < 5 or self.case['document'] != 'commercial_insurance':
            return payload
        self.stage('仅对关键字段缺少交叉支持、印章文字不完整的区域并行复读；保留不确定性。')
        deadline = min(self.deadline-2, time.time()+self.review_seconds)
        definitions = {d.key: d for d in load_schema(self.case['document']).fields}
        jobs = []
        # One page per focused job. Never use another page's OCR as support.
        for key in list(dict.fromkeys(keys))[:3]:
            for asset_id, page_sources in sources.items():
                pp = next((s for s in page_sources if s['model'] == 'pp_ocr'), None)
                if pp is None:
                    continue
                asset = self.tools._asset(asset_id)
                names = ['电子保单专用章'] if key == 'insurer_seal_text' else [definitions[key].label, *definitions[key].aliases]
                if key == 'insured_identity_number':
                    names.append('证件号码')
                token = next((t for t in pp.get('tokens', []) if t.get('bbox') and any(n and n in t['text'] for n in names)), None)
                if token is None:
                    continue
                x1, y1, x2, y2 = token['bbox']
                box = ([max(0,x1-220),max(0,y1-180),min(asset['width'],x2+220),min(asset['height'],y2+70)]
                       if key == 'insurer_seal_text' else [0,max(0,y1-25),asset['width'],min(asset['height'],y2+70)])
                crop = self.tools.prepare_region(asset_id, box, scale=2, focus_field=key)['asset']
                self.tools.state['rechecks'][key] = self.tools.state['rechecks'].get(key, 0)+1
                def focused(crop=crop, key=key):
                    return self.focused_read(crop, key, deadline)
                jobs.append(('recognize_image', {'asset_id': crop['asset_id'], 'model': 'qwen', 'focus_field': key},
                             'fast_qwen_focus', focused))
                break
        decisions = {}
        for args, value in self.parallel(jobs, deadline):
            entry = self.tools._record('recognition', {**value, **args, 'input_mode': 'image'})
            readings.append(entry)
            # Resolve only a new focused observation that is also verbatim in
            # this page's saved OCR. Unreadable or unsupported text stays open.
            parent = self.tools._asset(args['asset_id'])['parent_asset_id']
            body = '\n'.join(s['text'] for s in sources[parent])
            for field in value['reading'].get('fields', []):
                candidate = field['value_original']
                if candidate and candidate in body:
                    decisions[field['key']] = {'status': 'accepted', 'value': candidate,
                        'evidence_ids': [entry['evidence_id']], 'reason': 'New focused image reading with exact same-page OCR support.'}
        self.metrics['focused_decisions'] = decisions
        try:
            return assemble(self.case, self.tools.state['assets'], readings, decisions).model_dump(mode='json')
        except ValueError:
            # A refused decision is not permission to relax grounding checks.
            # Keep all observations/conflicts and the otherwise valid result.
            self.metrics['focused_decision_rejected'] = True
            return assemble(self.case, self.tools.state['assets'], readings).model_dump(mode='json')

    def run(self):
        write_json(self.root/'run.json', {'status': 'running', 'execution_mode': 'fast'})
        try:
            self.execute()
            status, reason = 'complete', 'submitted'
            return_code = 0
        except Exception as exc:
            timed_out = any('recognition_deadline' in e['error'] for e in self.metrics['errors'])
            status = 'timeout' if time.time() >= self.deadline or timed_out else 'failed'
            reason = self.safe_error(exc)
            self.emit(type='error', text=reason)
            from .drafts import save_draft
            save_draft(self.root, reason=reason)
            return_code = 1
        self.metrics.update(elapsed_seconds=round(time.monotonic()-self.started, 3), status=status)
        write_json(self.root/'fast.metrics.json', self.metrics)
        write_json(self.root/'run.json', {'status': status, 'execution_mode': 'fast', 'finish_reason': reason,
            'elapsed_seconds': self.metrics['elapsed_seconds'], 'submitted_result_valid': status == 'complete'})
        self.emit(type='final', text='快速流程已完成业务校验并保存结果；请检查待复核项。' if return_code == 0 else reason,
                  reason={'kind': reason})
        return return_code

    def execute(self):
        originals = [a for a in self.tools.state['assets'].values() if not a.get('parent_asset_id')]
        self.stage('并行读取 PP-OCR 与混元 OCR，分别保留原始响应和来源。')
        ocr_deadline = min(self.deadline-3, time.time()+self.ocr_seconds)
        jobs = []
        for asset in originals:
            for model in ('pp_ocr', 'hunyuan_ocr'):
                self.tools.state['initial_attempts'].setdefault(asset['asset_id'], {})[model] = 'attempted'
                def recognize(asset=asset, model=model):
                    return self.backend(asset, ocr_deadline).recognize(model, self.tools._path(asset['path']), self.case['fields'])
                jobs.append(('recognize_image', {'asset_id': asset['asset_id'], 'model': model}, 'fast_'+model, recognize))
        sources = {}
        for args, value in self.parallel(jobs, ocr_deadline):
            asset = self.tools._asset(args['asset_id'])
            if not value.get('text', '').strip():
                self.metrics['errors'].append({'stage': 'ocr', 'error': 'Empty OCR response', 'arguments': args})
                continue
            self.tools.state['initial_attempts'][asset['asset_id']][args['model']] = 'success'
            source = self.tools._record('recognition', {**value, **args, 'source_page': asset['source_page']})
            sources.setdefault(asset['asset_id'], []).append(source)
        if not sources:
            raise ValueError('两路 OCR 均未在时限内返回有效文字；未生成正式结果，请检查模型服务。')
        self.stage('结合原图和两路 OCR，一次提取字段、险种与完整长文本；程序恢复引用。')
        reading_deadline = self.deadline-3
        jobs = []
        page_blocks = {}
        for asset in originals:
            blocks = []
            for source in sorted(sources.get(asset['asset_id'], []), key=lambda e: e['model']):
                # HTML markup is not business text. Save the raw response and
                # expose visible cell text as immutable, provider-named blocks.
                normalized = source if source['model'] == 'pp_ocr' else {**source,
                    'text': '\n'.join(visible_lines(source['text']))}
                blocks.extend(blocks_for(normalized, asset))
            if not blocks:
                raise ValueError('某页缺少有效 OCR，不能遗漏该页后提交完整结果。')
            page_blocks[asset['asset_id']] = blocks
            def fused(asset=asset, blocks=blocks):
                return self.fused_read(asset, blocks, reading_deadline)
            jobs.append(('fuse_document', {'asset_id': asset['asset_id'], 'model': 'qwen_fused'}, 'fast_qwen_fused', fused))
        readings = []
        for args, value in self.parallel(jobs, reading_deadline):
            asset = self.tools._asset(args['asset_id'])
            readings.append(self.tools._record('candidates', {**value, **args, 'input_mode': 'image',
                'source_page': asset['source_page'], 'blocks': [b.model_dump(mode='json') for b in page_blocks[asset['asset_id']]],
                'parent_evidence_ids': [s['evidence_id'] for s in sources[asset['asset_id']]],
                'interpreter': 'qwen_fused', 'note': 'Joint interpretation; not independent votes.'}))
            usage = value.get('usage', {})
            self.emit(type='status', phase='step_end', turn=1, step=self.step,
                      usage={'inputTokens': usage.get('prompt_tokens', 0), 'outputTokens': usage.get('completion_tokens', 0)})
        if len(readings) != len(originals):
            detail = '; '.join(e['error'] for e in self.metrics['errors'])
            raise ValueError('结构化读取未覆盖全部页面，未提交正式结果。'+detail)
        if not any(f.get('value_original') for e in readings for f in e['reading'].get('fields', [])) and not any(
                e['reading'].get(key) for e in readings for key in ('insurance_items', 'registration_records', 'regions', 'special_agreements')):
            raise ValueError('模型没有返回可用字段或业务内容，不能把空结果标记为成功。')
        self.stage('执行证据、字段及业务规则校验，保留冲突和待复核项。')
        payload = assemble(self.case, self.tools.state['assets'], readings).model_dump(mode='json')
        payload = self.review(payload, readings, sources)
        self.refine_seal(payload)
        self.crosscheck(payload, sources)
        warnings = payload.setdefault('warnings', [])
        pending = [s['key'] for s in self.slots(payload) if s['processing_status'] != 'resolved']
        if pending:
            warnings.append('fast_fields_require_review')
            if 'document' in payload and payload['document']['document_status'] == 'completed':
                payload['document']['document_status'] = 'completed_with_warnings'
        if self.case['document'] == 'commercial_insurance':
            core = [s['key'] for s in self.slots(payload) if s.get('core') and s['processing_status'] != 'resolved']
            payload['assessments']['core_unresolved_keys'] = core
            payload['assessments']['extraction_audit']['unresolved_core_keys'] = core
        for asset in originals:
            if len(sources[asset['asset_id']]) < 2:
                warnings.append('fast_independent_ocr_path_unavailable:'+asset['asset_id'])
        warnings.append('fast_fused_interpretation_not_independent_votes')
        if self.metrics['errors']:
            if 'document' in payload:
                payload['document']['document_status'] = 'incomplete'
            warnings.append('fast_source_processing_incomplete')
        validate_business(payload, self.case['document'])
        if time.time() >= self.deadline:
            raise TimeoutError('60秒预算已用尽；保留证据与草稿，不将未完成任务标记成功。')
        write_json(self.root/'business_result.json', payload)
        write_json(self.root/'result.json', {'case_id': self.case['case_id'], 'document': self.case['document'],
            'fields': OCRTools._presentation(payload), 'business_result': payload,
            'budget': self.tools.shared_budget.snapshot(), 'execution_mode': 'fast'})
        self.tools.state['finalized'] = True
        self.tools._save()
        self.metrics['result_counts'] = {'readings': len(readings), 'evidence': len(payload.get('evidence', [])),
            'insurance_items': len(payload.get('insurance_items', []))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    return FastPipeline(args.run_dir).run()


if __name__ == '__main__':
    raise SystemExit(main())
