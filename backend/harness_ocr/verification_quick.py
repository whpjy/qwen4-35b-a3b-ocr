"""Bounded crop reads with per-field early completion and separate late audit."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import json
import time
import uuid


def parallel_crops(pipeline, jobs, deadline, receive):
    queue = deque(jobs)
    pool = ThreadPoolExecutor(max_workers=6, thread_name_prefix='quick-crop')
    futures, completed = {}, set()
    audit = pipeline.metrics.setdefault('quick_crop_execution', {
        'early_fields': [], 'not_submitted': [], 'stopped_waiting': []})

    def late_result(future, args, call_id, started):
        # A late response must never change targets, state.json or business JSON.
        record = {'call_id': call_id, 'arguments': args,
                  'elapsed_seconds': round(time.time()-started, 4),
                  'used_in_decision': False}
        try:
            record['result'] = future.result()
        except Exception as exc:
            record['error'] = pipeline.safe_error(exc)
        with pipeline.log_lock, (pipeline.root/'late_crop_results.jsonl').open('a', encoding='utf-8') as out:
            out.write(json.dumps(record, ensure_ascii=False)+'\n')

    def stop_waiting(future, item):
        name, args, call_id, started = item
        cancelled = future.cancel()
        info = {'call_id': call_id, 'target_id': args['target_id'],
                'model': args['model'], 'cancelled_before_start': cancelled}
        audit['stopped_waiting'].append(info)
        pipeline.emit(type='tool_result', callId=call_id, status='completed',
                      result={'waiting_stopped': True, 'used_in_decision': False,
                              'cancelled_before_start': cancelled,
                              'reason': 'two_source_crop_consensus'})
        with (pipeline.root/'tools.jsonl').open('a', encoding='utf-8') as out:
            out.write(json.dumps({'time': started, 'tool': name, 'arguments': args,
                'success': None, 'completion_reason': 'two_source_crop_consensus',
                'elapsed_seconds': None, 'wait_elapsed_seconds': round(time.time()-started, 4),
                'actual_result_file': 'late_crop_results.jsonl' if not cancelled else None})+'\n')
        if not cancelled:
            future.add_done_callback(lambda f: late_result(f, args, call_id, started))

    try:
        while queue or futures:
            while queue and len(futures) < 6 and time.time() < deadline:
                name, args, kind, action = queue.popleft()
                if args['target_id'] in completed:
                    audit['not_submitted'].append(args)
                    continue
                pipeline.tools.shared_budget.reserve(kind)
                call_id = 'quick_'+uuid.uuid4().hex
                started = time.time()
                pipeline.tools.state['tool_calls'] += 1
                pipeline.emit(type='tool_call', callId=call_id, tool=name, input=args)
                futures[pool.submit(action)] = (name, args, call_id, started)
            remaining = deadline-time.time()
            if remaining <= 0 or not futures:
                break
            ready, _ = wait(futures, timeout=remaining, return_when=FIRST_COMPLETED)
            # Process all results already received before deciding to detach
            # anything. Thus simultaneous errors still remain visible.
            for future in ready:
                name, args, call_id, started = futures.pop(future)
                try:
                    result = future.result()
                    pipeline.finish_call(name, args, call_id, started, value=result)
                except Exception as exc:
                    pipeline.finish_call(name, args, call_id, started, error=pipeline.safe_error(exc))
                    continue
                resolved = receive(args, result)
                if resolved and args['target_id'] not in completed:
                    completed.add(args['target_id'])
                    audit['early_fields'].append(args['target_id'])
            for future, item in list(futures.items()):
                if item[1]['target_id'] in completed:
                    futures.pop(future)
                    stop_waiting(future, item)
        for future, (name, args, call_id, started) in futures.items():
            future.cancel()
            pipeline.finish_call(name, args, call_id, started,
                error='recognition_deadline: stage deadline reached')
        audit['not_submitted'].extend(args for _, args, _, _ in queue)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        pipeline.tools._save()
