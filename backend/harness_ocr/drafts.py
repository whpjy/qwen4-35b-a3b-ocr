"""Continuously saved, explicitly unvalidated work. Never a result commit."""
import time
from pathlib import Path


def save_draft(root, reason='processing'):
    from .ocr_tools import read_json, write_json, OCRTools
    root = Path(root)
    try:
        state = read_json(root/'state.json')
        if state.get('finalized'):
            return
        case = read_json(root/'case.json')
        entries = [read_json(root/e['path']) for e in state.get('evidence',{}).values()]
        readings = [e for e in entries if 'reading' in e]
        draft = {'case_id':case['case_id'], 'document':case['document'],
                 'status':'draft', 'validated':False, 'updated_at':time.time(),
                 'notice':'未完成草稿，未经最终校验，不得作为已确认结果。',
                 'reason':reason, 'evidence_ids':list(state.get('evidence',{})),
                 'reading_ids':[e['evidence_id'] for e in readings],
                 'fields':{}, 'business_result':None}
        if readings:
            try:
                from .documents.bridge import assemble
                payload = assemble(case,state['assets'],readings).model_dump(mode='json')
                draft['business_result'] = payload
                draft['summary'] = OCRTools._report(payload)
                for field in draft['summary']['字段结果']:
                    field['处理状态'] = '草稿待复核，未经最终校验'
                draft['fields'] = {key:{**field,'status':'needs_review',
                    'reason':'未完成草稿，未经最终校验；'+field['reason']}
                    for key,field in OCRTools._presentation(payload).items()}
            except (ValueError,KeyError,TypeError) as exc:
                draft['assembly_error'] = str(exc)[:500]
        write_json(root/'draft.json',draft)
    except (OSError,ValueError,KeyError,TypeError):
        # Intermediate evidence files remain authoritative; draft failure must
        # never mask a tool failure or change the committed-result contract.
        return
