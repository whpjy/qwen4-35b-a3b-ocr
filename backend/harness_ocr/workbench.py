"""Commercial upload sessions, recognition subprocesses and evidence downloads."""
from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps
from starlette.concurrency import run_in_threadpool

from .runtime import ROOT, check_ocr_ready, load_harness_settings, _terminate_tree
from .profiles import load_profiles
from .results import committed_result_or_none

TERMINAL = {"completed", "failed", "cancelled", "interrupted"}
ID_PATTERN = re.compile(r"[a-f0-9]{32}\Z")
MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_TOTAL_BYTES = 40 * 1024 * 1024


def _read(path: Path) -> Any:
    from .ocr_tools import read_json
    return read_json(path)


def _write(path: Path, data: Any) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def read_events(path: Path, cursor: int, limit: int = 100) -> dict[str, Any]:
    """Byte cursors advance only over complete JSONL records, including UTF-8."""
    if not path.is_file():
        return {"events": [], "cursor": 0, "has_more": False}
    size = path.stat().st_size
    if cursor > size:
        return {"events": [], "cursor": 0, "has_more": False, "reset": True}
    events = []
    pending_record = False
    with path.open("rb") as stream:
        stream.seek(cursor)
        for _ in range(limit):
            start = stream.tell()
            line = stream.readline(1024 * 1024 + 1)
            if not line:
                break
            if len(line) > 1024 * 1024:
                while line and not line.endswith(b"\n"):
                    line = stream.readline(65536)
                if not line.endswith(b"\n"):
                    stream.seek(start)
                    pending_record = True
                    break
                event = {"type": "notice", "text": "该事件内容过大，已省略在线预览；完整内容保存在执行记录中。"}
            elif not line.endswith(b"\n"):
                stream.seek(start)
                pending_record = True
                break
            else:
                try:
                    event = json.loads(line.decode("utf-8"))
                except (ValueError, UnicodeDecodeError):
                    event = {"type": "notice", "text": "一条执行记录无法解析，已保留原始文件。"}
            if not isinstance(event, dict):
                event = {"type": "notice", "text": "非对象事件已跳过"}
            # The official session record includes the server's working directory.
            event.pop("cwd", None)
            events.append({**event, "event_id": str(start)})
        cursor = stream.tell()
    return {"events": events, "cursor": cursor, "has_more": cursor < size and not pending_record}


class HarnessWorkbench:
    def __init__(self, root: Path | None = None, workers: int = 2, commercial_only: bool = True) -> None:
        if not commercial_only:
            raise ValueError('此独立仓库仅提供商业险识别')
        self.commercial_only = True
        self.root = (root or ROOT / "data/sessions").resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="harness-workbench")
        self.cancel_events: dict[str, threading.Event] = {}
        for path in self.root.glob("*/task.json"):
            data = _read(path)
            if data["status"] not in TERMINAL:
                data.update(status="interrupted", error="服务重启中断了会话，请新建会话重试。", updated_at=time.time())
                _write(path, data)

    def _metadata(self, session_id: str) -> dict[str, Any]:
        if not ID_PATTERN.fullmatch(session_id):
            raise FileNotFoundError("会话不存在")
        path = self.root / session_id / "task.json"
        if not path.is_file():
            raise FileNotFoundError("会话不存在")
        return _read(path)

    def _update(self, session_id: str, **values: Any) -> None:
        with self.lock:
            path = self.root / session_id / "task.json"
            data = _read(path)
            data.update(values, updated_at=time.time())
            _write(path, data)


    def sessions(self) -> list[dict[str, Any]]:
        with self.lock:
            rows = [_read(path) for path in self.root.glob("*/task.json")]
            return [self._public(row) for row in sorted(rows, key=lambda row: row["created_at"], reverse=True)[:100]]

    @staticmethod
    def _public(metadata: dict[str, Any]) -> dict[str, Any]:
        return {**{key: metadata.get(key) for key in ("id", "title", "document", "status", "created_at", "updated_at", "source", "error", "execution_mode")},
                "reasoning": metadata.get("reasoning", "off")}

    def create(self, document: str, fields: list[str] | None, uploads: list[tuple[str, bytes]], reasoning: str = "off", check_options:dict|None=None, execution_mode: str = 'three_model_verification_quick') -> dict[str, Any]:
        if self.commercial_only and (document != 'commercial_insurance' or execution_mode != 'three_model_verification_quick'):
            raise ValueError('此服务仅支持商业险三模型快速校验')
        check_ocr_ready()
        reasoning = 'off'
        if check_options:
            raise ValueError('商业险接口不接受交强险核查参数')
        if reasoning not in {"off", "high"}:
            raise ValueError("分析模式必须为 high 或 off")
        profile=load_profiles().get(document)
        if fields is not None and tuple(fields)!=profile.field_names:raise ValueError('Use the canonical six-material fields')
        limits=load_harness_settings()['limits']
        if not uploads or len(uploads)>limits['max_pages'] or sum(len(raw) for _,raw in uploads)>limits['max_upload_bytes']:
            raise ValueError('Upload page or byte budget exceeded')
        session_id=uuid.uuid4().hex;directory=self.root/session_id
        (directory/'uploads').mkdir(parents=True)
        files=[]
        for index,(filename,raw) in enumerate(uploads):
            suffix=Path(filename).suffix.lower()
            if suffix not in {'.pdf','.jpg','.jpeg','.png','.webp','.bmp','.tif','.tiff','.mpo'}:raise ValueError('Unsupported image/PDF')
            target=directory/'uploads'/f'file{index:03d}{suffix}';target.write_bytes(raw)
            files.append({'name':Path(filename.replace('\\','/')).name,'path':str(target)})
        from .preparation import prepare
        run_dir=prepare([Path(f['path']) for f in files],document,output_root=directory/'runs',reasoning=reasoning)
        case=_read(run_dir/'case.json');case['source_names']=[f['name'] for f in files];_write(run_dir/'case.json',case)
        case['execution_mode'] = execution_mode
        _write(run_dir/'case.json', case)
        state=_read(run_dir/'state.json')
        for asset in state['assets'].values():asset['source_file']=files[asset['source_file_index']-1]['name']
        _write(run_dir/'state.json',state)
        title = files[0]["name"] + (f" 等{len(files)}页" if len(files) > 1 else "")
        metadata = {"id": session_id, "title": title, "document": document, "fields": fields,
                    "reasoning": reasoning, "execution_mode": execution_mode,
                    "files": files, "run_dir":str(run_dir), "status": "queued", "source": "upload", "error": None,
                    "created_at": time.time(), "updated_at": time.time()}
        with self.lock:
            _write(directory / "task.json", metadata)
            self.cancel_events[session_id] = threading.Event()
            self.executor.submit(self._execute, session_id)
        return self._public(metadata)

    def _run_dir(self, metadata: dict[str, Any]) -> Path | None:
        if metadata.get("run_dir"):
            directory = Path(metadata["run_dir"]).resolve()
            allowed_root = self.root / metadata["id"]
            if not directory.is_relative_to(allowed_root):
                raise ValueError("会话路径不在允许范围内")
            return directory
        paths = list((self.root / metadata["id"] / "runs").glob("*/case.json"))
        if len(paths) != 1:
            return None
        directory = paths[0].parent.resolve()
        if not directory.is_relative_to(self.root / metadata["id"]):
            raise ValueError("会话路径不在允许范围内")
        return directory

    def _execute(self, session_id: str) -> None:
        cancel = self.cancel_events[session_id]
        directory = self.root / session_id
        with self.lock:
            if cancel.is_set():
                return
            metadata = self._metadata(session_id)
            self._update(session_id, status="running")
        command=[sys.executable,'-m','harness_ocr.three_model_verification','--run-dir',metadata['run_dir']]
        started = time.monotonic()
        timeout = load_harness_settings().get('three_model_verification', {}).get('max_seconds', 900) + 15
        process = None
        try:
            with (directory / "launcher.stdout.log").open("wb") as stdout, (directory / "launcher.stderr.log").open("wb") as stderr:
                process = subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=stderr,
                    env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PYTHONPATH": str(ROOT / "backend")},
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0, start_new_session=os.name != "nt")
                while process.poll() is None:
                    if cancel.wait(0.3):
                        _terminate_tree(process)
                        self._update(session_id, status="cancelled", error=None)
                        return
                    if time.monotonic() - started > timeout:
                        _terminate_tree(process)
                        break
            run_dir = self._run_dir(metadata)
            if run_dir is None or committed_result_or_none(run_dir) is None:
                error_file = run_dir / "harness.stderr.log" if run_dir else directory / "launcher.stderr.log"
                error = error_file.read_text(encoding="utf-8", errors="replace")[-1800:] if error_file.exists() else ""
                if not error.strip():
                    run = _read(run_dir/'run.json') if run_dir and (run_dir/'run.json').is_file() else {}
                    error = str(run.get('finish_reason') or '')
                    event_path = run_dir/'harness.events.jsonl' if run_dir else None
                    if event_path and event_path.is_file():
                        for line in reversed(event_path.read_text(encoding='utf-8', errors='replace').splitlines()):
                            try:
                                event = json.loads(line)
                            except ValueError:
                                continue
                            if event.get('type') == 'final':
                                reason = event.get('reason', {})
                                kind = reason.get('kind') if isinstance(reason, dict) else reason
                                error = f"{kind or error or '未提交正式结果'}: {event.get('text', '')}"[:1800]
                                break
                    launcher = directory/'launcher.stderr.log'
                    if not error and launcher.is_file():
                        error = launcher.read_text(encoding='utf-8', errors='replace')[-1800:]
                    error = error or '未提交正式结果；请检查启动日志和执行轨迹。'
                self._update(session_id, status="cancelled" if cancel.is_set() else "failed", error=error)
            else:
                self._update(session_id, status="cancelled" if cancel.is_set() else "completed", run_dir=str(run_dir), error=None)
        except Exception as exc:
            if process is not None and process.poll() is None:
                _terminate_tree(process)
            self._update(session_id, status="cancelled" if cancel.is_set() else "failed", error=str(exc)[:1000])

    def detail(self, session_id: str) -> dict[str, Any]:
        with self.lock:
            metadata = self._metadata(session_id)
        directory = self._run_dir(metadata)
        state = _read(directory / "state.json") if directory and (directory / "state.json").is_file() else {}
        from .budget import Budget
        model_budget=Budget(directory).snapshot() if directory and (directory/'budget.sqlite3').is_file() else {'model_calls':0}
        assets = []
        for asset in state.get("assets", {}).values():
            safe = {key: value for key, value in asset.items() if key not in {"path", "transform_key", "source_from_asset"}}
            assets.append({**safe, "url": f"/api/v1/ocr/sessions/{session_id}/assets/{asset['asset_id']}"})
        result = _read(directory / "result.json") if directory and (directory / "result.json").is_file() else None
        tool_runs = []
        tool_path = directory / "tools.jsonl" if directory else None
        if tool_path and tool_path.is_file():
            for line in tool_path.read_text(encoding="utf-8").splitlines():
                try:
                    tool_runs.append(json.loads(line))
                except ValueError:
                    continue
        return {**self._public(metadata), "assets": assets, "result": result, "verification": _read(directory / "verification.metrics.json") if directory and (directory / "verification.metrics.json").is_file() else None,
                "tool_runs": tool_runs,
                "budget": {**model_budget, "tool_calls": state.get("tool_calls", 0),
                           "limits": _read(directory / "case.json")["settings"]["limits"] if directory else {}},
                "uploads": [{"name": file["name"], "url": f"/api/v1/ocr/sessions/{session_id}/uploads/{index}"}
                            for index, file in enumerate(metadata.get("files", []))],
                "evidence_ids": list(state.get("evidence", {}))}

    def events(self, session_id: str, cursor: int) -> dict[str, Any]:
        metadata = self._metadata(session_id)
        directory = self._run_dir(metadata)
        page = read_events(directory / "harness.events.jsonl", cursor) if directory else {"events": [], "cursor": 0, "has_more": False}
        return {**page, "status": metadata["status"]}

    def artifact(self, session_id: str, kind: str, artifact_id: str) -> Path:
        metadata = self._metadata(session_id)
        directory = self._run_dir(metadata)
        if kind == "uploads":
            if not artifact_id.isdigit() or int(artifact_id) >= len(metadata.get("files", [])):
                raise FileNotFoundError("图片不存在")
            path = Path(metadata["files"][int(artifact_id)]["path"]).resolve()
            allowed = self.root / session_id
        elif directory and kind in {"assets", "evidence"}:
            state = _read(directory / "state.json")
            key = "assets" if kind == "assets" else "evidence"
            item = state.get(key, {}).get(artifact_id)
            if item is None:
                raise FileNotFoundError("证据不存在")
            path = (directory / item["path"]).resolve()
            allowed = directory
        elif directory and kind == "downloads" and artifact_id in {"result", "events", "tools", "verification"}:
            path = directory / {"result": "business_result.json", "events": "harness.events.jsonl", "tools": "tools.jsonl", "verification": "verification.metrics.json"}[artifact_id]
            allowed = directory
        else:
            raise FileNotFoundError("文件不存在")
        if not path.resolve().is_relative_to(allowed.resolve()) or not path.is_file():
            raise FileNotFoundError("文件不存在或超出会话范围")
        return path

    def cancel(self, session_id: str) -> dict[str, Any]:
        with self.lock:
            metadata = self._metadata(session_id)
            if metadata["status"] in TERMINAL:
                return self._public(metadata)
            self.cancel_events[session_id].set()
            self._update(session_id, status="cancelled" if metadata["status"] == "queued" else "cancelling")
            return self._public(self._metadata(session_id))

    def shutdown(self) -> None:
        for session_id in list(self.cancel_events):
            self.cancel(session_id)
        self.executor.shutdown(wait=True, cancel_futures=True)


router = APIRouter(tags=["OCR"])
_initialization_lock = threading.Lock()


def manager(request: Request) -> HarnessWorkbench:
    with _initialization_lock:
        if not hasattr(request.app.state, "harness_workbench"):
            request.app.state.harness_workbench = HarnessWorkbench(commercial_only=getattr(request.app.state, 'commercial_only', False))
    return request.app.state.harness_workbench


@router.get("/options")
def options(request: Request) -> dict[str, Any]:
    commercial_only = True
    error = ""
    try:
        check_ocr_ready()
    except (ValueError, OSError) as exc:
        error = str(exc)
    settings=load_harness_settings()
    return {"available": not error, "error": error, "model": 'Qwen4-35B-A3B + PP-OCRv6 + HunyuanOCR',
            "upload_limits":{key:settings['limits'][key] for key in ['max_pages','max_upload_bytes']},
            "verification_settings":{key:settings.get('three_model_verification',{}).get(key) for key in
                ['max_short_chars','max_seconds','fallback_on_hunyuan_timeout']},
            "documents": [{"key": p.key, "name": p.name, "fields": list(p.field_names)} for p in load_profiles().profiles.values() if not commercial_only or p.key == 'commercial_insurance']}


@router.get("/sessions")
def sessions(request: Request) -> dict[str, Any]:
    return {"sessions": manager(request).sessions()}


@router.post("/sessions")
async def create_session(request: Request, document: str = Form("commercial_insurance"), fields: str = Form(""), reasoning: str = Form("off"),
                         files: list[UploadFile] = File(...), verification_time:str=Form(''),liability_standards:str=Form(''), execution_mode: str=Form('three_model_verification_quick')) -> dict[str, Any]:
    try:
        if getattr(request.app.state, 'commercial_only', False) and (document != 'commercial_insurance' or execution_mode != 'three_model_verification_quick'):
            raise ValueError('此服务仅支持商业险三模型快速校验')
        limits=load_harness_settings()['limits']
        if not files or len(files)>limits['max_pages']:
            raise ValueError('Request file/page budget exceeded')
        names = json.loads(fields) if fields.strip() else None
        if names is not None and not isinstance(names, list):
            raise ValueError("自定义字段需为数组")
        uploads = []
        for file in files:
            raw = await file.read(MAX_FILE_BYTES + 1)
            if len(raw) > MAX_FILE_BYTES:
                raise ValueError("单张图片不能超过20MB")
            uploads.append((file.filename or "image", raw))
            if sum(len(raw) for _, raw in uploads) > limits["max_upload_bytes"]:
                raise ValueError("图片总大小超过配置限制")
        checks={'verification_time':verification_time or None,'liability_standards':json.loads(liability_standards) if liability_standards else None}
        return await run_in_threadpool(manager(request).create, document, names, uploads, reasoning,checks if verification_time or liability_standards else None,execution_mode)
    except (ValueError, OSError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/sessions/{session_id}")
def session_detail(request: Request, session_id: str) -> dict[str, Any]:
    try:
        return manager(request).detail(session_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/sessions/{session_id}/events")
def session_events(request: Request, session_id: str, cursor: int = Query(0, ge=0)) -> dict[str, Any]:
    try:
        return manager(request).events(session_id, cursor)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/sessions/{session_id}/cancel")
def cancel_session(request: Request, session_id: str) -> dict[str, Any]:
    try:
        return manager(request).cancel(session_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/sessions/{session_id}/{kind}/{artifact_id}")
def session_artifact(request: Request, session_id: str, kind: str, artifact_id: str) -> Any:
    try:
        path = manager(request).artifact(session_id, kind, artifact_id)
        if kind == "evidence":
            return _read(path)
        return FileResponse(path, filename=path.name, content_disposition_type="attachment" if kind == "downloads" else "inline")
    except (FileNotFoundError, ValueError, KeyError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
