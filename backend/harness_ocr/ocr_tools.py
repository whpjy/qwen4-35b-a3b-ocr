"""Evidence tools shared by MCP and offline integration tests; no agent loop here."""
from __future__ import annotations

import base64
import json
import math
import threading
import time
import unicodedata
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image, ImageEnhance, ImageOps

from .model_client import OpenAICompatibleClient, parse_json_value
from .config import load_multimodal_config
from .config import load_config
from .providers import create_provider
from .providers.pp_ocrv6 import prepare_request_image, _restore_token_coordinates, _extract_preprocessor_angle

HERE = Path(__file__).resolve().parents[2]
MODELS = {"pp_ocr", "hunyuan_ocr", "qwen"}
STATUSES = {"accepted", "needs_review", "unreadable", "not_present"}


class RegionBudgetExceeded(ValueError):
    """An expected local image-resource limit, not an invalid OCR result."""


def read_json(path: Path) -> Any:
    for attempt in range(5):
        try:return json.loads(path.read_text(encoding="utf-8"))
        except PermissionError:
            if attempt==4:raise
            time.sleep(.01)


def write_json(path: Path, value: Any) -> None:
    import uuid
    temporary = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        for attempt in range(20):
            try:
                temporary.replace(path)
                break
            except PermissionError:
                if attempt == 19:
                    raise
                # Windows readers briefly hold a non-delete-sharing handle.
                time.sleep(.01)
    finally:
        temporary.unlink(missing_ok=True)


def compact(value: str) -> str:
    return "".join(unicodedata.normalize("NFKC", value).split())


def valid_credit_code(value: str) -> bool:
    """GB 32100 MOD 31 check, not a company-registry existence check.

    Reference: dromara/hutool CreditCodeUtil (GB 32100-2015).
    """
    alphabet = "0123456789ABCDEFGHJKLMNPQRTUWXY"
    weights = (1, 3, 9, 27, 19, 26, 16, 17, 20, 29, 25, 13, 8, 24, 10, 30, 28)
    code = compact(value).upper()
    return (len(code) == 18 and all(c in alphabet for c in code)
            and alphabet[-sum(alphabet.index(c) * weight for c, weight in zip(code[:17], weights)) % 31] == code[-1])


class OCRTools:
    def __init__(self, run_dir: Path, backend: Any = None) -> None:
        self.run_dir = run_dir.resolve()
        self.case = read_json(self.run_dir / "case.json")
        self.settings = self.case["settings"]
        self.fields = self.case["fields"]
        self.limits = self.settings["limits"]
        self.state_path = self.run_dir / "state.json"
        self.state = read_json(self.state_path)
        self.backend = backend or ModelBackend(self.settings, self.case.get("field_rules", ""))
        self.lock = threading.RLock()
        from .budget import Budget
        self.shared_budget=Budget(self.run_dir)
        self.state.setdefault("initial_attempts",{})
        self.backend.document=self.case["document"]
        self.backend.run_dir = self.run_dir
        self.backend.retry_reservation = lambda: self._reserve_model()
        self.backend.request_seconds = lambda: self.budget()['recognition_seconds_remaining']
        from .drafts import save_draft
        save_draft(self.run_dir)

    def _save(self) -> None:
        write_json(self.state_path, self.state)

    def _asset(self, asset_id: str) -> dict[str, Any]:
        try:
            return self.state["assets"][asset_id]
        except KeyError as exc:
            raise ValueError("Unknown asset_id; use get_case or prepare_region") from exc

    def _path(self, relative: str) -> Path:
        path = (self.run_dir / relative).resolve()
        if not path.is_relative_to(self.run_dir) or not path.is_file():
            raise ValueError("Artifact is missing or outside the run directory")
        return path

    def _evidence(self, evidence_id: str) -> dict[str, Any]:
        try:
            entry = self.state["evidence"][evidence_id]
        except KeyError as exc:
            raise ValueError("Unknown evidence_id") from exc
        return read_json(self._path(entry["path"]))

    def _record(self, kind: str, data: dict[str, Any], cache_key: str = "") -> dict[str, Any]:
        evidence_id = f"e{len(self.state['evidence']) + 1:04d}"
        result = {"evidence_id": evidence_id, "kind": kind, **data}
        relative = f"evidence/{evidence_id}.json"
        write_json(self.run_dir / relative, result)
        self.state["evidence"][evidence_id] = {"path": relative, "kind": kind}
        if cache_key:
            self.state["cache"][cache_key] = evidence_id
        self._save()
        return result

    def budget(self) -> dict[str, Any]:
        snapshot = self.shared_budget.snapshot()
        closing = (snapshot['seconds_remaining'] <= self.limits.get('closing_seconds',120)
            or snapshot['model_calls_remaining'] <= self.limits.get('closing_model_calls',3)
            or self.limits['max_tool_calls']-self.state['tool_calls'] <= self.limits.get('closing_tool_calls',4))
        return {**snapshot, 'phase':'closing' if closing else 'recognizing',
                'recognition_seconds_remaining':max(0,snapshot['seconds_remaining']-self.limits.get('closing_seconds',120)),
                'reserved_model_calls':self.limits.get('closing_model_calls',3),
                'reserved_tool_calls':self.limits.get('closing_tool_calls',4),
                "tool_calls":self.state['tool_calls'],
                "rechecks_per_field":self.state['rechecks'],"note":"Includes controller and all OCR/reader requests, including failed attempts."}

    def call(self, name: str, **arguments: Any) -> dict[str, Any]:
        """Serialize state mutations and persist every success/failure, including cache hits."""
        methods = {
            "get_case": self.get_case, "recognize_image": self.recognize_image,
            "extract_candidates": self.extract_candidates, "locate_text": self.locate_text,
            "prepare_region": self.prepare_region, "compare_candidates": self.compare_candidates,
            "read_evidence": self.read_evidence, "view_image": self.view_image,
            "submit_document": self.submit_document, "validate_document": self.validate_document,
            "get_draft": self.get_draft,
        }
        with self.lock:
            started = time.monotonic()
            event: dict[str, Any] = {"time": time.time(), "tool": name, "arguments": arguments}
            try:
                if name not in methods:
                    raise ValueError("Unknown tool")
                if name not in {"get_case", "submit_document"}:
                    if self.state["finalized"]:
                        raise ValueError("Result already submitted; this run is read-only")
                    if self.state["tool_calls"] >= self.limits["max_tool_calls"]:
                        raise ValueError("Tool-call budget exhausted; submit unresolved fields")
                    if time.time() - self.state["started_at"] >= self.limits["max_seconds"]:
                        raise ValueError("Run time budget exhausted; submit unresolved fields")
                snapshot = self.budget()
                closing = snapshot['phase'] == 'closing' or self.limits['max_tool_calls']-self.state['tool_calls'] <= self.limits.get('closing_tool_calls', 4)
                if closing and name in {'recognize_image', 'extract_candidates', 'prepare_region'}:
                    raise ValueError('closing_phase: stop new recognition; validate_document and submit_document with existing reading_ids')
                self.state["tool_calls"] += 1
                self._save()
                with (self.run_dir / 'tools.started.jsonl').open('a', encoding='utf-8') as handle:
                    handle.write(json.dumps(event, ensure_ascii=False)+'\n')
                result = methods[name](**arguments)
                event["success"] = True
                event["evidence_id"] = result.get("evidence_id")
                event['result'] = result
                return {**result, "budget": self.budget()}
            except Exception as exc:
                # Provider errors can contain response bodies. Keep them in local logs;
                # return a bounded, credential-redacted error to the controller.
                message = str(exc)
                for secret in self.backend.secrets():
                    if secret:
                        message = message.replace(secret, "[REDACTED]")
                code = ('closing_phase' if 'closing_phase' in message else
                        'recognition_deadline' if 'recognition_deadline' in message else
                        'image_payload_too_large' if 'data-uri' in message.lower() or 'getMaxStringLength' in message else 'tool_failed')
                event.update(success=False, error=message[:1000], error_code=code)
                raise ValueError(f'{code}: {message[:1000]}') from None
            finally:
                event["elapsed_seconds"] = round(time.monotonic() - started, 4)
                with (self.run_dir / "tools.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(event, ensure_ascii=False) + "\n")
                self._save()
                from .drafts import save_draft
                save_draft(self.run_dir)

    def get_case(self) -> dict[str, Any]:
        return {
            "case_id": self.case["case_id"], "document": self.case["document"],
            "fields": self.fields, "field_descriptions": self.case.get("field_descriptions", {}),
            "field_rules": self.case.get("field_rules", ""),
            "assets": list(self.state["assets"].values()), "limits": self.limits,
            "reading_ids":[i for i in self.state["evidence"] if "reading" in self._evidence(i)], "initial_attempts":self.state["initial_attempts"],
            "coordinate_system": "Each asset has EXIF-normalized pixel coordinates [left,top,right,bottom]. Use the returned asset_id with its boxes. original_bbox maps to its source page.",
            "model_roles": {"pp_ocr": "text/boxes/scores", "hunyuan_ocr": "independent OCR", "qwen": "image reading and semantic extraction"},
            "submitted": self.state["finalized"],
            "closing_instruction": "收尾阶段禁止新识别、提取和裁剪；立即校验并提交所有 reading_ids。未完成路径保留警告。草稿独立保存为 draft.json，未经最终校验。",
        }

    def get_draft(self) -> dict[str, Any]:
        from .drafts import save_draft
        save_draft(self.run_dir)
        return read_json(self.run_dir/'draft.json') if (self.run_dir/'draft.json').is_file() else {'status':'no_draft','validated':False}

    def _reserve_model(self, focus_field: str = "") -> None:
        if self.budget()['phase'] == 'closing':
            raise ValueError('closing_phase: recognition stopped; validate and submit existing evidence now')
        if self.shared_budget.snapshot()["model_calls_remaining"] <= 0:
            raise ValueError("Model-call budget exhausted; submit unresolved fields")
        if focus_field:
            if focus_field not in self.fields:
                raise ValueError("focus_field must be a task field")
            count = self.state["rechecks"].get(focus_field, 0)
            if count >= self.limits["max_rechecks_per_field"]:
                raise ValueError("Field recheck budget exhausted")
            self.state["rechecks"][focus_field] = count + 1
        # Reserve at the tool boundary under the existing shared DB lock. The
        # controller can reserve concurrently, so a prior snapshot is insufficient.
        with self.shared_budget.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            started = db.execute('SELECT started FROM task WHERE id=1').fetchone()[0]
            count = db.execute('SELECT count(*) FROM calls').fetchone()[0]
            if (self.limits['max_seconds']-(time.time()-started) <= self.limits.get('closing_seconds',120)
                    or self.limits['max_model_calls']-count <= self.limits.get('closing_model_calls',3)):
                raise ValueError('closing_phase: reserved controller and saving allowance reached')
            db.execute('INSERT INTO calls(kind,at) VALUES(?,?)',
                       (getattr(self,'_model_kind','tool_reader'),time.time()))
        self.state["model_calls"] += 1
        self._save()  # Failed requests still consume the budget.

    def _summary(self, result: dict[str, Any]) -> dict[str, Any]:
        text = json.dumps(result, ensure_ascii=False)
        if len(text) <= self.limits["max_result_chars"]:
            return result
        return {
            "evidence_id": result["evidence_id"], "kind": result["kind"],
            "asset_id": result.get("asset_id"), "model": result.get("model"),
            "fields_preview": json.dumps(result.get("fields", {}), ensure_ascii=False)[:5000],
            "text_preview": result.get("text", "")[:3000],
            "text_chars": len(result.get("text", "")),
            "token_count": len(result.get("tokens", [])), "truncated_in_tool_response": True,
            "instruction": "Full evidence is saved; use read_evidence with offset/limit or locate_text. Do not treat this preview as complete OCR.",
        }

    def recognize_image(self, asset_id: str, model: str, focus_field: str = "") -> dict[str, Any]:
        if model not in MODELS:
            raise ValueError("model must be pp_ocr, hunyuan_ocr, or qwen")
        asset = self._asset(asset_id)
        key = f"recognize:{asset_id}:{model}:{focus_field}"
        if key in self.state["cache"]:
            return {**self._summary(self._evidence(self.state["cache"][key])), "cached": True}
        self._model_kind="tool_"+model
        self._reserve_model(focus_field)
        fields = [focus_field] if focus_field else self.fields
        if not asset.get('parent_asset_id') and not focus_field:
            self.state['initial_attempts'].setdefault(asset_id,{})[model]='attempted';self._save()
        self.backend.context_asset=asset
        self.backend.context_original_sha256 = self._original_hash(asset)
        self.backend.remaining_seconds=self.budget()['recognition_seconds_remaining']
        result = self.backend.recognize(model, self._path(asset["path"]), fields)
        if not asset.get('parent_asset_id') and not focus_field:
            self.state['initial_attempts'][asset_id][model]='success';self._save()
        if 'reading' in result:result['input_mode']='image'
        result.update(asset_id=asset_id, model=model, source_page=asset["source_page"], focus_field=focus_field)
        if model == "pp_ocr":
            matrix = np.array(asset["source_from_asset"])
            for token in result.get("tokens", []):
                box = token.get("bbox")
                if box and len(box) == 4:
                    token["original_bbox"] = self._map_box(box, matrix)
        return self._summary(self._record("recognition", result, key))

    def extract_candidates(self, evidence_id: str) -> dict[str, Any]:
        source = self._evidence(evidence_id)
        if source["kind"] != "recognition" or source.get("model") not in {"pp_ocr", "hunyuan_ocr"}:
            raise ValueError("Provide raw PP-OCR or Hunyuan recognition evidence")
        key = f"extract:{evidence_id}"
        if key in self.state["cache"]:
            return self._summary(self._evidence(self.state["cache"][key]))
        text = source.get("text", "")
        if not text.strip():
            raise ValueError("No OCR text; inspect the image or another model")
        if len(text) > self.limits["max_text_chars"]:
            raise ValueError("OCR text exceeds extraction limit; split into regions instead of silently truncating")
        self.state.setdefault('extraction_attempts',{})[evidence_id]='attempted';self._save()
        self._model_kind='tool_qwen_extract'
        self._reserve_model()
        from .documents.bridge import blocks_for
        asset=self._asset(source['asset_id']);blocks=blocks_for(source,asset)
        self.backend.context_asset=asset;self.backend.context_blocks=blocks
        self.backend.remaining_seconds=self.budget()['recognition_seconds_remaining']
        result = self.backend.extract(text, self.fields)
        result.update(input_mode='ocr',blocks=[b.model_dump(mode='json') for b in blocks])
        for field, candidate in result["fields"].items():
            candidate["quote_verified"] = bool(candidate["quote"] and candidate["quote"] in text)
        return self._summary(self._record("candidates", {
            **result, "asset_id": source["asset_id"], "parent_evidence_id": evidence_id, "focus_field":source.get('focus_field',''),
            "model": source["model"], "interpreter": "qwen",
            "note": "Derived from the named OCR path; not an independent fourth vote.",
        }, key))

    def _original_hash(self, asset):
        while asset.get('parent_asset_id'):
            asset = self._asset(asset['parent_asset_id'])
        return asset.get('sha256')

    def read_evidence(self, evidence_id: str, offset: int = 0, limit: int = 8000) -> dict[str, Any]:
        if offset < 0 or not 1 <= limit <= 12000:
            raise ValueError("offset >= 0 and 1 <= limit <= 12000 required")
        evidence = self._evidence(evidence_id)
        text = json.dumps(evidence, ensure_ascii=False, indent=2)
        return {"evidence_id": evidence_id, "content": text[offset:offset + limit],
                "next_offset": offset + limit if offset + limit < len(text) else None,
                "total_chars": len(text)}

    def locate_text(self, evidence_id: str, query: str) -> dict[str, Any]:
        source = self._evidence(evidence_id)
        if not query.strip():
            raise ValueError("query must not be empty")
        needle = compact(query)
        hits = [token for token in source.get("tokens", []) if needle in compact(token.get("text", ""))]
        return {"evidence_id": evidence_id, "asset_id": source.get("asset_id"),
                "hits": hits[:60], "total_hits": len(hits),
                "note": "Boxes refer to asset_id; no hit does not prove absence. Inspect image or search shorter text."}

    @staticmethod
    def _map_box(box: list[float], matrix: np.ndarray) -> list[float]:
        left, top, right, bottom = box
        corners = np.array([[left, top, 1], [right, top, 1], [left, bottom, 1], [right, bottom, 1]]).T
        mapped = matrix @ corners
        return [round(float(mapped[0].min()), 2), round(float(mapped[1].min()), 2),
                round(float(mapped[0].max()), 2), round(float(mapped[1].max()), 2)]

    def prepare_region(self, asset_id: str, bbox: list[float], scale: float = 1,
                       rotation: int = 0, enhancement: str = "none", focus_field: str = "") -> dict[str, Any]:
        parent = self._asset(asset_id)
        extra_focus = self.case.get('verification_focus_fields', []) if self.case.get('execution_mode') in {'three_model_verification', 'three_model_verification_quick'} else []
        if focus_field and focus_field not in self.fields and focus_field not in extra_focus:
            raise ValueError("focus_field must be exactly one task field")
        if len(bbox) != 4 or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in bbox):
            raise ValueError("bbox must contain four finite pixel coordinates")
        left, top, right, bottom = [int(round(x)) for x in bbox]
        if not (0 <= left < right <= parent["width"] and 0 <= top < bottom <= parent["height"]):
            raise ValueError("bbox is outside the selected asset")
        if not math.isfinite(scale) or not 1 <= scale <= 3 or rotation not in {0, 90, 180, 270}:
            raise ValueError("scale must be 1..3; rotation must be clockwise 0/90/180/270")
        if enhancement not in {"none", "contrast", "grayscale", "autocontrast"}:
            raise ValueError("Unsupported enhancement")
        key = json.dumps([asset_id, bbox, scale, rotation, enhancement])
        for asset in self.state["assets"].values():
            if asset.get("transform_key") == key:
                return {"asset": asset, "cached": True}
        region_count = sum(a.get("parent_asset_id") is not None and a.get("focus_field", "") == focus_field
                           for a in self.state["assets"].values())
        if region_count >= self.limits.get("max_regions_per_field", 3):
            raise RegionBudgetExceeded("Region budget for this field exhausted; use existing regions or mark needs_review. Do not try more cosmetic variants.")
        if len(self.state["assets"]) >= self.limits["max_assets"]:
            raise RegionBudgetExceeded("Asset budget exhausted")
        width, height = right - left, bottom - top
        if width * height * scale * scale > self.limits["max_image_pixels"]:
            raise RegionBudgetExceeded("Requested region exceeds pixel budget")
        with Image.open(self._path(parent["path"])) as source:
            image = source.convert("RGB").crop((left, top, right, bottom))
        inverse_rotation = np.eye(3)
        if rotation == 90:
            image = image.transpose(Image.Transpose.ROTATE_270)
            inverse_rotation = np.array([[0, 1, 0], [-1, 0, height], [0, 0, 1]])
        elif rotation == 180:
            image = image.transpose(Image.Transpose.ROTATE_180)
            inverse_rotation = np.array([[-1, 0, width], [0, -1, height], [0, 0, 1]])
        elif rotation == 270:
            image = image.transpose(Image.Transpose.ROTATE_90)
            inverse_rotation = np.array([[0, -1, width], [1, 0, 0], [0, 0, 1]])
        before_width, before_height = image.size
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)
        if enhancement == "contrast":
            image = ImageEnhance.Contrast(image).enhance(1.5)
        elif enhancement == "grayscale":
            image = ImageOps.grayscale(image).convert("RGB")
        elif enhancement == "autocontrast":
            image = ImageOps.autocontrast(image)
        translate = np.array([[1, 0, left], [0, 1, top], [0, 0, 1]])
        inverse_resize = np.diag([before_width / image.width, before_height / image.height, 1])
        matrix = np.array(parent["source_from_asset"]) @ translate @ inverse_rotation @ inverse_resize
        new_id = f"region{len(self.state['assets']) + 1:03d}"
        relative = f"assets/{new_id}.png"
        image.save(self.run_dir / relative)
        asset = {"asset_id": new_id, "path": relative, "width": image.width, "height": image.height,
                 "source_page": parent["source_page"], "parent_asset_id": asset_id,
                 "focus_field": focus_field,
                 "bbox_on_parent": [left, top, right, bottom], "rotation": rotation,
                 "enhancement": enhancement, "source_from_asset": matrix.tolist(), "transform_key": key,
                 "original_bbox": self._map_box([0, 0, image.width, image.height], matrix)}
        self.state["assets"][new_id] = asset
        self._save()
        return {"asset": asset, "note": "Enhanced pixels do not add factual information; compare against original color image."}

    def view_image(self, asset_id: str) -> dict[str, Any]:
        asset = self._asset(asset_id)
        key = f"visual:{asset_id}"
        if key in self.state["cache"]:
            return {**self._evidence(self.state["cache"][key]), "cached": True}
        return self._record("visual", {"asset_id": asset_id, "source_page": asset["source_page"],
                                        "width": asset["width"], "height": asset["height"]}, key)

    def _field_key(self, field: str, value: str) -> str:
        if self.case["document"] != "general":
            from .profiles import load_profiles
            value = load_profiles().get(self.case["document"]).normalize({field: value}).get(field, value)
        return compact(value)

    def compare_candidates(self, evidence_ids: list[str]) -> dict[str, Any]:
        if len(evidence_ids) < 2 or len(evidence_ids) > 12:
            raise ValueError("Provide 2..12 candidate evidence IDs")
        evidence = [self._evidence(i) for i in dict.fromkeys(evidence_ids)]
        if any(not e.get("fields") for e in evidence):
            raise ValueError("Raw OCR has no field candidates; first call extract_candidates on PP/Hunyuan evidence, then compare its new evidence IDs")
        rows = {}
        for field in self.fields:
            candidates = [{"evidence_id": e["evidence_id"], "model": e.get("model"),
                           **e["fields"][field]} for e in evidence if field in e.get("fields", {})]
            values = {self._field_key(field, c["value"]) for c in candidates if c["value"].strip()}
            validation_issues = []
            if field == "统一社会信用代码":
                for candidate in candidates:
                    if candidate["value"].strip():
                        candidate["checksum_valid"] = valid_credit_code(candidate["value"])
                        if not candidate["checksum_valid"]:
                            validation_issues.append({"evidence_id": candidate["evidence_id"], "reason": "Credit code fails GB 32100 character/check-digit validation. Do not invent a replacement; recheck the supported candidate or mark needs_review."})
            if self.case["document"] != "general":
                from .profiles import load_profiles
                profile = load_profiles().get(self.case["document"])
                for candidate in candidates:
                    if field in profile.field_names and candidate["value"].strip() and not profile.normalize({field: candidate["value"]}).get(field):
                        validation_issues.append({"evidence_id": candidate["evidence_id"], "reason": "Nonempty candidate cannot be normalized to the task field format; re-read or submit unresolved."})
            rows[field] = {"status": "invalid" if validation_issues else "missing" if not values else "conflict" if len(values) > 1 else
                           "partial" if any(not c["value"].strip() for c in candidates) or len(candidates) < len(evidence) else "agreement",
                           "candidates": candidates, "validation_issues": validation_issues}
        return self._summary(self._record("comparison", {
            "fields": rows,"source_ids":list(dict.fromkeys(evidence_ids)),
            "note": "Agreement is not confirmation. Derived candidates retain the original OCR source; do not majority-vote.",
        }))



    def validate_document(self,evidence_ids:list[str],decisions:dict|None=None)->dict:
        from .documents.bridge import assemble
        from .results import validate_business
        entries=[self._evidence(i) for i in dict.fromkeys(evidence_ids)]
        if any('reading' not in e for e in entries):raise ValueError('Use structured reading evidence')
        result=assemble(self.case,self.state['assets'],entries,decisions)
        payload=result.model_dump(mode='json');validate_business(payload,self.case['document'])
        return self._summary(self._record('business_checks',{'business_result':payload,'reading_ids':evidence_ids}))

    def submit_document(self, evidence_ids: list[str], decisions: dict | None = None) -> dict:
        if self.state['finalized']:raise ValueError('Result already committed')
        closing = self.budget()['phase'] == 'closing' or self.limits['max_tool_calls']-self.state['tool_calls'] <= self.limits.get('closing_tool_calls',4)
        for item in self.case['inputs']:
            attempts=self.state['initial_attempts'].get(item['asset_id'],{})
            if not closing and set(attempts)!=MODELS:raise ValueError('First round must attempt PP, Hunyuan and Qwen on every original page')
        entries=[self._evidence(i) for i in dict.fromkeys(evidence_ids)]
        if not entries or any('reading' not in e for e in entries):raise ValueError('Submit structured reading evidence IDs')
        # All contradictory native readings must remain visible to final checks.
        available=[self._evidence(i) for i in self.state['evidence']]
        all_readings=[e for e in available if 'reading' in e]
        for original in self.case['inputs']:
            raw=[e for e in available if e.get('asset_id')==original['asset_id'] and not e.get('focus_field') and e.get('kind')=='recognition' and e.get('model') in {'pp_ocr','hunyuan_ocr'}]
            if not closing and any(e['evidence_id'] not in self.state.get('extraction_attempts',{}) for e in raw):
                raise ValueError('Convert each successful original OCR path into structured candidates before submission')
            first={e['evidence_id'] for e in all_readings if e.get('asset_id')==original['asset_id'] and not e.get('focus_field')}
            if not closing and len(first)>=2 and not any(e.get('kind')=='comparison' and first<=set(e.get('source_ids',[])) for e in available):
                raise ValueError('Compare all initial structured paths for each original page before submission')
        if set(e['evidence_id'] for e in entries)!=set(e['evidence_id'] for e in all_readings):
            raise ValueError('Include every structured reading; do not hide conflicting candidates')
        from .documents.bridge import assemble
        result=assemble(self.case,self.state['assets'],entries,decisions)
        payload=result.model_dump(mode='json')
        failed=[f"{item['asset_id']}:{model}" for item in self.case['inputs'] for model in MODELS if self.state['initial_attempts'].get(item['asset_id'],{}).get(model)!='success']
        if closing:
            failed.append('budget_closing_partial_processing')
            # Skipped reads/extractions/comparisons must not publish fields as
            # confirmed just because one available path happens to support them.
            slots = payload.get('fixed_fields',payload.get('standard_fields',[]))
            if 'policies' in payload:
                slots = [f for p in payload['policies'] for g in p['field_groups'] for f in g['fields']]
            def mark_pending(slot):
                if slot.get('processing_status') == 'resolved':
                    slot.update(processing_status='needs_review', review_required=True)
                    slot.setdefault('issues',[]).append('source_processing_incomplete')
                for child in slot.get('components',[]):mark_pending(child)
            for slot in slots:mark_pending(slot)
            if 'fixed_field_audit' in payload:
                audit=payload['fixed_field_audit']
                audit.update(resolved_count=0, review_keys=[f['key'] for f in slots if f['processing_status']=='needs_review'],
                             extraction_status='incomplete' if audit['missing_keys'] else 'needs_review')
        if failed:
            if 'document' in payload:payload['document']['document_status']='incomplete';payload['warnings'].append('initial_model_paths_failed:'+','.join(failed))
            else:payload['assessments']['processing']['status']='incomplete';payload['assessments']['processing'].setdefault('warnings',[]).append('initial_model_paths_failed:'+','.join(failed))
        # Round-trip through the concrete response model before publishing.
        from .results import validate_business
        validate_business(payload,self.case["document"])
        write_json(self.run_dir/'business_result.json',payload)
        write_json(self.run_dir/'result.json',{'case_id':self.case['case_id'],'document':self.case['document'],
            'fields':self._presentation(payload),'business_result':payload,'budget':self.budget()})
        self.state['finalized']=True;self._save()
        return {'saved':'business_result.json','status':'committed',
                'result_notice':'正式结果已通过程序校验；字段是否确认请分别查看字段状态，处理不完整项仍需复核。',
                'summary':self._report(payload)}

    @staticmethod
    def _report(payload):
        """Chinese report in tool output, independent of frontend or Harness UI."""
        fields=payload.get('fixed_fields',payload.get('standard_fields',[]))
        if 'policies' in payload:
            fields=[f for p in payload['policies'] for g in p['field_groups'] for f in g['fields']]
        report={'字段结果':[{'名称':f.get('label',f.get('key','')),'原文值':f.get('value_original',''),
                     '处理状态':{'resolved':'已处理','needs_review':'待复核','not_extracted':'未提取','incomplete':'处理不完整'}.get(f.get('processing_status'),'待复核'),
                     '值状态':f.get('value_status'),'问题':f.get('issues',[])} for f in fields]}
        if 'same_book_check' in payload:
            for title,key in [('登记记录','registration_records'),('同本核验','same_book_check'),
                              ('页面情况','registration_pages'),('负面信息','negative_information'),
                              ('负面信息检索状态','negative_information_status')]:
                report[title]=payload.get(key)
        return report

    @staticmethod
    def _presentation(payload):
        fields=payload.get('fixed_fields',payload.get('standard_fields',[]))
        if 'policies' in payload:fields=[f for p in payload['policies'] for g in p['field_groups'] for f in g['fields']]
        return {f.get('key',str(i)):{'value':f.get('value_original',''),'status':'accepted' if f.get('processing_status')=='resolved' else 'needs_review',
            'reason':'; '.join(f.get('issues',[])) or 'Schema and evidence checked','evidence_ids':[]} for i,f in enumerate(fields)}


class ModelBackend:
    """Read the three configured model endpoints independently of the workbench."""
    _audit_lock = threading.Lock()
    def __init__(self, settings: dict[str, Any], field_rules: str = "") -> None:
        self.settings = settings
        self.field_rules = field_rules
        self.vision = load_multimodal_config()
        self.ocr = load_config()

    def secrets(self) -> list[str]:
        return [p.resolve_api_key() for p in self.vision.providers.values()]

    def _client(self, model: str) -> OpenAICompatibleClient:
        config = self.vision.get_provider(self.settings["models"][model])
        # One server request per tool budget reservation, no hidden retry loops.
        seconds = self.request_seconds() if hasattr(self, 'request_seconds') else getattr(self,'remaining_seconds',120)
        if seconds <= 0: raise ValueError('closing_phase: recognition deadline reached')
        recovery=self.settings.get('reader_recovery',{})
        seconds=min(seconds,recovery.get('request_seconds',{}).get(model,seconds))
        config = replace(config, max_attempts=1, timeout=min(config.timeout,self.settings['limits']['request_timeout'],seconds))
        def session_factory() -> requests.Session:
            session = requests.Session()
            session.trust_env = False
            return session
        client = OpenAICompatibleClient(config, session_factory=session_factory)
        client.response_observer=lambda data:self._audit('reader_completion',{'model':model,**data})
        client.connect_timeout=recovery.get('connect_seconds',3)
        client.recovery_attempts=min(1,recovery.get('max_retries',1))
        client.retry_min_seconds=recovery.get('retry_min_seconds',6)
        if hasattr(self,'retry_reservation'):client.retry_reservation=self.retry_reservation
        client.recovery_observer=lambda data:self._audit('reader_recovery',{'model':model,**data})
        client.capacity_observer=lambda data:self._audit('reader_capacity',{'model':model,**data})
        client.deadline = time.monotonic()+config.timeout
        policy = self.settings.get('image_transport', {})
        client.image_max_side = min(policy.get('max_side',2560), config.vision_max_image_side or 2560)
        client.image_quality = policy.get('quality',85)
        client.image_max_uri_bytes = policy.get('max_uri_bytes',8*1024*1024)
        client.image_cache_dir = self.run_dir/'request_images' if hasattr(self,'run_dir') else None
        asset = getattr(self,'context_asset',{})
        client.image_context = {k:asset.get(k) for k in ('sha256','parent_asset_id','bbox_on_parent','rotation','enhancement','source_from_asset')}
        client.image_context['original_sha256'] = getattr(self,'context_original_sha256',asset.get('sha256'))
        return client

    def _reader_prompt(self, fields: list[str]) -> str:
        from .compact_reading import prompt
        return prompt(self.document, fields)

    def _parse_candidates(self, raw: str, fields: list[str]) -> dict[str, Any]:
        from .documents.bridge import protocol,flat_fields
        from .compact_reading import expand
        incoming=expand(parse_json_value(raw),getattr(self,'reading_blocks',[]),self.context_asset['source_page'])
        data=protocol(self.document).model_validate(incoming,strict=True).model_dump(mode='json')
        return {'fields':flat_fields(self.document,data),'reading':data,'raw_response':raw}

    def recognize(self, model: str, path: Path, fields: list[str]) -> dict[str, Any]:
        if model == "pp_ocr":
            config = self.ocr.get_provider(self.settings["models"][model])
            config = replace(config, retries=0, timeout=min(config.timeout,self.settings["limits"]["request_timeout"],max(.1,getattr(self,'remaining_seconds',120))))
            provider = create_provider(config)
            image, scale, size = prepare_request_image(path, config.max_image_side)
            seconds = self.request_seconds() if hasattr(self,'request_seconds') else getattr(self,'remaining_seconds',120)
            if seconds <= 0:raise ValueError('closing_phase: recognition deadline reached')
            recovery=self.settings.get('reader_recovery',{})
            config = replace(config,timeout=min(config.timeout,seconds,recovery.get('request_seconds',{}).get('pp_ocr',12)))
            # Non-linear warping has no inverse box map in the Provider contract.
            from .tool_transport import before_deadline
            deadline=time.monotonic()+config.timeout
            from .reader_recovery import failure_kind
            for attempt in range(2):
                response=None
                try:
                    remaining=deadline-time.monotonic()
                    if remaining<=0:raise TimeoutError('recognition_deadline: PP request exhausted')
                    response = before_deadline(lambda: provider.get_session().post(config.service_url,
                        timeout=(min(recovery.get('connect_seconds',3),remaining),remaining), json={
                        "file": base64.b64encode(image).decode("ascii"), "fileType": 1,
                        "visualize": False, "useDocUnwarping": False,
                    }), deadline,dispose_late=lambda r:r.close())
                    response.raise_for_status()
                    data = response.json()
                    break
                except Exception as exc:
                    retry=(attempt==0 and recovery.get('max_retries',1)>0 and
                        failure_kind(exc) in {'connect_timeout','transient_http'} and deadline-time.monotonic()>=recovery.get('retry_min_seconds',6)
                        and hasattr(self,'retry_reservation'))
                    self._audit('reader_recovery',{'model':model,'attempt':attempt+1,'failure_kind':failure_kind(exc),'retry_planned':retry})
                    if not retry:raise
                    self.retry_reservation()
                finally:
                    if response is not None:response.close()
            self._audit('raw_response', {'model':'pp_ocr','response':data})
            for page in (data.get("result") or {}).get("ocrResults", []):
                preprocessor = (page.get("prunedResult") or {}).get("doc_preprocessor_res") or {}
                if (preprocessor.get("model_settings") or {}).get("use_doc_unwarping"):
                    raise ValueError("PP service ignored disabled unwarping; cannot trust region coordinates")
            result = _restore_token_coordinates(provider.parse_response(data), scale, size, _extract_preprocessor_angle(data))
            if not result.text.strip():
                raise ValueError("PP-OCR returned no readable text")
            return {"text": result.text, "tokens": [dict(t) for t in result.tokens],
                    "request_options": {"useDocUnwarping": False}}
        client = self._client(model)
        self.reading_blocks = []
        system = '' if model == 'hunyuan_ocr' else self._reader_prompt(fields)
        prompt = '提取图中的文字。' if model == 'hunyuan_ocr' else '独立读取当前图片，输出材料协议JSON。当前source_page='+str(self.context_asset['source_page'])
        from .image_transport import ModelHTTPError
        for attempt in range(2):
            payload = client.build_general_vision_payload([path], system_prompt=system, user_prompt=prompt)
            if model=='hunyuan_ocr':
                payload['max_tokens']=max(payload.get('max_tokens',0),self.settings.get('reader_recovery',{}).get('hunyuan_output_tokens',8192))
                # Official Hunyuan sampling and streaming anti-repeat protection.
                # Explicit provider sampling overrides remain respected.
                payload.setdefault('repetition_penalty',1.08)
                payload.setdefault('top_p',1.0)
                payload.setdefault('top_k',-1)
                payload.setdefault('skip_special_tokens',True)
                payload['stream']=True
                payload['stream_options']={**payload.get('stream_options',{}),'include_usage':True}
                client.repetition_guard=True
            self._audit('image_transport', client.image_transport)
            try:
                raw = client._complete_payload(payload)
                self._audit('raw_response', {'model':model,'content':raw})
                break
            except ModelHTTPError as exc:
                self._audit('request_error', {'model':model,'status':exc.status,'error':str(exc),'attempt':attempt+1})
                if attempt or not exc.image_too_large:
                    raise
                # Every actual request has its own shared-budget reservation.
                self.retry_reservation()
                client = self._client(model)
                policy = self.settings.get('image_transport',{})
                client.image_max_side = min(client.image_max_side,policy.get('retry_max_side',1920))
                client.image_quality = policy.get('retry_quality',75)
                client.image_max_uri_bytes = min(client.image_max_uri_bytes,4*1024*1024)
        if model == 'hunyuan_ocr':
            return {'text':raw}
        return self._parse_candidates(raw, fields)

    def _audit(self, kind, data):
        if not hasattr(self,'run_dir'):return
        data = {**data}
        # Raw provider output stays local and is saved even when parsing fails.
        text = json.dumps({'time':time.time(),'kind':kind,'asset_id':getattr(self,'context_asset',{}).get('asset_id'),**data},ensure_ascii=False)
        for secret in self.secrets():
            if secret:text=text.replace(secret,'[REDACTED]')
        with self._audit_lock, (self.run_dir/'requests.jsonl').open('a',encoding='utf-8') as handle:
            handle.write(text+'\n')

    def extract(self, text: str, fields: list[str]) -> dict[str, Any]:
        started = time.monotonic()
        client = self._client("qwen")
        from .compact_reading import input_blocks
        self.reading_blocks = self.context_blocks
        payload = {"model": client.config.model, "temperature": 0,
                   "messages": [{"role": "system", "content": self._reader_prompt(fields)},
                                {"role": "user", "content": json.dumps({'source_page':self.context_asset['source_page'],
                                    'blocks':input_blocks(self.context_blocks)},ensure_ascii=False,separators=(',',':'))}],
                   **client.config.extra_body}
        raw = client._complete_payload(payload)
        self._audit('raw_response', {'model':'qwen_extract','content':raw})
        result = self._parse_candidates(raw, fields)
        self._audit('reading_transport', {'protocol':'compact-v1','model':'qwen_extract',
            'elapsed_seconds':round(time.monotonic()-started,3),'raw_characters':len(raw),
            'request_bytes':len(json.dumps(payload,ensure_ascii=False,separators=(',',':')).encode('utf-8')),
            'expanded_reading_characters':len(json.dumps(result['reading'],ensure_ascii=False))})
        return result

