"""Prepare image/PDF cases without the Harness agent runtime."""
from pathlib import Path
import time
import uuid
from .runtime import ROOT
from .config import load_multimodal_config
from .profiles import load_profiles
from .ocr_tools import read_json, write_json

def prepare(images: list[Path], document: str, fields: list[str] | None = None,
            settings_path: Path | None = None, output_root: Path | None = None,
            reasoning: str | None = None) -> Path:
    started_at=time.time()
    if settings_path is None:
        from .runtime import settings_path as configured_settings_path
        settings_path = configured_settings_path()
    settings = read_json(settings_path)
    if reasoning is not None:
        settings["planner"]["reasoning"] = reasoning
    if settings["planner"].get("reasoning", "off") not in {"off", "high"}:
        raise ValueError("Planner reasoning must be off or high")
    # Fail before copying inputs when model names or limits are invalid.
    from .config import load_config
    vision = load_multimodal_config()
    for key in ("qwen", "hunyuan_ocr"):
        vision.get_provider(settings["models"][key])
    load_config().get_provider(settings["models"]["pp_ocr"])
    for key, value in settings["limits"].items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise ValueError(f"Limit must be positive: {key}")
    for key in ("max_model_calls", "max_tool_calls", "max_assets", "max_rechecks_per_field", "max_image_pixels", "max_text_chars", "max_result_chars"):
        if not isinstance(settings["limits"][key], int):
            raise ValueError(f"Limit must be an integer: {key}")
    for key in ("context_window", "max_tokens", "timeout_seconds"):
        value = settings["planner"][key]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"Planner setting must be a positive integer: {key}")
    if settings["planner"]["max_tokens"] >= settings["planner"]["context_window"]:
        raise ValueError("Planner output limit must be smaller than context window")
    descriptions = {}
    profile=load_profiles().get(document)
    if fields is not None and tuple(fields)!=profile.field_names:
        raise ValueError('Six material contracts cannot be overridden by custom fields')
    fields=list(profile.field_names)
    field_rules=profile.user_prompt_template.split('{{ fields }}')[0]
    if not images:
        raise ValueError("At least one image or PDF is required")
    output_root = output_root or ROOT / "data/runs"
    # Dates in directory names follow the user's timezone even on a UTC server.
    from datetime import datetime
    from zoneinfo import ZoneInfo
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")
    run_dir = (output_root / f"{stamp}_{uuid.uuid4().hex[:8]}").resolve()
    run_dir.mkdir(parents=True)
    for name in ("assets", "evidence"):
        (run_dir / name).mkdir()
    from .preprocessing import prepare_inputs
    assets = prepare_inputs([(p.name,p.read_bytes()) for p in images],run_dir,settings["limits"])
    # Five reader requests and six controller-driven tools per page, plus
    # get_case, validation, submission and the final controller response.
    if settings['limits']['max_model_calls']<11*len(assets)+4 or settings['limits']['max_tool_calls']<6*len(assets)+3:
        raise ValueError('Configured budget cannot support mandatory first-round reads and submission')
    case = {"version": 1, "case_id": run_dir.name, "document": document,
            "fields": fields, "field_descriptions": descriptions, "field_rules": field_rules, "settings": settings,"started_at":started_at,
            "inputs": [{"asset_id": a["asset_id"], "sha256": a["sha256"]} for a in assets.values()]}
    write_json(run_dir / "case.json", case)
    write_json(run_dir / "state.json", {"assets": assets, "evidence": {}, "cache": {},
               "started_at": time.time(), "model_calls": 0, "tool_calls": 0, "rechecks": {}, "finalized": False})
    write_json(run_dir / "run.json", {"status": "prepared", "case_id": run_dir.name})
    return run_dir

