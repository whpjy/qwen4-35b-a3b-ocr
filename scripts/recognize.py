"""Recognize one policy (one or more images/PDF), using the deployed hybrid method."""
import argparse
import json
import os
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', nargs='+', type=Path)
    parser.add_argument('--output-root', type=Path, default=ROOT / 'data/runs')
    parser.add_argument('--config', type=Path, help='Private provider YAML')
    parser.add_argument('--settings', type=Path, help='Override settings JSON')
    args = parser.parse_args()
    if args.config:
        os.environ['HARNESS_OCR_CONFIG'] = str(args.config.resolve())
    if args.settings:
        os.environ['HARNESS_OCR_SETTINGS'] = str(args.settings.resolve())
    from harness_ocr.runtime import check_ocr_ready
    from harness_ocr.preparation import prepare
    from harness_ocr.ocr_tools import read_json, write_json
    from harness_ocr.three_model_verification import ThreeModelVerification, QUICK_MODE
    check_ocr_ready()
    root = prepare([p.resolve() for p in args.files], 'commercial_insurance',
                   output_root=args.output_root.resolve(), reasoning='off')
    case = read_json(root / 'case.json')
    case['execution_mode'] = QUICK_MODE
    write_json(root / 'case.json', case)
    print(str(root), flush=True)
    code = ThreeModelVerification(root).run()
    report = read_json(root / 'verification.metrics.json')
    print(json.dumps({k: report.get(k) for k in ('status', 'output_status', 'error', 'verification_counts')},
                     ensure_ascii=False), flush=True)
    return code

if __name__ == '__main__':
    raise SystemExit(main())
