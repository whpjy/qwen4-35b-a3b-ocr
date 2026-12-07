"""Run the standalone commercial application from any working directory."""
import argparse
import os
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8101)
    args = parser.parse_args()
    os.environ.setdefault('OCR_APP_PROFILE', 'commercial')
    import uvicorn
    uvicorn.run('harness_ocr.commercial_app:app', host=args.host, port=args.port, workers=1)

if __name__ == '__main__':
    main()
