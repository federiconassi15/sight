#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
    echo "Missing environment. Run bash install.sh first."
    exit 1
fi
.venv/bin/python -m unittest -q
.venv/bin/python extras.py
.venv/bin/python -m pip install --only-binary=:all: ai-edge-litert==2.5.0 || echo 'Gesture classifier unavailable, keeping landmark geometry'
.venv/bin/python -m pip install --only-binary=:all: rapidocr-onnxruntime==1.4.4 || echo 'Neural OCR unavailable, keeping Tesseract'
.venv/bin/python -m pip install --only-binary=:all: 'tokenizers==0.22.2' || echo 'Visual brand suggestions unavailable'
.venv/bin/python -m pip install --only-binary=:all: zxing-cpp || echo 'Barcode scanning unavailable'
if [[ "${1:-}" == "--gpu" ]]; then
    SIGHT_FORCE_GPU=1 bash gpu.sh
    shift
    if [[ "${1:-}" == "--resume" ]]; then shift; exec bash run.sh "$@"; fi
    exec bash run.sh --gpu
fi
bash gpu.sh
if [[ "${1:-}" == "--resume" ]]; then shift; exec bash run.sh "$@"; fi
exec bash run.sh
