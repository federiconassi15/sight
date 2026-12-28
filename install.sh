#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
    python3 -m venv --system-site-packages .venv || {
        echo 'Install python3-venv with sudo apt install python3-venv and retry.' >&2
        exit 1
    }
fi
py=.venv/bin/python
"$py" -m pip install --upgrade pip
# Reuse an existing JetPack-compatible torch/torchvision pair when present.
"$py" -m pip install "ultralytics==8.4.263" "opencv-python>=4.10,<5.2,!=4.13.0.90" onnxruntime tqdm
# RTMLib declares two overlapping OpenCV distributions. Only one is needed.
"$py" -m pip install --no-deps rtmlib==0.0.16
"$py" - <<'PY'
import cv2, torch, torchvision
from urllib.request import urlretrieve
from pathlib import Path
import hashlib
model=Path('yoloe-26s-seg-pf.pt')
if not model.exists():
    print('Downloading',model,flush=True)
    file=model.with_suffix('.part')
    urlretrieve('https://github.com/ultralytics/assets/releases/download/v8.4.0/'+model.name,file)
else:
    file=model
if hashlib.sha256(file.read_bytes()).hexdigest()!='01605da3f2e0e5325df45d5f5eef8e40b5b5c7d085399be3c33ac638258b150a':
    raise SystemExit('Model checksum mismatch. Check the YOLOE release before retrying.')
if file!=model:file.replace(model)
print('OpenCV:',cv2.__version__)
PY
"$py" -m pip install 'onnx>=1.17,<1.21' || echo 'Secondary export unavailable'
.venv/bin/python extras.py
.venv/bin/python -m pip install --only-binary=:all: ai-edge-litert==2.5.0 || echo 'Gesture classifier unavailable, keeping landmark geometry'
.venv/bin/python -m pip install --only-binary=:all: rapidocr-onnxruntime==1.4.4 || echo 'Neural OCR unavailable, keeping Tesseract'
.venv/bin/python -m pip install --only-binary=:all: 'tokenizers==0.22.2' || echo 'Visual brand suggestions unavailable'
.venv/bin/python -m pip install --only-binary=:all: zxing-cpp || echo 'Barcode scanning unavailable'
bash gpu.sh
if command -v ollama >/dev/null && ollama list >/dev/null 2>&1; then
    ollama pull qwen3-vl:2b || echo "Qwen unavailable. Live tracking still works."
else
    echo 'Optional inspection needs local Ollama and ollama pull qwen3-vl:2b'
fi
echo 'Ready. Run bash run.sh to launch again.'
if [[ -n "${DISPLAY:-}" ]]; then exec bash run.sh; fi
echo 'Launch from a terminal on the graphical desktop.'
