#!/usr/bin/env bash
# Called from the project directory by install.sh and update.sh.
set -euo pipefail
py=.venv/bin/python
device=$("$py" -c 'from acceleration import jetson; print(int(jetson()))')
if [[ "$device" != 1 && "${SIGHT_FORCE_GPU:-0}" != 1 ]]; then
    echo "No Jetson detected. Keeping the portable backend."
    "$py" sight.py --check blank
    exit 0
fi
if ! command -v tesseract >/dev/null && command -v apt-get >/dev/null; then
    sudo apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng || echo "OCR unavailable. Install tesseract-ocr to read labels."
fi
if ! command -v xclip >/dev/null && ! command -v wl-copy >/dev/null && command -v apt-get >/dev/null; then
    sudo apt-get install -y --no-install-recommends xclip || echo "Clipboard helper unavailable. Y prints to terminal."
fi
echo "Checking JetPack TensorRT and CUDA..."
if ! "$py" -c 'import tensorrt; from acceleration import cuda_runtime; cuda_runtime()'; then
    sudo apt-get update
    sudo apt-get install -y --no-install-recommends python3-libnvinfer libnvonnxparsers-dev
fi
"$py" -c 'import tensorrt; print("TensorRT",tensorrt.__version__); from acceleration import cuda_runtime; cuda_runtime()'
"$py" -m pip install 'onnx>=1.17,<1.21' 'onnxslim==0.1.101'
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
"$py" prepare_gpu.py
"$py" sight.py --gpu --check blank
