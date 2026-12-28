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
echo "Checking JetPack TensorRT and CUDA..."
if ! "$py" -c 'import tensorrt; from acceleration import cuda_runtime; cuda_runtime()'; then
    # Without a user at the terminal sudo must not ask for a password.
    sudo ${SIGHT_UNATTENDED:+-n} apt-get update
    sudo ${SIGHT_UNATTENDED:+-n} apt-get install -y --no-install-recommends python3-libnvinfer libnvonnxparsers-dev
fi
"$py" -c 'import tensorrt; print("TensorRT",tensorrt.__version__); from acceleration import cuda_runtime; cuda_runtime()'
"$py" -m pip install 'onnx>=1.17,<1.21' 'onnxslim==0.1.101'
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
"$py" prepare_gpu.py
"$py" sight.py --gpu --check blank
