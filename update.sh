#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
    echo "Missing environment. Run bash install.sh first."
    exit 1
fi
.venv/bin/python -m pip install OneEuroFilter==0.2.1 || echo 'Keeping installed packages'
# Never leave the user without the app because one self-check failed.
.venv/bin/python -m unittest -q || echo 'Some self-checks failed. Continuing with the update.'
echo 'Downloading new models if needed. Keep this terminal open.'
.venv/bin/python extras.py || echo 'Some models could not be prepared. Sight will retry on the next update.'
.venv/bin/python -m pip install --only-binary=:all: ai-edge-litert==2.5.0 || echo 'Gesture classifier unavailable, keeping landmark geometry'
if [[ "${1:-}" == "--gpu" ]]; then
    SIGHT_FORCE_GPU=1 bash gpu.sh
    shift
    if [[ "${1:-}" == "--resume" ]]; then shift; exec bash run.sh "$@"; fi
    exec bash run.sh --gpu
fi
bash gpu.sh
if [[ "${1:-}" == "--resume" ]]; then shift; exec bash run.sh "$@"; fi
exec bash run.sh
