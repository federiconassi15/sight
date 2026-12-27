#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
    echo "Missing environment. Run bash install.sh first."
    exit 1
fi
.venv/bin/python -m unittest -q
if [[ "${1:-}" == "--lips" ]]; then
    .venv/bin/python lips.py --setup || echo 'Lip setup failed. Live tracking is still available.'
fi
if [[ "${1:-}" == "--gpu" ]]; then
    SIGHT_FORCE_GPU=1 bash gpu.sh
    exec bash run.sh --gpu
fi
bash gpu.sh
exec bash run.sh
