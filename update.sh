#!/usr/bin/env bash
# With --prepare as the first argument it installs and builds without launching.
set -euo pipefail
cd "$(dirname "$0")"

main() {
    local launch=1
    if [[ "${1:-}" == "--prepare" ]]; then
        launch=0
        shift
    fi
    if [[ ! -x .venv/bin/python ]]; then
        echo "Missing environment. Run bash install.sh first."
        exit 1
    fi
    .venv/bin/python -m pip install OneEuroFilter==0.2.1 || echo 'Keeping installed packages'
    if [[ $launch == 1 ]]; then
        # Never leave the user without the app because one self-check failed.
        .venv/bin/python -m unittest -q || echo 'Some self-checks failed. Continuing with the update.'
    fi
    echo 'Downloading new models if needed. Keep this terminal open.'
    .venv/bin/python extras.py || echo 'Some models could not be prepared. Sight will retry on the next update.'
    .venv/bin/python -m pip install --only-binary=:all: ai-edge-litert==2.5.0 || echo 'Gesture classifier unavailable, keeping landmark geometry'
    local gpu=0
    if [[ "${1:-}" == "--gpu" ]]; then
        gpu=1
        shift
        SIGHT_FORCE_GPU=1 bash gpu.sh
    else
        bash gpu.sh
    fi
    if [[ $launch == 0 ]]; then exit 0; fi
    if [[ "${1:-}" == "--resume" ]]; then
        shift
        exec bash run.sh "$@"
    fi
    if [[ $gpu == 1 ]]; then exec bash run.sh --gpu; fi
    exec bash run.sh
}

# Bash reads the whole function first, so replacing this file cannot confuse it.
main "$@"
exit
