#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
starter=starter.py
# After a power cut in the middle of an update, the copy made before it finishes the job.
if [[ -s .git/sight/switching && -s .git/sight/starter.py ]]; then
    starter=.git/sight/starter.py
fi
exec .venv/bin/python "$starter" "$@"
