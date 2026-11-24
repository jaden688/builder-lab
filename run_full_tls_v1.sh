#!/usr/bin/env bash
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON:-python3}"
cd "$ROOT_DIR" || exit 1
export OMP_NUM_THREADS=8
PYTHONPATH="$ROOT_DIR/TransformerLens${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON_BIN" -u "$ROOT_DIR/mpf_full_tls.py" "${MPF_JSON:-$ROOT_DIR/full_slappy_v1.json}" > "$ROOT_DIR/v1_run.log" 2>&1
echo "exit=$?"
