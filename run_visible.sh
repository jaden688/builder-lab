#!/usr/bin/env bash
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON:-python3}"
cd "$ROOT_DIR" || exit 1
export OMP_NUM_THREADS=8
JSON="${1:-${MPF_JSON:-$ROOT_DIR/full_slappy_v1.json}}"
echo "############################################################"
echo "# FULL-config MPF -> TransformerLens (CPU bf16, eager)      #"
echo "# payload: $JSON"
echo "############################################################"
date
echo
PYTHONPATH="$ROOT_DIR/TransformerLens${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON_BIN" -u "$ROOT_DIR/mpf_full_tls.py" "$JSON"
code=$?
echo
echo "########## EXIT CODE: $code ##########"
read -r -p "Done. Press Enter to close this window..."
