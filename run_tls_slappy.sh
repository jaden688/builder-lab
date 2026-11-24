#!/usr/bin/env bash
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON:-python3}"
cd "$ROOT_DIR" || exit 1
PYTHONPATH="$ROOT_DIR/TransformerLens${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON_BIN" "$ROOT_DIR/mpf_tls.py" \
  "${MPF_JSON:-$ROOT_DIR/full_slappy_v1.json}" \
  --mode boot --inspect \
  --script "Hey Slappy my Python script keeps crashin. Got a duct-tape fix?|||It says ModuleNotFoundError No module named requests" \
  --max-new-tokens 120 2>&1 | grep -v "Loading weights"
