#!/usr/bin/env bash
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
export HF_HUB_OFFLINE=1
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR" || exit 1

PYTHONPATH="$ROOT_DIR/TransformerLens${PYTHONPATH:+:$PYTHONPATH}" python3 - <<'PY'
import torch
from transformer_lens import TransformerBridge

name = "Qwen/Qwen3.5-4B"
print("Booting", name, "(bf16, cpu, eager)...", flush=True)
model = TransformerBridge.boot_transformers(name, device="cpu", dtype=torch.bfloat16)
print("loaded:", type(model).__name__, flush=True)
print("n_layers", model.cfg.n_layers, "d_model", model.cfg.d_model, "n_heads", model.cfg.n_heads, flush=True)

tokens = model.to_tokens("The capital of France is")
print("tokens", tuple(tokens.shape), flush=True)
with torch.no_grad():
    logits = model(tokens)
print("logits", tuple(logits.shape), flush=True)
nxt = logits[0, -1].argmax().item()
print("next token:", repr(model.to_string([nxt])), flush=True)
PY
