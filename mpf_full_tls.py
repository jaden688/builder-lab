"""Full MPF config fed as a SINGLE system message through TransformerLens (CPU).

No extraction, no trimming: the entire agent JSON is the system prompt.
Loads Qwen3.5-4B in bf16 on CPU (single device; stateful arch blocks offload),
forces eager attention via the bridge, captures only the final-query-row
attention pattern per full-attention layer, then generates a reply.

Usage: python mpf_full_tls.py /path/to/Agent_Full.json
"""

import gc
import json
import sys
import time

import torch
from transformers import AutoConfig, AutoModelForCausalLM
from transformer_lens import TransformerBridge

MODEL_NAME = "Qwen/Qwen3.5-4B"
PROBE = "I can't get my Python script to run. It just prints a traceback. What should I do?"


def load_cpu(name=MODEL_NAME):
    hf = AutoModelForCausalLM.from_pretrained(
        name,
        config=AutoConfig.from_pretrained(name).text_config,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    return TransformerBridge.boot_transformers(
        name, hf_model=hf, device="cpu", dtype=torch.bfloat16
    )


def render(tok, system, user):
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": user})
    try:
        return tok.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False
        )
    except TypeError:
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


def main():
    path = sys.argv[1]
    with open(path, encoding="utf-8") as fh:
        raw = fh.read()
    blob = json.loads(raw)
    name = blob.get("identity", {}).get("name", path)
    system = raw

    model = load_cpu()
    tok = model.tokenizer
    n_layers = model.cfg.n_layers

    text = render(tok, system, PROBE)
    base = render(tok, None, PROBE)
    toks = model.to_tokens(text, prepend_bos=False)
    base_toks = model.to_tokens(base, prepend_bos=False)
    span = toks.shape[1] - base_toks.shape[1]

    print(f"=== TLS FULL-config session: {name} ===")
    print(
        f"system payload={len(system)} chars | total tokens={toks.shape[1]} | "
        f"prompt span={span} | n_layers={n_layers} | n_heads={model.cfg.n_heads}"
    )

    names = set(model.hook_dict.keys())
    full_attn = [i for i in range(n_layers) if f"blocks.{i}.attn.hook_pattern" in names]
    print(f"full-attention layers: {full_attn}")
    sys.stdout.flush()

    captured = {}

    def make_pat(i):
        def fn(act, hook):
            captured[i] = act[0, :, -1, :].detach().float().cpu()
            return act

        return fn

    hooks = [(f"blocks.{i}.attn.hook_pattern", make_pat(i)) for i in full_attn]

    t0 = time.time()
    with torch.no_grad():
        model.run_with_hooks(toks, fwd_hooks=hooks)
    print(f"[forward done in {time.time() - t0:.1f}s]")
    sys.stdout.flush()

    print("attention mass from final position onto full-config span (head max / head mean):")
    for i in full_attn:
        pat = captured[i]
        mass = pat[:, :span].sum(-1)
        print(f"  L{i:02d}  max_head={mass.max().item():.3f}  mean_head={mass.mean().item():.3f}")
    sys.stdout.flush()

    captured.clear()
    gc.collect()

    print("=== reply ===")
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(
            text,
            max_new_tokens=140,
            do_sample=False,
            prepend_bos=False,
            verbose=False,
            return_type="tokens",
        )
    seq = out[0]
    new = model.to_string(seq[toks.shape[1]:]) if seq.shape[0] > toks.shape[1] else model.to_string(seq)
    print(new.strip())
    print(f"[generate done in {time.time() - t0:.1f}s]")


if __name__ == "__main__":
    main()
