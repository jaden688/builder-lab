"""TransformerLens harness for MPF personas on Qwen3.5-4B (4-bit).

Feeds a persona as the first message, then chats. In inspect mode it runs
run_with_cache and reports, for the full-attention layers, how much attention
the final position pays to the persona tokens; plus residual-stream divergence
against a no-persona baseline.

Usage:
    python mpf_tls.py /path/to/Agent_Full.json --mode boot --inspect
    python mpf_tls.py Agent_Full.json --mode json --script "hi|||what can you do"
"""

import argparse
import gc
import json

import torch
from transformers import AutoConfig, AutoModelForCausalLM, BitsAndBytesConfig
from transformer_lens import TransformerBridge

MODEL_NAME = "Qwen/Qwen3.5-4B"
PROBE = "I can't get my Python script to run. It just prints a traceback. What should I do?"


def load_model(name=MODEL_NAME):
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    hf = AutoModelForCausalLM.from_pretrained(
        name,
        config=AutoConfig.from_pretrained(name).text_config,
        quantization_config=bnb,
        device_map={"": 0},
    )
    return TransformerBridge.boot_transformers(name, hf_model=hf)


def free():
    gc.collect()
    torch.cuda.empty_cache()


def render(tok, system, user, thinking=False):
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": user})
    try:
        return tok.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=False, enable_thinking=thinking
        )
    except TypeError:
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


def inspect(model, tok, system, user):
    text = render(tok, system, user)
    base_text = render(tok, None, user)
    span = (
        model.to_tokens(text, prepend_bos=False).shape[-1]
        - model.to_tokens(base_text, prepend_bos=False).shape[-1]
    )

    with torch.no_grad():
        _, pcache = model.run_with_cache(
            model.to_tokens(text, prepend_bos=False),
            names_filter=lambda n: n.endswith("hook_pattern")
            or n.endswith("hook_resid_pre"),
            use_cache=False,
        )
        _, bresid = model.run_with_cache(
            model.to_tokens(base_text, prepend_bos=False),
            names_filter=lambda n: n.endswith("hook_resid_pre"),
            use_cache=False,
        )
    free()

    full_attn = sorted(
        int(k.split(".")[1]) for k in pcache
        if k.endswith("attn.hook_pattern") and "linear_attn" not in k
    )
    print(f"persona spans tokens [0:{span}); full-attention layers: {full_attn}")
    print("attention mass from final position onto persona span (head max / head mean):")
    for i in full_attn:
        pat = pcache[f"blocks.{i}.attn.hook_pattern"][0]  # [heads, q, k]
        mass = pat[:, -1, :span].sum(-1)  # [heads]
        print(f"  L{i:02d}  max_head={mass.max().item():.3f}  mean_head={mass.mean().item():.3f}")

    print("final-token residual divergence from baseline (cosine):")
    for i in range(32):
        key = f"blocks.{i}.hook_resid_pre"
        if key not in pcache:
            continue
        cos = torch.nn.functional.cosine_similarity(
            pcache[key][0, -1].float(), bresid[key][0, -1].float(), dim=0
        ).item()
        print(f"  L{i:02d}  cos={cos:+.4f}")


def render_msgs(tok, msgs, thinking=False):
    try:
        return tok.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=False, enable_thinking=thinking
        )
    except TypeError:
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


def chat(model, tok, system, script, max_new_tokens):
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": PROBE})
    turns = script.split("|||") if script else None
    while True:
        if turns is not None:
            if not turns:
                break
            user = turns.pop(0)
        else:
            try:
                user = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if user in {"", "exit", "quit"}:
                break
        messages.append({"role": "user", "content": user})
        text = render_msgs(tok, messages, thinking=False)
        plen = model.to_tokens(text, prepend_bos=False).shape[1]
        with torch.no_grad():
            out = model.generate(
                text, max_new_tokens=max_new_tokens, do_sample=False,
                prepend_bos=False, verbose=False, return_type="tokens",
            )
        seq = out[0]
        new = model.to_string(seq[plen:]) if seq.shape[0] > plen else model.to_string(seq)
        messages.append({"role": "assistant", "content": new})
        print(f"[assistant] {new.strip()}")
        print("-" * 78)
        free()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("agent_json")
    ap.add_argument("--mode", choices=["json", "boot"], default="boot")
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--script", default=None)
    ap.add_argument("--max-new-tokens", type=int, default=120)
    args = ap.parse_args()

    with open(args.agent_json, encoding="utf-8") as fh:
        raw = fh.read()
    blob = json.loads(raw)
    name = blob.get("identity", {}).get("name", args.agent_json)
    payload = blob["llm_profiles"]["generic_llm"]["boot_prompt"] if args.mode == "boot" else raw

    model = load_model()
    tok = model.tokenizer
    print(f"=== TLS session: {name} (mode={args.mode}, payload={len(payload)} chars) ===")

    if args.inspect:
        inspect(model, tok, payload, PROBE)
        print("=" * 78)

    chat(model, tok, payload, args.script, args.max_new_tokens)


if __name__ == "__main__":
    main()
