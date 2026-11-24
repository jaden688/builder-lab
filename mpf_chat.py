"""Interactive MPF chat harness on Qwen3.5-4B (4-bit).

The persona payload is the FIRST message to the model, then you talk to it.
One process = one session; start a new process to "shake the MPF".

Usage:
    python mpf_chat.py /path/to/Agent_Full.json                 # interactive
    python mpf_chat.py Agent_Full.json --mode boot              # boot_prompt instead of raw JSON
    python mpf_chat.py Agent_Full.json --script "hi|||what can you do"
"""

import argparse
import gc
import json

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

MODEL_NAME = "Qwen/Qwen3.5-4B"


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
        attn_implementation="sdpa",
    )
    tok = AutoTokenizer.from_pretrained(name)
    return hf, tok


def free():
    gc.collect()
    torch.cuda.empty_cache()


def reply(hf, tok, messages, max_new_tokens):
    text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to(
        next(hf.parameters()).device
    )
    prompt_len = enc["input_ids"].shape[1]
    with torch.no_grad():
        try:
            out = hf.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=False, logits_to_keep=1
            )
        except TypeError:
            out = hf.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
    del enc
    free()
    return tok.decode(out[0, prompt_len:], skip_special_tokens=True).strip(), prompt_len


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("agent_json")
    ap.add_argument("--mode", choices=["json", "boot"], default="json")
    ap.add_argument("--script", default=None, help="turn texts separated by |||")
    ap.add_argument("--max-new-tokens", type=int, default=120)
    args = ap.parse_args()

    with open(args.agent_json, encoding="utf-8") as fh:
        raw = fh.read()
    blob = json.loads(raw)
    name = blob.get("identity", {}).get("name", args.agent_json)
    payload = (
        blob["llm_profiles"]["generic_llm"]["boot_prompt"]
        if args.mode == "boot"
        else raw
    )

    hf, tok = load_model()
    free_b, _ = torch.cuda.mem_get_info()
    print(f"=== SESSION: {name}  (mode={args.mode}, payload={len(payload)} chars,"
          f" free={free_b/1024**3:.2f} GB) ===")

    # First message to the model is the persona itself.
    messages = [{"role": "user", "content": payload}]
    first, plen = reply(hf, tok, messages, args.max_new_tokens)
    messages.append({"role": "assistant", "content": first})
    print(f"[{name} | prompt {plen} tok] {first}")
    print("-" * 78)

    turns = args.script.split("|||") if args.script else None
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
        out, plen = reply(hf, tok, messages, args.max_new_tokens)
        messages.append({"role": "assistant", "content": out})
        print(f"[{name} | prompt {plen} tok] {out}")
        print("-" * 78)

    print("=== session end (start a new process to shake the MPF) ===")


if __name__ == "__main__":
    main()
