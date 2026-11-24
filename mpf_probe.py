"""Feed entire MPF agent JSON files to Qwen3.5-4B and measure the effect.

The whole JSON file is handed to the model as its system prompt, then a fixed
probe question is asked. Baseline (no persona) is included for contrast.

Uses raw HuggingFace transformers (no TLS bridge): the bridge swaps in eager
attention, which OOMs on multi-thousand-token prompts on a 6 GB GPU. The
readout uses the transformer body (no LM head) and generation uses
logits_to_keep=1 so the 248k-vocab logits are never materialised for every
prompt position.

Usage: python mpf_probe.py /path/to/A_Full.json [/path/to/B_Full.json ...]
"""

import gc
import json
import sys

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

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
        attn_implementation="sdpa",
    )
    tok = AutoTokenizer.from_pretrained(name)
    return hf, tok


def render(tok, system):
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": PROBE})
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


def free():
    gc.collect()
    torch.cuda.empty_cache()


def vram(marker):
    free_b, total_b = torch.cuda.mem_get_info()
    print(f"  [vram] {marker}: free={free_b/1024**3:.2f} GB  peak={torch.cuda.max_memory_allocated()/1024**3:.2f} GB")


def resid_final(hf, tok, text):
    device = next(hf.parameters()).device
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to(device)
    body = getattr(hf, "model", hf)
    with torch.no_grad():
        out = body(**enc, output_hidden_states=True, use_cache=False)
    vecs = [h[0, -1].float().cpu() for h in out.hidden_states]
    ntoks = enc["input_ids"].shape[-1]
    del out, enc
    free()
    return ntoks, vecs


def gen_text(hf, tok, text, max_new_tokens=64):
    device = next(hf.parameters()).device
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to(device)
    prompt_len = enc["input_ids"].shape[1]
    with torch.no_grad():
        try:
            out = hf.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=False,
                logits_to_keep=1,
            )
        except TypeError:
            out = hf.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
    return tok.decode(out[0, prompt_len:], skip_special_tokens=True)


def main():
    paths = sys.argv[1:]
    agents = []
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            raw = fh.read()
        try:
            name = json.loads(raw).get("identity", {}).get("name", path)
        except json.JSONDecodeError:
            name = path
        agents.append({"name": name, "raw": raw})

    hf, tok = load_model()
    vram("after load")

    texts = {"BASELINE": render(tok, None)}
    for agent in agents:
        print(f"agent {agent['name']}: raw json {len(agent['raw'])} chars")
        texts[f"JSON::{agent['name']}"] = render(tok, agent["raw"])

    print("=" * 78)
    print("forward readout (body only, sdpa, output_hidden_states, no_grad)")
    resid = {}
    for label, text in texts.items():
        ntoks, vecs = resid_final(hf, tok, text)
        resid[label] = vecs
        print(f"  {label}: {ntoks} tokens, {len(vecs)} hidden-state levels")
    vram("after forwards")

    base = resid["BASELINE"]
    labels = [k for k in resid if k != "BASELINE"]
    print("=" * 78)
    print("final-token hidden-state divergence from baseline (cosine per level)")
    print("  level  " + "".join(f"{k.split('::')[1][:11]:>13}" for k in labels))
    for i in range(len(base)):
        row = f"  H{i:02d}    "
        for k in labels:
            cos = torch.nn.functional.cosine_similarity(base[i], resid[k][i], dim=0).item()
            row += f"{cos:>+13.4f}"
        print(row)
    print("  mean(last8) " + "".join(
        f"{sum(torch.nn.functional.cosine_similarity(base[i], resid[k][i], dim=0).item() for i in range(len(base)-8, len(base)))/8:>+13.4f}"
        for k in labels
    ))

    print("=" * 78)
    print("generation (greedy, HF native, KV cache, logits_to_keep=1)")
    for label, text in texts.items():
        free()
        try:
            result = gen_text(hf, tok, text)
        except Exception as exc:
            result = f"GENERATION FAILED: {exc!r}"
        print("-" * 78)
        print(label)
        print(result.strip())
        free()

    vram("end")


if __name__ == "__main__":
    main()
