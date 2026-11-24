import json
import sys

import torch
from transformers import AutoConfig, AutoModelForCausalLM, BitsAndBytesConfig
from transformer_lens import TransformerBridge

MODEL = "Qwen/Qwen3.5-4B"
path = sys.argv[1]


def load_gpu():
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    hf = AutoModelForCausalLM.from_pretrained(
        MODEL,
        config=AutoConfig.from_pretrained(MODEL).text_config,
        quantization_config=bnb,
        device_map={"": 0},
    )
    return TransformerBridge.boot_transformers(MODEL, hf_model=hf)


raw = open(path, encoding="utf-8").read()
model = load_gpu()
tok = model.tokenizer
msgs = [{"role": "system", "content": raw}, {"role": "user", "content": "hi"}]
try:
    text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
except TypeError:
    text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
toks = model.to_tokens(text, prepend_bos=False)

free, total = torch.cuda.mem_get_info()
n = toks.shape[1]
need = 16 * n * n * 4 / 1e9
print(f"tokens={n} | free_vram={free/1e9:.2f}GB / total={total/1e9:.2f}GB")
print(f"one eager attention pattern = 16 heads x {n} x {n} x fp32 = {need:.2f} GB")
print("torch attn impl:", model.cfg.attn_implementation if hasattr(model.cfg, "attn_implementation") else "?")
sys.stdout.flush()

try:
    with torch.no_grad():
        model(toks)
    print("FORWARD OK (unexpected)")
except RuntimeError as e:
    print("FORWARD FAILED (CUDA OOM):")
    print(str(e)[:1200])
