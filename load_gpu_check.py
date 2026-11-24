import time

import torch
from transformers import AutoConfig, AutoModelForCausalLM, BitsAndBytesConfig
from transformer_lens import TransformerBridge

MODEL = "Qwen/Qwen3.5-4B"

free, total = torch.cuda.mem_get_info()
print(f"before load: free={free/1e9:.2f}GB / total={total/1e9:.2f}GB")

t0 = time.time()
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
bridge = TransformerBridge.boot_transformers(MODEL, hf_model=hf)
print(f"loaded in {time.time()-t0:.1f}s")

free, total = torch.cuda.mem_get_info()
print(f"after load: free={free/1e9:.2f}GB / total={total/1e9:.2f}GB (model={4449/1e3 if False else ''}")

tok = bridge.tokenizer
t = bridge.to_tokens("Hello there, how are you?", prepend_bos=False)
with torch.no_grad():
    out = bridge(t)
shape = out.shape if hasattr(out, "shape") else type(out)
print("short forward OK; output:", shape)

free, total = torch.cuda.mem_get_info()
print(f"after short fwd: free={free/1e9:.2f}GB / total={total/1e9:.2f}GB")
