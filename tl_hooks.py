import torch
from transformers import AutoConfig, AutoModelForCausalLM, BitsAndBytesConfig
from transformer_lens import TransformerBridge

name = "Qwen/Qwen3.5-4B"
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
m = TransformerBridge.boot_transformers(name, hf_model=hf)
ks = sorted(m.hook_dict.keys())
print("total hooks:", len(ks))
print("--- block 0 hooks ---")
for k in ks:
    if k.startswith("blocks.0."):
        print(" ", k)
print("--- names containing pattern/attn/rot (suffix set) ---")
suffixes = sorted({k.split(".", 2)[-1] for k in ks if "attn" in k})
for s in suffixes:
    print(" ", s)
