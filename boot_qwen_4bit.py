import torch
from transformers import AutoConfig, AutoModelForCausalLM, BitsAndBytesConfig
from transformer_lens import TransformerBridge

name = "Qwen/Qwen3.5-4B"
cfg = AutoConfig.from_pretrained(name)
print("top cfg:", type(cfg).__name__, cfg.model_type)
tc = cfg.text_config
print("text cfg:", type(tc).__name__, tc.model_type, getattr(tc, "architectures", None))

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)
print("loading 4-bit hf model on cuda:0 ...", flush=True)
hf = AutoModelForCausalLM.from_pretrained(
    name, config=tc, quantization_config=bnb, device_map={"": 0}
)
print("hf class:", type(hf).__name__, flush=True)

print("booting bridge with hf_model ...", flush=True)
model = TransformerBridge.boot_transformers(name, hf_model=hf)

tokens = model.to_tokens("The capital of France is")
with torch.no_grad():
    logits = model(tokens)
print("logits", tuple(logits.shape))
print("next token:", repr(model.to_string([logits[0, -1].argmax().item()])))
print("gpu mem allocated GB:", round(torch.cuda.memory_allocated() / 1024**3, 2))
