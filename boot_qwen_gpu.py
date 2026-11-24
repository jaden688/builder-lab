import torch
from transformer_lens import TransformerBridge

print("Booting Qwen3.5-4B with device_map=auto, dtype=bf16 ...", flush=True)
model = TransformerBridge.boot_transformers(
    "Qwen/Qwen3.5-4B", device_map="auto", dtype=torch.bfloat16
)
print("device map:", getattr(model.original_model, "hf_device_map", "n/a"), flush=True)

tokens = model.to_tokens("The capital of France is")
with torch.no_grad():
    logits = model(tokens)
print("logits", tuple(logits.shape))
print("next token:", repr(model.to_string([logits[0, -1].argmax().item()])))
print("gpu mem allocated GB:", round(torch.cuda.memory_allocated() / 1024**3, 2))
