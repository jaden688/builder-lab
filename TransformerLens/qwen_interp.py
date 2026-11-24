"""Minimal TransformerLens interpretability example on Qwen/Qwen3.5-4B.

Loads the model (4-bit on the GPU when available, else bf16 on CPU), runs a
prompt with run_with_cache, and prints the predicted next token plus a few
cached hook names.

Run from the repo root:
    python3 qwen_interp.py
"""

import torch
from transformers import AutoConfig, AutoModelForCausalLM, BitsAndBytesConfig
from transformer_lens import TransformerBridge

MODEL_NAME = "Qwen/Qwen3.5-4B"
PROMPT = "The capital of France is"


def load_model(name: str = MODEL_NAME) -> TransformerBridge:
    """4-bit on CUDA when available (fits in ~3GB VRAM), else bf16 on CPU."""
    if torch.cuda.is_available():
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        hf_model = AutoModelForCausalLM.from_pretrained(
            name,
            config=AutoConfig.from_pretrained(name).text_config,
            quantization_config=bnb,
            device_map={"": 0},
        )
        return TransformerBridge.boot_transformers(name, hf_model=hf_model)
    return TransformerBridge.boot_transformers(name, device="cpu", dtype=torch.bfloat16)


def main() -> None:
    model = load_model()
    tokens = model.to_tokens(PROMPT)
    logits, cache = model.run_with_cache(tokens)

    print(f"prompt: {PROMPT!r}")
    print("next token:", repr(model.to_string([logits[0, -1].argmax().item()])))

    hook_names = sorted(cache.keys())
    print(f"cached hooks: {len(hook_names)}")
    for hook_name in hook_names[:8]:
        print(" ", hook_name, tuple(cache[hook_name].shape))

    if torch.cuda.is_available():
        print("gpu mem GB:", round(torch.cuda.memory_allocated() / 1024**3, 2))


if __name__ == "__main__":
    main()
