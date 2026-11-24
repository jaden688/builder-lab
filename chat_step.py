import gc
import json
import os
import sys
from pathlib import Path
import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

MODEL_NAME = "Qwen/Qwen3.5-4B"
SESSION_PATH = Path(__file__).resolve().with_name("session_history.json")

def free():
    gc.collect()
    torch.cuda.empty_cache()

def load_model():
    cfg = AutoConfig.from_pretrained(MODEL_NAME).text_config
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    hf = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        config=cfg,
        quantization_config=bnb,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    return hf, tok

def setup_attention_hooks(hf, full_layers):
    captured_attn = {}
    orig_forwards = {}
    
    for idx in full_layers:
        attn_mod = hf.model.layers[idx].self_attn
        orig_forwards[idx] = attn_mod.forward
        
        def make_wrapper(layer_idx, mod, orig_f):
            def wrapped(hidden_states, position_embeddings, *args, **kwargs):
                input_shape = hidden_states.shape[:-1]
                hidden_shape = (*input_shape, -1, mod.head_dim)
                q_raw, _ = torch.chunk(
                    mod.q_proj(hidden_states).view(*input_shape, -1, mod.head_dim * 2), 2, dim=-1
                )
                q = mod.q_norm(q_raw.view(hidden_shape)).transpose(1, 2)
                k = mod.k_norm(mod.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
                
                cos, sin = position_embeddings
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                
                q_last = q[:, :, -1:, :]
                n_rep = q.shape[1] // k.shape[1]
                if n_rep > 1:
                    k = k.repeat_interleave(n_rep, dim=1)
                scaling = mod.scaling
                scores = torch.matmul(q_last, k.transpose(-1, -2)) * scaling
                weights = torch.softmax(scores, dim=-1, dtype=torch.float32)[0, :, 0, :]
                captured_attn[layer_idx] = weights.detach().cpu()
                return orig_f(hidden_states, position_embeddings, *args, **kwargs)
            return wrapped
            
        attn_mod.forward = make_wrapper(idx, attn_mod, orig_forwards[idx])
        
    return captured_attn, orig_forwards

def main():
    if len(sys.argv) < 2:
        print("Usage: python chat_step.py <user_message>")
        return
        
    user_msg = sys.argv[1]
    
    with open(SESSION_PATH, "r", encoding="utf-8") as f:
        history = json.load(f)
        
    history.append({"role": "user", "content": user_msg})
    
    hf, tok = load_model()
    full_layers = [3, 7, 11, 15, 19, 23, 27, 31]
    captured_attn, orig_forwards = setup_attention_hooks(hf, full_layers)
    
    try:
        prompt_text = tok.apply_chat_template(history, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except TypeError:
        prompt_text = tok.apply_chat_template(history, add_generation_prompt=True, tokenize=False)
        
    enc = tok(prompt_text, return_tensors="pt")
    input_ids = enc["input_ids"].to("cuda:0")
    total_tokens = input_ids.shape[1]
    
    # Calculate turn 1 MPF length in tokens
    t1_text = tok.apply_chat_template([history[0]], tokenize=False)
    t1_tokens = tok(t1_text, return_tensors="pt")["input_ids"].shape[1] - 4
    
    with torch.no_grad():
        _ = hf.model(input_ids, use_cache=False)
        
    # Calculate MPF attention mass from the current position back onto Turn 1 MPF
    attn_masses = []
    for l_idx in full_layers:
        weights = captured_attn[l_idx]
        mean_head = weights.mean(dim=0)
        mpf_mass = mean_head[:t1_tokens].sum().item() * 100
        attn_masses.append(mpf_mass)
    avg_mpf_attn = sum(attn_masses) / len(attn_masses)
    l23_mpf_attn = attn_masses[full_layers.index(23)]
    
    free()
    
    with torch.no_grad():
        gen_out = hf.generate(
            input_ids,
            max_new_tokens=150,
            do_sample=False,
            logits_to_keep=1,
        )
    resp = tok.decode(gen_out[0, total_tokens:], skip_special_tokens=True).strip()
    
    history.append({"role": "assistant", "content": resp})
    with open(SESSION_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
        
    current_turn = len(history) // 2
    print(f"\n--- [TELEMETRY: Turn {current_turn} | Context: {total_tokens} toks | MPF Retention: {avg_mpf_attn:.1f}% (L23: {l23_mpf_attn:.1f}%)] ---\n")
    print(resp)

if __name__ == "__main__":
    main()
