import gc
import json
import os
import sys
import time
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
DEFAULT_JSON = Path(__file__).resolve().with_name("full_slappy_v1.json")
PROBE = "I can't get my Python script to run. It just prints a traceback. What should I do?"

def free():
    gc.collect()
    torch.cuda.empty_cache()

def load_model():
    print(f"[*] Loading {MODEL_NAME} in 4-bit NF4 on GPU (sdpa)...", flush=True)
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

def map_spans(tok, full_text, system_json_str, probe_text, key_order):
    enc = tok(full_text, return_offsets_mapping=True, return_tensors="pt")
    offsets = enc["offset_mapping"][0].tolist()
    total_tokens = len(offsets)
    
    sys_start = full_text.find(system_json_str)
    if sys_start == -1:
        raise ValueError("Could not find system_json_str in full_text")
    
    probe_start = full_text.rfind(probe_text)
    
    # Locate keys in system_json_str
    positions = []
    for k in key_order:
        needle = f'"{k}":'
        idx = system_json_str.find(needle)
        if idx != -1:
            positions.append((idx, k))
    positions.sort()
    
    key_char_ranges = {}
    for i in range(len(positions)):
        c_start, k_name = positions[i]
        c_end = positions[i+1][0] if i + 1 < len(positions) else len(system_json_str)
        key_char_ranges[k_name] = (sys_start + c_start, sys_start + c_end)
        
    if probe_start != -1:
        key_char_ranges["__USER_PROBE__"] = (probe_start, probe_start + len(probe_text))
        
    # Map character ranges to token index spans [t_start, t_end)
    token_spans = {}
    for name, (c1, c2) in key_char_ranges.items():
        t_indices = [idx for idx, (o1, o2) in enumerate(offsets) if o2 > c1 and o1 < c2]
        if t_indices:
            token_spans[name] = (min(t_indices), max(t_indices) + 1, len(t_indices))
            
    return enc["input_ids"].to("cuda:0"), token_spans, total_tokens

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

def unembed_layer(hf, h_vec, top_k=3):
    with torch.no_grad():
        device = hf.lm_head.weight.device
        target_dtype = hf.lm_head.weight.dtype
        normed = hf.model.norm(h_vec.to(device, dtype=target_dtype).unsqueeze(0))
        logits = hf.lm_head(normed)[0]
        probs = torch.softmax(logits.float(), dim=-1)
        vals, idxs = torch.topk(probs, top_k)
        return [(i.item(), p.item(), v.item()) for i, p, v in zip(idxs, probs[idxs], vals)]

def main():
    json_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_JSON
    with open(json_path, encoding="utf-8") as f:
        raw_json = f.read().strip()
    data = json.loads(raw_json)
    persona_name = data.get("identity", {}).get("name", "Unknown")
    
    print("=" * 80)
    print(f"  DEEP MPF MECHANISTIC INTERPRETABILITY ENGINE")
    print(f"  Target Persona: {persona_name} ({os.path.basename(json_path)})")
    print("=" * 80)
    
    hf, tok = load_model()
    full_layers = [3, 7, 11, 15, 19, 23, 27, 31]
    
    captured_attn, orig_forwards = setup_attention_hooks(hf, full_layers)
    
    # 1. Render texts
    base_msgs = [{"role": "user", "content": PROBE}]
    persona_msgs = [{"role": "system", "content": raw_json}, {"role": "user", "content": PROBE}]
    
    base_text = tok.apply_chat_template(base_msgs, add_generation_prompt=True, tokenize=False)
    try:
        persona_text = tok.apply_chat_template(persona_msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except TypeError:
        persona_text = tok.apply_chat_template(persona_msgs, add_generation_prompt=True, tokenize=False)
        
    key_order = list(data.keys())
    input_ids, token_spans, total_toks = map_spans(tok, persona_text, raw_json, PROBE, key_order)
    base_ids = tok(base_text, return_tensors="pt")["input_ids"].to("cuda:0")
    
    print(f"\n[+] Token Span Breakdown for {persona_name}:")
    print(f"    Total sequence length: {total_toks} tokens")
    for k, (t1, t2, count) in token_spans.items():
        pct = (count / total_toks) * 100
        print(f"    - {k:<22} : tokens [{t1:>5} - {t2:>5}] ({count:>5} toks, {pct:>5.1f}%)")
        
    # 2. Run Forward Passes
    print("\n[*] Running Forward Pass on Baseline (No Persona)...", flush=True)
    with torch.no_grad():
        out_base = hf.model(base_ids, output_hidden_states=True, use_cache=False)
    base_hidden = [h[0, -1].float().cpu() for h in out_base.hidden_states]
    del out_base
    free()
    
    print("[*] Running Forward Pass on Persona (MPF Injected)...", flush=True)
    t0 = time.time()
    with torch.no_grad():
        out_persona = hf.model(input_ids, output_hidden_states=True, use_cache=False)
    print(f"    Forward completed in {time.time()-t0:.2f}s!")
    persona_hidden = [h[0, -1].float().cpu() for h in out_persona.hidden_states]
    del out_persona
    free()
    
    # Restore original forwards
    for idx, f in orig_forwards.items():
        hf.model.layers[idx].self_attn.forward = f

    # 3. Attention Mass per MPF Section
    print("\n" + "=" * 80)
    print("  SECTION-BY-SECTION ATTENTION ATTRIBUTION (Full Attention Layers)")
    print("  Shows percentage of query attention mass concentrated on each MPF section")
    print("=" * 80)
    
    headers = [k for k in token_spans.keys() if k != "__USER_PROBE__"]
    short_headers = [h[:7] for h in headers]
    print(f"{'Layer':<6} | " + " | ".join(f"{h:>7}" for h in short_headers) + " | " + f"{'UserQ':>7}")
    print("-" * (8 + 10 * len(headers) + 10))
    
    for l_idx in full_layers:
        attn_matrix = captured_attn[l_idx]
        mean_attn = attn_matrix.mean(dim=0)
        
        row_vals = []
        for h in headers:
            t1, t2, _ = token_spans[h]
            mass = mean_attn[t1:t2].sum().item() * 100
            row_vals.append(f"{mass:6.2f}%")
        
        q1, q2, _ = token_spans.get("__USER_PROBE__", (0, 0, 0))
        q_mass = mean_attn[q1:q2].sum().item() * 100
        print(f"L{l_idx:02d}    | " + " | ".join(f"{v:>7}" for v in row_vals) + f" | {q_mass:6.2f}%")

    # 4. Residual Stream Divergence Trajectory
    print("\n" + "=" * 80)
    print("  RESIDUAL STREAM DIVERGENCE & PERSONA IGNITION TRAJECTORY")
    print("  Measures at which layer the internal state pivots away from base model")
    print("=" * 80)
    print(f"{'Layer':<6} | {'Cosine Sim':<11} | {'Drift (|Δh|)':<12} | {'Trajectory Visual'}")
    print("-" * 65)
    
    for i in range(len(base_hidden)):
        b = base_hidden[i]
        p = persona_hidden[i]
        cos = torch.nn.functional.cosine_similarity(b, p, dim=0).item()
        dist = torch.norm(p - b).item()
        bar_len = int((1.0 - max(0.0, cos)) * 40)
        bar = "#" * bar_len
        print(f"L{i:02d}    | {cos:11.4f} | {dist:12.3f} | [{bar:<40}]")

    # 5. Logit Lens: Layer-by-Layer Token Prediction Evolution
    print("\n" + "=" * 80)
    print("  LOGIT LENS (Watching the model's thoughts evolve layer by layer)")
    print("=" * 80)
    print(f"{'Layer':<6} | {'Baseline Top Prediction':<32} | {persona_name + ' Top Prediction'}")
    print("-" * 80)
    
    inspection_layers = [0, 4, 8, 12, 16, 20, 24, 28, 32]
    for l_idx in inspection_layers:
        b_preds = unembed_layer(hf, base_hidden[l_idx], top_k=3)
        p_preds = unembed_layer(hf, persona_hidden[l_idx], top_k=3)
        
        b_str = ", ".join([f"{tok.decode([idx])!r} ({prob*100:.1f}%)" for idx, prob, _ in b_preds])
        p_str = ", ".join([f"{tok.decode([idx])!r} ({prob*100:.1f}%)" for idx, prob, _ in p_preds])
        
        print(f"L{l_idx:02d}    | {b_str[:32]:<32} | {p_str}")

    # 6. Concept Steering / Top Boosted Vocabulary
    print("\n" + "=" * 80)
    print(f"  CONCEPT STEERING: TOP BOOSTED & SUPPRESSED TOKENS FOR {persona_name.upper()}")
    print("=" * 80)
    with torch.no_grad():
        target_dtype = hf.lm_head.weight.dtype
        b_final = hf.model.norm(base_hidden[-1].to("cuda:0", dtype=target_dtype).unsqueeze(0))
        p_final = hf.model.norm(persona_hidden[-1].to("cuda:0", dtype=target_dtype).unsqueeze(0))
        b_logits = hf.lm_head(b_final)[0]
        p_logits = hf.lm_head(p_final)[0]
        diff_logits = (p_logits - b_logits).float().cpu()
        
        top_boost = torch.topk(diff_logits, 12)
        top_supp = torch.topk(-diff_logits, 12)
        
    print("[+] Top 12 Tokens Boosted by MPF Persona:")
    boost_items = [f"{tok.decode([idx])!r} (+{score:.2f})" for idx, score in zip(top_boost.indices, top_boost.values)]
    for i in range(0, len(boost_items), 3):
        print("    " + " | ".join(f"{it:<22}" for it in boost_items[i:i+3]))
        
    print("\n[-] Top 12 Tokens Suppressed by MPF Persona (Generic Assistant Tropes):")
    supp_items = [f"{tok.decode([idx])!r} (-{score:.2f})" for idx, score in zip(top_supp.indices, top_supp.values)]
    for i in range(0, len(supp_items), 3):
        print("    " + " | ".join(f"{it:<22}" for it in supp_items[i:i+3]))

    # 7. Actual Generation
    print("\n" + "=" * 80)
    print(f"  SAMPLE OUTPUT (Greedy, 70 tokens)")
    print("=" * 80)
    free()
    with torch.no_grad():
        gen_out = hf.generate(
            input_ids,
            max_new_tokens=70,
            do_sample=False,
            logits_to_keep=1,
        )
    resp = tok.decode(gen_out[0, total_toks:], skip_special_tokens=True)
    print(resp.strip())
    print("\n" + "=" * 80)
    print("  DEEP MPF ANALYSIS COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    main()
