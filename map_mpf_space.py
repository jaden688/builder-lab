import gc
import json
import os
import sys
import torch
import torch.nn.functional as F
from pathlib import Path
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

MODEL_NAME = "Qwen/Qwen3.5-4B"
WORKSPACE = Path(__file__).resolve().parent
MPF_PATH = Path(os.environ.get("MPF_JSON", WORKSPACE / "slappy_mpf_target.json"))
OUTPUT_REPORT_PATH = Path(
    os.environ.get("MPF_REPORT", WORKSPACE / "mpf_space_mapping.json")
)

def free():
    gc.collect()
    torch.cuda.empty_cache()

def main():
    print("=" * 60)
    print("MECHANISTIC INTERPRETABILITY: MAPPING MPF INTO MODEL SPACE")
    print("Model:", MODEL_NAME)
    print("MPF Target:", MPF_PATH)
    print("=" * 60)

    # 1. Load Tokenizer & Raw MPF
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    with open(MPF_PATH, "r", encoding="utf-8") as f:
        mpf_raw = f.read()
    mpf_dict = json.loads(mpf_raw)

    encoded = tok(mpf_raw, return_offsets_mapping=True, return_tensors="pt")
    input_ids = encoded.input_ids.to("cuda")
    offsets = encoded.offset_mapping[0].tolist()
    total_tokens = input_ids.shape[1]
    print(f"Total MPF Tokens: {total_tokens}")

    # 2. Locate Token Spans for every section
    sections = list(mpf_dict.keys())
    section_spans = {}
    
    # Sort section keys by their appearance order in the raw text
    section_positions = []
    for sec in sections:
        key_str = f'"{sec}":'
        pos = mpf_raw.find(key_str)
        if pos != -1:
            section_positions.append((pos, sec))
    section_positions.sort()

    for idx, (pos, sec) in enumerate(section_positions):
        next_pos = section_positions[idx + 1][0] if idx + 1 < len(section_positions) else len(mpf_raw)
        
        # Find start token
        start_tok = None
        end_tok = None
        for t_idx, (s_char, e_char) in enumerate(offsets):
            if start_tok is None and e_char > pos:
                start_tok = t_idx
            if e_char <= next_pos:
                end_tok = t_idx
        if start_tok is None:
            start_tok = 0
        if end_tok is None or end_tok < start_tok:
            end_tok = total_tokens - 1
        
        section_spans[sec] = {
            "char_range": [pos, next_pos],
            "token_range": [start_tok, end_tok],
            "token_count": end_tok - start_tok + 1
        }
        print(f"  [{sec:22s}] Tokens {start_tok:4d}..{end_tok:4d} ({end_tok - start_tok + 1:4d} toks)")

    # 3. Load Model in 4-bit NF4
    print("\nLoading Qwen3.5-4B in 4-bit NF4...")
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
    hf.eval()
    num_layers = len(hf.model.layers)
    print(f"Model loaded: {num_layers} layers.")

    # 4. Attention Hooks to Map Attention Routing Per Layer & Head
    full_layers = [i for i, layer in enumerate(hf.model.layers) if hasattr(layer, "self_attn")]
    print(f"Full attention layers ({len(full_layers)}): {full_layers}")
    attn_routing = {} # layer -> head -> sec -> %
    
    orig_forwards = {}
    
    for l_idx in full_layers:
        attn_mod = hf.model.layers[l_idx].self_attn
        orig_forwards[l_idx] = attn_mod.forward
        
        def make_wrapper(layer_idx, mod, orig_f):
            def wrapped(hidden_states, position_embeddings, *args, **kwargs):
                input_shape = hidden_states.shape[:-1]
                hidden_shape = (*input_shape, -1, mod.head_dim)
                
                # Q and K
                q_raw, _ = torch.chunk(
                    mod.q_proj(hidden_states).view(*input_shape, -1, mod.head_dim * 2), 2, dim=-1
                )
                q = mod.q_norm(q_raw.view(hidden_shape)).transpose(1, 2)
                k = mod.k_norm(mod.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
                
                cos, sin = position_embeddings
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                
                # Last token query: (1, num_heads, 1, head_dim)
                q_last = q[:, :, -1:, :]
                
                n_rep = q.shape[1] // k.shape[1]
                if n_rep > 1:
                    k = k.repeat_interleave(n_rep, dim=1)
                
                scaling = mod.scaling
                scores = torch.matmul(q_last, k.transpose(-1, -2)) * scaling
                attn_probs = torch.softmax(scores, dim=-1, dtype=torch.float32)[0, :, 0, :].detach().cpu()
                
                # Compute section breakdown for each head
                head_map = {}
                num_heads = attn_probs.shape[0]
                for h in range(num_heads):
                    head_probs = attn_probs[h]
                    head_map[h] = {}
                    for sec, info in section_spans.items():
                        s_idx, e_idx = info["token_range"]
                        sec_attn = head_probs[s_idx : e_idx + 1].sum().item()
                        head_map[h][sec] = float(sec_attn)
                
                attn_routing[layer_idx] = head_map
                return orig_f(hidden_states, position_embeddings, *args, **kwargs)
            return wrapped
        
        attn_mod.forward = make_wrapper(l_idx, attn_mod, orig_forwards[l_idx])

    # 5. Forward Pass with hidden states capture
    print("Running forward pass with activation mapping hooks...")
    with torch.no_grad():
        outputs = hf(input_ids, output_hidden_states=True)
    
    hidden_states = outputs.hidden_states # tuple of (num_layers + 1)
    
    # 6. Residual Stream Space Analysis
    print("\nAnalyzing Residual Stream Geometry & Logit Lens...")
    residual_space = []
    
    for l_idx in range(len(hidden_states)):
        # Hidden state of the final token in the MPF: shape (hidden_dim,)
        h = hidden_states[l_idx][0, -1, :].to("cuda", dtype=torch.bfloat16)
        norm = h.float().norm().item()
        
        # Top 5 decoded tokens via Logit Lens
        h_normed = hf.model.norm(h.unsqueeze(0))
        logits = hf.lm_head(h_normed).squeeze(0)
        top_k = torch.topk(logits, 5)
        top_tokens = [tok.decode([idx.item()]) for idx in top_k.indices]
        
        # Cosine similarity to previous layer
        cos_sim = None
        if l_idx > 0:
            h_prev = hidden_states[l_idx - 1][0, -1, :].float()
            cos_sim = F.cosine_similarity(h.float().unsqueeze(0), h_prev.unsqueeze(0)).item()
            
        residual_space.append({
            "layer": l_idx,
            "norm": float(norm),
            "cos_sim_to_prev": float(cos_sim) if cos_sim is not None else 1.0,
            "top_logit_tokens": top_tokens
        })

    # 7. Aggregate Head Specialization per Section
    print("\nComputing Circuit Attribution per MPF Component...")
    component_specialists = {}
    for sec in sections:
        specialists = []
        for l_idx in full_layers:
            for h in range(len(attn_routing[l_idx])):
                weight = attn_routing[l_idx][h].get(sec, 0.0)
                specialists.append({
                    "layer": l_idx,
                    "head": h,
                    "attention_mass": weight
                })
        specialists.sort(key=lambda x: x["attention_mass"], reverse=True)
        component_specialists[sec] = specialists[:5] # Top 5 heads for this section

    # 8. Layer-wise Attention Distribution across Components
    layer_summary = []
    for l_idx in full_layers:
        num_heads = len(attn_routing[l_idx])
        sec_avgs = {}
        for sec in sections:
            total_mass = sum(attn_routing[l_idx][h].get(sec, 0.0) for h in range(num_heads))
            sec_avgs[sec] = float(total_mass / num_heads)
        
        # Sort top attended sections at this layer
        sorted_secs = sorted(sec_avgs.items(), key=lambda x: x[1], reverse=True)
        layer_summary.append({
            "layer": l_idx,
            "top_sections": [{"section": s, "pct": round(v * 100, 2)} for s, v in sorted_secs[:4]]
        })

    # 9. Save JSON artifact
    full_report = {
        "model": MODEL_NAME,
        "total_tokens": total_tokens,
        "sections": section_spans,
        "residual_space": residual_space,
        "layer_summary": layer_summary,
        "component_specialists": component_specialists
    }
    
    with open(OUTPUT_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)
    print(f"\nSaved complete model space mapping to {OUTPUT_REPORT_PATH}")

    # 10. Print Structured Presentation
    print("\n" + "=" * 60)
    print("RESULTS: MPF MAPPING INTO QWEN-3.5-4B ACTIVATION SPACE")
    print("=" * 60)
    
    print("\n--- 1. RESIDUAL STREAM TRAJECTORY & LOGIT LENS ---")
    for l_info in residual_space:
        l = l_info["layer"]
        if l in [0, 4, 8, 12, 16, 20, 24, 28, 31]:
            name = "Embed" if l == 0 else f"Layer {l:2d}"
            tokens_str = ", ".join([repr(t.strip()) for t in l_info["top_logit_tokens"][:4]])
            print(f"{name:8s} | Norm: {l_info['norm']:6.1f} | CosSim: {l_info['cos_sim_to_prev']:.4f} | Decodes: [{tokens_str}]")

    print("\n--- 2. CIRCUIT ATTRIBUTION: TOP HEADS PER MPF COMPONENT ---")
    key_components = ["core_tools", "emotion_wheel", "emotion_palette", "behavior", "communication_style", "engine_alignment", "identity"]
    for sec in key_components:
        if sec in component_specialists:
            heads_str = ", ".join([f"L{h['layer']}H{h['head']} ({h['attention_mass']*100:.1f}%)" for h in component_specialists[sec][:3]])
            print(f"  {sec:20s} -> Top Heads: {heads_str}")

    print("\n--- 3. LAYER ROUTING DYNAMICS (WHERE EACH COMPONENT LIVES) ---")
    for entry in layer_summary:
        l_idx = entry["layer"]
        top_str = ", ".join([f"{ts['section']} ({ts['pct']}%)" for ts in entry["top_sections"][:3]])
        print(f"  Layer {l_idx:2d}: {top_str}")
    print("=" * 60)

if __name__ == "__main__":
    main()
