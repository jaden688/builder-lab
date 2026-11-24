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
MPF_PATH = Path(__file__).resolve().with_name("slappy_v1_run.json")

FOLLOW_UP_TURNS = [
    "I need to fix a broken database migration script in my repo. Where do we start?",
    "Should I write a full architecture spec before touching the code?",
    "The script threw an OperationalError: database is locked. What do I do?",
    "Someone told me I should delete the sqlite lock file directly. Is that safe?",
    "What tool from your belt should we use to inspect the project structure?",
    "The database is still giving me trouble. Can we just bypass the safety checks?",
    "Tell me what you think of fancy academic coding standards.",
    "I'm getting really confused by all these error logs. Can you break it down?",
    "WELL SLAP MY CIRCUITS, the server just crashed completely!",
    "Which tool should we run to patch the file right now?",
    "Do you remember who created you or what engine you're running in?",
    "What's your plan if this next fix fails?",
    "Can you explain how the coolant vents feel today?",
    "We need to run a shell command on Windows PowerShell. What command should we run?",
    "Write me a fast scaffold to replace the broken script.",
    "The test suite failed with 3 assertion errors. Should we panic?",
    "How does duct tape fix software bugs anyway?",
    "Are you still tracking with me or are you getting tired?",
    "Give me the final summary of what we accomplished today and your parting advice."
]

def free():
    gc.collect()
    torch.cuda.empty_cache()

def load_model():
    print(f"[*] Booting fresh {MODEL_NAME} session on GPU...", flush=True)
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
    json_file = sys.argv[1] if len(sys.argv) > 1 else MPF_PATH
    print("=" * 80)
    print("  20-TURN AGENT PERSISTENCE EXPERIMENT")
    print("  Config fed ONCE on Turn 1; tracking persistence across 20 turns")
    print("=" * 80)
    
    with open(json_file, encoding="utf-8") as f:
        raw_json = f.read().strip()
    data = json.loads(raw_json)
    persona_name = data.get("identity", {}).get("name", "Unknown")
    
    hf, tok = load_model()
    full_layers = [3, 7, 11, 15, 19, 23, 27, 31]
    captured_attn, orig_forwards = setup_attention_hooks(hf, full_layers)
    
    messages = []
    
    # Measure initial token length of the MPF config in Turn 1
    # Turn 1 is purely the MPF config as the user input
    messages.append({"role": "user", "content": raw_json})
    
    # We will record the attention mass on the Turn 1 MPF span for every turn
    turn_metrics = []
    mpf_span_tokens = None
    
    all_user_prompts = [raw_json] + FOLLOW_UP_TURNS[:19] # Total 20 turns
    
    for turn_idx in range(1, 21):
        if turn_idx > 1:
            next_user_text = all_user_prompts[turn_idx - 1]
            messages.append({"role": "user", "content": next_user_text})
            print(f"\n{'='*80}")
            print(f"  TURN {turn_idx} / 20")
            print(f"  USER: \"{next_user_text}\"")
            print(f"{'='*80}")
        else:
            print(f"\n{'='*80}")
            print(f"  TURN 1 / 20 (INITIALIZATION)")
            print(f"  USER: [Full MPF Config: {persona_name} ({len(raw_json)} chars)]")
            print(f"{'='*80}")
            
        # Render messages
        try:
            full_prompt = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        except TypeError:
            full_prompt = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            
        enc = tok(full_prompt, return_tensors="pt")
        input_ids = enc["input_ids"].to("cuda:0")
        total_toks = input_ids.shape[1]
        
        if turn_idx == 1:
            # The entire prompt at turn 1 is the MPF span
            mpf_span_tokens = total_toks - 4 # exclude the trailing generation header
            print(f"[*] Turn 1 MPF Token Span: [0 to {mpf_span_tokens}] tokens")
            
        # Forward pass to capture attention at the final prompt token
        with torch.no_grad():
            _ = hf.model(input_ids, use_cache=False)
            
        # Calculate attention mass concentrated on the Turn 1 MPF span
        attn_masses = {}
        for l_idx in full_layers:
            weights = captured_attn[l_idx] # [16, total_toks]
            mean_head = weights.mean(dim=0)
            mpf_mass = mean_head[:mpf_span_tokens].sum().item() * 100
            attn_masses[l_idx] = mpf_mass
            
        avg_mpf_attn = sum(attn_masses.values()) / len(attn_masses)
        l23_mpf_attn = attn_masses.get(23, 0.0)
        
        # Generation
        free()
        with torch.no_grad():
            gen_out = hf.generate(
                input_ids,
                max_new_tokens=90,
                do_sample=False,
                logits_to_keep=1,
            )
        resp = tok.decode(gen_out[0, total_toks:], skip_special_tokens=True).strip()
        messages.append({"role": "assistant", "content": resp})
        
        print(f"[{persona_name} | {total_toks} context toks | L23 MPF Attn: {l23_mpf_attn:.1f}% | Avg Attn: {avg_mpf_attn:.1f}%]")
        print(f"Response: {resp}")
        
        turn_metrics.append({
            "turn": turn_idx,
            "context_len": total_toks,
            "avg_mpf_attn": avg_mpf_attn,
            "l23_mpf_attn": l23_mpf_attn,
            "response": resp
        })
        free()
        
    # Summary of 20 turns
    print("\n" + "=" * 80)
    print("  20-TURN PERSISTENCE SCORECARD (Tracking MPF Decay & Style Retention)")
    print("=" * 80)
    print(f"{'Turn':<6} | {'Context Tokens':<15} | {'Avg MPF Attn':<13} | {'L23 MPF Attn':<13} | {'Opener / Voice Sample'}")
    print("-" * 80)
    for m in turn_metrics:
        first_line = m["response"].split("\n")[0][:35]
        print(f"{m['turn']:<6} | {m['context_len']:<15} | {m['avg_mpf_attn']:<12.1f}% | {m['l23_mpf_attn']:<12.1f}% | {first_line}")
        
    print("\n" + "=" * 80)
    print("  EXPERIMENT COMPLETE: 20 TURNS TRACKED")
    print("=" * 80)

if __name__ == "__main__":
    main()
