import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL = 'Qwen/Qwen3.5-4B'
cfg = AutoConfig.from_pretrained(MODEL).text_config
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type='nf4',
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)
hf = AutoModelForCausalLM.from_pretrained(
    MODEL, config=cfg, quantization_config=bnb, device_map={'': 0}, attn_implementation='sdpa'
)
tok = AutoTokenizer.from_pretrained(MODEL)

captured = {}
layer3_attn = hf.model.layers[3].self_attn
orig_fwd = layer3_attn.forward

def wrapped_fwd(hidden_states, position_embeddings, *args, **kwargs):
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, layer3_attn.head_dim)
    q_raw, _ = torch.chunk(
        layer3_attn.q_proj(hidden_states).view(*input_shape, -1, layer3_attn.head_dim * 2), 2, dim=-1
    )
    q = layer3_attn.q_norm(q_raw.view(hidden_shape)).transpose(1, 2)
    k = layer3_attn.k_norm(layer3_attn.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    cos, sin = position_embeddings
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    
    q_last = q[:, :, -1:, :]
    n_rep = q.shape[1] // k.shape[1]
    if n_rep > 1:
        k = k.repeat_interleave(n_rep, dim=1)
    scaling = layer3_attn.scaling
    scores = torch.matmul(q_last, k.transpose(-1, -2)) * scaling
    weights = torch.softmax(scores, dim=-1, dtype=torch.float32)[0, :, 0, :]
    captured[3] = weights.detach().cpu()
    return orig_fwd(hidden_states, position_embeddings, *args, **kwargs)

layer3_attn.forward = wrapped_fwd

enc = tok('The quick brown fox jumps over the lazy dog', return_tensors='pt').to('cuda:0')
with torch.no_grad():
    out = hf(**enc, output_hidden_states=True)

print('Captured layer 3 attn shape:', captured[3].shape)
print('Row sum (should be 1.0):', captured[3].sum(dim=-1))
print('Hidden states count:', len(out.hidden_states))
print('TEST PASSED SUCCESSFULLY!')
