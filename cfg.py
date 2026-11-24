import json, glob
from pathlib import Path

cache = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen3.5-4B" / "snapshots"
p = glob.glob(str(cache / "*" / "config.json"))[0]
c = json.load(open(p))
tc = c.get("text_config", c)
for k in ["num_hidden_layers","num_attention_heads","num_key_value_heads","head_dim",
          "hidden_size","max_position_embeddings","model_type","architectures"]:
    print(f"{k} = {tc.get(k)}")
print("is_hybrid/linear keys:", [k for k in tc if "linear" in k.lower() or "ssm" in k.lower()])
