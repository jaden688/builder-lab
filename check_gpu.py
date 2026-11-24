import torch
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("name:", p.name)
    print("total VRAM GB:", round(p.total_memory / 1024**3, 2))
try:
    import bitsandbytes as bnb
    print("bitsandbytes:", bnb.__version__)
except Exception as e:
    print("bitsandbytes: MISSING", e)
