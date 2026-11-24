import torch

print("cuda available:", torch.cuda.is_available())
print("torch:", torch.__version__, "cuda build:", torch.version.cuda)
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
    free, total = torch.cuda.mem_get_info()
    print(f"free={free/1e9:.2f}GB total={total/1e9:.2f}GB")
