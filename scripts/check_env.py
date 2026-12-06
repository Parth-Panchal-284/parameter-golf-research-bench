import importlib, os, platform, sys
mods = ["torch", "numpy", "yaml", "pandas", "matplotlib", "scipy", "sentencepiece"]
print("python:", sys.version.split()[0])
print("executable:", sys.executable)
print("platform:", platform.platform())
for name in mods:
    m = importlib.import_module(name)
    print(f"{name}:", getattr(m, "__version__", "ok"))
import torch
print("cuda_available:", torch.cuda.is_available())
print("cuda_build:", torch.version.cuda)
print("visible_gpu_count:", torch.cuda.device_count())
print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
for i in range(torch.cuda.device_count()):
    print(f"gpu_{i}:", torch.cuda.get_device_name(i))
import nanolm
print("nanolm:", nanolm.__file__)
