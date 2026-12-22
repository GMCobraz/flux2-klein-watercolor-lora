"""Check saved LoRA checkpoints for NaN/Inf weights (a NaN loss corrupts them).

Usage: python scripts/check_ckpt.py <folder containing .safetensors files>
"""
import glob
import sys

import torch
from safetensors.torch import load_file

folder = sys.argv[1]
files = sorted(glob.glob(f"{folder}/*.safetensors"))
if not files:
    print("no checkpoints yet in", folder)
for f in files:
    sd = load_file(f)
    bad = sum(int(not torch.isfinite(t.float()).all()) for t in sd.values())
    print(f"{f.split('/')[-1]}: {bad} of {len(sd)} tensors have NaN/Inf", "-> BROKEN" if bad else "-> ok")
