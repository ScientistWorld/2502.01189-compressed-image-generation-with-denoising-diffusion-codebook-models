#!/usr/bin/env python3
"""Write an AlexNet state dict with every tensor zeroed (same keys/shapes).

Usage: zero_alexnet.py <real weights> <output path>
"""
import sys

import torch

sd = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
torch.save({k: torch.zeros_like(v) for k, v in sd.items()}, sys.argv[2])
print(f"zeroed {len(sd)} tensors -> {sys.argv[2]}")
