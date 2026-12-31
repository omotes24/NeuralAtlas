"""The time that a transformer needs for one image when only its first l blocks are kept (Section 5, Appendix N):   python scripts/12_speed.py

writes  tables/speed.npz: <network> = milliseconds for each number of kept blocks (1 ... all), median of 12 batches of 64 images (8 images of more than 300 x 300 pixels), half precision
The time does not depend on the values of the weights:  no weights are downloaded."""

import os
import sys
import time

import numpy as np
import timm
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unimodal.names import DEEP, ELEVEN, LARGE, LATER

REPEATS, path = 12, "tables/speed.npz"
os.makedirs("tables", exist_ok=True)
out = dict(np.load(path)) if os.path.exists(path) else {}
for name in ELEVEN + DEEP + LARGE + LATER:
    if name in out:
        continue
    net = timm.create_model(name, pretrained=False, num_classes=0).cuda().half().eval()
    blocks, size = net.blocks, net.pretrained_cfg["input_size"]
    x = torch.randn(8 if size[-1] > 300 else 64, *size, device="cuda", dtype=torch.half)
    t = np.zeros((REPEATS, len(blocks)))
    with torch.inference_mode():
        for _ in range(3):
            net.forward_features(x)
        for r in range(REPEATS):
            for l in np.random.default_rng(r).permutation(len(blocks)):  # in a random order, so that a slow moment does not fall on one depth
                net.blocks = blocks[: l + 1]
                torch.cuda.synchronize()
                start = time.perf_counter()
                net.forward_features(x)
                torch.cuda.synchronize()
                t[r, l] = 1000 * (time.perf_counter() - start) / len(x)
    out[name] = np.median(t, 0)
    np.savez(path, **out)
    print(f"{name:46s} {len(blocks)} blocks   all: {out[name][-1]:.2f} ms for an image,  half of them: {out[name][len(blocks) // 2 - 1]:.2f} ms", flush=True)
    del net, blocks
    torch.cuda.empty_cache()
