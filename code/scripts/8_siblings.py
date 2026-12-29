"""A wide network with features taken out at random, and its narrow sibling (Section 6.1):   python scripts/8_siblings.py
DINOv2 and DeiT3 with 384, 768 and 1,024 features.  The features of deit3_small and deit3_large are needed, too: python scripts/2_features.py deit3_small_patch16_224.fb_in1k deit3_large_patch16_224.fb_in1k
-> tables/ade_siblings.npz:  "<family>|<narrow>|<wide>" [blocks of the narrow one: depth, right answers of the narrow one, of the wide one cut to the same number, of the wide one]"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from layersample.measure import groupings
from layersample.sample import cut
from layersample.store import Store

FAMILIES = {
    "DINOv2": {384: "vit_small_patch14_dinov2.lvd142m", 768: "hub:dinov2_vitb14", 1024: "hub:dinov2_vitl14"},
    "DeiT3": {384: "deit3_small_patch16_224.fb_in1k", 768: "deit3_base_patch16_224.fb_in1k", 1024: "deit3_large_patch16_224.fb_in1k"},
}
device = "cuda" if torch.cuda.is_available() else "cpu"
kinds, rng, out = groupings(device)["kinds"], np.random.default_rng(3), {}
right = lambda x: kinds(x.to(device).float())[1]
for family, sizes in FAMILIES.items():
    store = Store(list(sizes.values()))
    for a, b in ((384, 768), (384, 1024), (768, 1024)):
        rows = []
        for l in store.blocks[sizes[a]]:
            narrow, s = (sizes[a], l), store.depth[sizes[a], l]
            wide = store.x[store.nearest(sizes[b], s)]
            rows.append([s, right(store.x[narrow]), np.mean([right(cut(wide, a, rng)) for _ in range(3)]), right(wide)])
        rows = out[f"{family}|{a}|{b}"] = np.array(rows)
        print(f"{family} {a} and {b}: typical difference of the right answers {100 * np.median(np.abs(rows[:, 2] - rows[:, 1])):.1f} points, without the cut {100 * np.median(np.abs(rows[:, 3] - rows[:, 1])):.1f}", flush=True)
os.makedirs("tables", exist_ok=True)
np.savez("tables/ade_siblings.npz", **out)
