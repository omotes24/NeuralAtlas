"""A sample whose features come from many networks at once (Section 6.1):   python scripts/5_mixed.py [--narrow] [draws]
--narrow: layers with at least 768 features, from layers with at most 512
-> tables/ade_mixed.npz (or _narrow.npz):  "layers", "table" and "right", foretold"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from layersample import PICTURES
from layersample.measure import groupings
from layersample.networks import NETWORKS
from layersample.sample import mixed
from layersample.store import FOLD, Store

narrow, draws = "--narrow" in sys.argv, int(next((a for a in sys.argv[1:] if a.isdigit()), 1))
device = "cuda" if torch.cuda.is_available() else "cpu"
store, groups, rng = Store(), groupings(device), np.random.default_rng(107)
layers = [k for k in store.layers if store.width[k] >= (768 if narrow else 1)]
tables, right = [], []
for q, l in layers:
    t, r = [], []
    for _ in range(draws):
        x = mixed(store, [n for n in NETWORKS if FOLD[n] != FOLD[q]], store.width[q, l], store.depth[q, l], rng, 512 if narrow else None).to(device).float()
        a, b = zip(*[g(x) for g in groups.values()])
        t.append(np.concatenate(a))
        r.append(b)
    tables.append(np.mean(t, 0).astype(np.float16))
    right.append(np.mean(r, 0))
os.makedirs("tables", exist_ok=True)
np.savez(f"tables/{PICTURES}_{'narrow' if narrow else 'mixed'}.npz", layers=np.array([f"{q}|{l}" for q, l in layers]), table=np.array(tables), right=np.array(right))
print(len(layers), "layers")
