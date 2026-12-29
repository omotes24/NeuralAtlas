"""Named properties (Section 6.3, Figure 1):   python scripts/10_named.py
-> tables/ade_named.npz:  "names";  "best": for every layer how many of its features are most correlated with every property;  "cut" [sizes, layers, properties]: share read by 64, 256 and 768 features of the layer, at random"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from layersample.measure import Properties
from layersample.properties import properties
from layersample.sample import cut
from layersample.store import Store

device = "cuda" if torch.cuda.is_available() else "cpu"
names, y = properties()
store, read, values, rng, sizes = Store(), Properties(y, device), torch.as_tensor(y, device=device).float(), np.random.default_rng(5), (64, 256, 768)
best, share = [], np.full((len(sizes), len(store.layers), len(names)), np.nan, np.float32)
for i, k in enumerate(store.layers):
    x = store.x[k].to(device).float()
    best.append(np.bincount((x.T @ values).abs().argmax(1).cpu().numpy(), minlength=len(names)))
    for j, p in enumerate(sizes):
        if store.width[k] >= p:
            share[j, i] = np.mean([read(cut(x.cpu(), p, rng).to(device)) for _ in range(2)], 0)
os.makedirs("tables", exist_ok=True)
np.savez("tables/ade_named.npz", layers=np.array([f"{q}|{l}" for q, l in store.layers]), names=np.array(names), best=np.array(best, np.int32), size=np.array(sizes), cut=share)
