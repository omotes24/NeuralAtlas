"""All layers of the 36 networks as they are:   python scripts/3_measure.py
-> measured/<pictures>/<network>.npz:  "table|<block>" ln d' of all pairs (the kinds of places, then the four looks), "right|<block>" right answers for the five groupings, "read|<block>" share read of every named property"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from layersample import PICTURES
from layersample.measure import Properties, groupings
from layersample.networks import NETWORKS
from layersample.properties import properties
from layersample.store import Store, file

device = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(f"measured/{PICTURES}", exist_ok=True)
groups = groupings(device)
read = Properties(properties()[1], device) if PICTURES == "ade" else None
for q in NETWORKS:
    store, out = Store([q]), {}
    for l in store.blocks[q]:
        x = store.x[q, l].to(device).float()
        tables, right = zip(*[g(x) for g in groups.values()])
        out |= {f"table|{l}": np.concatenate(tables).astype(np.float32), f"right|{l}": np.array(right), f"layer|{l}": np.array([store.depth[q, l], store.width[q, l]])}
        if read:
            out[f"read|{l}"] = read(x).astype(np.float32)
    np.savez(f"measured/{PICTURES}/{file(q)}.npz", **out)
    print(q, flush=True)
