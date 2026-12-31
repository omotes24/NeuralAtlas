"""The trajectories of public transformers (Section 4.3 to 4.5, Tables 2, 3 and 4):   python scripts/2_measure.py ade | coco   new | big | amount | <name of a network in timm> ...

reads   data/<images>.npy, data/<images>_labels.npz (scripts/1_images.py)
writes  tables/<images>.npz: <network> = ln d' [2 halves, at most 14 layers, pairs of classes], ends = the last pair of every classification;  networks that are there already are not measured again"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unimodal.names import SETS
from unimodal.networks import Layers
from unimodal.ratio import rho
from unimodal.separability import Separability

images, names = sys.argv[1], [n for a in sys.argv[2:] for n in SETS.get(a, [a])]
x = np.load(f"data/{images}.npy", mmap_mode="r")
measure = Separability(dict(np.load(f"data/{images}_labels.npz")), device="cuda")
os.makedirs("tables", exist_ok=True)
path = f"tables/{images}.npz"
out = dict(np.load(path)) if os.path.exists(path) else {}
out["ends"] = measure.ends
for name in names:
    if name not in out:
        out[name] = measure.trajectories(Layers(name, most=14)(x, batch=64))
        np.savez(path, **out)
        torch.cuda.empty_cache()
    r, alone = rho(out[name].astype(float), measure.ends)
    print(f"{name:52s} rho {r:.3f}   " + "  ".join(f"{n} {q:.2f}" for n, q in zip(measure.names, alone)), flush=True)
