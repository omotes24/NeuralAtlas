"""The trajectories of the networks that were trained here (Appendix O.2, Table 20):   python scripts/8_trajectories.py nets/cut6/1.pt ...

reads   data/ade.npy, data/ade_labels.npz (scripts/1_images.py)
writes  tables/trained.npz: <run>/<share> = ln d' [2 halves, 12 layers, pairs of classes], ends"""

import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unimodal.models import load
from unimodal.ratio import rho
from unimodal.separability import Separability

x = np.load("data/ade.npy", mmap_mode="r")
measure = Separability(dict(np.load("data/ade_labels.npz")), device="cuda")
os.makedirs("tables", exist_ok=True)
path = "tables/trained.npz"
out = dict(np.load(path)) if os.path.exists(path) else {}
out["ends"] = measure.ends
for file in sys.argv[1:]:
    name = "/".join(file[:-3].split("/")[-2:])
    net, z = load(file, "cuda")
    net.eval()
    got = []
    with torch.no_grad():
        for i in range(0, len(x), 64):
            y = torch.from_numpy(np.array(x[i : i + 64])).cuda().permute(0, 3, 1, 2).float()
            y = F.interpolate(y, size=128, mode="bicubic", antialias=True).clamp(0, 255) / 127.5 - 1
            got.append(torch.stack([h.mean((2, 3)) for h in net.layers(y)[1:]], 1))
    out[name] = measure.trajectories(torch.cat(got))
    np.savez(path, **out)
    r, alone = rho(out[name].astype(float), measure.ends)
    colour = out[name].mean(0)[:, measure.ends[1] : measure.ends[2]].mean(1)
    print(f"{name}   rho {r:.3f}   " + "  ".join(f"{n} {q:.2f}" for n, q in zip(measure.names, alone)) + "   ln d' of colour " + " ".join(f"{q:.2f}" for q in colour), flush=True)
