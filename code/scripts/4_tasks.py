"""All layers of transformers on the 16 tasks of VTAB (Section 4.6 and Section 9):   python scripts/4_tasks.py eleven | deep | large | later | amount

reads   data/vtab (scripts/3_vtab.py)
writes  tables/tasks_<set>.npz:  probe|<network>|<task> = share of right answers of a linear probe [layers, 2]: leave-one-out on the training images, and on the test images
                                 pairs|<network>|<task> = ln d' of all pairs of classes [2 halves, layers, pairs] (for the set eleven)
stopping.stop says at which layer the search could have stopped.  All layers are computed here to see whether a better one comes later.
The probe is a ridge regression on one-against-the-rest targets;  its strength is chosen by the leave-one-out error, which has a closed form."""

import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unimodal.names import SETS, TASKS
from unimodal.networks import Layers
from unimodal.separability import Separability


def probe(X, y, Z, w):
    """X, y: training images;  Z, w: test images  ->  the two shares of right answers"""
    X, Z = X.double(), Z.double()
    m, s = X.mean(0), X.std(0).clamp_min(1e-12)
    X, Z = (X - m) / s, (Z - m) / s
    Y = F.one_hot(y, int(max(y.max(), w.max())) + 1).double()
    mean = Y.mean(0)
    Y = Y - mean
    e, V = torch.linalg.eigh(X.T @ X)
    e = e.clamp_min(0)
    U, best = X @ V, (-1, None)
    UY = U.T @ Y
    for a in torch.logspace(-6, 4, 21, dtype=torch.double, device=X.device) * e.mean():
        fit, own = U @ (UY / (e + a)[:, None]), (U**2 / (e + a)).sum(1) + 1 / len(X)
        left_out = Y - (Y - fit) / (1 - own).clamp_min(1e-9)[:, None] + mean
        right = float((left_out.argmax(1) == y).double().mean())
        if right > best[0]:
            best = (right, a)
    test = (Z @ V) @ (UY / (e + best[1])[:, None]) + mean
    return best[0], float((test.argmax(1) == w).double().mean())


which, dev = sys.argv[1], "cuda"
path = f"tables/tasks_{which}.npz"
os.makedirs("tables", exist_ok=True)
out = dict(np.load(path)) if os.path.exists(path) else {}
for name in SETS[which]:
    if all(f"probe|{name}|{t}" in out for t in TASKS):
        continue
    layers = Layers(name)
    for task in TASKS:
        label = np.load(f"data/vtab/{task}.npz")
        a, b = (layers(np.load(f"data/vtab/{task}_{part}.npy", mmap_mode="r"), batch=64) for part in ("train", "test"))
        y, w = (torch.from_numpy(label[part]).to(dev) for part in ("train", "test"))
        r = out[f"probe|{name}|{task}"] = np.array([probe(a[:, l], y, b[:, l], w) for l in range(a.shape[1])])
        if which == "eleven":
            out[f"pairs|{name}|{task}"] = Separability({task: np.concatenate([label["train"], label["test"]])}, device=dev).trajectories(torch.cat([a, b]))
        print(f"{name:44s} {task:30s} " + " ".join(f"{100 * q:.1f}" for q in r[:, 0]), flush=True)
    np.savez(path, **out)
    del layers
    torch.cuda.empty_cache()
