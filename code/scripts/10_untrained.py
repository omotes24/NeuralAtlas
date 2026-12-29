"""The same networks before they learn (Section 5.3):   python scripts/10_untrained.py
The networks that learn from the labels of ImageNet-1K, with their weights as they are drawn at the start.  Only the statistics of the batch normalisation are taken from the pictures (1,024, at random).
before       every layer foretold by samples from the other networks, before any of them has learned (which networks are used is the same as in the paper)
twin         every layer foretold by the same layer of the same network with other weights at the start
after        the samples of scripts/4_two_stage.py from the same networks only, after they have learned
All are scored on the same layers.   Needs tables/ade_two_stage.npz.
-> features/ade_untrained_<seed>, tables/ade_untrained.npz"""

import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from layersample import score
from layersample.measure import groupings
from layersample.networks import NETWORKS, load, others
from layersample.sample import cut, sources
from layersample.store import Store, file

NAMES = [q for q, row in NETWORKS.items() if row[2] == "label" and row[3] == 1.28]
pictures = np.load("data/ade.npy", mmap_mode="r")


def batch(k, side):
    y = torch.from_numpy(np.array(pictures[k])).cuda().permute(0, 3, 1, 2).float() / 255
    return F.interpolate(y, size=side, mode="bicubic", antialias=True) if side != y.shape[-1] else y


def features(seed):
    """all blocks of the untrained networks -> folder"""
    folder = f"features/ade_untrained_{seed}"
    os.makedirs(folder, exist_ok=True)
    for q in NAMES:
        if os.path.exists(f"{folder}/{file(q)}.json"):
            continue
        torch.manual_seed(seed)
        f, side = load(q, pretrained=False)
        norms = [m for m in f.net.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
        for m in norms:
            m.reset_running_stats()
            m.momentum = None  # the mean over all batches
            m.train()
        if norms:
            for k in np.sort(np.random.default_rng(0).permutation(len(pictures))[:1024].reshape(8, 128)):
                f(batch(k, side))
        f.net.eval()
        out = []
        for i in range(0, len(pictures), 128):
            v, channels = f(batch(slice(i, i + 128), side))
            out.append(v.cpu().numpy())
        np.save(f"{folder}/{file(q)}.npy", np.concatenate(out))
        json.dump(channels, open(f"{folder}/{file(q)}.json", "w"))
        print(q, len(channels), "blocks", flush=True)
    return folder


folders = [features(seed) for seed in (0, 1)]
device = "cuda" if torch.cuda.is_available() else "cpu"
groups, rng = groupings(device), np.random.default_rng(12)


def measure(xs):
    """ln d' of all pairs and right answers of every x"""
    tables, right = [], []
    for x in xs:
        t, r = zip(*[g(x.to(device).float()) for g in groups.values()])
        tables.append(np.concatenate(t).astype(np.float32))
        right.append(r)
    return np.stack(tables), np.array(right)


twin, twin_right = measure(Store(NAMES, folders[1]).x.values())
store = Store(NAMES, folders[0])
layers, numbers, used = store.layers, {}, []
real, right = measure(store.x[k] for k in layers)
for q, l in layers:
    p = store.width[q, l]
    used.append([numbers.setdefault((*k, min(p, store.width[k])), len(numbers)) for k in sources(store, [n for n in NAMES if n in others(q)], p, store.depth[q, l])])
names = [k[0] for k in numbers]
before, before_right = (score.foretell(v, names, used)[0] for v in measure(cut(store.x[q, l], p, rng) for q, l, p in numbers))
print(len(layers), "layers,", len(numbers), "samples", flush=True)

# ---- after they have learned: the samples of scripts/4_two_stage.py
z = np.load("tables/ade_two_stage.npz")
at = {str(k): i for i, k in enumerate(z["layers"])}
source = [str(k).rsplit("|", 2)[0] for k in z["key"]]
some = [at[f"{q}|{l}"] for q, l in layers]
used_ = [[int(v) for v in str(z["used"][i]).split()] for i in some]
after, after_right = (score.foretell(z[k].astype(np.float32), source, used_, lambda i, v: source[v] in NAMES)[0] for k in ("table", "right"))
real_, right_ = score.load()[3][some], score.load("right")[3][some]
ok = np.isfinite(after[:, 0])  # the layers for which one of the other networks has enough features

# pairs of places by the number of pictures of the smaller kind: the distance of two kinds with few pictures is measured with a large error
labels = np.load("data/ade_groups.npz")["kinds"]
size = np.bincount(labels[labels >= 0])
size = size[size >= 20]
fewest = np.minimum(*(size[i] for i in np.triu_indices(len(size), 1)))
LEAST = (20, 50, 100, 200)

out = {"layers": np.array([f"{q}|{l}" for q, l in layers]), "depth": np.array([store.depth[k] for k in layers]), "scored": ok, "least": np.array(LEAST), "kinds": np.array([(size >= n).sum() for n in LEAST])}
for name, y, r, new, r_new in (("before", real, right, before, before_right), ("twin", real, right, twin, twin_right), ("after", real_, right_, after, after_right)):
    common = score.mean_table(layers, y)
    charts = [slice(a, b) for a, b in zip(score.ENDS, score.ENDS[1:])]
    spread, error = (np.array([[((v[c] - w[c]) ** 2).mean() for c in charts] for v, w in zip(y, x)]) for x in (common, new))  # mean squared difference from the mean of the other networks, and from the prediction
    out |= {f"right|{name}": r, f"right|{name}_sample": r_new, f"spread|{name}": spread, f"error|{name}": error}
    out |= {f"{what}_places|{name}": np.array([[((v[: len(fewest)] - w[: len(fewest)])[fewest >= n] ** 2).mean() for n in LEAST] for v, w in zip(y, x)]) for what, x in (("spread", common), ("error", new))}
    print("   places with at least", LEAST, "pictures:", (1 - out[f"error_places|{name}"][ok].sum(0) / out[f"spread_places|{name}"][ok].sum(0)).round(2))
    print(f"{name}: {ok.sum()} layers, places: differ by {spread[ok, 0].mean():.3f}, share foretold {score.share(y[ok], new[ok], common[ok]):.2f};  looks: {spread[ok, 1:].mean():.3f}, {score.share_looks(y[ok], new[ok], common[ok]):.2f};  right answers for places r {np.corrcoef(r[ok, 0], r_new[ok, 0])[0, 1]:.2f}")
np.savez("tables/ade_untrained.npz", **out)
