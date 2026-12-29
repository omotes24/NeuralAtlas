"""Predictions without a sample (Appendix D):   python scripts/6_rivals.py [--same-build]      (no GPU)
same_depth   mean of ln d' over the layers of the other networks at about the same depth
regression   ln d' as a linear function of the depth and of ln(width), fitted for every pair and every depth to the layers of the other networks
The other networks are those of networks.others, as for the sample;  --same-build: as for 4_two_stage.py --same-build.  Of two windows in depth the one that foretells the places better.
cnn, other, lab, nol   the mean at the same depth from the networks of one kind alone, for the layers of the other kind (Section 7);  build: from the networks of the same build in other folds
-> tables/<pictures>_rivals.npz (or _rivals_same_build.npz)"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from layersample import PICTURES, score
from layersample.networks import BUILD, CNN, NETWORKS, others

same_build = "--same-build" in sys.argv
layers, depth, width, table = score.load()
_, _, _, right = score.load("right")
y = np.concatenate([table, right], 1).astype(np.float32)


def fit(window, columns, networks=lambda q: others(q, same_build)):
    """weighted least squares around the depth of every layer;  the weights fall off with the distance in depth (Gaussian);  networks(q): the networks that are used for the network q"""
    out = np.full_like(y, np.nan)
    for i, (q, _) in enumerate(layers):
        if not networks(q):
            continue
        w = np.sqrt(score.weights(layers, networks(q)) * np.exp(-0.5 * ((depth - depth[i]) / window) ** 2))
        X = np.stack([np.ones(len(y)), *[c - c[i] for c in columns]], 1)
        out[i] = (np.linalg.pinv(X * w[:, None])[0] * w).astype(np.float32) @ y
    return out


common, out = score.mean_table(layers, table), {}
for name, windows, columns in (("same_depth", (0.04, 0.08), []), ("regression", (0.06, 0.12), [depth, np.log(width)])):
    best = -np.inf
    for window in windows:
        v = fit(window, columns)
        places, looks = (f(table, v[:, : score.ENDS[-1]], common) for f in (score.share, score.share_looks))
        print(f"{name}, window {window}: places {places:.3f}, looks {looks:.3f}", flush=True)
        if places > best:
            best = places
            out |= {f"{name}|table": v[:, : score.ENDS[-1]].astype(np.float16), f"{name}|right": v[:, score.ENDS[-1] :], f"{name}|window": window}
if not same_build:
    label = {q: row[2] == "label" for q, row in NETWORKS.items()}
    alone = lambda kind: lambda q: [] if kind(q) else [n for n in others(q) if kind(n)]
    for name, networks in (("cnn", alone(lambda q: q in CNN)), ("other", alone(lambda q: q not in CNN)), ("lab", alone(lambda q: label[q])), ("nol", alone(lambda q: not label[q])), ("build", lambda q: [n for n in others(q, True) if BUILD[n] == BUILD[q]])):
        v = fit(0.04, [], networks)[:, : score.ENDS[-1]]
        out[f"{name}|table"], q = v.astype(np.float16), np.isfinite(v[:, 0])
        print(f"same depth, {name} only, {q.sum()} layers: places {score.share(table[q], v[q], common[q]):.3f}, looks {score.share_looks(table[q], v[q], common[q]):.3f}", flush=True)
os.makedirs("tables", exist_ok=True)
np.savez(f"tables/{PICTURES}_rivals{'_same_build' if same_build else ''}.npz", **out)
