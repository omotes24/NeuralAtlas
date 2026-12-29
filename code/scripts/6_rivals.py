"""Predictions without a sample (Appendix D):   python scripts/6_rivals.py      (no GPU)
same_depth   mean of ln d' over the layers of the other folds at about the same depth
regression   ln d' as a linear function of the depth and of ln(width), fitted for every pair and every depth to the layers of the other folds
-> tables/<pictures>_rivals.npz"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from layersample import PICTURES, score
from layersample.store import FOLD

layers, depth, width, table = score.load()
_, _, _, right = score.load("right")
fold = np.array([FOLD[q] for q, _ in layers])
y = np.concatenate([table, right], 1).astype(np.float32)


def fit(window, columns):
    """weighted least squares around the depth of every layer;  the weights fall off with the distance in depth (Gaussian)"""
    out = np.zeros_like(y)
    for i in range(len(y)):
        w = np.sqrt(score.weights(layers, fold[i]) * np.exp(-0.5 * ((depth - depth[i]) / window) ** 2))
        X = np.stack([np.ones(len(y)), *[c - c[i] for c in columns]], 1)
        out[i] = (np.linalg.pinv(X * w[:, None])[0] * w).astype(np.float32) @ y
    return out


common, out = score.mean_table(layers, table), {}
for name, window, columns in (("same_depth", 0.04, []), ("regression", 0.12, [depth, np.log(width)])):
    v = fit(window, columns)
    out |= {f"{name}|table": v[:, : score.ENDS[-1]].astype(np.float16), f"{name}|right": v[:, score.ENDS[-1] :]}
    print(f"{name}: places {score.share(table, v[:, :score.ENDS[-1]], common):.2f}, looks {score.share_looks(table, v[:, :score.ENDS[-1]], common):.2f}")
os.makedirs("tables", exist_ok=True)
np.savez(f"tables/{PICTURES}_rivals.npz", **out)
