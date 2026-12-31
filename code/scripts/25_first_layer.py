"""The share of the features of the first layer that is still there in every layer, without any label (Section 4.4, Appendix H):   python scripts/25_first_layer.py between | <name of a network in timm> ...

The features of a layer are whitened.  Each direction is explained by a linear function of the features of the first layer to some share of its variance;  the mean over all directions is taken.
As many random features would explain (number of features) / (number of pictures) of it;  this chance is taken out.

reads   data/ade.npy (scripts/1_images.py)
writes  tables/first_layer.npz: <network> = share in every measured layer (1 in the first one)"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unimodal.names import SETS
from unimodal.networks import Layers


def basis(x):
    """x: features [pictures, channels]  ->  orthonormal directions over the pictures"""
    x = x.double() - x.double().mean(0)
    size, turn = torch.linalg.eigh(x.T @ x / len(x))
    keep = size > 1e-10 * size.max()
    return (x @ (turn[:, keep] / size[keep].sqrt())) / len(x) ** 0.5


def share(first, later):
    chance = first.shape[1] / len(first)
    return (float(((first.T @ later) ** 2).sum()) / later.shape[1] - chance) / (1 - chance)


if __name__ == "__main__":
    names = [n for a in sys.argv[1:] for n in SETS.get(a, [a])]
    x = np.load("data/ade.npy", mmap_mode="r")
    os.makedirs("tables", exist_ok=True)
    path = "tables/first_layer.npz"
    out = dict(np.load(path)) if os.path.exists(path) else {}
    for name in names:
        if name in out:
            continue
        features = Layers(name, most=14)(x, batch=64).float()
        first = basis(features[:, 0])
        out[name] = np.array([share(first, basis(features[:, l])) for l in range(features.shape[1])], np.float32)
        np.savez(path, **out)
        print(f"{name:52s} " + " ".join(f"{q:.2f}" for q in out[name]), flush=True)
        del features
        torch.cuda.empty_cache()
