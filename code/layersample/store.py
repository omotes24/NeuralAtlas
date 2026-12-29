"""The features of all layers (written by scripts/2_features.py)."""

import json

import numpy as np
import torch

from . import PICTURES
from .networks import FOLDS, NETWORKS, SIBLINGS, chosen

FOLD = {q: next(k for k, out in FOLDS.items() if SIBLINGS[q] in out) for q in NETWORKS}


def file(name):
    return name.replace("/", "_").replace(":", "_")


def key(layer):
    return f"{layer[0]}|{layer[1]}"


class Store:
    """features of the chosen blocks of the networks, every feature with mean 0 and variance 1 over the pictures, in half precision

    layers    [(network, block)]
    depth     {(network, block): number of the block / number of blocks}
    width     {(network, block): number of features};  features that hardly vary are left out"""

    def __init__(self, networks=NETWORKS, folder=f"features/{PICTURES}"):
        self.x, self.depth, self.layers, self.blocks = {}, {}, [], {}
        for q in networks:
            channels = json.load(open(f"{folder}/{file(q)}.json"))
            all_ = np.load(f"{folder}/{file(q)}.npy", mmap_mode="r")
            all_ = np.array(all_)  # the whole file at once: columns of a file on the disk are slow
            ends = np.cumsum([0, *channels])
            self.blocks[q] = chosen(len(channels))
            for l in self.blocks[q]:
                x = torch.from_numpy(all_[:, ends[l] : ends[l + 1]].copy()).float()
                x = x - x.mean(0)
                s = x.pow(2).mean(0).sqrt()
                keep = s > 1e-6 * s.max()
                self.x[q, l] = (x[:, keep] / s[keep]).half()
                self.depth[q, l] = (l + 1) / len(channels)
                self.layers.append((q, l))
        self.width = {k: v.shape[1] for k, v in self.x.items()}

    def nearest(self, network, depth):
        """the layer of a network that is nearest to a depth"""
        return network, min(self.blocks[network], key=lambda l: abs(self.depth[network, l] - depth))
