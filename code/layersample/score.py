"""How well a table of ln d' has been foretold (Section 3)."""

import numpy as np

from . import PICTURES
from .networks import FOLD, NETWORKS, SIBLINGS, TASK
from .store import file

SIZES = ({"ade": 25200, "coco": 2016}[PICTURES], 780, 780, 780, 780)  # pairs of the kinds of places (225; COCO: 64 kinds of things) and of the four looks
ENDS = np.cumsum((0, *SIZES))
PLACES, LOOKS = slice(ENDS[0], ENDS[1]), slice(ENDS[1], ENDS[5])


def load(what="table"):
    """layers [(network, block)], depth, width, measured values of all layers:  what = table | right | read"""
    layers, value, place = [], [], []
    for q in NETWORKS:
        z = np.load(f"measured/{PICTURES}/{file(q)}.npz")
        for l in sorted(int(k.split("|")[1]) for k in z.files if k.startswith("layer|")):
            layers.append((q, l))
            value.append(z[f"{what}|{l}"])
            place.append(z[f"layer|{l}"])
    place = np.array(place)
    return layers, place[:, 0], place[:, 1].astype(int), np.stack(value)


def weights(layers, networks):
    """of the layers of these networks:  every task, every group of siblings of a task, every network of the siblings and every layer of the network counts the same"""
    keep = [k for k in layers if k[0] in networks]
    groups = {SIBLINGS[q] for q, _ in keep}
    tasks = {TASK[g] for g in groups}
    count = lambda f: sum(f(q) for q in {q for q, _ in keep})
    return np.array([0.0 if q not in networks else 1 / len(tasks) / sum(TASK[g] == TASK[SIBLINGS[q]] for g in groups) / count(lambda n: SIBLINGS[n] == SIBLINGS[q]) / sum(k[0] == q for k in keep) for q, _ in layers])


def mean_table(layers, table):
    """what is common to all layers:  for every layer the mean over the layers of the other folds (of every build)"""
    out = np.zeros_like(table)
    fold = np.array([FOLD[q] for q, _ in layers])
    for k in sorted(set(fold)):
        out[fold == k] = weights(layers, [q for q in NETWORKS if FOLD[q] != k]).astype(table.dtype) @ table
    return out


def foretell(values, names, used, keep=None):
    """the mean of the samples that belong to every layer;  the networks count the same, siblings count as one

    values    [samples, ...];  names: network of every sample
    used      for every layer the numbers of its samples
    keep      function (layer, sample) -> bool: the samples that may be used
    -> predictions (nan where no sample is left), weights of the samples of every layer"""
    out, weight = np.full((len(used), values.shape[1]), np.nan, np.float32), []
    for i, u in enumerate(used):
        u = [v for v in u if keep is None or keep(i, v)]
        family = [SIBLINGS[names[v]] for v in u]
        w = {v: 1 / len(set(family)) / family.count(f) for v, f in zip(u, family)}
        weight.append(w)
        if u:
            out[i] = np.array(list(w.values()), np.float32) @ values[u].astype(np.float32)
    return out, weight


def share(measured, foretold, common, part=PLACES):
    """Equation 3: the share of what differs between the layers that is foretold;  one value for all layers that are given"""
    return 1 - ((measured - foretold)[:, part].astype(float) ** 2).sum() / ((measured - common)[:, part].astype(float) ** 2).sum()


def share_looks(measured, foretold, common):
    return share(measured, foretold, common, LOOKS)


def right_share(measured, foretold):
    """share of the differences of the right answers between the layers that is foretold"""
    return 1 - ((measured - foretold) ** 2).sum() / ((measured - measured.mean()) ** 2).sum()
