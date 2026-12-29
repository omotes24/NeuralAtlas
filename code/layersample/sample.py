"""A sample of p features at depth s, from networks other than the one that is foretold (Section 4.3)."""

import numpy as np
import torch


def cut(x, p, rng):
    """p features of a layer, at random"""
    return x if x.shape[1] <= p else x[:, torch.tensor(np.sort(rng.choice(x.shape[1], p, replace=False)))]


def sources(store, networks, p, s):
    """the layers that a sample can come from: of every network the one nearest to the depth s, if it has p features;  the two widest if there is none"""
    near = [store.nearest(q, s) for q in networks]
    return [k for k in near if store.width[k] >= p] or sorted(near, key=lambda k: -store.width[k])[:2]


def sources_any_depth(store, networks, p, rng, most=3):
    """the depth is not looked at: of every network up to three layers with at least p features, at random"""
    out = []
    for q in networks:
        wide = [l for l in store.blocks[q] if store.width[q, l] >= p]
        out += [(q, int(l)) for l in rng.permutation(wide)[:most]]
    return out


def mixed(store, networks, p, s, rng, narrow=None):
    """p features drawn from all networks together: for every feature a network is chosen at random, no feature is taken twice

    narrow    only from layers with at most so many features, not further than 0.12 from the depth s"""
    if narrow:
        pool = {q: [(q, l) for l in store.blocks[q] if store.width[q, l] <= narrow and abs(store.depth[q, l] - s) < 0.12] for q in networks}
        pool = {q: min(ls, key=lambda k: abs(store.depth[k] - s)) for q, ls in pool.items() if ls}
    else:
        pool = {q: store.nearest(q, s) for q in networks}
    has = {q: store.width[k] for q, k in pool.items()}
    take, left = dict.fromkeys(pool, 0), min(p, sum(has.values()))
    while left:
        free = [q for q in pool if take[q] < has[q]]
        for q, n in zip(free, np.bincount(rng.integers(len(free), size=left), minlength=len(free))):
            n = min(int(n), has[q] - take[q])
            take[q] += n
            left -= n
    return torch.cat([store.x[pool[q]][:, torch.tensor(np.sort(rng.choice(has[q], n, replace=False)))] for q, n in take.items() if n], 1)
