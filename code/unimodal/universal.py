"""The common way of all transformers and the places of the layers on it (Section 3, 4.3 and 4.7, Appendix C).

    ln d'_i (network n, layer l)  =  G_n + F_i(s)        the law:  s never falls along the layers, and F_i has one peak

F_i(x)   the way: mean of the trajectories of pair i in the networks of other families at the relative depth x = (layer - 1) / (blocks - 1)
s        the place of a layer: the point of the way that is nearest to the layer.  One number for a layer;  the order of the layers is not used
G        the level: one number for a network
Nothing else is fitted."""

import numpy as np
from scipy.interpolate import PchipInterpolator

FAMILIES = (  # the same authors and the same way of training;  the first that is found in the name counts
    "clip dinov3 dinov2 siglip aimv2 eva02 eva_ beit deit3 deit_ dino mixer resmlp gmixer cait convit sbb sw_in1k rope augreg ijepa orig miil sam_in1k"
).split()
DEPTHS = np.linspace(0, 1, 14)


def family(name):
    return next((f for f in FAMILIES if f in name.lower()), name)


def depth(blocks):
    """the relative depths of the measured layers: all, or 14 at equal distances"""
    return np.unique(np.linspace(0, blocks - 1, min(14, blocks)).round().astype(int)) / (blocks - 1)


def read_at(v, places, x):
    """v: values at increasing places [places, pairs]  ->  the values at x, on straight lines between the places"""
    k = np.clip(np.searchsorted(places, x, side="right") - 1, 0, len(places) - 2)
    w = ((x - places[k]) / (places[k + 1] - places[k]))[:, None]
    return v[k] * (1 - w) + v[k + 1] * w


class Way:
    """the common way of some networks

    v         trajectories, ln d' [2 halves of the pictures, layers, pairs] of every network
    depths    the relative depths of their layers
    weight    of every pair, sum 1"""

    def __init__(self, v, depths, weight):
        rows = [read_at(q.mean(0), x, DEPTHS) for q, x in zip(v, depths)]
        self.weight, self.values = weight, np.mean([r - (r @ weight).mean() for r in rows], 0)
        self.shared = np.mean([read_at((q[0] - q[1]) / 2, x, DEPTHS) for q, x in zip(v, depths)], 0)
        self.fine = np.linspace(0, 1, 401)
        self.curve, self.mean = self.at(self.fine), self.values.mean(0)

    @classmethod
    def given(cls, curve, weight):
        """a way whose points at equal distances from 0 to 1 are given"""
        way = cls.__new__(cls)
        way.weight, way.fine = weight, np.linspace(0, 1, len(curve))
        way.curve = curve - (curve @ weight).mean()
        way.mean = way.curve.mean(0)
        return way

    def at(self, x):
        return PchipInterpolator(DEPTHS, self.values, axis=0)(x)

    def own(self, v, places):
        """ln d' [2 halves of the pictures, layers, pairs] of a network without the difference between the halves that all networks share

        All networks were measured with the same pictures, so a part of the sampling error is common to all of them, and it is in the way as well.
        The errors of a foretelling (function error) would come out too small if it stayed in the network."""
        d = read_at(self.shared, DEPTHS, places)
        return np.stack([v[0] - d, v[1] + d])

    def locate(self, v, weight=None, steps=30):
        """v: ln d' [layers, pairs] of a network  ->  its level, the places of its layers, the points of the way at these places"""
        w = self.weight if weight is None else weight
        size, level = (self.curve**2) @ w, ((v - self.mean) @ w).mean()
        for _ in range(steps):
            near = (size[None] - 2 * ((v - level) * w) @ self.curve.T).argmin(1)
            level = ((v - self.curve[near]) @ w).mean()
        return level, self.fine[near], self.curve[near]

    def foretell(self, v, depths, halves):
        """level and places are taken from one half of the pairs, the other half is foretold, and the other way round
        ->  dict of errors (square roots of mean squares of ln d', without the noise of the measurement):  law,  depth: the relative depth in place of s,  level: no place at all,  noise"""
        m, out = v.mean(0), []
        u = self.own(v, self.locate(m)[1])
        for a, b in (halves, halves[::-1]):
            level, _, points = self.locate(m, a)
            by_depth = self.at(depths)
            said = (level + points, ((m - by_depth) @ a).mean() + by_depth, ((m - self.mean) @ a).mean() + self.mean)
            out.append([error(u, p, b) for p in said] + [np.sqrt((((v[0] - v[1]) ** 2 / 4) @ b).mean())])
        return dict(zip(("law", "depth", "level", "noise"), np.mean(out, 0)))


def error(v, said, weight):
    """the two halves of the pictures are multiplied with each other, so that the noise of the measurement does not count"""
    return np.sqrt(max((((v[0] - said) * (v[1] - said)) @ weight).mean(), 0))


def back(places):
    """the largest distance that the layers go back along the way (its whole length: 1)"""
    return max(0.0, (np.maximum.accumulate(places) - places).max())


def half_of_pairs(ends, seed=0):
    """weights of two random halves of the pairs;  every classification counts the same"""
    rng, first = np.random.default_rng(seed), np.zeros(ends[-1], bool)
    weight = np.concatenate([np.full(b - a, 1 / ((len(ends) - 1) * (b - a))) for a, b in zip(ends, ends[1:])])
    for a, b in zip(ends, ends[1:]):
        first[(a + rng.permutation(b - a))[: (b - a) // 2]] = True
    a, b = np.where(first, weight, 0), np.where(first, 0, weight)
    return a / a.sum(), b / b.sum()


def ways(v, depths, weight):
    """{network: ln d'}, {network: relative depths}  ->  a function that gives, for the name of a network, the way of the networks of other families"""
    made = {}

    def of(name):
        f = family(name)
        if f not in made:
            others = [m for m in v if family(m) != f]
            made[f] = Way([v[m] for m in others], [depths[m] for m in others], weight)
        return made[f]

    return of
