"""The formula for the layers in between (Section 4.1, Appendix H): every layer between the first and the last one is the sum of two movements.  The influence of the first layer fades, and the layers go on to the last layer.

    ln d'_i(x)  =  O_i + 2^(-x / h) (A_i - O_i) + t(x) (B_i - O_i)  +  a quantity that all pairs share,        t(x) = x + k x (1 - x)        (Equations 3 and 4)

x      the depth of the layer: 0 for the first layer, 1 for the last layer
A, B   the first and the last layer of the transformer itself
O      the origin, where a layer would start without the influence of the first layer: one state for all transformers;  it is taken from transformers of other families
h      0.12 for all transformers: the depth after which the influence of the first layer has halved
k      the acceleration, the first number of the transformer
G      the level of the origin, the second number of the transformer

ln d' is kept for the two halves of the pictures apart [2 halves, layers, pairs], so that the noise of the measurement does not count in the errors."""

import numpy as np
from scipy.interpolate import PchipInterpolator

from .universal import DEPTHS, read_at

HALF = 0.12


def free(v, weight):
    """ln d' [..., pairs] without the level, the quantity that all pairs share"""
    return v - (v @ weight)[..., None]


def product(p, q, weight):
    """p, q: [2 halves, ..., pairs]  ->  mean product over the pairs, one half of the pictures of p with the other half of q"""
    return ((p[0] * q[1]) @ weight + (p[1] * q[0]) @ weight) / 2


def error(v, said, weight):
    """root mean square over the layers between the first and the last one, in ln d'"""
    r = (v - said)[:, 1:-1]
    return np.sqrt(max(((r[0] * r[1]) @ weight).mean(), 0))


def depths(v):
    return np.linspace(0, 1, v.shape[1])


def place(x, k):
    """t(x): how far the layer is on the straight line from the origin to the own last layer"""
    return x + k * x * (1 - x)


def shares(x, t, half=HALF):
    """how much of the own first layer, of the origin and of the own last layer is in the layer at the relative depth x"""
    fade = 2.0 ** (-x / half)
    first = fade - t * fade[-1]  # so that the last layer is the last layer itself
    return first, 1 - first - t, t


def mixed(v, origin, t, half=HALF):
    first, middle, last = (s[None, :, None] for s in shares(depths(v), t, half))
    return first * v[:, :1] + middle * origin[:, None] + last * v[:, -1:]


def acceleration(v, origin, weight, half=HALF):
    """k of a transformer: least squares over the layers between the ends.  v, origin: ln d' without the level.  The formula is linear in k, so no search is needed"""
    x = depths(v)
    steady = mixed(v, origin, place(x, 0), half)
    more = (mixed(v, origin, place(x, 1), half) - steady)[:, 1:-1]
    return product((v - steady)[:, 1:-1], more, weight).sum() / product(more, more, weight).sum()


def common_origin(networks, weight, half=HALF, rounds=6, known=None):
    """the origin of a list of transformers (ln d' without the level): least squares, in turn with the k of every transformer

    known: the k of the transformers, if they were found elsewhere"""
    ks = list(known) if known is not None else [0.2] * len(networks)
    for _ in range(1 if known is not None else rounds):
        above, below = 0, 0
        for v, k in zip(networks, ks):
            x = depths(v)
            first, middle, last = (s[1:-1] for s in shares(x, place(x, k), half))
            rest = v[:, 1:-1] - first[None, :, None] * v[:, :1] - last[None, :, None] * v[:, -1:]
            above = above + np.tensordot(middle, rest, (0, 1)) / len(middle)
            below += (middle**2).mean()
        origin = above / below
        if known is None:
            ks = [acceleration(v, origin, weight, half) for v in networks]
    return origin


def measured_places(v, origin, weight, half=HALF):
    """the place of every layer on the line, one number for a layer, from the measured layer itself"""
    fade = 2.0 ** (-depths(v) / half)
    a, b = v[:, 0] - origin, v[:, -1] - origin
    b = b - fade[-1] * a
    y = v - origin[:, None] - fade[None, :, None] * a[:, None]
    return product(y, np.repeat(b[:, None], v.shape[1], 1), weight) / product(b, b, weight)


def layers(v, origin, t, weight, level=None):
    """Equation 3 with the quantity that all pairs share (Equation 10): ln d' of all layers of a transformer from its two end layers

    v: ln d' of the transformer (only the first and the last layer are read, and all layers for the level of the origin if it is not given)
    t: the places of the layers      weight: of the pairs from which the level is taken      ->  ln d' [2 halves, layers, all pairs], the level of the origin"""
    first, middle, last = shares(depths(v), t)
    origin = free(origin, weight)
    states = [s.mean(0) for s in (v[:, 0], origin, v[:, -1])]
    spread = lambda z: (z**2) @ weight - (z @ weight) ** 2
    mix = first[:, None] * states[0] + middle[:, None] * states[1] + last[:, None] * states[2]
    shared = first * spread(states[0]) + middle * spread(states[1]) + last * spread(states[2]) - spread(mix)
    if level is None:
        measured = v.mean(0) @ weight
        rest = (measured - first * measured[0] - last * measured[-1] - shared)[1:-1]
        level = (middle[1:-1] @ rest) / (middle[1:-1] @ middle[1:-1])
    a, b, c = (s[None, :, None] for s in (first, middle, last))
    return a * v[:, :1] + b * (origin[:, None] + level) + c * v[:, -1:] + shared[None, :, None], level


def between_ends(v, weight):
    """the straight line between the own first and last layer, with two numbers as well: an acceleration, and one number that lifts the middle"""
    f, x = free(v, weight), depths(v)
    line = lambda q, t: (1 - t)[None, :, None] * q[:, :1] + t[None, :, None] * q[:, -1:]
    more = (line(f, place(x, 1)) - line(f, x))[:, 1:-1]
    t = place(x, product((f - line(f, x))[:, 1:-1], more, weight).sum() / product(more, more, weight).sum())
    d = (v[:, -1] - v[:, 0]).mean(0)
    said = line(v, t) + (t * (1 - t) * ((d**2) @ weight - (d @ weight) ** 2))[None, :, None]
    lift, rest = x * (1 - x), (v - said).mean(0) @ weight
    return said + (lift * (lift[1:-1] @ rest[1:-1]) / (lift[1:-1] @ lift[1:-1]))[None, :, None]


class Common:
    """the common way (Equation 23) of some transformers, the two halves of the pictures apart"""

    def __init__(self, networks, weight):
        rows = np.mean([[read_at(half, depths(v), DEPTHS) for half in v] for v in networks], 0)
        self.fine = np.stack([PchipInterpolator(DEPTHS, half, axis=0)(np.linspace(0, 1, 401)) for half in rows])
        self.curve, self.mean, self.weight = self.fine.mean(0), rows.mean(0).mean(0), weight

    def layers(self, v, weight):
        """the method with the common way (Equation 24): one level for the transformer and one place on the way for every layer"""
        m, size = v.mean(0), (self.curve**2) @ weight
        level = ((m - self.mean) @ weight).mean()
        for _ in range(30):
            near = (size[None] - 2 * ((m - level) * weight) @ self.curve.T).argmin(1)
            level = ((m - self.curve[near]) @ weight).mean()
        return self.fine[:, near] + level

    def through_ends(self, v, weight):
        """the whole way, moved so that it goes through the own first and last layer: an acceleration of the places, and one number that lifts the middle"""
        x, f = depths(v), free(v, weight)
        start, end = v[:, 0] - self.fine[:, 0], v[:, -1] - self.fine[:, -1]
        moved = lambda k: self.fine[:, np.round(np.clip(place(x, k), 0, 1) * 400).astype(int)] + (1 - x)[None, :, None] * start[:, None] + x[None, :, None] * end[:, None]
        said = moved(min(np.linspace(-1.6, 2.0, 73), key=lambda k: error(f, free(moved(k), weight), weight)))
        lift, rest = x * (1 - x), (v - said).mean(0) @ weight
        return said + (lift * (lift[1:-1] @ rest[1:-1]) / (lift[1:-1] @ lift[1:-1]))[None, :, None]

    def layers_free(self, v, weight):
        """the same without the level: one place on the way for every layer"""
        way = free(self.fine, weight)
        points, m = way.mean(0), v.mean(0)
        return way[:, (((points**2) @ weight)[None] - 2 * (m * weight) @ points.T).argmin(1)]


def foretell(v, origin, way, halves):
    """the layers between the first and the last one are foretold;  all numbers are taken from one half of the pairs, the errors from the other half, and the other way round

    formula   the formula for the layers in between, 2 numbers for the transformer
    way       the common way, 1 number for the transformer and 1 for every layer
    line      the straight line between the own two ends, 2 numbers
    bent      the whole common way through the own two ends, 2 numbers
    same      the formula with k = 0.2 for every transformer, 1 number
    places    the formula with a place for every layer, 1 number for the transformer and 1 for every layer"""
    out, ks, x = [], [], depths(v)
    for a, b in (halves, halves[::-1]):
        f, o = free(v, a), free(origin, a)
        k = acceleration(f, o, a)
        said = dict(
            formula=layers(v, origin, place(x, k), a)[0],
            way=way.layers(v, a),
            line=between_ends(v, a),
            bent=way.through_ends(v, a),
            same=layers(v, origin, place(x, 0.2), a)[0],
            places=layers(v, origin, measured_places(f, o, a), a)[0],
        )
        out.append([error(v, s, b) for s in said.values()])
        ks.append(k)
    return dict(zip(said, np.mean(out, 0))) | dict(k=np.mean(ks))


def foretell_free(v, origin, way, halves, half=HALF, weight=None, k=None):
    """the same without the level (Table 12): k is the only number of the transformer;  k: known from elsewhere"""
    out, x = [], depths(v)
    for a, b in (halves, halves[::-1]):
        fa, fb, oa, ob = free(v, a), free(v, b), free(origin, a), free(origin, b)
        line = lambda q, t: (1 - t)[None, :, None] * q[:, :1] + t[None, :, None] * q[:, -1:]
        more = (line(fa, place(x, 1)) - line(fa, x))[:, 1:-1]
        k_line = product((fa - line(fa, x))[:, 1:-1], more, a).sum() / product(more, more, a).sum()
        own = acceleration(fa, oa, a, half) if k is None else k
        near = way.layers_free(fa, a) if way is not None else fa
        chosen = near if way is None else free(near, b)
        out.append([error(fb, mixed(fb, ob, place(x, own), half), b), error(fb, chosen, b), error(fb, line(fb, place(x, k_line)), b)])
    return dict(zip(("formula", "way", "line"), np.mean(out, 0)))


def turning_k(half=HALF):
    """Proposition 1: for -1 <= k <= this number, no trajectory of the two movements turns more than once"""
    r = np.log(2) / half
    return r / (2 + r)


def trajectories(v, origin, k, weight, shared=True, points=401):
    """Equation 3 on a fine grid of depths, from the first and the last layer (mean of the two halves of the pictures)   ->  ln d' [points, pairs], and the pairs whose two ends both lie above the origin"""
    level = layers(v, origin, place(depths(v), k), weight)[1]
    x = np.linspace(0, 1, points)
    a, o, b = v[:, 0].mean(0), free(origin, weight).mean(0) + level, v[:, -1].mean(0)
    first, middle, last = shares(x, place(x, k))
    mix = first[:, None] * a + middle[:, None] * o + last[:, None] * b
    if shared:
        spread = lambda z: (z**2) @ weight - (z @ weight) ** 2
        mix = mix + (first * spread(a) + middle * spread(o) + last * spread(b) - spread(mix))[:, None]
    return mix, (a > o) & (b > o)


def turns(trajectory):
    """how often the direction of every trajectory turns, and how much it rises again after it has fallen"""
    step = np.diff(trajectory, axis=0)
    sign = np.where(abs(step) < 1e-9, 0, np.sign(step))
    count, before = np.zeros(sign.shape[1], int), np.zeros(sign.shape[1])
    for s in sign:
        count += (s != 0) & (before != 0) & (s != before)
        before = np.where(s != 0, s, before)
    return count, abs(step).sum(0) - (2 * trajectory.max(0) - trajectory[0] - trajectory[-1])
