"""The waypoint law (Section 6.3, Appendix K): the way of every transformer consists of two straight lines through one state that is common to all of them.

    own first layer  ->  waypoint  ->  own last layer

On a line between the states A and B every pair i of classes follows

    ln d'_i(t)  =  (1 - t) A_i + t B_i + t (1 - t) * variance of (B - A) over the pairs        (Equation 10)

waypoint   the state of the common way at the relative depth where transformers differ least from each other (0.3)
All states are kept for the two halves of the pictures apart, so that the noise of the measurement does not count in the errors."""

import numpy as np
from scipy.interpolate import PchipInterpolator

from .universal import DEPTHS, read_at

FINE = np.linspace(0, 1, 401)
PLACES = np.linspace(0, 1, 61)[:, None]


def free(v, weight):
    """ln d' [..., pairs] without the level, the quantity that all pairs share"""
    return v - (v @ weight)[..., None]


class Common:
    """the mean of the trajectories of some networks (ln d' [2 halves of the pictures, layers, pairs]) at the relative depths 0 ... 1, the halves of the pictures apart"""

    def __init__(self, v, depths, weight):
        self.weight = weight
        self.halves = np.mean([[read_at(half, x, DEPTHS) for half in q] for q, x in zip(v, depths)], 0)
        self.values = self.halves.mean(0)
        self.fine = np.stack([PchipInterpolator(DEPTHS, half, axis=0)(FINE) for half in self.halves])
        self.curve, self.mean = self.fine.mean(0), self.values.mean(0)

    def state(self, depth):
        return np.stack([PchipInterpolator(DEPTHS, half, axis=0)(depth) for half in self.halves])


def straight(a, b, weight):
    """a, b: two states [2 halves, pairs]  ->  Equation 10 at 61 places from a to b [2, 61, pairs]"""
    d = free(b.mean(0) - a.mean(0), weight)
    return np.stack([(1 - PLACES) * p + PLACES * q for p, q in zip(a, b)]) + (d**2 @ weight) * PLACES * (1 - PLACES)


def lines(states, weight):
    return np.concatenate([straight(a, b, weight) for a, b in zip(states, states[1:])], 1)


def nearest(v, points, weight):
    """squared distance of every layer (row of v) to every point, up to a constant for the layer that is included"""
    return ((v**2) @ weight)[:, None] - 2 * (v * weight) @ points.T + ((points**2) @ weight)[None]


def error(v, said, weight):
    """root mean square;  the two halves of the pictures are multiplied with each other"""
    r = v - said
    return np.sqrt(max(((r[0] * r[1]) @ weight).mean(), 0))


def on_way(v, points, lift, level, a, b):
    """the layers between the first and the last one are placed on the points of a way [2 halves, points, pairs]

    points + G * lift   G: one number for the network, lift: how far each point moves with it
    G and the places are chosen on the pairs with the weights a  ->  error on the pairs with the weights b, G, the point of every layer
    G is the best of all values: every G within 3 of `level` in steps of 0.02 is tried, and the best five are moved to the mean that is best for the points they have chosen"""
    m, middle, rows = v.mean(0)[1:-1], points.mean(0), np.arange(v.shape[1] - 2)
    size, gap, best = nearest(m, middle, a), (m @ a)[:, None] - (middle @ a)[None], None
    miss = lambda G: size - 2 * G * lift * gap + (G * lift) ** 2
    tried = level + np.arange(-3, 3.001, 0.02)
    for G in tried[np.argsort([miss(G).min(1).sum() for G in tried], kind="stable")[:5]]:
        for _ in range(50):
            j = miss(G).argmin(1)
            if lift[j] @ lift[j] < 1e-12:
                break
            better = (lift[j] * gap[rows, j]).sum() / (lift[j] @ lift[j])
            if abs(better - G) < 1e-10:
                break
            G = better
        total = miss(G).min(1).sum()
        if best is None or total < best[0]:
            best = (total, G)
    G = best[1]
    j = miss(G).argmin(1)
    return error(v[:, 1:-1], points[:, j] + G * lift[j][:, None], b), G, j


def law(first, states, last, weight):
    """the straight lines first -> common states -> last [2, points, pairs], and how far each point is lifted when the level of the common states rises by 1"""
    k, t = [0.0] + [1.0] * len(states) + [0.0], PLACES[:, 0]
    return lines([first, *states, last], weight), np.concatenate([(1 - t) * p + t * q for p, q in zip(k, k[1:])])


def bent(v, common):
    """the whole common way, moved so that it goes through the own first and last layer;  its middle is lifted"""
    t = FINE[:, None]
    start, end = v[:, 0] - common.fine[:, 0], v[:, -1] - common.fine[:, -1]
    return common.fine + (1 - t) * start[:, None] + t * end[:, None], 4 * FINE * (1 - FINE)


def near_level(m, common, weight):
    return ((m[0] - common.values[0]) @ weight + (m[-1] - common.values[-1]) @ weight) / 2


def foretell(v, common, waypoint, halves):
    """errors in all layers but the first and the last, for pairs that were not used to choose the places
    law: own first layer, waypoint, own last layer   way: the common way   line: own first and last layer   bent: the common way moved to the own first and last layer"""
    w, m, out = common.weight, v.mean(0), []
    for a, b in (halves, halves[::-1]):
        three = on_way(v, *law(v[:, 0], [waypoint], v[:, -1], w), near_level(m, common, a), a, b)[0]
        size, G = common.curve**2 @ a, ((m - common.mean) @ a).mean()
        for _ in range(30):
            j = (size[None] - 2 * ((m - G) * a) @ common.curve.T).argmin(1)
            G = ((m - common.curve[j]) @ a).mean()
        way = error(v[:, 1:-1], common.fine[:, j[1:-1]] + G, b)
        points = straight(v[:, 0], v[:, -1], w)
        line = error(v[:, 1:-1], points[:, nearest(m[1:-1], points.mean(0), a).argmin(1)], b)
        out.append((three, way, line, on_way(v, *bent(v, common), 0.0, a, b)[0]))
    return dict(zip(("law", "way", "line", "bent"), np.mean(out, 0)))


def said_layers(v, common, waypoint):
    """the trajectories that the law gives for the layers of a network [2, layers, pairs], and whether the layers go only forwards on the two lines"""
    w = common.weight
    points, lift = law(v[:, 0], [waypoint], v[:, -1], w)
    _, G, j = on_way(v, points, lift, near_level(v.mean(0), common, w), w, w)
    k = np.maximum.accumulate(j)
    return np.concatenate([v[:, :1], points[:, k] + G * lift[k][:, None], v[:, -1:]], 1), bool((np.diff(j) >= 0).all())


def distance(a, b, weight):
    d = free(a - b, weight)
    return np.sqrt(np.maximum((d[0] * d[1]) @ weight, 0))


def passes(v, waypoint, weight):
    """the smallest distance between the waypoint and the way of a network (monotone cubic between its layers), the relative depth where it is reached, and the smallest distance of the straight line between its first and last layer"""
    g, x = np.linspace(0, 1, 201), np.linspace(0, 1, v.shape[1])
    real = np.stack([PchipInterpolator(x, half, axis=0)(g) for half in v])
    chord = np.stack([half[0] + g[:, None] * (half[-1] - half[0]) for half in v])
    near = distance(real, waypoint[:, None], weight)
    return near.min(), g[near.argmin()], distance(chord, waypoint[:, None], weight).min()


def apart(v, common, weight):
    """mean square distance of a network from the common way at the relative depths 0, 0.1, ... 1, without the level and the direction of the way"""
    m, curve, fine, out = v.mean(0), free(common.curve, weight), free(common.fine, weight), []
    for l in range(len(m)):
        j = int((((curve - free(m[l], weight)) ** 2) @ weight).argmin())
        t = free(curve[min(j + 6, len(FINE) - 1)] - curve[max(j - 6, 0)], weight)
        r = free(v[:, l], weight) - fine[:, j]
        out.append(r - ((r.mean(0) * weight) @ t / ((t * t) @ weight)) * t)
    out = np.array(out)
    x, g = np.linspace(0, 1, len(m)), np.linspace(0, 1, 11)
    return (PchipInterpolator(x, out[:, 0], axis=0)(g) * PchipInterpolator(x, out[:, 1], axis=0)(g)) @ weight
