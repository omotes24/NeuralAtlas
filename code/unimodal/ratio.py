"""The unimodality ratio rho (Section 3.1, Appendix B).

v[half, layer, pair]   ln d' of every pair of classes in every layer, measured on two halves of the images without a common image
total variation        the sum of all rises and falls between neighbouring layers
needed variation       from the first layer up to the highest value, and from there down to the last layer
rho                    needed / total;   1 if and only if no trajectory rises again after a fall

Directions and the place of the maximum are taken from one half of the images, amounts from the other half, and the other way round.
Changes that are smaller than the noise of the measurement are hidden, so the ratio of unimodal trajectories is not exactly 1 when it is measured.
The same ratio is therefore taken for the nearest unimodal trajectories with the measured noise added, and rho is divided by it."""

import numpy as np


def rising(y):
    """nearest non-decreasing sequence (least squares) of every column"""
    layers, n = y.shape
    total = np.vstack([np.zeros(n), np.cumsum(y, 0)])
    out = np.empty_like(y)
    for l in range(layers):
        best = np.full(n, -np.inf)
        for i in range(l + 1):
            best = np.maximum(best, np.min([(total[k + 1] - total[i]) / (k + 1 - i) for k in range(l, layers)], 0))
        out[l] = best
    return out


def nearest_unimodal(y):
    """nearest sequence that rises up to one layer and falls from there on"""
    layers, n = y.shape
    error, out = np.full(n, np.inf), y.copy()
    for m in range(layers):
        u = np.vstack([rising(y[: m + 1]), -rising(-y[m + 1 :])]) if m + 1 < layers else rising(y)
        e = ((u - y) ** 2).sum(0)
        better = e < error
        error[better] = e[better]
        out[:, better] = u[:, better]
    return out


def nearest_monotone(y):
    """nearest sequence that only rises or only falls"""
    up, down = rising(y), -rising(-y)
    return np.where(((up - y) ** 2).sum(0) < ((down - y) ** 2).sum(0), up, down)


NEAREST = {"unimodal": nearest_unimodal, "monotone": nearest_monotone}


def needed(a, b, kind="unimodal"):
    """needed variation of every pair;  directions from a, amounts from b"""
    if kind == "monotone":
        return np.sign(a[-1] - a[0]) * (b[-1] - b[0])
    top = b[a.argmax(0), np.arange(a.shape[1])]
    return 2 * top - b[0] - b[-1]


def total(a, b):
    """total variation of every pair;  directions from a, amounts from b"""
    return (np.diff(b, axis=0) * np.sign(np.diff(a, axis=0))).sum(0)


def amounts(a, b, weight, kind):
    pairs = ((a, b), (b, a))
    return tuple(sum((weight * f).sum() for f in fs) / 2 for fs in ([needed(x, y, kind) for x, y in pairs], [total(x, y) for x, y in pairs]))


def ratio(v, sets, weight, kind="unimodal", draws=12, seed=3):
    """v: [2, layers, pairs];  sets: slices of the pairs that come from the same classification;  weight: of every pair, sum 1
    -> dict(rho, spread of the correction, needed, total, raw: rho before the correction)"""
    rng = np.random.default_rng(seed)
    a, b = v
    mean, noise = (a + b) / 2, a - b
    clean = NEAREST[kind](mean)
    need, all_ = amounts(a, b, weight, kind)
    alone = []
    for _ in range(draws):
        halves = []
        for _ in range(2):  # the noise of another pair of the same classification that is about as separable
            pick = np.empty(mean.shape[1], int)
            for s in sets:
                o = np.arange(s.start, s.stop)[np.argsort(mean[:, s].mean(0))]
                pick[o] = o[np.clip(np.arange(len(o)) + rng.integers(-15, 16, len(o)), 0, len(o) - 1)]
            halves.append(clean + noise[:, pick] * rng.choice([-1, 1], mean.shape[1]) / np.sqrt(2))
        x, y = amounts(*halves, weight, kind)
        alone.append(x / y)
    return dict(rho=need / all_ / np.mean(alone), spread=np.std(alone), needed=need, total=all_, raw=need / all_)


def classifications(ends):
    """slices of the pairs of every classification, and weights with which every classification counts the same"""
    sets = [slice(i, j) for i, j in zip(ends, ends[1:])]
    return sets, np.concatenate([np.full(s.stop - s.start, 1 / (len(sets) * (s.stop - s.start))) for s in sets])


def only(sets, i, n):
    """weights with which one classification counts alone"""
    w = np.zeros(n)
    w[sets[i]] = 1 / (sets[i].stop - sets[i].start)
    return w


def rho(v, ends, kind="unimodal", draws=12):
    """rho of a network, and rho of every classification alone"""
    sets, weight = classifications(ends)
    return ratio(v, sets, weight, kind, draws)["rho"], [ratio(v, sets, only(sets, i, ends[-1]), kind, 6)["rho"] for i in range(len(sets))]


def rebuilt(v):
    """total - needed variation of every pair (the noise of the measurement included)"""
    a, b = v
    return (total(a, b) + total(b, a) - needed(a, b) - needed(b, a)) / 2
