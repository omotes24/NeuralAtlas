"""Why the way is common (Section 6, Appendix J.2 and K).

In a linear residual network every block multiplies a component by the same factor (Theorem 2).  With s = layer / number of layers, every pair i of classes then follows

    ln d'_i(s)  =  (1 - s) ln d'_i(0) + s ln d'_i(1) + common(s)        (Equation 17)

Apart from a quantity that all pairs share, the way is the straight line between its two ends."""

import numpy as np

from .universal import error


def unshared(v, weight):
    """ln d' [..., pairs] without the quantity that all pairs share"""
    return v - (v @ weight)[..., None]


def line_through(v, weight):
    """the straight line through all layers of some networks, when the shared quantity is taken out of every layer  ->  mean, first principal component"""
    rows = np.concatenate([unshared(q.mean(0), weight) for q in v])
    mean, root = rows.mean(0), np.sqrt(weight)
    return mean, np.linalg.svd((rows - mean) * root, full_matrices=False)[2][0] / root


def foretell_by_layer(v, curve, line, halves):
    """the shared quantity and the place of every layer are taken from one half of the pairs, the other half is foretold, and the other way round
    ->  dict of errors:  curve: a place on the common way,  line: a place on the straight line,  level: no place at all"""
    (mean, axis), m, out = line, v.mean(0), []
    for a, b in (halves, halves[::-1]):
        shared = (m @ a)[:, None]
        y, c = m - shared, curve - (curve @ a)[:, None]
        near = (((c**2) @ a)[None] - 2 * (y * a) @ c.T).argmin(1)
        middle, to = mean - mean @ a, axis - axis @ a
        s = ((y - middle) * a) @ to / ((to**2) @ a)
        out.append([error(v, p + shared, b) for p in (c[near], middle + s[:, None] * to, middle)])
    return dict(zip(("curve", "line", "level"), np.mean(out, 0)))


def way_between(start, end, weight, shared=True):
    """Equation 17 between two ends, at 401 places from 0 to 1.  The ratios of the shares are taken as log-normal:  common(s) = s (1 - s) * variance of end - start over the pairs"""
    s, d = np.linspace(0, 1, 401)[:, None], unshared(end - start, weight)
    return (1 - s) * start + s * end + shared * ((d**2) @ weight) * s * (1 - s)


def direction(v, weight):
    """the change of ln d' [layers, pairs] from the first to the last layer, without the quantity that all pairs share"""
    return unshared(v[-1] - v[0], weight)


def cosine(a, b, weight):
    return ((a * weight) @ b) / np.sqrt(((a**2) @ weight) * ((b**2) @ weight))
