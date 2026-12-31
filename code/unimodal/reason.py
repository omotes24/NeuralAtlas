"""Why the way is common (Section 6, Appendix J.2 and L).

In a linear residual network every block multiplies a component by the same factor (Theorem 2).  With s = layer / number of layers, every pair i of classes then follows

    ln d'_i(s)  =  (1 - s) ln d'_i(0) + s ln d'_i(1) + common(s)        (Equation 19)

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
    """Equation 19 between two ends, at 401 places from 0 to 1.  The ratios of the shares are taken as log-normal:  common(s) = s (1 - s) * variance of end - start over the pairs"""
    s, d = np.linspace(0, 1, 401)[:, None], unshared(end - start, weight)
    return (1 - s) * start + s * end + shared * ((d**2) @ weight) * s * (1 - s)


def direction(v, weight):
    """the change of ln d' [layers, pairs] from the first to the last layer, without the quantity that all pairs share"""
    return unshared(v[-1] - v[0], weight)


def cosine(a, b, weight):
    return ((a * weight) @ b) / np.sqrt(((a**2) @ weight) * ((b**2) @ weight))


def place_on_line(v, way):
    """v: ln d' [layers, pairs]  ->  the place of every layer on the straight line between the two ends of a way (start 0, end 1), when the shared quantity is taken out"""
    start = unshared(way.values[0], way.weight)
    along = unshared(way.values[-1], way.weight) - start
    return (unshared(v, way.weight) - start) @ (way.weight * along) / ((along**2) @ way.weight)


def factors(before, after, cut=None):
    """the places of the layers before and after one more task has been learned (Section 7.5)
    ->  one factor for all places, measured from the first layer, and its error (root mean square over the layers)
        with a cut after the block `cut`: the factor of the blocks 2 ... cut, the factor of the later blocks, measured from the block `cut`, and the error of both together"""
    a, b = before - before[0], after - after[0]
    fit = lambda x, y: (x @ y) / (x @ x)
    if cut is None:
        k = fit(a[1:], b[1:])
        return k, np.sqrt(((b[1:] - k * a[1:]) ** 2).mean())
    front, rear = fit(a[1:cut], b[1:cut]), fit(a[cut:] - a[cut - 1], b[cut:] - b[cut - 1])
    said = np.concatenate([front * a[:cut], b[cut - 1] + rear * (a[cut:] - a[cut - 1])])
    return front, rear, np.sqrt(((b[1:] - said[1:]) ** 2).mean())
