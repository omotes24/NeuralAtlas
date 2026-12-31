"""The places of the layers before and after one more task has been learned (Section 4.3, Appendix K).

The places are measured on the straight line between the mean first and the mean last layer of the 61 transformers, when the quantity that all pairs share is taken out of every layer."""

import numpy as np


def unshared(v, weight):
    """ln d' [..., pairs] without the quantity that all pairs share"""
    return v - (v @ weight)[..., None]


def place_on_line(v, way):
    """v: ln d' [layers, pairs]  ->  the place of every layer on the straight line between the two ends of a way (start 0, end 1), when the shared quantity is taken out"""
    start = unshared(way.values[0], way.weight)
    along = unshared(way.values[-1], way.weight) - start
    return (unshared(v, way.weight) - start) @ (way.weight * along) / ((along**2) @ way.weight)


def factors(before, after, cut=None):
    """the places of the layers before and after one more task has been learned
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
