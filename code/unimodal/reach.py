"""Where the score of a task is highest (Theorem 2, Section 5.1).

A score that never falls when an ability rises is highest in a layer between the first and the last peak of the abilities, and never recovers after the last one."""

import numpy as np


def span(v, share=1.0):
    """v: ln d' [layers, pairs]  ->  the first and the last layer (from 0) between which the given share of the pairs has its peak"""
    top = np.sort(v.argmax(0))
    k = int(np.floor((1 - share) / 2 * (len(top) - 1)))
    return int(top[k]), int(top[len(top) - 1 - k])


def lost(score, first, last):
    """how far the best layer of the span stays below the best of all layers"""
    return score.max() - score[first : last + 1].max()


def by_chance(score, first, last, limit):
    """share of all spans of the same length that lose at most `limit`"""
    n = last - first
    return np.mean([lost(score, a, a + n) <= limit for a in range(len(score) - n)])
