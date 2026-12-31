"""The layer for a new task (Section 9, Appendix R).

By the Single-Peak Law, what a layer has lost does not come back.  So the blocks can be computed one after the other, and the search can stop at the first layer whose rate of right answers is
significantly lower than the best so far.  The best layer is used, and all later blocks are taken away;  those after the stop have never been computed."""


def lower(best, rate, n, z=1.96):
    """is `rate` significantly lower than `best`?  the usual two-sided test of two rates of n images, 5 % level (Equation 26)"""
    return best - rate > z * ((best * (1 - best) + rate * (1 - rate)) / n) ** 0.5


def stop(rates, n):
    """rates: the rate of right answers of layer 1, 2, ... (leave-one-out, on the n training images), as a list or as a generator that computes one block at a time
    -> (chosen layer, number of layers that were computed), both counted from 1"""
    best = chosen = computed = 0
    for rate in rates:
        computed += 1
        if computed == 1 or rate > best:
            best, chosen = rate, computed
        elif lower(best, rate, n):
            break
    return chosen, computed
