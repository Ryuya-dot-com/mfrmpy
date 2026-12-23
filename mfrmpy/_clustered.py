"""Conservative tails for independent clusters with conditional sign marginals."""
import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit


def _tail_function(groups):
    # At negative delta, probabilities decrease with gap. A single uniform
    # per cluster turns signs on in this order as the uniform decreases.
    ordered = sorted(tuple(sorted(g)) for g in groups)
    gaps = np.concatenate(ordered)
    offsets = np.cumsum([0, *map(len, ordered)]).tolist()
    blocks = [(start, stop, np.cumsum(gaps[start:stop]))
              for start, stop in zip(offsets[:-1], offsets[1:], strict=True)]

    def tail(delta, t):
        p = expit(-abs(delta)*gaps)
        pmf = np.ones(1)
        for start, stop, scores in blocks:
            mass = np.zeros(scores[-1]+1)
            mass[0] = 1-p[start]
            mass[scores[:-1]] = p[start:stop-1]-p[start+1:stop]
            mass[scores[-1]] = p[stop-1]
            pmf = np.convolve(pmf, mass)
        if delta > 0:
            pmf = pmf[::-1]
        # A common uniform maximizes convex expectations, not tail probabilities.
        # Two reverse sums give E[(S-z)+] for z from zero to total-1.
        losses = np.cumsum(np.cumsum(pmf[:0:-1]))[::-1]
        return min(1., float(np.min(losses[:t]/np.arange(t, 0, -1)) / pmf.sum()))

    return tail


def limits(groups, target, level, bound):
    """Invert an upper bound on each inclusive tail, reflecting the second."""
    total = sum(map(sum, groups))
    tail = _tail_function(groups)
    alpha = (1-level)/2

    def lower(t):
        if t == 0:
            return -math.inf
        return float(brentq(lambda delta: tail(delta, t)-alpha, -bound, bound, xtol=1e-13))

    return lower(target), -lower(total-target)
