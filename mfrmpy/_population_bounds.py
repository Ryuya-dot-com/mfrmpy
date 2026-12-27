"""Outer confidence bounds for arbitrary mixing laws on a stated interval."""
import math

import numpy as np
from scipy.optimize import linprog
from scipy.special import betaincinv, logit, logsumexp

# Unordered cells 00, 01, 02, 11, 12, 22. At fixed ability the
# log weights are log multiplicity + total*x + number of ones*t.
_FEATURES = np.array([[0, 0], [1, 1], [2, 0], [2, 2], [3, 1], [4, 0]])
_BASE = np.log([1., 2., 2., 1., 2., 1.])


def _envelope(edges, step):
    # Bound each reciprocal probability by interval arithmetic on all
    # log-weight differences. No point-mass or grid restriction on ability.
    delta = _FEATURES[None, :, :]-_FEATURES[:, None, :]
    shift = _BASE[None, :]-_BASE[:, None]
    x = edges[:, None, None]*delta[:, :, 0]
    t = np.array(step)[:, None, None]*delta[:, :, 1]
    below = shift + x + t.min(axis=0)
    above = shift + x + t.max(axis=0)
    # Split mass at x between neighboring knots, preserving its mean.
    # For any cell p with score s and total S, |(log p)'| <= 4 and
    # p''/p = (s-E[S])**2 - Var[S], so |p''| <= 16*p. Linear interpolation
    # errs by at most h**2/8 times max |p''|. Throughout the segment,
    # p is at most exp(4*h) times its value at either endpoint.
    h = np.diff(edges).max()
    error = 2*h**2*np.exp(4*h)
    return (np.exp(-logsumexp(above, axis=2)).T*max(0., 1-error),
            np.minimum(1., np.exp(-logsumexp(below, axis=2)).T*(1+error)))


def _lower(objective, matrix, rhs):
    result = linprog(objective, A_ub=matrix, b_ub=rhs, A_eq=np.ones((1, len(objective))),
                     b_eq=[1.], bounds=(0, None), method="highs")
    if not result.success:
        raise ArithmeticError("incompatible_bounds" if result.status == 2 else "bounds_unresolved")
    # Recompute a dual lower bound. A feasible primal grid value by itself
    # would be an upper bound on the minimum.
    y = np.minimum(result.ineqlin.marginals, 0.)
    value = (objective-y@matrix).min() + y@rhs
    if not math.isfinite(value):
        raise ArithmeticError("bounds_unresolved")
    return float(value-1e-10*(1+np.abs(y).sum()+np.max(np.abs(objective))))


def _cp(k, n, tail):
    return betaincinv(k, n-k+1, tail) if k else 0.


def _group(table, support, tail):
    counts = (table+np.triu(table.T, 1))[np.triu_indices(3)]
    n = int(counts.sum())
    r, s = int(counts[3]), int(counts[2])
    lo, hi = support
    base = dict(n=n, middle_pairs=r, opposite_pairs=s)
    if not r or not s:
        return dict(base, status="step_unresolved", lower=lo, upper=hi)
    step = (.5*(math.log(2)+logit(_cp(r, r+s, tail))),
            .5*(math.log(2)-logit(_cp(s, r+s, tail))))
    lower = np.array([_cp(k, n, tail) for k in counts])
    upper = np.array([1-_cp(n-k, n, tail) for k in counts])
    edges = np.linspace(lo, hi, 1+max(512, math.ceil(40*(hi-lo))))
    floor, ceiling = _envelope(edges, step)
    # If any continuous mixing law is possible, its interpolated masses satisfy
    # floor @ mass <= upper and ceiling @ mass >= lower.
    matrix = np.vstack([floor, -ceiling])
    rhs = np.r_[upper, -lower] + 1e-12
    left = max(lo, _lower(edges, matrix, rhs))
    right = min(hi, -_lower(-edges, matrix, rhs))
    if left > right:
        raise ArithmeticError("bounds_unresolved")
    return dict(base, status="bounded", lower=left, upper=right, step_interval=step)


def population_bounds(tables, support, level):
    # Six simultaneous cell probabilities and one conditional step
    # probability per group, with Bonferroni coverage across both groups.
    return [_group(y, support, (1-level)/28) for y in tables]
