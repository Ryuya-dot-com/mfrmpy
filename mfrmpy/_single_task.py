"""Outer bounds on a population mean from one three-category task."""
from functools import lru_cache
import math

import numpy as np
from scipy.special import betaincinv
from scipy.spatial import ConvexHull, QhullError

from ._calibrated_score import _family, _STEP


def _slopes(points):
    """Candidate affine lower planes. The hull is never itself a bound."""
    try:
        eq = ConvexHull(points).equations
    except QhullError:
        return np.empty((0, 2))
    lower = eq[eq[:, 2] < -1e-7]
    return -lower[:, :2]/lower[:, 2:3]


@lru_cache(maxsize=32)
def _planes(tasks, bounds, core, with_variance):
    # A component is either a point mass or an entire normal law. Its
    # coordinates are P(0), P(2), E(theta) and E(theta**2).
    components = [_family(tasks, bounds)]
    if core is not None:
        components.append(_family(tasks, core[:2], core[2]))
    prob = np.concatenate([p[:, ::2] for p, _, _ in components])
    mean = np.concatenate([x for _, x, _ in components])
    second = np.concatenate([x*x+(core[2]**2 if i else 0.)
                             for i, (_, x, _) in enumerate(components)])
    pad = max(error for _, _, error in components)
    # Include endpoint pairs. More planes improve precision, never validity.
    pick = np.unique(np.linspace(0, len(mean)-1, min(121, len(mean))).astype(int))
    penalties = (0., .025, .05, .075, .1, .125, .15, .2, .25, .35, .5, .75, 1., 1.5, 2.) if with_variance else (0.,)
    rows = []
    for sign in (1, -1):
        for t in penalties:
            y = sign*mean + t*second
            slopes = _slopes(np.c_[prob[pick], y[pick]])
            # Include the constant projection even for degenerate hulls.
            a = np.unique(np.round(np.vstack([slopes, [0., 0.]]), 9), axis=0)
            span = np.ptp(np.c_[a, np.zeros(len(a))], axis=1)
            # Recompute every intercept on the fine grid. Between neighbors
            # the interpolation errors are bounded by span*pad for the score
            # and t*h**2/4 for the second moment. Mixtures preserve the planes.
            c = np.min(y[:, None]-prob@a.T, axis=0) - span*pad - t*_STEP**2/4
            c -= 1e-10*(1+span+np.abs(c))
            rows.append((sign, t, a, span, c))
    return rows


def _box(p, n, level):
    # Exact binomial limits for six simultaneous proportions, including
    # zero cells. Use the lower tail for both ends to avoid cancellation.
    k = np.rint(p*n)
    tail = (1-level)/12
    def lower(x):
        return np.where(x == 0, 0., betaincinv(np.maximum(x, 1.), n+1-x, tail))
    return np.concatenate((lower(k), 1-lower(n-k)), axis=-1)


def _range(tasks, model, spec, p, n, group=0):
    # One event for the six category frequencies. The centered slope
    # vector has l1 norm equal to its span after subtracting the median.
    box = _box(p, n, spec["sampling_level"]) if "sampling_level" in spec else None
    radius = math.sqrt(math.log(12/(1-spec["level"]))/(2*n))
    v = spec["max_population_variance"]
    if isinstance(v, tuple):
        v = v[group]
    low, high = spec["mean_range"]
    limits = {1:np.full(p.shape[:-1], low, dtype=float), -1:np.full(p.shape[:-1], -high, dtype=float)}
    for sign, t, a, span, c in _planes(tasks, *model[:2], v is not None):
        l = limits[sign]
        if box is None:
            rhs = np.max(p[..., ::2]@a.T + (c-radius*span), axis=-1)
        else:
            slopes = np.insert(a, 1, 0., axis=1)
            median = np.median(slopes, axis=1)
            centered = slopes-median[:, None]
            coeff = np.c_[np.maximum(centered, 0.), np.minimum(centered, 0.)]
            constant = c + median - (spec.get("calibration_pad", 0.)+1e-12)*span
            rhs = np.max(box@coeff.T + constant, axis=-1)
        if t:
            # With z = sign*mean, z + t*z**2 >= rhs - t*V. Only
            # advance a lower endpoint strictly inside the forbidden gap.
            # E(theta**2) never exceeds 20**2 + 5**2 on the supported models.
            y = rhs-t*np.minimum(v, 425.)
            root = np.sqrt(np.maximum(0., 1+4*t*y))
            candidate = np.where(l+t*l*l < y-1e-10, 2*y/(1+root)-1e-10, l)
        else:
            candidate = rhs
        limits[sign] = np.maximum(l, candidate)
    return limits[1], -limits[-1]


def limits(tasks, model, spec, first, second, sizes):
    a, b = _range(tasks, model, spec, first, sizes[0])
    c, d = _range(tasks, model, spec, second, sizes[1], 1)
    return a-d, b-c, (a>b) | (c>d)


def score_limits(first, second, sizes, level):
    """Difference of expected ratings for this task, in points, not logits."""
    d = (first-second) @ np.arange(3)
    radius = math.sqrt(2*math.log(2/(1-level))*sum(1/n for n in sizes))
    return d, np.maximum(-2., d-radius), np.minimum(2., d+radius)
