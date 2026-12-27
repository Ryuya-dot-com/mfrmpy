"""Simultaneous inference from independent people's mean scores on calibrated tasks."""
from functools import lru_cache
import math

import numpy as np
from scipy.fft import dct
from scipy.special import roots_legendre

from ._calibrated_score import _family, score_spec


# The mean score per task is in [0,2]. The analytic continuation at
# |Im(x)| <= 1 is bounded by 2/cos(1) (divide the category weights by
# exp(x-b) and take real parts). This controls both approximations below.
_PAD = 1e-10


@lru_cache(maxsize=64)
def _curve(tasks, core):
    lo, hi, sd = core
    # On each segment of length <= 1 interpolate at 20 Chebyshev zeros.
    # Cauchy's derivative bound and the monic node polynomial give error
    # <= (2/cos(1)) * 2/4**20. No fixed grid rounding of the endpoints.
    count = math.ceil(hi-lo)
    order = 20
    points = np.cos((np.arange(order)+.5)*np.pi/order)
    means = lo + ((hi-lo)/count)*(np.arange(count)[:, None]+(1+points)/2)
    # Composite 16-point Gauss-Legendre on [-10,10]. Segment length <=
    # min(1,1/sd), so the normal-weighted integrand has modulus < 3
    # on the corresponding complex disks. Total quadrature error is at
    # most 60/(33*comb(32,16)**2), plus < 4e-23 for the omitted tails.
    pieces = math.ceil(20*max(1., sd))
    nodes, weights = roots_legendre(16)
    z = -10 + (2*np.arange(pieces)[:, None]+1+nodes)*(10/pieces)
    mass = (weights*(10/pieces)*np.exp(-.5*z*z)/math.sqrt(2*math.pi)).ravel()
    theta = means.reshape(-1, 1) + sd*z.ravel()
    values = np.zeros(theta.shape[0])
    for b, t in tasks:
        a = np.exp(theta-b)
        values += ((math.exp(t)+2*a)/(1/a+math.exp(t)+a)) @ mass
    coeff = dct(values.reshape(means.shape)/len(tasks), type=2, axis=1)/order
    coeff[:, 0] *= .5
    return coeff


def _expected(coeff, core, mu):
    lo, hi, _ = core
    x = ((mu-lo)/(hi-lo))*len(coeff)
    i = np.clip(x.astype(int), 0, len(coeff)-1)
    return np.polynomial.chebyshev.chebval(2*(x-i)-1, np.moveaxis(coeff[i], -1, 0), tensor=False)


def _invert(tasks, core, targets, upper):
    # Bisect OUTWARDS, with padding for function evaluation. The exact
    # monotone curve need not have a numerically resolvable derivative.
    lo, hi, _ = core
    coeff = _curve(tasks, core)
    y = np.asarray(targets, dtype=float) + (_PAD if upper else -_PAD)
    left, right = np.full_like(y, lo), np.full_like(y, hi)
    for _ in range(42):
        mid = (left+right)/2
        below = _expected(coeff, core, mid) < y
        left, right = np.where(below, mid, left), np.where(below, right, mid)
    if upper:
        return np.where(y < _expected(coeff, core, np.asarray(lo)), -np.inf, right)
    return np.where(y > _expected(coeff, core, np.asarray(hi)), np.inf, left)


def _mean_range(model):
    bounds, core, eps = model
    if core is None:
        return bounds
    return (min(core[0], (1-eps)*core[0]+eps*bounds[0]),
            max(core[1], (1-eps)*core[1]+eps*bounds[1]))


@lru_cache(maxsize=64)
def _variance_bound(tasks, core):
    # For every point in a grid cell use the SAME center for both ends.
    # Var(S) <= E[(S-center)^2]. The interpolation allowance from _family
    # applies to this statistic with range at most four.
    p, _, pad = _family(tasks, core[:2], core[2])
    scores = np.arange(p.shape[1])/len(tasks)
    means = p @ scores
    center = (means[:-1]+means[1:])/2
    square = (scores-center[:, None])**2
    worst = max(float(np.max(np.sum(q*square, axis=1))) for q in (p[:-1], p[1:]))
    return min(1., worst+4*pad)


def interval_design(tasks, model, sizes, level):
    lo, hi = _mean_range(model)
    if model[2]:
        return dict(score_spec(tasks, model, sizes, level), method="bounded_score",
                    mean_range=(lo, hi))
    core = model[1]
    variance = _variance_bound(tasks, core)
    # Both bounds are fixed before seeing responses. A single person's
    # deviation is at most two, regardless of the number of tasks.
    rates = [math.log(4/(1-level))/n for n in sizes]
    radii = tuple(min(math.sqrt(2*t), 2*t/3 + math.sqrt((2*t/3)**2+2*t*variance))
                  for t in rates)
    # Before observing scores, bound the length of any inverse interval.
    # Round its lower endpoint up to a mesh point and allow one mesh
    # spacing below that point. Only used for the design summary.
    x = np.linspace(lo, hi, 1025)
    mean = _expected(_curve(tasks, core), core, x)
    lengths = [min(hi-lo, float(np.max(_invert(tasks, core, mean+2*r+_PAD, True)-x))
                   + (hi-lo)/1024) for r in radii]
    return dict(method="normal_inverse", mean_range=(lo, hi), score_radii=radii,
                concentration="simultaneous_hoeffding_bernstein", variance_bound=variance,
                half_width=sum(lengths)/2,
                identification=dict(point_identified=True, ambiguity_bound=0., example=None,
                                    bound_source="monotone_normal_location"))


def intervals(tasks, model, spec, first, second):
    """Use the same map for observed and simulated normalized histograms."""
    low, high = spec["mean_range"]
    if spec["method"] == "bounded_score":
        d = (first-second) @ spec["score"]
        return np.maximum(low-high, d-spec["half_width"]), np.minimum(high-low, d+spec["half_width"])
    scores = np.arange(2*len(tasks)+1)/len(tasks)
    ends = []
    for p, r in zip((first, second), spec["score_radii"]):
        s = p @ scores
        ends.append((_invert(tasks, model[1], s-r, False), _invert(tasks, model[1], s+r, True)))
    (a, b), (c, d) = ends
    return a-d, b-c
