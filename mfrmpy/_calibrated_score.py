"""Bounded scores for a calibrated, conditionally independent task battery."""
import math
from functools import lru_cache

import numpy as np
from scipy.optimize import linprog
from scipy.signal import fftconvolve
from scipy.special import ndtr, softmax

from ._double import _confidence, _pair
from ._paired import _number


def _bounds(bounds):
    a, b = (_number(x, "bound") for x in _pair(bounds))
    if not -20 <= a < b <= 20:
        raise ValueError("Use increasing bounds inside [-20, 20] logits")
    return a, b


def assumptions(ability_bounds, normal_sd, location_bounds, contamination, level, margin):
    bounds = _bounds(ability_bounds)
    eps = _number(contamination, "contamination")
    margin = _number(margin, "margin")
    if margin < 0 or not 0 <= eps <= 1:
        raise ValueError("Use a nonnegative margin and contamination in [0, 1]")
    if eps == 1:
        if normal_sd is not None or location_bounds is not None:
            raise ValueError("For an arbitrary bounded population omit the normal core")
        core = None
    else:
        sd = _number(normal_sd, "normal_sd")
        if not .05 <= sd <= 5:
            raise ValueError("Supply the externally justified core SD in [0.05, 5]")
        core = (*_bounds(location_bounds), sd)
    return (bounds, core, eps), _confidence(level), margin


def battery(tasks):
    if (not isinstance(tasks, dict) or not 1 <= len(tasks) <= 16
            or not all(isinstance(k, str) and k and k == k.strip() for k in tasks)):
        raise ValueError("Map 1 to 16 distinct task names to (difficulty, step)")
    values = tuple(tuple(_number(x, "calibration") for x in _pair(pair))
                   for pair in tasks.values())
    if any(abs(x) > 12 for pair in values for x in pair):
        raise ValueError("Use absolute task difficulties and steps at most 12")
    return values


def kernel(tasks, x):
    # The total is sufficient. Multiply polynomials with coefficients
    # (1, exp(t-b), exp(-2b)), retaining log coefficients for large spreads.
    coef = np.zeros(1)
    for b, t in tasks:
        terms = np.full((3, len(coef)+2), -np.inf)
        for k, offset in enumerate((0., t-b, -2*b)):
            terms[k, k:k+len(coef)] = coef + offset
        coef = np.logaddexp.reduce(terms, axis=0)
    return softmax(coef + np.outer(x, np.arange(len(coef))), axis=1)


_STEP = .01


def _normal_weights(sd):
    # Exact Gaussian expectations of linear hat functions. Collapse the
    # tails beyond 8 SD to the endpoints and include their mass in the bound.
    m = math.ceil(8*sd/_STEP)
    z = np.arange(-m, m+1)*_STEP/sd
    density = np.exp(-.5*z*z)/math.sqrt(2*math.pi)
    mass = np.diff(ndtr(z))
    right = np.clip((-np.diff(density)-z[:-1]*mass)*(sd/_STEP), 0., mass)
    weights = np.r_[mass-right, 0.] + np.r_[0., right]
    weights[[0, -1]] += ndtr(z[0])
    return (weights+weights[::-1])/(2*weights.sum())


def _family(tasks, limits, sd=0.):
    lo, hi = limits
    # Round the outermost location up, never inward.
    x = lo + _STEP*np.arange(1+math.ceil((hi-lo)/_STEP))
    # For score values in [0,R], g''(x) is the expectation of the
    # centered score times (total-E[total])**2. Var(total) <= task count.
    # Thus interpolation error is at most R * J * h**2 / 8 per axis.
    error = len(tasks)*_STEP**2/8
    if not sd:
        p = kernel(tasks, x)
    else:
        w = _normal_weights(sd)
        m = len(w)//2
        values = kernel(tasks, lo+_STEP*np.arange(-m, len(x)+m))
        p = fftconvolve(values, w[:, None], mode="valid", axes=0)
        error = 2*error + 2*ndtr(-8.)
    return p, x, error+1e-10


def _optimize(components, eps, sampling):
    """Choose the bounded statistic before seeing the responses.

    Minimize the span of population bias plus sampling error. For a
    mixture, bound both endpoints of the allowed contamination fraction.
    """
    k = components[0][0].shape[1]
    # score[0:k], span R, lower/upper for each component, overall lower/upper
    count = k+1+2*len(components)+2
    matrix, rhs = [], []
    limits = np.zeros((k, count))
    limits[:, :k] = np.eye(k)
    limits[:, k] = -1
    matrix.append(limits)
    rhs.append(np.zeros(k))
    for j, (p, x, err) in enumerate(components):
        for side in (0, 1):
            sign = 2*side-1
            rows = np.zeros((len(p), count))
            rows[:, :k] = sign*p
            rows[:, k] = err
            rows[:, k+1+2*j+side] = -sign
            matrix.append(rows)
            rhs.append(sign*x)
    mix = ((1.,),) if len(components) == 1 else ((1., 0.), (1-eps, eps))
    for weights in mix:
        rows = np.zeros((2, count))
        for side in (0, 1):
            sign = 2*side-1
            rows[side, k+1+side:-2:2] = sign*np.array(weights)
            rows[side, -2+side] = -sign
        matrix.append(rows)
        rhs.append(np.zeros(2))
    cost = np.zeros(count)
    cost[k], cost[-2], cost[-1] = sampling, -1., 1.
    constraints = dict(A_ub=np.vstack(matrix), b_ub=np.concatenate(rhs),
                       bounds=[(0, None)]*(k+1)+[(None, None)]*(count-k-1))
    # Nearly coincident constraints can leave HiGHS without a solution
    # status. Retry the same problem using an alternative numerical path.
    for method, options in (("highs", {}), ("highs-ipm", {"presolve": False})):
        fit = linprog(cost, **constraints, method=method, options=options)
        if fit.success and np.isfinite(fit.x).all():
            break
    else:
        return None
    # Recompute the actual bias envelope. Solver feasibility tolerances
    # can affect the choice of weights, never the reported envelope.
    score = fit.x[:k]-fit.x[:k].min()
    width = float(score.max())
    ranges = []
    for p, x, err in components:
        bias = p@score-x
        pad = width*err + 1e-10
        ranges.append([bias.min()-pad, bias.max()+pad])
    endpoints = np.array(mix)@np.array(ranges)
    lo, hi = float(endpoints[:, 0].min()), float(endpoints[:, 1].max())
    return tuple(map(float, score)), hi-lo, sampling*width, method


@lru_cache(maxsize=64)
def transform(tasks, model, sizes, level):
    bounds, core, eps = model
    components = []
    if core is not None:
        components.append(_family(tasks, core[:2], core[2]))
    if eps:
        components.append(_family(tasks, bounds))
    factor = math.sqrt(.5*math.log(2/(1-level))*sum(1/n for n in sizes))
    primary = _optimize(components, eps, factor)
    if primary is None:
        raise ArithmeticError("Could not optimize the calibrated score")
    score, bias, hoeffding, solver = primary
    # Any score bounds ambiguity by its bias span. Secondary optimization
    # only tightens this diagnostic, which is not used to form the interval.
    auxiliary = _optimize(components, eps, 0.) if eps else None
    ambiguity, source = (auxiliary[1], auxiliary[3]) if auxiliary else (bias, "score_bias")
    # Var(W) <= E[(W-c)^2] for every fixed c. Interpolate the squared
    # statistic with the same response kernels and curvature allowance.
    span = max(score)
    square = (np.asarray(score)-span/2)**2
    cap = span**2/4
    moments = [float((p@square).max()) + pad*cap for p, _, pad in components]
    variance = min(cap, max(moments[0], (1-eps)*moments[0]+eps*moments[-1]))
    # Invert the two-sided Bernstein inequality for independent weighted
    # observations. Choosing between bounds uses no realized scores.
    t = math.log(2/(1-level))
    linear = t*span/(3*min(sizes))
    bernstein = linear+math.sqrt(linear**2+2*t*variance*sum(1/n for n in sizes))
    return score, bias, hoeffding, bernstein, variance, ambiguity, solver, source


def _identification(tasks, model, ambiguity, source):
    bounds, core, eps = model
    if not eps:
        # At known SD the expected raw score increases strictly in location.
        return dict(point_identified=True, ambiguity_bound=0., example=None,
                    bound_source="monotone_normal_location")
    # With J tasks, every probability is a polynomial of degree <= 2J
    # in z=exp(x), divided by D=1/P(total=0). Divided differences of
    # order 2J+1 annihilate those polynomials. Split the signed weights
    # D(z_i) / product_{k!=i}(z_i-z_k) into two probability measures.
    nodes = np.linspace(*bounds, 2*len(tasks)+2)
    diff = np.abs(np.exp(nodes[:, None])-np.exp(nodes))
    np.fill_diagonal(diff, 1.)
    example = None
    p = kernel(tasks, nodes)
    if diff.min() > 0 and p[:, 0].min() > 0:
        logw = -np.log(p[:, 0])-np.log(diff).sum(axis=1)
        a, b = softmax(logw[::2]), softmax(logw[1::2])
        error = float(np.max(np.abs(a@p[::2]-b@p[1::2])))
        gap = eps*float(abs(a@nodes[::2]-b@nodes[1::2]))
        if error < 1e-10 and gap > 1e-10:
            example = dict(first=list(zip(nodes[::2].tolist(), a.tolist())),
                           second=list(zip(nodes[1::2].tolist(), b.tolist())),
                           common_core_location=None if core is None else (core[0]+core[1])/2,
                           max_probability_error=error, mean_gap=gap)
    return dict(point_identified=False, ambiguity_bound=ambiguity, example=example,
                bound_source=source)


def score_spec(tasks, model, sizes, level):
    score, bias, hoeffding, bernstein, variance, ambiguity, solver, source = transform(
        tasks, model, sizes, level)
    noise = min(hoeffding, bernstein)
    return dict(score=score, bias_bound=bias, sampling_bound=noise,
                variance_bound=variance, hoeffding_bound=hoeffding, bernstein_bound=bernstein,
                concentration="hoeffding" if hoeffding <= bernstein else "bernstein",
                half_width=bias+noise, solver=solver,
                identification=_identification(tasks, model, ambiguity, source))
