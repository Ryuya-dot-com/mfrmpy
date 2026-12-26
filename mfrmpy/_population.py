"""Nine-pattern marginal likelihood for independent parallel ratings."""
from functools import lru_cache
import math

import numpy as np
from scipy.linalg import block_diag

from . import _common
from ._profile import profile


@lru_cache(maxsize=64)
def _normal_grid(n):
    z = np.linspace(-10., 10., 2*n+1)
    w = np.exp(-.5*z*z)
    return z, w/w.sum()


def _patterns(theta, refinement=1):
    """Integrate pair probabilities and derivatives w.r.t. mu, variance and t."""
    mu, variance, t = theta
    sd = math.sqrt(variance)
    # Resolve the normal density and both logistic transitions, even at
    # large SD. Differentiate w.r.t. variance by the Gaussian heat equation.
    z, w = _normal_grid(refinement*max(64, math.ceil(32*sd)))
    x = mu + sd*z
    e = np.exp(-np.abs(x))
    middle = math.exp(t)*e
    mass = np.array([np.where(x > 0, e*e, 1.), middle, np.where(x > 0, 1., e*e)])
    mass /= 1 + middle + e*e
    score = mass[1] + 2*mass[2]
    var = score + 2*mass[2] - score*score
    dp = mass*(_SCORES-score)
    ddp = dp*(_SCORES-score)-mass*var
    dt = mass*(_MIDDLE-mass[1])
    right = (mass*w).T
    slope = dp @ right
    curve = ddp @ right
    step = dt @ right
    jac = np.array([slope+slope.T, .5*(curve+curve.T)+(dp*w)@dp.T, step+step.T])
    return (mass @ right).ravel(), jac.reshape(3, 9).T


_SCORES = np.arange(3)[:, None]
_MIDDLE = _SCORES == 1
_LOW = np.array([-40., 0., -25.])
_HIGH = np.array([40., 40.**2, 25.])


def _information(p, jac):
    return (jac.T/p) @ jac


def _initial(y):
    counts = y.sum(0)+y.sum(1)+1.
    a, b, c = counts/counts.sum()
    mu = .5*math.log(c/a)
    t = math.log(b/math.sqrt(a*c))
    var = b+4*c-(b+2*c)**2
    cov = (y[1, 1]+2*(y[1, 2]+y[2, 1])+4*y[2, 2])/y.sum()-(b+2*c)**2
    v = np.clip(cov/max(var*(var-cov), .01), .05, 16.)
    return [mu, v, t]


def fit_groups(tables, level, common=None):
    extra = {}
    if common is not None:
        link = _common.support(common)
        extra["common"] = link
        if link["status"] != "supported":
            return dict(status=link["status"], **extra)
    for y in tables:
        if np.any(y.sum(0)+y.sum(1) == 0):
            return dict(status="missing_category", **extra)
        if y.trace() == y.sum():
            return dict(status="no_disagreement", **extra)
    start = np.concatenate([_initial(y) for y in tables])
    counts = np.array(tables).reshape(2, 9)
    totals = counts.sum(1)
    relative = counts/totals[:, None]
    reference = np.where(counts, relative, 1.)

    bounds = (np.tile(_LOW, 2), np.tile(_HIGH, 2))
    contrast = np.array([1., 0., 0., -1., 0., 0.])
    if common is not None:
        start = np.append(start, 0.)
        bounds = (np.append(bounds[0], -40.), np.append(bounds[1], 40.))
        # Local locations measure ability minus severity.
        contrast = np.append(contrast, 1.)

    def likelihood(x):
        value, gradients, blocks = 0., [], []
        for i, theta in enumerate(x[:6].reshape(2, 3)):
            p, jac = _patterns(theta)
            value += counts[i] @ np.log(reference[i]/p)
            gradients.append(-(counts[i]/p) @ jac)
            blocks.append(totals[i]*_information(p, jac))
        if common is not None:
            cost, score, info = _common.conditional(x, common)
            score[:6] += np.concatenate(gradients)
            info[:6, :6] += block_diag(*blocks)
            return value+cost, score, info
        return value, np.concatenate(gradients), block_diag(*blocks)

    try:
        result, points = profile(likelihood, start, bounds, contrast, level)
        if common is not None:
            center, lower, upper = points
            info = likelihood(center)[2]
            shared = _common.conditional(center, common)[2]

            def forecast(information):
                return math.sqrt(contrast @ np.linalg.solve(information, contrast))

            result["common"] = dict(
                link, status="estimated", severity_difference=float(center[6]),
                local_difference=float(center[0]-center[3]),
                severity_at_lower=float(lower[6]), severity_at_upper=float(upper[6]),
                severity_se=math.sqrt(np.linalg.inv(info)[6, 6]),
                se_floor=1/math.sqrt(info[6, 6]),
                se_double_populations=forecast(2*info-shared),
                se_double_common=forecast(info+shared))
        details = []
        for i, n in enumerate(totals):
            fits = []
            for point in points:
                theta = point[:6].reshape(2, 3)[i]
                p = _patterns(theta)[0]
                if n*np.max(np.abs(p-_patterns(theta, 2)[0])) > 1e-5:
                    raise ArithmeticError("integration_failure")
                fits.append(dict(location=float(theta[0]), sd=math.sqrt(theta[1]),
                                 step=float(theta[2])))
            y = tables[i]
            details.append(dict(n=int(n), status="estimated", **fits[0],
                                middle_pairs=int(y[1, 1]), opposite_pairs=int(y[0, 2]+y[2, 0]),
                                variance_boundary=any(f["sd"] < 1e-4 for f in fits),
                                at_lower=fits[1], at_upper=fits[2]))
        return dict(status="estimated", **result, details=details,
                    variance_boundary=any(row["variance_boundary"] for row in details))
    except np.linalg.LinAlgError:
        return dict(status="weak_information", **extra)
    except ArithmeticError as exc:
        return dict(status=str(exc), **extra)
