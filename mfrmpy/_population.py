"""Nine-pattern marginal likelihood for independent parallel ratings."""
from functools import lru_cache
import math

import numpy as np
from scipy.linalg import block_diag
from scipy.special import gammaincc, rel_entr

from . import _common
from ._profile import profile


@lru_cache(maxsize=64)
def _normal_grid(n):
    z = np.linspace(-10., 10., 2*n+1)
    w = np.exp(-.5*z*z)
    return z, w/w.sum()


def _rating(x, t):
    e = np.exp(-np.abs(x))
    middle = math.exp(t)*e
    mass = np.array([np.where(x > 0, e*e, 1.), middle, np.where(x > 0, 1., e*e)])
    mass /= 1 + middle + e*e
    score = mass[1] + 2*mass[2]
    var = score + 2*mass[2] - score*score
    dp = mass*(_SCORES-score)
    ddp = dp*(_SCORES-score)-mass*var
    dt = mass*(_MIDDLE-mass[1])
    return mass, dp, ddp, dt


def _patterns(theta, refinement=1):
    """Integrate the two scores over the same latent draw.

    A fourth parameter gives fixed severities (+b, -b) around the panel
    midpoint. The variance derivative uses the Gaussian heat equation.
    """
    mu, variance, t = theta[:3]
    sd = math.sqrt(variance)
    z, w = _normal_grid(refinement*max(64, math.ceil(32*sd)))
    x = mu + sd*z
    b = theta[3] if len(theta) == 4 else 0.
    mass, dp, ddp, dt = _rating(x-b, t)
    other, dq, ddq, du = _rating(x+b, t) if b else (mass, dp, ddp, dt)
    right = (other*w).T
    first = dp @ right
    second = (mass*w) @ dq.T if b else first.T
    curve = ddp @ right
    step = dt @ right
    jac = [first+second,
           .5*(curve+((mass*w) @ ddq.T if b else curve.T))+(dp*w)@dq.T,
           step+((mass*w) @ du.T if b else step.T)]
    if len(theta) == 4:
        jac.append(second-first)
    return (mass @ right).ravel(), np.array(jac).reshape(len(theta), 9).T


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


def _response_fit(table, probabilities, centered, boundary):
    """Descriptive lack of fit to the observable cells, not a normality test."""
    y = table.ravel()
    expected = probabilities*y.sum()
    if not centered:
        # Directions are checked separately. The parallel likelihood for
        # model parameters depends only on the six unordered counts.
        def pooled(a):
            m = a.reshape(3, 3)
            return (m+np.triu(m.T, 1))[np.triu_indices(3)]
        y, expected = pooled(y), pooled(expected)
    df = len(y)-1-(4 if centered else 3)
    deviance = max(0., 2*float(rel_entr(y, expected).sum()))
    usable = not boundary and expected.min() >= 5
    return dict(deviance=deviance, df=df, min_expected=float(expected.min()),
                observed=y.tolist(), expected=expected.tolist(),
                approximate_p=float(gammaincc(df/2, deviance/2)) if usable else None)


def fit_groups(tables, level, common=None, *, centered=False):
    if centered and common is not None:
        raise ValueError("Common works require equivalent raters")
    extra = {}
    if common is not None:
        link = _common.support(common)
        extra["common"] = link
        if link["status"] != "supported":
            return dict(status=link["status"], **extra)
    missing = [np.flatnonzero(y.sum(0)+y.sum(1) == 0).tolist() for y in tables]
    if any(missing):
        if common is None:
            return dict(status="missing_category")
        extra["missing_categories"] = missing
        # Before taking a finite optimum seriously, rule out a joint escape
        # direction in the two locations, steps and calibration contrast.
        status = _common.joint_support(missing, common)
        if status != "supported":
            return dict(status=status, **extra)
    if any(y.trace() == y.sum() for y in tables):
        return dict(status="no_disagreement", **extra)
    dim = 4 if centered else 3
    start = np.concatenate([_initial(y)+([0.] if centered else []) for y in tables])
    counts = np.array(tables).reshape(2, 9)
    totals = counts.sum(1)
    relative = counts/totals[:, None]
    reference = np.where(counts, relative, 1.)

    bounds = (np.tile(np.append(_LOW, -25.) if centered else _LOW, 2),
              np.tile(np.append(_HIGH, 25.) if centered else _HIGH, 2))
    contrast = np.zeros(2*dim)
    contrast[0], contrast[dim] = 1., -1.
    if common is not None:
        start = np.append(start, 0.)
        bounds = (np.append(bounds[0], -40.), np.append(bounds[1], 40.))
        # Local locations measure ability minus severity.
        contrast = np.append(contrast, 1.)

    def likelihood(x):
        value, gradients, blocks = 0., [], []
        for i, theta in enumerate(x[:2*dim].reshape(2, dim)):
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
            if any(missing):
                result["missing_categories"] = missing
                # Expected information can remain positive when sample
                # curvature is nearly zero. Check the fitted likelihood too.
                h = np.cbrt(np.finfo(float).eps)*np.maximum(1., np.abs(center))
                grad = likelihood(center)[1]
                columns = []
                for j, step in enumerate(np.diag(h)):
                    right = likelihood(center+step)[1]
                    if center[j]-h[j] < bounds[0][j]:
                        columns.append((right-grad)/h[j])
                    else:
                        columns.append((right-likelihood(center-step)[1])/(2*h[j]))
                observed = np.array(columns)
                curvature = (observed+observed.T)/2
                if np.linalg.eigvalsh(curvature)[0] <= 0 or np.linalg.cond(curvature) > 1e12:
                    raise ArithmeticError("weak_information")
        details = []
        for i, n in enumerate(totals):
            fits = []
            for point in points:
                theta = point[:2*dim].reshape(2, dim)[i]
                p = _patterns(theta)[0]
                if n*np.max(np.abs(p-_patterns(theta, 2)[0])) > 1e-5:
                    raise ArithmeticError("integration_failure")
                if not fits:
                    fitted = p
                fits.append(dict(location=float(theta[0]), sd=math.sqrt(theta[1]),
                                 step=float(theta[2])))
                if centered:
                    fits[-1]["severities"] = (float(theta[3]), -float(theta[3]))
            y = tables[i]
            details.append(dict(n=int(n), status="estimated", missing_categories=missing[i], **fits[0],
                                middle_pairs=int(y[1, 1]), opposite_pairs=int(y[0, 2]+y[2, 0]),
                                variance_boundary=any(f["sd"] < 1e-4 for f in fits),
                                at_lower=fits[1], at_upper=fits[2]))
            if common is None:
                details[-1]["response_fit"] = _response_fit(
                    y, fitted, centered, details[-1]["variance_boundary"])
        return dict(status="estimated", **result, details=details,
                    variance_boundary=any(row["variance_boundary"] for row in details))
    except np.linalg.LinAlgError:
        return dict(status="weak_information", **extra)
    except ArithmeticError as exc:
        return dict(status=str(exc), **extra)
