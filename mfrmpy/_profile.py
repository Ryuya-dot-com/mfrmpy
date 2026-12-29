"""Profile a scalar linear contrast in a smooth likelihood with box constraints."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtri


def critical(level):
    return float(-ndtri((1-level)/2))


def _solve(fun, start, transform, bounds, direction=None, cutoff=None):
    # Work in approximately unit-information coordinates. Constraints on
    # original parameters (including zero variance) stay linear.
    low, high = bounds
    cached = None

    def evaluate(z):
        nonlocal cached
        if cached is None or not np.array_equal(z, cached[0]):
            x = np.clip(start + transform @ z, low, high)
            value, grad = fun(x)[:2]
            cached = z.copy(), value, grad @ transform
        return cached[1:]

    constraints = [dict(type="ineq", fun=lambda z: np.r_[start-low+transform@z,
                                                         high-start-transform@z],
                        jac=lambda z: np.vstack((transform, -transform)))]
    objective = evaluate
    initial = np.zeros_like(start)
    if direction is not None:
        slope = direction @ transform
        slope /= np.linalg.norm(slope)
        objective = lambda z: (-slope @ z, -slope)
        constraints.append(dict(type="ineq", fun=lambda z: cutoff-evaluate(z)[0],
                                jac=lambda z: -evaluate(z)[1]))
    fit = minimize(objective, initial, jac=True, method="SLSQP", constraints=constraints,
                   options=dict(ftol=1e-9, maxiter=120))
    if fit.status == 9 and direction is not None:
        # At large N the likelihood constraint can fluctuate by a few
        # billionths around the cutoff. Restart there, retaining the same
        # likelihood and projected-score checks below.
        fit = minimize(objective, fit.x, jac=True, method="SLSQP", constraints=constraints,
                       options=dict(ftol=1e-8, maxiter=30))
    x = np.clip(start + transform @ fit.x, low, high)
    loss, gradient, info = fun(x)
    # Verify stationarity in the original coordinates. A variance on its
    # lower face needs a one-sided score check, including at the endpoints.
    if (not np.isfinite(loss) or not np.isfinite(gradient).all() or
            np.any(x >= high-1e-7) or np.any((low != 0) & (x <= low+1e-7))):
        raise ArithmeticError("parameter_boundary")
    if direction is not None:
        multiplier = (gradient @ direction)/(direction @ direction)
        if multiplier <= 0 or abs(loss-cutoff) > 2e-6:
            raise ArithmeticError("profile_failure")
        gradient = gradient - multiplier*direction
    gradient = np.where(x <= low+1e-9, np.minimum(gradient, 0), gradient)
    if (not fit.success and fit.status != 8) or np.linalg.norm(gradient @ transform) > 3e-4:
        raise ArithmeticError("score_failure")
    if not np.isfinite(info).all() or np.linalg.cond(info) > 1e12:
        raise ArithmeticError("weak_information")
    return x, loss, info


def profile(fun, start, bounds, contrast, level, *, refine=False):
    """Extrema on the LR region. All nuisance coordinates vary on each side."""
    def whitening(info):
        return np.linalg.inv(np.linalg.cholesky(info)).T

    center, loss, info = _solve(fun, start, whitening(fun(start)[2]), bounds)
    if refine:
        # The conditional likelihood is convex with an exact Hessian.
        # A tiny objective change can leave several micro-logits of error.
        # Check the Newton step and keep the original boundary guards.
        for _ in range(4):
            gradient = fun(center)[1]
            step = np.linalg.solve(info, gradient)
            if np.linalg.norm(step, ord=np.inf) < 1e-10:
                break
            trial = center - step
            if np.any(trial <= bounds[0]+1e-7) or np.any(trial >= bounds[1]-1e-7):
                raise ArithmeticError("parameter_boundary")
            value, next_score, curvature = fun(trial)
            if (not np.isfinite(value) or value > loss + 64*np.spacing(max(1., abs(loss)))
                    or not np.isfinite(next_score).all() or not np.isfinite(curvature).all()
                    or np.linalg.cond(curvature) > 1e12):
                raise ArithmeticError("score_failure")
            center, loss, info = trial, value, curvature
        else:
            raise ArithmeticError("score_failure")
    transform = whitening(info)
    cutoff = loss + .5*critical(level)**2
    ends = [_solve(fun, center, transform, bounds, sign*contrast, cutoff)[0]
            for sign in (-1, 1)]
    values = [float(contrast @ x) for x in (center, *ends)]
    if not values[1] < values[0] < values[2]:
        raise ArithmeticError("profile_failure")
    return dict(zip(("estimate", "lower", "upper"), values, strict=True),
                expected_information_se=float(np.linalg.norm(contrast @ transform))), [center, *ends]
