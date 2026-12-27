"""Fixed-support marginal likelihood diagnostics for calibrated task totals."""
from collections.abc import Sequence

import numpy as np
from scipy.optimize import brentq, linprog, minimize
from scipy.special import rel_entr, softmax

from ._calibrated_score import kernel
from ._paired import _number
from ._parallel import _decision


_TOL = 1e-6


def grids(values):
    if isinstance(values, (str, bytes)) or not isinstance(values, (Sequence, np.ndarray)):
        raise ValueError("Give a sequence of grids")
    out = []
    for grid in values:
        if not isinstance(grid, (Sequence, np.ndarray)) or isinstance(grid, (str, bytes)):
            raise ValueError("Each grid must be an ordered sequence of logits")
        x = tuple(_number(v, "node") for v in grid)
        if (not 2 <= len(x) <= 101 or x[0] < -20 or x[-1] > 20
                or np.any(np.diff(x) <= 0) or x in out):
            raise ValueError("Use distinct grids of 2 to 101 increasing nodes inside [-20, 20]")
        out.append(x)
    return out


def _run(y, p, x, start, maxiter):
    # On a simplex the difference between the optimum and the current
    # average log likelihood is bounded by the best directional derivative.
    # Scaling rows avoids underflow for rarely occupied extreme scores.
    scale = p.max(axis=1, keepdims=True)
    if scale.min() < 1e-150:
        return dict(converged=False, iterations=0, reason="extreme_response_probability")
    a = p/scale
    centered = x-(x[0]+x[-1])/2
    initial = softmax(-.5*(centered/start)**2) if start else np.full(len(x), 1/len(x))

    def loss(w):
        q = np.maximum(a@w, 1e-200)
        return float(-y@np.log(q)), -a.T@(y/q)

    if len(x) == 2:
        # Concavity makes the endpoint score signs decisive even when
        # the total change in likelihood is below a solver tolerance.
        def slope(t):
            return float(y @ ((a[:, 1]-a[:, 0])/((1-t)*a[:, 0]+t*a[:, 1])))

        success, nit = True, 0
        if slope(0.) <= 0:
            t = 0.
        elif slope(1.) >= 0:
            t = 1.
        else:
            t, root = brentq(slope, 0., 1., full_output=True, maxiter=maxiter, disp=False)
            success, nit = root.converged, root.iterations
        w = np.array([1-t, t])
    else:
        fit = minimize(loss, initial, jac=True, method="SLSQP",
                       bounds=[(0., 1.)]*len(x), constraints={
                           "type": "eq", "fun": lambda w: w.sum()-1,
                           "jac": lambda w: np.ones_like(w)},
                       options=dict(ftol=1e-13, maxiter=maxiter))
        w = np.maximum(fit.x, 0.)
        success, nit = fit.success, int(fit.nit)
    if not np.isfinite(w).all() or not w.sum() or (p@w <= 0).any():
        return dict(converged=False, iterations=nit)
    w /= w.sum()
    gap = max(0., float(np.max(p.T@(y/(p@w)))-1))
    return dict(converged=bool(success and gap <= _TOL),
                iterations=nit, gap_per_person=gap,
                mean=float(w@x), weights=w.tolist(),
                kl=float(rel_entr(y, p@w).sum()))


def _extrema(x, p, predicted):
    # The likelihood only depends on the probabilities of observed totals.
    # Equality on all other rows would impose unwarranted constraints.
    # Remove the common probability before scaling nearly saturated rows.
    a = np.vstack([np.ones(len(x)), p-p[:, :1]])
    b = np.r_[1., predicted-p[:, 0]]
    scale = np.maximum(np.max(a, axis=1), 1e-14)
    out = []
    for sign in (1, -1):
        fit = linprog(sign*x, A_eq=a/scale[:, None], b_eq=b/scale, method="highs",
                      options={"primal_feasibility_tolerance": 1e-9,
                               "dual_feasibility_tolerance": 1e-9})
        if not fit.success or np.max(np.abs(a@fit.x-b)) > 1e-8:
            return None
        out.append(float(fit.x@x))
    if out[0] > out[1]+1e-8:
        return None
    return tuple(sorted(out))


def _numerical_range(y, p, x, best):
    """Outer bounds for every solution within _TOL of the optimum.

    Let r be the ratio of a candidate probability to the fitted one.
    E_y[r-1] <= gap by the simplex tangent, E_y[log r] >= -_TOL.
    Thus each y_i*(r_i-1-log r_i) <= gap+_TOL. Use
    r-1-log r >= (r-1)^2/(2*max(1,r)) and the tangent inequality.
    """
    ratio = p/(p@best["weights"])[:, None]-1
    d = (best["gap_per_person"]+_TOL+1e-12)/y
    A = np.vstack([ratio, -ratio, -(y@ratio)])
    b = np.r_[d+np.sqrt(d*d+2*d), np.sqrt(2*d), _TOL+1e-12]
    scale = np.maximum(np.max(abs(A), axis=1), b)
    A, b = A/scale[:, None], b/scale
    limits = []
    for sign in [1, -1]:
        fit = linprog(sign*x, A_ub=A, b_ub=b, A_eq=np.ones((1, len(x))),
                      b_eq=[1.], method="highs")
        if not fit.success:
            return None
        # Any nonpositive dual multipliers give a safe lower bound
        # after minimizing the residual over the simplex.
        dual = np.minimum(fit.ineqlin.marginals, 0.)
        bound = float(dual@b + np.min(sign*x-dual@A))
        pad = 1e-10*(1+abs(dual).sum()+max(abs(x)))
        if not np.isfinite(bound+pad):
            return None
        limits.append(sign*max(min(sign*x), bound-pad))
    return tuple(limits) if limits[0] <= best["mean"] <= limits[1] else None


def _fit(counts, p, x, maxiter):
    keep = counts > 0
    y, a = counts[keep]/counts.sum(), p[keep]
    runs = {name: _run(y, a, x, sd, maxiter)
            for name, sd in (("normal", 1.), ("wide", 2.), ("uniform", 0.))}
    valid = [k for k in runs if runs[k]["converged"]]
    result = dict(runs=runs, n=int(counts.sum()), same_fit_mean_range=None, numerical_mean_range=None,
                  all_converged=len(valid) == len(runs))
    if not valid:
        return dict(result, status="unconverged")
    key = min(valid, key=lambda k: runs[k]["kl"])
    best = runs[key]
    law = p@best["weights"]
    predicted = a@best["weights"]
    endpoints = _extrema(x, a, predicted)
    result["numerical_mean_range"] = _numerical_range(y, a, x, best)
    result.update(selected_start=key, fitted_totals=law.tolist(),
                  deviance=max(0., float(2*counts.sum()*best["kl"])),
                  same_fit_mean_range=endpoints)
    if (endpoints is None or not endpoints[0]-1e-6 <= best["mean"] <= endpoints[1]+1e-6):
        return dict(result, status="range_unresolved", same_fit_mean_range=None)
    return dict(result, status="fitted" if result["all_converged"] else "partial_convergence")


def sensitivity(tables, names, tasks, nodes, maxiter, margin):
    fits = []
    for grid in nodes:
        x = np.array(grid)
        center = (x[0]+x[-1])/2
        p = kernel(tuple((b-center, t) for b, t in tasks), x-center).T
        groups = [_fit(y, p, x, maxiter) for y in tables]
        a, b = (g["same_fit_mean_range"] for g in groups)
        contrasts = None
        if a is not None and b is not None:
            contrasts = (a[0]-b[1], a[1]-b[0])
        a, b = (g["numerical_mean_range"] for g in groups)
        outer, precision = None, "unresolved"
        if a is not None and b is not None:
            outer = (a[0]-b[1], a[1]-b[0])
            if contrasts is not None and all(g["all_converged"] for g in groups):
                precision = ("margin_sensitive" if _decision(*outer, margin) == "withheld"
                             else "stable_at_margin")
        fits.append(dict(nodes=grid, groups=dict(zip(names, groups)),
                         numerical_difference_range=outer, tolerance_per_person=_TOL,
                         numerical_status=precision,
                         same_fit_difference_range=contrasts,
                         all_converged=all(g["all_converged"] for g in groups)))
    return fits
