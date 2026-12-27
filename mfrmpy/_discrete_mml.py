"""Fixed-support marginal likelihood diagnostics for calibrated task totals."""
from collections.abc import Sequence

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.special import rel_entr, softmax

from ._calibrated_score import kernel
from ._paired import _number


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
    initial = softmax(-.5*(x/start)**2) if start else np.full(len(x), 1/len(x))

    def loss(w):
        q = np.maximum(a@w, 1e-200)
        return float(-y@np.log(q)), -a.T@(y/q)

    fit = minimize(loss, initial, jac=True, method="SLSQP",
                   bounds=[(0., 1.)]*len(x), constraints={
                       "type": "eq", "fun": lambda w: w.sum()-1,
                       "jac": lambda w: np.ones_like(w)},
                   options=dict(ftol=1e-13, maxiter=maxiter))
    w = np.maximum(fit.x, 0.)
    if not np.isfinite(w).all() or not w.sum() or (p@w <= 0).any():
        return dict(converged=False, iterations=int(fit.nit))
    w /= w.sum()
    gap = max(0., float(np.max(p.T@(y/(p@w)))-1))
    return dict(converged=bool(fit.success and gap <= 1e-6),
                iterations=int(fit.nit), gap_per_person=gap,
                mean=float(w@x), weights=w.tolist(),
                kl=float(rel_entr(y, p@w).sum()))


def _extrema(x, p, predicted):
    # The likelihood only depends on the probabilities of observed totals.
    # Equality on all other rows would impose unwarranted constraints.
    a = np.vstack([np.ones(len(x)), p])
    b = np.r_[1., predicted]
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


def _fit(counts, p, x, maxiter):
    keep = counts > 0
    y, a = counts[keep]/counts.sum(), p[keep]
    runs = {name: _run(y, a, x, sd, maxiter)
            for name, sd in (("normal", 1.), ("wide", 2.), ("uniform", 0.))}
    valid = [k for k in runs if runs[k]["converged"]]
    result = dict(runs=runs, n=int(counts.sum()), same_fit_mean_range=None,
                  all_converged=len(valid) == len(runs))
    if not valid:
        return dict(result, status="unconverged")
    key = min(valid, key=lambda k: runs[k]["kl"])
    best = runs[key]
    law = p@best["weights"]
    endpoints = _extrema(x, a, law[keep])
    result.update(selected_start=key, fitted_totals=law.tolist(),
                  deviance=max(0., float(2*counts.sum()*best["kl"])),
                  same_fit_mean_range=endpoints)
    if (endpoints is None or not endpoints[0]-1e-6 <= best["mean"] <= endpoints[1]+1e-6):
        return dict(result, status="range_unresolved", same_fit_mean_range=None)
    return dict(result, status="fitted" if result["all_converged"] else "partial_convergence")


def sensitivity(tables, names, tasks, nodes, maxiter):
    fits = []
    for grid in nodes:
        x = np.array(grid)
        p = kernel(tasks, x).T
        groups = [_fit(y, p, x, maxiter) for y in tables]
        a, b = (g["same_fit_mean_range"] for g in groups)
        contrasts = None
        if a is not None and b is not None:
            contrasts = (a[0]-b[1], a[1]-b[0])
        fits.append(dict(nodes=grid, groups=dict(zip(names, groups)),
                         same_fit_difference_range=contrasts,
                         all_converged=all(g["all_converged"] for g in groups)))
    return fits
