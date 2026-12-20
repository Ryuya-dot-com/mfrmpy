"""Separation and numerical checks for paired conditional prompt contrasts."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from scipy.special import expit

from ._core.design_rank import MAX_DENSE_CELLS, RowSpace


class _Uncertain(ArithmeticError):
    """An LP or its numerical certificate did not establish the requested result."""


def slope_estimable(space, target):
    """Test a zero-sum slope difference in a three-column-per-rater design."""
    if not space.available:
        return None
    # A common shift of all intercepts, or of either set of slopes, is
    # exactly null. At maximal rank these span the entire null space.
    # Avoid testing a noisy SVD rotation against these three known zeros.
    if space.rank == len(target) - 3:
        return True
    return space.contains(target)


def _lp(objective, constraints, bounds, tolerance):
    fit = linprog(objective, A_ub=constraints, b_ub=np.zeros(constraints.shape[0]),
                  bounds=bounds, method="highs",
                  options={"primal_feasibility_tolerance": tolerance,
                           "dual_feasibility_tolerance": tolerance})
    if not fit.success or not np.isfinite(fit.x).all():
        raise _Uncertain
    return fit


def _retained(z, full, tolerance):
    """Return the rows forced to zero in every recession direction.

    Maximize sum(u) with 0 <= u <= 1 and z @ v >= u. Adding feasible
    directions and scaling makes every attainable strict margin at least
    one simultaneously. Dual weights certify the remaining margins are zero.
    """
    n, p = z.shape
    constraints = sparse.hstack((-z, sparse.eye(n, format="csr")), format="csr")
    solution = _lp(np.r_[np.zeros(p), -np.ones(n)], constraints,
                   [(None, None)] * p + [(0., 1.)] * n, tolerance)
    u = solution.x[p:]
    keep = u < .5
    margins = z @ solution.x[:p]
    dual = -np.asarray(solution.ineqlin.marginals)
    if (not np.isfinite(margins).all() or not np.isfinite(dual).all()
            or np.any(np.abs(u - (~keep)) > 1.e-7)
            or np.any(margins[~keep] < 1 - 1.e-7)
            or np.any(np.abs(margins[keep]) > 1.e-7)
            or np.any(dual[keep] < 1 - 1.e-7)
            or np.any(np.abs(z[keep].T @ dual[keep]) > 1.e-7)):
        raise _Uncertain
    face = full if keep.all() else RowSpace(z[keep])
    if keep.any():
        # A tiny raw dual residual can hide a missing direction when columns
        # are nearly proportional. Project the weights onto the left null
        # space in orthogonal coordinates and require a strictly positive
        # balance there as well. Independent rows cannot balance at all.
        if not face.available or face.rank >= keep.sum():
            raise _Uncertain
        rows = z[keep]
        q, _ = np.linalg.qr(rows[:, face.active] @ face.basis.T, mode="reduced")
        weights = dual[keep] - q @ (q.T @ dual[keep])
        if (not np.isfinite(weights).all() or np.any(weights < .5)
                or np.any(np.abs(rows.T @ weights) > 1.e-7)):
            raise _Uncertain
        if not keep.all():
            # The margins must still be strictly positive after imposing
            # zero change on all the rows kept for the conditional fit.
            direction = face.residual(solution.x[:p])
            change = z[~keep] @ direction
            if not np.isfinite(change).all() or np.any(change < .5):
                raise _Uncertain
    return keep, face


def _movement(z, target, tolerance):
    """Find which signs are possible along separating rays, not a fitted sign."""
    possible = []
    for sign in (1, -1):
        fit = _lp(-sign * target, -z, (-1., 1.), tolerance)
        gain = -fit.fun
        if (not np.isfinite(gain) or np.min(z @ fit.x) < -1.e-7 or gain < -1.e-9
                or 1.e-9 < gain <= 1.e-7):
            raise _Uncertain
        possible.append(gain > 1.e-7)
    if not any(possible):
        raise _Uncertain
    if all(possible):
        return "both"
    return "increase" if possible[0] else "decrease"


def _loss_score_info(x, beta):
    eta = x @ beta
    residual = expit(-eta)
    loss = np.logaddexp(0., -eta).sum()
    score = x.T @ residual
    info = x.T @ (x * (residual * expit(eta))[:, None])
    return loss, score, info


@dataclass
class _Fit:
    basis: np.ndarray
    beta: np.ndarray
    loss: float
    score: float
    information: np.ndarray
    iterations: int

    def curvature(self, target):
        weight = self.basis @ target
        variance = weight @ np.linalg.solve(self.information, weight)
        if not np.isfinite(variance) or variance <= 0:
            raise FloatingPointError
        return 1. / variance


def _fit(z, space, max_iter):
    """Use the identified coordinates of the retained rows only."""
    basis = np.zeros((space.rank, z.shape[1]))
    basis[:, space.active] = space.basis
    x = z @ basis.T
    beta = np.zeros(space.rank)
    for iteration in range(max_iter + 1):
        loss, score, info = _loss_score_info(x, beta)
        step = np.linalg.solve(info, score)
        if not np.isfinite(step).all() or not np.isfinite(loss):
            raise FloatingPointError
        error = np.max(np.abs(score))
        if error <= 1.e-8 and np.max(np.abs(step)) <= 1.e-7:
            np.linalg.cholesky(info)
            return _Fit(basis, basis.T @ beta, float(loss), float(error), info, iteration)
        if iteration == max_iter:
            break
        scale = min(1., 2. / np.max(np.abs(step)))
        for _ in range(32):
            candidate = beta + scale * step
            new_loss = np.logaddexp(0., -(x @ candidate)).sum()
            if new_loss <= loss - 1.e-4 * scale * (score @ step) + 8 * np.spacing(loss):
                beta = candidate
                break
            scale *= .5
        else:
            return None
    return None


@dataclass
class _Diagnostic:
    separation: str
    targets: list[dict]
    retained: np.ndarray | None = None
    fit: _Fit | None = None


def diagnose(design, gaps, targets, spans, *, tolerance=1.e-9, floor=1.e-6, max_iter=80):
    """Diagnose the joint model and each requested slope separately."""
    checks = [dict(target=label, estimable=None, invariant=None, direction=None,
                   information=None, status="not_evaluated") for label in ("between", "within")]
    result = _Diagnostic("not_evaluated", checks)
    n, p = design.shape
    if not n:
        result.separation = "no_comparisons"
        for row in checks:
            row.update(estimable=False, status="no_comparisons")
        return result
    if n * p > MAX_DENSE_CELLS:
        return result

    try:
        # RowSpace canonicalizes sparse storage in place. Keep the original
        # rows intact for the signed gap likelihood and its certificates.
        full = RowSpace(design.copy())
        for row, target in zip(checks, targets):
            row["estimable"] = slope_estimable(full, target)
            row["status"] = "undetermined" if row["estimable"] else "not_estimable"
        signed = design.multiply(np.sign(gaps)[:, None]).tocsr()
        keep, retained = _retained(signed, full, tolerance)
    except (_Uncertain, np.linalg.LinAlgError, FloatingPointError):
        result.separation = "undetermined"
        return result

    result.retained = keep
    result.separation = "overlap" if keep.all() else "quasi_complete" if keep.any() else "complete"
    fixed = []
    for row, target, span in zip(checks, targets, spans):
        if not row["estimable"]:
            continue
        if slope_estimable(retained, target):
            row.update(invariant=True, direction="none")
            fixed.append((row, target * span))
        else:
            try:
                direction = _movement(signed, target, tolerance)
            except _Uncertain:
                continue
            row.update(status="separated", invariant=False, direction=direction)
    if not fixed:
        return result

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            z = design[keep].multiply(gaps[keep, None])
            result.fit = _fit(z, retained, max_iter)
    except (np.linalg.LinAlgError, FloatingPointError):
        for row, _ in fixed:
            row["status"] = "numerical_failure"
        return result
    for row, change in fixed:
        if result.fit is None:
            row["status"] = "nonconvergence"
            continue
        try:
            info = result.fit.curvature(change)
        except (np.linalg.LinAlgError, FloatingPointError):
            row["status"] = "numerical_failure"
            continue
        row["information"] = float(info)
        if info <= floor:
            row["status"] = "weak_curvature"
        else:
            row["status"] = "finite" if keep.all() else "finite_limit"
    return result
