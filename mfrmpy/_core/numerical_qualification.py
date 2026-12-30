"""Retained numerical evidence for ordinary MML uncertainty outputs.

Fixed-SD fits use the fixed-SD same-point review; ordinary estimated-SD
fits use the estimated-SD review, whose joint gradient/information cover
the log-SD coordinate.

This is a same-point sensitivity check, not an integration error bound or a
coverage certificate. Displaying a saved result never runs it implicitly.
"""
import numpy as np
from scipy import sparse

from . import anchor_prediction, engine, jmle_boundary, mml_estimated_sd_review as estimated_review, mml_fixed_sd_review as review, mml_joint, output_qualification, structural_intervals


REASON = "stat.mml.general_numerical_review_unavailable"


def fit_auto(data, settings, progress):
    """Refit only for sensitivity to the rule, within the reviewed GH range."""
    attempts = []
    q = settings["quad_points"]
    while True:
        progress("estimating")
        result = engine.mfrm_estimate(data=data, **dict(settings, quad_points=q))
        progress("numerical_review")
        record = compute(result, retain_fixed=True)
        checks = {row["check"]: row for row in record["checks"]}
        failed = {key for key, row in checks.items() if not row["passed"]}
        fine = 2*q-1
        sensitivity = {"quadrature_score_shift", "full_covariance_change", "posterior_mean_change",
                       "posterior_sd_change", f"GH{fine}:scaled_gradient", f"GH{fine}:population_sd_stationarity"}
        if settings.get("adaptive_quadrature"):
            # The moving-rule optimizer and the integrated score can disagree.
            # For estimated SD, a changing covariance or a stationarity check
            # that passes only on the finer rule also indicates order sensitivity.
            scores = ("scaled_gradient", "population_sd_stationarity")
            changed = settings.get("estimate_population_sd") and (
                "full_covariance_change" in failed or any(
                    f"GH{q}:{key}" in failed and checks.get(f"GH{fine}:{key}", {}).get("passed")
                    for key in scores))
            if "quadrature_score_shift" in failed or changed:
                sensitivity.update(f"GH{q}:{key}" for key in scores)
        refine = bool(failed) and failed <= sensitivity
        retry = refine and fine <= mml_joint.MAX_REVIEW_ORDER
        passed = record["passed"] or record.get("anchor_prediction", False)
        attempts.append(dict(
            Rule="adaptive" if settings.get("adaptive_quadrature") else "fixed",
            Points=q, ComparisonPoints=fine if record.get("points") else None,
            Passed=passed, Action="refit" if retry else ("accepted" if passed else "stopped"),
            ScoreShift=checks.get("quadrature_score_shift", {}).get("value"),
            CovarianceChange=checks.get("full_covariance_change", {}).get("value"),
            PosteriorMeanChange=checks.get("posterior_mean_change", {}).get("value"),
            PosteriorSDChange=checks.get("posterior_sd_change", {}).get("value"),
            Reason=record["reason"] + ("; order_limit" if refine and not retry else "")))
        if not retry:
            record.pop("record_hash")
            record["attempts"] = attempts
            record["record_hash"] = engine.stable_json_fingerprint(record, 64)
            result["numerical_review"] = record
            return result
        q = fine


def _identity(result):
    return engine.stable_json_fingerprint(dict(
        config=result["config"], data=result["prep"]["data"],
        coordinates=result["opt"].x, objective=result["opt"].fun,
        params=result["params"], success=result["opt"].success), 64)


def compute(result, *, retain_fixed=False):
    """Check the returned fit without changing its model or point estimates."""
    record = dict(version=1, identity=_identity(result), passed=False,
                  covariance=None, information=None, checks=[],
                  continuous_reference_checked=False, coverage_qualified=False)
    try:
        config = result["config"]
        if anchor_prediction.anchored(config):
            rows, checks = anchor_prediction.assess(result)
            checks.extend(_posterior_checks(rows, record))
            # Never release general SEs or intervals from a conditional prediction check.
            record.update(anchor_prediction=all(r["passed"] for r in checks),
                          points=[r["points"] for r in rows], checks=checks,
                          reason="; ".join(r["check"] for r in checks if not r["passed"])
                                 or "Predictions conditional on fixed anchors only")
            record["record_hash"] = engine.stable_json_fingerprint(record, 64)
            return record
        if config.get("estimate_population_sd") and config.get("mml_engine") != "joint":
            return _compute_estimated_sd(result, record)
        prepared = review.prepare_fixed_sd_check(result)
        q = prepared["config"]["quad_points"]
        evaluated = review.evaluate_fixed_sd_quadrature_check(prepared, comparison_points=2*q-1)
        rows = evaluated["comparison"]["rows"]
        checks, covariance = structural_intervals._assess(dict(
            boundary=evaluated["structural_boundary"], calculations=rows,
            coordinates=prepared["coordinates"], optimizer_success=bool(result["opt"].success)))
        boundary = evaluated["structural_boundary"]
        if boundary["no_finite_mle_certified"] or 0 < boundary["structural_design_rank"] < len(prepared["coordinates"]):
            # Only for profiles independently verified by Locations.supports.
            # Never substitute this evidence for full-model uncertainty.
            record["profile_checks"] = _projected_checks(
                rows, boundary, prepared["coordinates"], bool(result["opt"].success), prepared["problem"])
        checks.extend(_posterior_checks(rows, record))
        passed = all(row["passed"] for row in checks)
        record.update(passed=passed, checks=checks,
                      covariance=covariance.tolist() if passed else None,
                      information=rows[0]["information"] if passed else None,
                      points=[q, 2*q-1],
                      reason="; ".join(row["check"] for row in checks if not row["passed"]))
        if retain_fixed and passed:
            # Keep just the additional evidence for a later fixed-SD contrast.
            # The primary information is already in the record above.
            record["fixed_comparison"] = dict(
                input_id=prepared["input_id"], boundary=evaluated["structural_boundary"],
                raw_nll=rows[0]["raw_nll"], gradient=rows[0]["gradient"],
                fine={k: rows[1][k] for k in ("points", "raw_nll", "gradient", "information")})
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        record["reason"] = str(exc)
    record["record_hash"] = engine.stable_json_fingerprint(record, 64)
    return record


def _invariant_basis(problem):
    """Span the targets orthogonal to all separation and alias directions in free coordinates."""
    present = np.asarray(problem.counts.sum(axis=0)).reshape(-1, len(problem.k)) > 0
    cell, observed = np.nonzero(present)
    loss = problem.design[cell] - problem.design[cell, observed, None, :]
    loss = np.unique(loss.reshape(-1, problem.linear_d), axis=0)
    space = jmle_boundary._invariant_space(
        sparse.csr_matrix(loss), sparse.csr_matrix((0, problem.linear_d)), 0)
    if space is None or not space.available or not 0 < space.rank < problem.linear_d:
        return None
    basis = np.zeros((problem.linear_d, space.rank))
    basis[space.active] = space.basis.T
    return basis


def _projected_checks(rows, boundary, coordinates, success, problem):
    rank = boundary["structural_design_rank"]
    info = np.asarray(rows[0]["information"])
    if info.ndim != 2 or not np.isfinite(info).all():
        return []
    if boundary["no_finite_mle_certified"]:
        # At the limit, both the score and curvature vanish off the face.
        # Require negligible discarded components at BOTH quadrature orders.
        basis = _invariant_basis(problem)
        if basis is None or basis.shape[1] >= rank:
            return []
        tol = 1e-8
    else:
        values, vectors = np.linalg.eigh(info)
        tol = np.finfo(float).eps * max(abs(values)) * len(values) * 64
        if values[-rank] <= tol or max(abs(values[:-rank])) > tol:
            return []
        basis = vectors[:, -rank:]
    reduced = []
    for row in rows:
        h, g = np.asarray(row["information"]), np.asarray(row["gradient"])
        if (h.shape != info.shape or not np.allclose(basis @ (basis.T @ h), h, rtol=0, atol=tol)
                or not np.allclose(basis @ (basis.T @ g), g, rtol=0, atol=1e-8)):
            return []
        reduced.append(dict(points=row["points"], information=basis.T @ h @ basis,
                            gradient=basis.T @ g))
    checks, _ = structural_intervals._assess(dict(
        calculations=reduced, coordinates=basis.T @ coordinates,
        optimizer_success=success, boundary=boundary))
    return [row for row in checks if row["check"].startswith("GH") or row["check"] == "quadrature_score_shift"]


def prediction_hold(result, joint=None):
    """Check the point used by a conditional prediction, independently of posterior SD and SE."""
    cfg = result["config"]
    if cfg["method"] != "MML":
        return ""
    record = joint if joint is not None else valid_record(result) or {}
    points = ([row["points"] for row in joint["calculations"]] if joint is not None
              else record.get("points", ()))
    checks = {row["check"]: row["passed"] for row in record.get("checks", ())}
    if checks.get("structural_identification") is False or checks.get("structural_boundary") is False:
        checks.update({row["check"]: row["passed"] for row in record.get("profile_checks", ())})
    required = ["optimizer_termination", "quadrature_score_shift"]
    for q in points:
        required.extend([f"GH{q}:positive_information", f"GH{q}:inverse_residual", f"GH{q}:scaled_gradient"])
        if cfg.get("estimate_population_sd"):
            required.append(f"GH{q}:population_sd_stationarity")
    failures = [name for name in required if checks.get(name) is not True]
    if len(points) != 2 or failures:
        return ("Conditional probabilities withheld. Refit with verified MML stationarity and "
                "quadrature stability. Missing or failed checks: " + ", ".join(failures or ["two orders"]))
    return ""


def _posterior_checks(rows, record):
    # Posterior scores feed ordinary fit, agreement and person precision.
    # Their stability is not implied by stability of marginal information.
    checks = []
    sd = np.asarray(rows[0]["posterior_sd"])
    fine_sd = np.asarray(rows[1]["posterior_sd"])
    eap_shift = np.abs(np.asarray(rows[1]["eap"])-rows[0]["eap"])
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        mean_change = eap_shift / np.maximum(sd, np.finfo(float).tiny)
        sd_change = np.abs(fine_sd/sd-1)
    # Both same-point evaluators return the retained prep["levels"]["Person"]
    # order. Keep the individual decision inside the fingerprinted review record.
    record["eap_stable"] = (np.isfinite(mean_change) & (sd > 0) & (mean_change <= .01)).tolist()
    for name, values in (("posterior_mean_change", mean_change), ("posterior_sd_change", sd_change)):
        value = float(np.max(values))
        checks.append(dict(check=name, passed=bool(np.isfinite(value) and value <= .01),
                           value=value, limit=.01))
    return checks


def _compute_estimated_sd(result, record):
    """Same-point review for ordinary estimated-SD MML fits.

    The assess step runs on the full joint (structural + log-SD) gradient and
    information, so doubled-order quadrature comparison and stationarity
    cover the SD coordinate. The covariance retained for general tables is
    the structural block of the full inverse -- the nuisance-adjusted
    structural covariance -- while the joint matrices and the SD's own
    same-point standard error stay in the record for audit.
    """
    try:
        if output_qualification.estimated_sd_at_bound(result["config"]):
            raise ValueError(output_qualification.MML_SD_BOUND_HOLD_REASON)
        prepared = estimated_review.prepare_estimated_sd_check(result)
        q = prepared["config"]["quad_points"]
        evaluated = estimated_review.evaluate_estimated_sd_quadrature_check(
            prepared, comparison_points=2*q-1)
        rows = evaluated["comparison"]["rows"]
        checks, joint_covariance = estimated_review.assess(dict(
            boundary=evaluated["structural_boundary"], calculations=rows,
            coordinates=prepared["coordinates"], optimizer_success=bool(result["opt"].success)))
        checks.extend(_posterior_checks(rows, record))
        passed = all(row["passed"] for row in checks)
        p = len(prepared["coordinates"])
        sigma = float(prepared["estimated_sd"])
        record.update(
            passed=passed, checks=checks,
            covariance=(joint_covariance[:p, :p].tolist()
                        if passed and joint_covariance is not None else None),
            information=(np.asarray(rows[0]["information"])[:p, :p].tolist()
                         if passed else None),
            joint_covariance=(joint_covariance.tolist()
                              if passed and joint_covariance is not None else None),
            joint_information=rows[0]["information"] if passed else None,
            population_sd=dict(
                estimate=sigma, mode="estimated",
                se=(float(sigma * np.sqrt(joint_covariance[-1, -1]))
                    if passed and joint_covariance is not None else None),
                se_basis=("same-point joint observed information (log-SD coordinate); "
                          "not a coverage certificate")),
            points=[q, 2*q-1],
            reason="; ".join(row["check"] for row in checks if not row["passed"]))
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        record["reason"] = str(exc)
    record["record_hash"] = engine.stable_json_fingerprint(record, 64)
    return record


def retained_record(result):
    """Validate the historical evidence independently of current reporting rules."""
    record = result.get("numerical_review")
    if not isinstance(record, dict) or record.get("version") != 1:
        return None
    body = {k: v for k, v in record.items() if k != "record_hash"}
    if record.get("record_hash") != engine.stable_json_fingerprint(body, 64):
        return None
    if record.get("identity") != _identity(result):
        return None
    return record


def valid_record(result):
    """An older passing check at an SD limit cannot supply covariance today."""
    record = retained_record(result)
    if record and record.get("passed") and output_qualification.estimated_sd_at_bound(result["config"]):
        return None
    return record


def unverified_people(result):
    """Identify unavailable EAPs even when the review failed for several reasons."""
    labels = list(map(str, result["prep"]["levels"]["Person"]))
    record = valid_record(result) or {}
    if not output_qualification.optimizer_termination_established(result):
        return set(labels)
    # Two coarse grids can agree for an individual while the calibration
    # moves. Require stationarity at both orders, including fitted log SD.
    checks = {row["check"]: row["passed"] for row in record.get("checks", ())}
    orders = record.get("points", ())
    required = {"optimizer_termination", "structural_identification",
                "structural_boundary", "quadrature_score_shift"}
    for q in orders:
        required.add(f"GH{q}:scaled_gradient")
        if result["config"].get("estimate_population_sd"):
            required.add(f"GH{q}:population_sd_stationarity")
    if len(orders) != 2 or not all(checks.get(key) is True for key in required):
        return set(labels)
    stable = record.get("eap_stable")
    if stable is None:
        # Old archives recorded only the maximum. A pass certifies every
        # person, a failure cannot identify a safe subset.
        if checks.get("posterior_mean_change") is True:
            return set()
        return set(labels)
    if not isinstance(stable, list) or len(stable) != len(labels):
        return set(labels)
    return {label for label, passed in zip(labels, stable, strict=True) if passed is not True}


def block_reason(result):
    if result.get("config", {}).get("method") != "MML":
        return ""
    record = valid_record(result)
    return "" if record and record.get("passed") is True else REASON
