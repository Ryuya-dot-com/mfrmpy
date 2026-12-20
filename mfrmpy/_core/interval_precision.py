"""Same-fit checks for requested MML contrasts, without changing the reported fit."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from . import contrast_intervals, mml_estimated_sd_review, mml_fixed_sd_review
from . import numerical_qualification


def _close(estimate, half_width, change):
    # For V = (LL')^-1 the spectral norm of L'(V_fine - V)L bounds
    # |d' V_fine d / (d' V d) - 1| for every nonzero contrast d.
    # Zero cannot switch sides outside this envelope at a fixed estimate.
    if not (0 <= change < 1 and half_width > 0):
        return True
    return (np.nextafter(half_width * np.sqrt(1-change), -np.inf) <= abs(estimate)
            <= np.nextafter(half_width * np.sqrt(1+change), np.inf))


def _finer_covariance(result, review):
    cached = review.get("fixed_comparison")
    if cached:
        return np.linalg.inv(np.asarray(cached["fine"]["information"]))
    estimated = result["config"].get("estimate_population_sd")
    if estimated:
        prepared = mml_estimated_sd_review.prepare_estimated_sd_check(result)
        evaluate = mml_estimated_sd_review.evaluate_estimated_sd_quadrature_check
    else:
        prepared = mml_fixed_sd_review.prepare_fixed_sd_check(result)
        evaluate = mml_fixed_sd_review.evaluate_fixed_sd_quadrature_check
    fine = evaluate(prepared, comparison_points=review["points"][1])["comparison"]["rows"][1]
    covariance = fine["information_review"]["covariance"]
    if covariance is None or fine["points"] != review["points"][1]:
        raise ValueError("Finer covariance unavailable")
    # Invert the full information first, then omit the log-SD coordinate.
    p = len(prepared["coordinates"])
    return np.asarray(covariance)[:p, :p]


def check(result, settings, entry, cache):
    """Save only comparisons requiring closer inspection. Never run on display."""
    if result["config"]["method"] != "MML" or not (settings.get("difference") or settings.get("contrasts")):
        return []
    if entry["status"] == "computed":
        record = entry["record"]
        rows = record["table"] if "contrasts" in settings else record["table"][-1:]
        directions = {row["Target"]: direction for row, direction in
                      zip(record["table"], record["target_jacobian"], strict=True)}
        checks = record["checks"]
        orders = [r["points"] for r in record["calculations"]]
    elif entry["status"] == "derived":
        review = numerical_qualification.valid_record(result)
        if not review or not review["passed"]:
            return []
        directions = {}
        rows = contrast_intervals._mml_rows(result, settings, directions=directions)
        checks, orders = review["checks"], review["points"]
    else:
        return []
    change = next((r["value"] for r in checks if r["check"] == "full_covariance_change"), None)
    if change is None:
        return []
    z = (norm.ppf((1+settings["level"])/2) if entry["status"] == "computed"
         else norm.isf((1-settings["level"])/2))
    flagged = []
    for row in rows:
        if row["Lower"] is None or not np.isfinite(row["Lower"]):
            continue
        if not _close(row["Estimate"], z*row["SE"], change):
            continue
        item = dict(target=row["Target"], orders=orders, lower=None, upper=None)
        try:
            if entry["status"] == "computed":
                d = np.asarray(directions[row["Target"]])
                h = np.asarray(record["calculations"][1]["information"])
                variance = d @ np.linalg.solve(h, d)
            else:
                if "cov" not in cache:
                    # Remember failed checks too, so a batch never repeats a failed solve.
                    cache["cov"] = None
                    cache["cov"] = _finer_covariance(result, review)
                if cache["cov"] is None:
                    flagged.append(item)
                    continue
                d = directions[row["Target"]]
                variance = d @ cache["cov"] @ d
            if np.isfinite(variance) and variance > 0:
                radius = z*np.sqrt(variance)
                lo, hi = float(row["Estimate"]-radius), float(row["Estimate"]+radius)
                if (row["Lower"] <= 0 <= row["Upper"]) == (lo <= 0 <= hi):
                    continue
                item.update(lower=lo, upper=hi)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            # An inconclusive extra check cannot invalidate the original evidence.
            pass
        flagged.append(item)
    return flagged


def validate_notices(cfg, entry):
    """Validate optional evidence without numerical integration on archive load."""
    from .project import ProjectError

    items = entry["precision_notices"]
    settings = entry["settings"]
    pair = settings.get("difference")
    if (cfg["method"] != "MML" or not isinstance(items, list)
            or (items and entry["status"] not in {"computed", "derived"})
            or (pair and (not isinstance(pair, (tuple, list)) or len(pair) != 2
                          or not all(isinstance(x, str) for x in pair)))):
        raise ProjectError("Invalid interval precision record")
    targets = {" − ".join(pair)} if pair else set(settings.get("contrasts", {}))
    q = cfg["quad_points"]
    for item in items:
        if (not isinstance(item, dict) or not isinstance(item.get("target"), str)
                or item["target"] not in targets or item.get("orders") != [q, 2*q-1]
                or not {"lower", "upper"} <= item.keys()):
            raise ProjectError("Invalid interval precision target or quadrature orders")
        targets.remove(item["target"])
        lo, hi = item["lower"], item["upper"]
        if lo is None and hi is None:
            continue
        if not (all(isinstance(x, float) and np.isfinite(x) for x in (lo, hi)) and lo < hi):
            raise ProjectError("Invalid interval precision limits")


def notices(result, entry, table):
    """Respect current holds. Earlier archives lack a directional check."""
    settings = entry["settings"]
    if ("CIEligible" not in table or result["config"]["method"] != "MML"
            or not (settings.get("difference") or settings.get("contrasts"))):
        return
    requested = table.tail(1) if settings.get("difference") else table
    visible = requested.loc[requested.CIEligible]
    if visible.empty:
        return
    if "precision_notices" in entry:
        targets = set(visible.Target)
        for item in entry["precision_notices"]:
            if item["target"] in targets:
                yield item
        return
    # Never assert that an actual switch occurred from the bound alone.
    record = entry.get("record") or numerical_qualification.valid_record(result) or {}
    change = next((r["value"] for r in record.get("checks", [])
                   if r["check"] == "full_covariance_change"), None)
    if change is not None:
        for row in visible.itertuples():
            if _close(row.Estimate, (row.Upper-row.Lower)/2, change):
                yield dict(target=row.Target, lower=None, upper=None)


def warning(item, *, detail=False):
    if item["lower"] is None:
        return "Zero is near an interval limit. The finer numerical check was unavailable."
    text = "Whether the interval includes zero depends on numerical precision."
    if detail:
        first, second = item["orders"]
        text += (f" At the same estimate, increasing quadrature from {first} to {second} points "
                 f"gives [{item['lower']:.6g}, {item['upper']:.6g}].")
    return text
