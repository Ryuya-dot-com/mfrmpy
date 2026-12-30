"""First-order mean bias sensitivity of an unanchored RSM contrast."""

import json

import numpy as np
import pandas as pd

from . import contrast_intervals as ci


def record_lengths(data):
    counts = data.groupby("Person", observed=True).size()
    if len(counts):
        return dict(minimum=int(counts.min()), median=float(counts.median()), maximum=int(counts.max()))


def length_summary(counts):
    low, high = counts["minimum"], counts["maximum"]
    if low == high:
        return f"Ratings per person · {low} for every person."
    return f"Ratings per person · median {counts['median']:g}, range {low} to {high}."


def shift(person, design, prob, variance, cross, root):
    """Structural part of +I^-1 grad(log det I)/2 at the ordinary JMLE.

    Each alternative has a design row relative to the observed category.
    Schur projection gives the structural part of its leverage. Add the
    conditional person term before contracting the third central moment.
    """
    rows, k = prob.shape
    coords = np.zeros((rows, k+1, root.shape[1]))
    coords[:, 1:] = (design @ root - person @ ((cross @ root)/variance[:, None])).reshape(rows, k, -1)
    local = np.zeros((rows, k+1))
    local[:, 1:] = (person @ (1/np.sqrt(variance))).reshape(rows, k)
    p = np.column_stack((1-prob.sum(axis=1), prob))
    coords -= np.einsum("ij,ijk->ik", p, coords)[:, None, :]
    local -= (p*local).sum(axis=1, keepdims=True)
    leverage = np.einsum("ijk,ijk->ij", coords, coords) + local**2
    delta = .5 * root @ np.einsum("ij,ijk->k", p*leverage, coords)
    if not np.isfinite(delta).all():
        return None, "covariance_unavailable"
    return delta, ""


def _adjustments(result):
    prep, cfg = result["prep"], result["config"]
    specs = [cfg["theta_spec"], *cfg["facet_specs"].values()]
    if (cfg["model"] != "RSM" or cfg["noncenter_facet"] != "Person"
            or cfg.get("interaction_specs") or cfg.get("facet_regularization_enabled")
            or any(any(s["groups"]) or np.isfinite(s["anchors"]).any() for s in specs)
            or not prep["data"].Weight.eq(1).all()):
        return {}, "requires_unanchored_rsm"
    if prep["data"].duplicated(["Person", *cfg["facet_names"]]).any():
        return {}, "repeated_cells"
    data, cfg, loss, equal, blocks, expansion, space = ci._jmle_design(prep, cfg)
    if not space.available or data.empty:
        return {}, "unverified_design"
    delta, reason = ci._information(cfg, result["params"], data, loss, expansion,
                                    space.rank-equal.shape[0], adjustment=True)
    if delta is None:
        return {}, reason
    shifts = {}
    offset = 0
    for key, block in zip(cfg["facet_names"], blocks[1:], strict=True):
        end = offset + block.shape[1]
        shifts[key] = dict(zip(cfg["facet_levels"][key], block @ delta[offset:end], strict=True))
        offset = end
    return shifts, ""


def check(analysis, tables):
    """Evaluate retained, eligible contrasts only. Never refit or release a held row."""
    result = analysis.get("result") or {}
    cfg = result.get("config") or {}
    if cfg.get("method") != "JMLE" or not tables:
        raise ValueError("Request a JMLE contrast at fit time or with diagnose() first")
    counts = record_lengths(result["prep"]["data"])
    rows = []
    shifts = None
    for index, (_, frame, _) in enumerate(tables):
        for row in frame.itertuples():
            reason = row.Reason or row.Status
            estimate = adjusted = np.nan
            if row.CIEligible and row.Status == "provided":
                estimate = row.Estimate
                if shifts is None:
                    try:
                        shifts, hold = _adjustments(result)
                    except (ArithmeticError, np.linalg.LinAlgError):
                        shifts, hold = {}, "covariance_unavailable"
                reason = hold
                if not reason:
                    change = sum(weight*shifts[row.Facet][label]
                                 for label, weight in json.loads(row.Weights).items())
                    if row.Scale == "Severity":
                        change *= -cfg["facet_signs"][row.Facet]
                    adjusted = estimate+change
                    if not np.isfinite(adjusted):
                        reason, adjusted = "nonfinite_adjustment", np.nan
            rows.append(dict(Request=index, Facet=row.Facet, Target=row.Target, Scale=row.Scale,
                             Unit="logits", JMLE=estimate, AdjustedJMLE=adjusted,
                             Adjustment=adjusted-estimate,
                             DirectionReversed=(min(abs(estimate), abs(adjusted)) > 1e-10
                                                and estimate * adjusted < 0) if not reason else None,
                             MinRatings=counts["minimum"], MedianRatings=counts["median"],
                             MaxRatings=counts["maximum"],
                             Use="withheld" if reason else "sensitivity_only", Reason=reason,
                             SupportsFormalInference=False))
    return pd.DataFrame(rows)
