"""Conditional person measures for the FACETS main Xtreme convention.

https://www.winsteps.com/facetman64/xtremescore.htm
"""
from numbers import Real

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import brentq
from scipy.special import softmax

from . import design_rank, engine, jmle_boundary

TITLE = "FACETS-Style Person Measures"
COLUMNS = ["Person", "Count", "Total", "ScoredTotal", "Measure", "Status"]


def validate(settings, value):
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 < float(value) < 1:
        raise ValueError("facets_xtreme must be a fraction of one score point in (0, 1)")
    if (settings.get("method") != "JMLE" or settings.get("noncenter_facet", "Person") != "Person"
            or any(settings.get(key) for key in ("anchors", "group_anchors", "dummy_facets", "facet_interactions"))):
        raise ValueError("FACETS person scoring requires unanchored additive JMLE with Person noncentered")
    return float(value)


def _hold(snapshot):
    return bool(not snapshot["optimizer_terminated"] or snapshot["calibration_hold_reason"]
                or snapshot["screening_block_reason"] or snapshot["identifiability_state"] != "eta_identified")


def _measure(offset, steps, adjustment, maximum):
    # Solve in distances from the observed endpoint. Reversing the categories
    # for a perfect score avoids subtracting nearly equal large totals.
    if maximum:
        offset, steps = -offset, -steps[..., ::-1]
    k = np.arange(steps.shape[-1] + 1)
    base = np.cumsum(offset[:, None] - steps, axis=1)
    base = np.pad(base, ((0, 0), (1, 0)))

    def residual(theta):
        return (softmax(base + theta * k, axis=1) @ k).sum() - adjustment

    breaks = steps - offset[:, None]
    margin = 4 + np.log(offset.size) - np.log(adjustment)
    theta = brentq(residual, breaks.min() - margin, breaks.max() + margin)
    return -theta if maximum else theta


def _supported(result, n_extreme):
    # An extreme person who alone connects two panels cannot anchor their
    # relative locations. Check all calibrated effects and threshold ladders.
    cfg, prep = result["config"], result["prep"]
    data = jmle_boundary.calibration_rows(prep, cfg)
    if data.empty:
        return False
    loss, equal = jmle_boundary.category_directions(data, prep, cfg)
    space = design_rank.RowSpace(sparse.vstack([loss, equal]), len(cfg["theta_spec"]["levels"]))
    # Only the omitted persons' own intercepts should remain unidentified.
    return space.available and space.rank == loss.shape[1] - n_extreme


def score(result, snapshot):
    cfg, params = result["config"], result["params"]
    scores = result["person_boundary"]["persons"]
    out = scores[["Person", "ObservedCount", "RawScoreTotal"]].copy().reset_index(drop=True)
    out.columns = COLUMNS[:3]
    out["ScoredTotal"] = out["Total"].astype(float)
    out["Measure"] = scores["ReportableEstimate"].to_numpy(dtype=float)
    out["Status"] = "Interior"
    extreme = np.flatnonzero(scores["ExtremeScorePattern"])
    if _hold(snapshot) or (extreme.size and not _supported(result, extreme.size)):
        out["ScoredTotal"] = np.nan
        out["Measure"] = np.nan
        out["Status"] = "Withheld"
        return out
    if not extreme.size:
        return out
    idx = engine.build_indices(result["prep"], step_facet=cfg.get("step_facet"))
    offsets = engine.compute_base_eta(idx, params, cfg)
    delta = cfg["facets_xtreme"]
    groups = idx["rows_by_person"]
    for pos in extreme:
        rows = groups[pos]
        maximum = scores.iloc[pos]["ExtremeScoreDirection"] == "all_maximum"
        steps = (params["steps"] if cfg["model"] == "RSM"
                 else params["steps_mat"][idx["step_idx"][rows]])
        span = len(rows) * steps.shape[-1]
        if 2 * delta >= span:
            raise ValueError("facets_xtreme must be below 0.5 for a single binary rating "
                             "to preserve the order of the two endpoints")
        total = out.at[pos, "Total"]
        adjusted = total + (-delta if maximum else delta)
        if adjusted == total or abs(adjusted - total) >= span / 2:
            raise ValueError("facets_xtreme cannot be represented as a distinct, ordered "
                             "interior total at this score precision")
        out.at[pos, "ScoredTotal"] = adjusted
        out.at[pos, "Measure"] = _measure(offsets[rows], steps, delta, maximum)
        out.at[pos, "Status"] = "Maximum" if maximum else "Minimum"
    return out


def table(result, snapshot):
    frame = result["facets_scores"].copy()
    note = (f"Logits. Xtreme = {result['config']['facets_xtreme']:g} score points per extreme person total. "
            f"Interior measures use JMLE (relative tolerance {result['config']['reltol']:g}). "
            "Minimum and Maximum use conditional score inversion "
            "with the calibrated facets and steps held fixed. Adjusted values are descriptive only. "
            "They do not enter calibration, fit, reliability, contrasts or intervals.")
    if _hold(snapshot) or frame.Status.eq("Withheld").any():
        frame["ScoredTotal"] = np.nan
        frame["Measure"] = np.nan
        frame["Status"] = "Withheld"
        note += (" Person scoring withheld. Check convergence and identification after "
                 "excluding persons with extreme totals.")
    return TITLE, frame, note
