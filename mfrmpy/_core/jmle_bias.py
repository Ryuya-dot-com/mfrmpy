"""First-order mean bias sensitivity of an unanchored RSM contrast."""

import json

import numpy as np
import pandas as pd

from . import contrast_intervals as ci


def record_lengths(data):
    counts = data.groupby("Person", observed=True).size()
    if len(counts):
        return dict(minimum=int(counts.min()), median=float(counts.median()), maximum=int(counts.max()))


def support(data, scores, low, high):
    """Partition retained people by record length and possible same-total patterns."""
    grouped = pd.Series(np.asarray(scores)).groupby(data.Person.to_numpy(), sort=False)
    n = grouped.size()
    interior = (grouped.max() > low) & (grouped.min() < high)
    return dict(SingleRatingPeople=int(n.eq(1).sum()), RepeatedPeople=int(n.gt(1).sum()),
                InteriorSingleRatingPeople=int((n.eq(1) & interior).sum()),
                NonExtremeRepeatedPeople=int((n.gt(1) & interior).sum()))


def support_text(counts):
    if not counts["SingleRatingPeople"]:
        return ""
    return (f"People with one rating · {counts['SingleRatingPeople']} "
            f"({counts['InteriorSingleRatingPeople']} interior). "
            f"People with multiple ratings · {counts['RepeatedPeople']} "
            f"({counts['NonExtremeRepeatedPeople']} with a non-extreme total).")


def length_summary(counts):
    low, high = counts["minimum"], counts["maximum"]
    if low == high:
        return f"Ratings per person · {low} for every person."
    return f"Ratings per person · median {counts['median']:g}, range {low} to {high}."


def shift(person, design, prob, variance, cross, root, single):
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
    # Preserve the full contraction. The second column partitions that
    # same local calculation with the fitted information held fixed.
    weights = p*leverage
    total = np.einsum("ij,ijk->k", weights, coords)
    one = np.einsum("ij,ijk->k", weights*single[:, None], coords)
    delta = np.column_stack((.5 * root @ total, .5 * root @ one))
    if not np.isfinite(delta).all():
        return None, "covariance_unavailable"
    return delta, ""


def _unsupported(result):
    prep, cfg = result["prep"], result["config"]
    specs = [cfg["theta_spec"], *cfg["facet_specs"].values()]
    if (cfg["model"] != "RSM" or cfg["noncenter_facet"] != "Person"
            or cfg.get("interaction_specs") or cfg.get("facet_regularization_enabled")
            or any(any(s["groups"]) or np.isfinite(s["anchors"]).any() for s in specs)
            or not prep["data"].Weight.eq(1).all()):
        return "requires_unanchored_rsm"
    if prep["data"].duplicated(["Person", *cfg["facet_names"]]).any():
        return "repeated_cells"
    return ""


def _adjustments(result):
    if reason := _unsupported(result):
        return {}, reason
    prep, cfg = result["prep"], result["config"]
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
    prep = result["prep"]
    counts = record_lengths(prep["data"])
    population = support(prep["data"], prep["data"].Score, prep["rating_min"], prep["rating_max"])
    rows = []
    shifts = None
    for index, (_, frame, _) in enumerate(tables):
        for row in frame.itertuples():
            reason = row.Reason or row.Status
            estimate = adjusted = single = repeat = np.nan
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
                    adjusted = estimate + change[0]
                    single, repeat = change[1], change[0]-change[1]
                    if not np.isfinite([adjusted, single, repeat]).all():
                        reason = "nonfinite_adjustment"
                        adjusted = single = repeat = np.nan
            rows.append(dict(Request=index, Facet=row.Facet, Target=row.Target, Scale=row.Scale,
                             Unit="logits", JMLE=estimate, AdjustedJMLE=adjusted,
                             Adjustment=adjusted-estimate, SingleRatingContribution=single,
                             MultipleRatingContribution=repeat, **population,
                             DirectionReversed=(min(abs(estimate), abs(adjusted)) > 1e-10
                                                and estimate * adjusted < 0) if not reason else None,
                             MinRatings=counts["minimum"], MedianRatings=counts["median"],
                             MaxRatings=counts["maximum"],
                             Use="withheld" if reason else "sensitivity_only", Reason=reason,
                             SupportsFormalInference=False))
    return pd.DataFrame(rows)


def repeat_check(analysis, full):
    """Explicit second calibration on complete retained records with multiple marks."""
    from mfrmpy import fit

    result = analysis["result"]
    prep, cfg = result["prep"], result["config"]
    data = prep["data"]
    repeated = data.Person.duplicated(keep=False)
    facets = cfg["facet_names"]
    # Do not switch the model or silently change the requested facet levels.
    def held(reason):
        return full.assign(RepeatJMLE=np.nan, RepeatAdjustedJMLE=np.nan, RepeatDirectionReversed=None,
                           RepeatUse="withheld", RepeatReason=reason)

    if analysis.get("rating_selection") != "planned":
        return held("requires_planned_selection")
    if len(prep.get("excluded_rows", ())):
        return held("reconcile_roster")
    if reason := _unsupported(result):
        return held(reason)
    if repeated.all():
        return held("no_single_ratings")
    if not repeated.any():
        return held("no_repeated_people")
    subset = data.loc[repeated, ["Person", *facets, "Score"]].reset_index(drop=True)
    if any(subset[f].nunique() != len(cfg["facet_levels"][f]) for f in facets):
        return held("lost_facet_levels")
    requests = [entry["settings"] for entry in ci.entries(analysis)]
    if analysis.get("rating_scale"):
        return held("requires_numeric_rubric")
    options = analysis["fit_settings"]
    try:
        refit = fit(subset, person="Person", facets=facets, score="Score",
                    rating_min=prep["rating_min"], rating_max=prep["rating_max"],
                    positive_facets=[f for f in facets if cfg["facet_signs"][f] > 0],
                    method="JMLE", selection="planned", outputs=[], interval_requests=requests,
                    maxit=options["maxit"], reltol=options["reltol"])
        second = refit.jmle_bias_check()
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
        return held(f"repeat_fit_failed · {error}")
    keys = ["Request", "Facet", "Target", "Scale"]
    if not full[keys].equals(second[keys]):
        return held("changed_contrast")
    return full.assign(RepeatJMLE=second.JMLE, RepeatAdjustedJMLE=second.AdjustedJMLE,
                       RepeatDirectionReversed=second.DirectionReversed,
                       RepeatUse=second.Use, RepeatReason=second.Reason)
