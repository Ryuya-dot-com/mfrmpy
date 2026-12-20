"""Score-boundary checks for JMLE calibration."""

from contextvars import ContextVar
from functools import wraps

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog

from .design_rank import RowSpace, constraint_indices, incidence_design


HOLD_REASON = "stat.jmle.facet_score_boundary_review"
HOLD_MESSAGE = (
    "A free facet level has only minimum or only maximum scores. "
    "Optimizer termination does not establish a finite unpenalized estimate; "
    "review score coverage and constraints before inference."
)

SEPARATION = "stat.jmle.no_finite_structural_mle"
UNVERIFIED = "stat.jmle.separation_check_unavailable"
CALIBRATION_UNVERIFIED = "stat.jmle.calibration_rank_unverified"
CALIBRATION_MESSAGE = (
    "JMLE cannot separate all effects. Some links depend on persons with "
    "unconstrained ability and only minimum or only maximum scores."
)


def separation_reason(prep, config):
    """Test for a strictly improving recession direction in additive RSM/PCM.

    Every observed category must gain or tie against *every* alternative.
    A strict gain anywhere rules out a finite joint maximum. A flat direction
    has zero gain and belongs to the separate rank audit.
    """
    if (config.get("method") != "JMLE" or config.get("model") not in {"RSM", "PCM"}
            or config.get("interaction_specs") or config.get("facet_regularization_enabled")
            or config.get("jmle_facet_boundary_review") or not config.get("theta_spec")):
        return ""
    data = calibration_rows(prep, config)
    if data.empty:
        return ""
    loss, equal = category_directions(data, prep, config)
    gain = maximum_gain(loss, equal, -np.asarray(loss.sum(axis=0)).ravel())
    if gain is None:
        return UNVERIFIED
    return SEPARATION if gain > 1e-8 else ""


def calibration_rows(prep, config):
    """Keep informative ratings and all positive-weight benchmark ratings."""
    data = prep["data"]
    if "Weight" in data:
        data = data.loc[data.Weight > 0]
    theta = config["theta_spec"]
    # An unrestricted endpoint-only person can take its own intercept to
    # infinity for any calibration. Fixed benchmarks still constrain the fit.
    if not theta["centered"]:
        free = [lv for lv, anchor, group in zip(theta["levels"], theta["anchors"], theta["groups"], strict=True)
                if not np.isfinite(anchor) and not group]
        by_person = data.groupby("Person", observed=True)["Score"]
        extreme = ((by_person.transform("max") == prep["rating_min"]) |
                   (by_person.transform("min") == prep["rating_max"]))
        data = data.loc[~(extreme & data.Person.isin(free))]
    return data


def calibration_rank(prep, config):
    """Audit the eta design on the finite calibration rows, preserving all levels.

    An omitted free person leaves exactly one empty intercept column.
    Discount that column alone. A lost facet level or a lost link between
    panels still counts against the rank, even if every facet has observations.
    """
    theta = config.get("theta_spec")
    if config.get("method") != "JMLE" or not theta or theta["centered"]:
        return None
    data = calibration_rows(prep, config)
    if len(data) == len(prep["data"]):
        return None
    omitted = len(theta["levels"]) - data["Person"].nunique()
    if config.get("interaction_specs"):
        # Preserve the engine's full zero-margin interaction parameterization.
        from . import engine
        audit = engine.build_jmle_eta_identifiability_audit(dict(prep, data=data), config)
        nullity = int(audit["summary"].EtaStructuralNullity.iloc[0]) if audit["available"] else None
    else:
        facets = ["Person", *config["facet_names"]]
        specs = [theta, *(config["facet_specs"][f] for f in facets[1:])]
        signs = {"Person": 1, **config["facet_signs"]}
        matrix = incidence_design(data, facets, prep["levels"], signs, constraint_indices(specs))
        space = RowSpace(matrix, len(theta["levels"]))
        nullity = matrix.shape[1] - space.rank if space.available else None
    return dict(omitted_persons=int(omitted), ratings=len(data),
                nullity=None if nullity is None else int(nullity - omitted))


_rank_cache = ContextVar("jmle_calibration_rank_cache", default=None)


def reuse_calibration_rank(function):
    """Share a rank check across the tables of one operation, even for old fits."""
    @wraps(function)
    def wrapped(*args, **kwargs):
        if _rank_cache.get() is not None:
            return function(*args, **kwargs)
        token = _rank_cache.set({})
        try:
            return function(*args, **kwargs)
        finally:
            _rank_cache.reset(token)
    return wrapped


def retained_calibration_rank(result):
    """Recheck older fits with their original rating bounds, without refitting."""
    audit = result.get("identifiability") or {}
    if "calibration_rank" in audit:
        return audit["calibration_rank"]
    config = result.get("config") or {}
    if "prep" not in result or config.get("method") != "JMLE":
        return None
    cache = _rank_cache.get()
    if cache is None:
        return calibration_rank(result["prep"], config)
    # Qualification can pass shallow views of the same fitted result.
    if cache.get("audit") is not audit or cache.get("prep") is not result["prep"]:
        cache.update(audit=audit, prep=result["prep"], rank=calibration_rank(result["prep"], config))
    return cache["rank"]


def category_directions(data, prep, config):
    """Alternative minus observed category logits, and homogeneous constraints."""
    theta = config["theta_spec"]
    facets = ["Person", *config["facet_names"]]
    specs = [theta, *(config["facet_specs"][f] for f in facets[1:])]
    signs = {"Person": 1, **config["facet_signs"]}
    design = incidence_design(data, facets, prep["levels"], signs, constraint_indices(specs))
    n = len(data)
    k = int(config["n_cat"]) - 1
    # Category j has logit j * eta - cumulative_step[j]. Centering fixes
    # both endpoint cumulatives to zero, leaving k-1 free ones per ladder.
    y = data.Score.to_numpy(dtype=int) - int(prep["rating_min"])
    rows = np.repeat(np.arange(n), k)
    alt = np.tile(np.arange(k), n)
    alt += alt >= y[rows]
    loss = design[rows].multiply((alt - y[rows])[:, None])
    equal = design[n:]
    if k > 1:
        owner = config.get("step_facet") if config["model"] == "PCM" else None
        levels = prep["levels"][owner] if owner else [None]
        ladder = pd.Index(levels).get_indexer(data[owner]) if owner else np.zeros(n, dtype=int)
        width = len(levels) * (k - 1)

        def cumulative(category):
            active = np.flatnonzero((category > 0) & (category < k))
            columns = ladder[rows[active]] * (k - 1) + category[active] - 1
            return sparse.csr_matrix((np.ones(len(active)), (active, columns)), shape=(len(rows), width))

        loss = sparse.hstack([loss, cumulative(y[rows]) - cumulative(alt)], format="csr")
        equal = sparse.hstack([equal, sparse.csr_matrix((equal.shape[0], width))], format="csr")

    return loss.tocsr(), equal


def maximum_gain(loss, equal, target):
    """Bound the homogeneous cone in a unit box. Zero is always feasible."""
    solution = linprog(-target, A_ub=loss, b_ub=np.zeros(loss.shape[0]),
                       A_eq=equal, b_eq=np.zeros(equal.shape[0]),
                       bounds=(-1, 1), method="highs")
    if not solution.success or not np.isfinite(solution.fun):
        return None
    return -solution.fun


def facet_score_boundary_audit(prep, config):
    """Flag extreme free levels, respecting fixed and group-mean constraints.

    This is a screening hold, not a separation certificate: coupled constraints
    or penalties can yield finite estimates. No flag does not prove existence
    of a finite MLE or rule out separation involving several facets together.
    """
    columns = ["Facet", "Level", "ObservedRows", "MinimumScore", "MaximumScore",
               "FreeEffect", "ExtremeScorePattern", "RequiresReview"]
    if str(config.get("method", "")).upper() != "JMLE":
        return pd.DataFrame(columns=columns)
    data = prep["data"]
    if "Weight" in data:
        data = data.loc[data["Weight"].gt(0)]
    rows = []
    for facet in config["facet_names"]:
        spec = config["facet_specs"][facet]
        free = np.isnan(spec["anchors"])
        groups = [None if pd.isna(g) or g == "" else g for g in spec["groups"]]
        group_counts = {}
        for is_free, group in zip(free, groups, strict=True):
            if is_free:
                group_counts[group] = group_counts.get(group, 0) + 1
        scores = data.groupby(facet, observed=True)["Score"].agg(["size", "min", "max"])
        scores.index = scores.index.astype(str)
        for index, level in enumerate(spec["levels"]):
            group = groups[index]
            varies = bool(free[index]) and (
                group_counts.get(group, 0) > 1
                if group is not None or spec["centered"] else True
            )
            observed = scores.loc[str(level)] if str(level) in scores.index else None
            minimum = observed["min"] if observed is not None else np.nan
            maximum = observed["max"] if observed is not None else np.nan
            extreme = bool(minimum == maximum and minimum in (prep["rating_min"], prep["rating_max"]))
            rows.append(dict(Facet=facet, Level=str(level),
                ObservedRows=int(observed["size"]) if observed is not None else 0,
                MinimumScore=minimum, MaximumScore=maximum, FreeEffect=varies,
                ExtremeScorePattern=extreme, RequiresReview=varies and extreme))
    return pd.DataFrame(rows, columns=columns)
