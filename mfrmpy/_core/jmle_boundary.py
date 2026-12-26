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
    """Test for a strictly improving recession direction in RSM/PCM, including fitted interactions.

    Every observed category must gain or tie against *every* alternative.
    A strict gain anywhere rules out a finite joint maximum. A flat direction
    has zero gain and belongs to the separate rank audit.
    """
    if (config.get("method") != "JMLE" or config.get("model") not in {"RSM", "PCM"}
            or config.get("facet_regularization_enabled")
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


def _can_shift_origin(config):
    theta = config.get("theta_spec") or {}
    origin = config.get("noncenter_facet")
    facet = config.get("facet_specs", {}).get(origin, {})
    return (theta.get("origin_constraint") == "sum_to_zero"
            and facet.get("origin_constraint") == "free"
            and config.get("model") in {"RSM", "PCM"}
            and not config.get("facet_regularization_enabled"))


def relative_calibration(prep, config):
    """Profile endpoints for rank and zero-sum contrasts only.

    For eta = theta + s*b, replace b by b - mean(b) and theta by
    theta + s*mean(b). All predictors and differences are unchanged.
    Keep the original constraints for the joint separation check since
    an individual coefficient in the fitted coordinates can diverge.
    """
    if not _can_shift_origin(config):
        return calibration_rows(prep, config), config
    from . import engine
    origin = config["noncenter_facet"]
    facets = config["facet_specs"].copy()
    facets[origin] = engine.build_facet_constraint(facets[origin]["levels"])
    theta = engine.build_facet_constraint(config["theta_spec"]["levels"], centered=False)
    relative = dict(config, theta_spec=theta, facet_specs=facets, noncenter_facet="Person")
    data = calibration_rows(prep, relative)
    rows = prep["data"]
    n_positive = int((rows.Weight > 0).sum()) if "Weight" in rows else len(rows)
    return data, relative if len(data) < n_positive else config


def calibration_rank(prep, config):
    """Audit the eta design on the finite calibration rows, preserving all levels.

    An omitted free person leaves exactly one empty intercept column.
    Discount that column alone. A lost facet level or a lost link between
    panels still counts against the rank, even if every facet has observations.
    """
    if config.get("method") != "JMLE" or not config.get("theta_spec"):
        return None
    data, config = relative_calibration(prep, config)
    theta = config["theta_spec"]
    if theta["centered"] or len(data) == len(prep["data"]):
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


def retained_point_check(result):
    """Recheck legacy successful fits using saved parameters, never reoptimize."""
    config = result.get("config") or {}
    if "jmle_point_check" in config:
        return config["jmle_point_check"]
    if (config.get("method") != "JMLE" or not result.get("params") or not result.get("prep")
            or not getattr(result.get("opt"), "success", False)):
        return "not_applicable"
    from .contrast_intervals import point_check
    cache = _rank_cache.get()
    if cache is None:
        return point_check(result["prep"], config, result["params"])
    if cache.get("point_result") is not result:
        cache.update(point_result=result, point=point_check(result["prep"], config, result["params"]))
    return cache["point"]


def retained_calibration_rank(result):
    """Recheck older fits with their original rating bounds, without refitting."""
    audit = result.get("identifiability") or {}
    config = result.get("config") or {}
    # Earlier builds stored None without checking centered abilities.
    if "calibration_rank" in audit and (audit["calibration_rank"] is not None or not _can_shift_origin(config)):
        return audit["calibration_rank"]
    if "prep" not in result or config.get("method") != "JMLE":
        return None
    cache = _rank_cache.get()
    if cache is None:
        return calibration_rank(result["prep"], config)
    # Qualification can pass shallow views of the same fitted result.
    if cache.get("audit") is not audit or cache.get("prep") is not result["prep"]:
        cache.update(audit=audit, prep=result["prep"], rank=calibration_rank(result["prep"], config))
    return cache["rank"]


def retained_separation_reason(result):
    """An empty rc3 check covered main effects only. Never rewrite an archive."""
    config = result["config"]
    reason = config.get("jmle_separation_reason")
    if reason or (reason == "" and not config.get("interaction_specs")):
        return reason
    prep = result["prep"]
    cache = _rank_cache.get()
    if cache is None:
        return separation_reason(prep, config)
    if cache.get("separation_config") is not config or cache.get("separation_prep") is not prep:
        cache.update(separation_config=config, separation_prep=prep, separation=separation_reason(prep, config))
    return cache["separation"]


def _interaction_design(data, spec):
    """One signed column per cell in engine order, with both margins zero."""
    a, b = spec["n_levels_a"], spec["n_levels_b"]
    i = pd.Index(spec["levels_a"]).get_indexer(data[spec["facet_a"]])
    j = pd.Index(spec["levels_b"]).get_indexer(data[spec["facet_b"]])
    rows = sparse.csr_matrix((np.full(len(data), spec["sign"]), (np.arange(len(data)), i*b + j)),
                             shape=(len(data), a*b))
    # The last column sum is implied by the rows and other column sums.
    margins = sparse.vstack([sparse.kron(sparse.eye(a), np.ones((1, b))),
                             sparse.kron(np.ones((1, a)), sparse.eye(b-1, b))])
    return rows, margins


def category_directions(data, prep, config):
    """Alternative minus observed category logits, and homogeneous constraints."""
    theta = config["theta_spec"]
    facets = ["Person", *config["facet_names"]]
    specs = [theta, *(config["facet_specs"][f] for f in facets[1:])]
    signs = {"Person": 1, **config["facet_signs"]}
    design = incidence_design(data, facets, prep["levels"], signs, constraint_indices(specs))
    return category_inequalities(data, prep, config, design)


def category_inequalities(data, prep, config, design):
    """Compare observed and alternative categories for a supplied location design."""
    n = len(data)
    k = int(config["n_cat"]) - 1
    # Category j has logit j * eta - cumulative_step[j]. Centering fixes
    # both endpoint cumulatives to zero, leaving k-1 free ones per ladder.
    y = data.Score.to_numpy(dtype=int) - int(prep["rating_min"])
    rows = np.repeat(np.arange(n), k)
    alt = np.tile(np.arange(k), n)
    alt += alt >= y[rows]
    equal = design[n:]
    if config.get("interaction_specs"):
        blocks = [_interaction_design(data, spec) for spec in config["interaction_specs"].values()]
        design = sparse.hstack([design[:n], *(block[0] for block in blocks)], format="csr")
        equal = sparse.block_diag([equal, *(block[1] for block in blocks)], format="csr")
    loss = design[rows].multiply((alt - y[rows])[:, None])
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


def _invariant_space(loss, equal, n_person, *, integer=False):
    """Linear functionals constant along *all* non-worsening directions.

    For Ld <= 0 and Ed = 0, a row which can improve strictly can attain
    slack 1 by scaling. Adding such directions preserves every inequality,
    so one LP attains all possible unit slacks simultaneously. The remaining
    tight rows and E span the orthogonal complement of the cone. This handles
    both flat directions and separation without an LP per person.
    """
    m, n = loss.shape
    if m:
        solution = linprog(
            np.r_[np.zeros(n), -np.ones(m)],
            A_ub=sparse.hstack([loss, sparse.eye(m)]), b_ub=np.zeros(m),
            A_eq=sparse.hstack([equal, sparse.csr_matrix((equal.shape[0], m))]),
            b_eq=np.zeros(equal.shape[0]),
            bounds=[(None, None)] * n + [(0., 1.)] * m, method="highs")
        if not solution.success or not np.isfinite(solution.x).all():
            return None
        d, slack = solution.x[:n], solution.x[n:]
        strict = slack > .5
        if (np.any(np.abs(slack - strict) > 1e-7) or np.any(loss @ d + slack > 1e-7)
                or np.any(np.abs(equal @ d) > 1e-7)):
            return None
        loss = loss[~strict]
    matrix = sparse.vstack([loss, equal])
    return RowSpace(matrix, n_person, integer=True) if integer else RowSpace(matrix, n_person)


def moving_locations(result):
    """Recheck problematic fits in the original coordinates, including anchors."""
    prep, cfg = result["prep"], result["config"]
    cache = _rank_cache.get()
    if cache and cache.get("location_config") is cfg and cache.get("location_prep") is prep:
        return cache["moving"]
    labels = [(facet, str(level)) for facet in ["Person", *cfg["facet_names"]]
              for level in prep["levels"][facet]]
    if (cfg.get("model") not in {"RSM", "PCM"} or not cfg.get("theta_spec")
            or cfg.get("facet_regularization_enabled")):
        return set(labels)
    data = calibration_rows(prep, cfg)
    loss, equal = category_directions(data, prep, cfg)
    space = _invariant_space(loss, equal, len(cfg["theta_spec"]["levels"]))
    if space is None or not space.available:
        moving = set(labels)
    else:
        units = sparse.eye(len(labels), loss.shape[1], format="csr")
        moving = {key for i, key in enumerate(labels) if not space.contains(units[i])}
    if cache is not None:
        cache.update(location_config=cfg, location_prep=prep, moving=moving)
    return moving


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
