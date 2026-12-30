"""Requested intervals derived from retained JMLE and MML fits."""
from collections.abc import Mapping
import json
from numbers import Real

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import softmax
from scipy.stats import norm

from . import design_rank, engine, jmle_boundary as boundary, output_qualification, project
from ._selection import names


NOTE = ("The pointwise normal intervals are exploratory, conditional on the recorded constraints. "
        "Fixed contrasts have no sampling interval. Coverage has not been established.")
REASONS = {
    "provided": "",
    "fixed_by_design": "Constraints determine this value.",
    "unidentified_contrast": "The assignments and constraints do not identify this contrast.",
    "no_finite_contrast_mle": "Score separation prevents a finite estimate of this contrast.",
    "contrast_invariant_covariance_unverified": "Separation leaves the contrast unchanged. Its covariance is unverified.",
    "boundary_check_unavailable": "The separation check could not be completed.",
    "audit_size_limit": "The reduced matrix exceeds the numerical audit size limit.",
    "optimizer_unverified": "Successful JMLE termination was not established.",
    "covariance_unavailable": "The joint information rank or curvature check did not pass.",
    "stationarity_unverified": "Try reltol=1e-11 if your tolerance was looser. The interval convergence check failed.",
}


def normalize(request, facets, method):
    if not isinstance(request, dict):
        raise ValueError("interval_requests must be a list of dictionaries.")
    unknown = [k for k in request if k not in {"facet", "difference", "contrasts", "level", "work_facets", "allocation"}]
    if unknown:
        raise ValueError(f"Unknown interval field {unknown[0]!r}. Valid fields are facet, difference, contrasts, level, work_facets and allocation.")
    facet, level = request.get("facet"), request.get("level", .95)
    if not isinstance(facet, str) or facet not in facets:
        problem = "Missing facet" if facet is None else f"Unknown facet {facet!r}"
        raise ValueError(f"{problem}. Choose from {names(facets)}.")
    if isinstance(level, bool) or not isinstance(level, Real) or not 0 < level < 1:
        raise ValueError("Interval level must be between zero and one")
    pair = request.get("difference")
    if pair is not None:
        if "contrasts" in request:
            raise ValueError("Use separate interval requests for difference and contrasts.")
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                or any(not isinstance(x, str) for x in pair) or pair[0] == pair[1]):
            raise ValueError(f"difference requires two distinct {facet} labels as strings, in subtraction order.")
        pair = list(pair)
    if "allocation" in request and "work_facets" not in request:
        raise ValueError("Declare work_facets when specifying allocation.")
    if "work_facets" in request:
        from .pair_review import check_work
        if pair is None:
            raise ValueError("work_facets requires a difference pair.")
        work = check_work(request["work_facets"], facets, facet)
        out = dict(facet=facet, level=float(level), difference=pair, work_facets=work)
        if "allocation" in request:
            if request["allocation"] not in ("independent", "unknown", "ability"):
                raise ValueError("Use independent, ability or unknown for allocation.")
            out["allocation"] = request["allocation"]
        return out
    if "contrasts" not in request:
        if method == "JMLE" and pair is None:
            raise ValueError("JMLE interval requests require difference or contrasts")
        return dict(facet=facet, level=float(level), difference=pair)
    contrasts = request["contrasts"]
    if not isinstance(contrasts, Mapping) or not contrasts:
        raise ValueError("Supply named severity contrasts")
    clean = {}
    for name, terms in contrasts.items():
        if (not isinstance(name, str) or not name.strip() or not isinstance(terms, Mapping)
                or not terms or any(not isinstance(k, str) for k in terms)
                or any(isinstance(w, bool) or not isinstance(w, Real) or not np.isfinite(w) for w in terms.values())):
            raise ValueError("Each named contrast requires finite weights on fitted level labels")
        weights = np.array(list(terms.values()), dtype=float)
        scale = np.max(np.abs(weights))
        if not scale or abs(np.sum(weights / scale)) > 1e-10:
            raise ValueError("Contrast weights must be nonzero and sum to zero")
        clean[name] = dict(zip(terms, weights.tolist(), strict=True))
    return dict(facet=facet, level=float(level), contrasts=clean)


def derived(cfg):
    return cfg["method"] == "JMLE" or cfg.get("estimate_population_sd", False)


def level_error(cfg, request):
    facet = request["facet"]
    levels = cfg["facet_levels"][facet]
    labels = request.get("difference") or (k for terms in request.get("contrasts", {}).values() for k in terms)
    for label in labels:
        if label not in levels:
            return f"Unknown {facet} level {label!r}. Fitted levels are {names(levels)}."
    return ""


def validate_request(cfg, request):
    method = cfg.get("method")
    if (method not in {"JMLE", "MML"} or cfg.get("model") not in {"RSM", "PCM"}
            or cfg.get("interaction_specs") or cfg.get("facet_regularization_enabled")
            or (method == "JMLE" and not cfg.get("theta_spec"))):
        raise ValueError("Requested contrasts require an unpenalized additive RSM or PCM fit")
    if normalize(request, cfg["facet_names"], method) != request or not (derived(cfg) or "contrasts" in request):
        raise ValueError("Invalid stored interval request")
    if problem := level_error(cfg, request):
        raise ValueError(problem)


def entries(analysis):
    """Include the earlier 0.3.1 candidate's request without mutating saved content."""
    items = list(analysis.get("interval_analyses", []))
    if "jmle_contrasts" in analysis:
        items.append(dict(settings=analysis["jmle_contrasts"], analysis_id=analysis["analysis_id"],
                          status="derived", record=None, reason=""))
    return items


def _information(cfg, params, data, loss, expansion, rank, *, point=False, adjustment=False):
    """Return an inverse square root restricted to the identified directions."""
    theta = cfg["theta_spec"]
    n = theta["n_params"] if not theta["centered"] and not any(theta["groups"]) else 0
    if (expansion.shape[1] - n)**2 > design_rank.MAX_DENSE_CELLS:
        return None, "audit_size_limit"
    k = cfg["n_cat"] - 1
    steps = params["steps_mat"] if cfg["model"] == "PCM" else params["steps"]
    cumulative = np.cumsum(np.atleast_2d(steps), axis=1)[:, :-1].ravel()
    cells = [np.ravel(params["interactions"][key]) for key in cfg.get("interaction_specs") or {}]
    beta = np.concatenate([params["theta"], *(params["facets"][f] for f in cfg["facet_names"]), *cells, cumulative])
    # The observed logit is the reference zero. Retain each alternative's
    # probability, including dependence between all steps and locations.
    logits = (loss @ beta).reshape(len(data), k)
    p = softmax(np.column_stack((np.zeros(len(data)), logits)), axis=1)[:, 1:].ravel()
    weights = data.Weight.to_numpy(float) if "Weight" in data else np.ones(len(data))
    X = loss @ expansion
    means = sparse.csr_matrix((p, np.arange(p.size), np.arange(0, p.size+1, k)),
                              shape=(len(data), p.size)) @ X
    score = means.T @ weights
    info = X.T @ X.multiply((np.repeat(weights, k)*p)[:, None]) - means.T @ means.multiply(weights[:, None])
    # Independent person intercepts have a diagonal block. Profile them out
    # before forming a dense matrix. Endpoint-only free persons have no rows.
    H = info[n:, n:].toarray()
    g = score[n:]
    decrement = 0.
    if n:
        active = np.unique(X[:, :n].indices)
        variance = info.diagonal()[active]
        if np.any(variance <= 0):
            return None, "covariance_unavailable"
        cross = info.tocsr()[active, n:]
        H -= (cross.T @ cross.multiply(1 / variance[:, None])).toarray()
        g = g - cross.T @ (score[active] / variance)
        decrement = np.sum(score[active]**2 / variance)
        rank -= len(active)
    if not np.all(np.isfinite(H)) or not np.all(np.isfinite(g)):
        return None, "covariance_unavailable"
    try:
        eigen, vectors = np.linalg.eigh((H + H.T) / 2)
    except np.linalg.LinAlgError:
        return None, "covariance_unavailable"
    # Require the numerical curvature rank to match the independent design
    # rank. A weakly measured direction must not be dropped as a flat alias.
    tol = np.max(np.abs(eigen), initial=0.) * 1e-10
    keep = eigen > tol
    if np.any(eigen < -tol) or keep.sum() != rank:
        return None, "covariance_unavailable"
    root = vectors[:, keep] / np.sqrt(eigen[keep])
    decrement += np.sum((g @ root)**2)
    if point:
        # A small total likelihood change can hide a large correction along
        # a weak link. Check both joint information units and expanded logits.
        step = root @ (g @ root)
        movement = np.max(np.abs(expansion[:, n:] @ step), initial=0.)
        if n:
            person = (score[active] - cross @ step) / variance
            movement = np.maximum(movement, np.max(np.abs(person), initial=0.))
        if not (np.isfinite(decrement) and decrement <= 1e-4 and movement <= .001):
            return None, "stationarity_unverified"
    elif not np.isfinite(decrement) or decrement > 1e-6:
        return None, "stationarity_unverified"
    if adjustment:
        from .jmle_bias import shift
        if not n or root.shape[1] != H.shape[0]:
            return None, "unidentified_calibration"
        if (len(data)*(k+1)+len(active))*root.shape[1] > design_rank.MAX_DENSE_CELLS:
            return None, "audit_size_limit"
        single = ~data.Person.duplicated(keep=False).to_numpy()
        return shift(X[:, active], X[:, n:], p.reshape(len(data), k), variance, cross, root, single)
    return (n, root), "provided"


def _jmle_design(prep, cfg_fitted):
    data, cfg = boundary.relative_calibration(prep, cfg_fitted)
    loss, equal = boundary.category_directions(data, prep, cfg)
    specs = [cfg["theta_spec"], *(cfg["facet_specs"][f] for f in cfg["facet_names"])]
    blocks = [design_rank.constraint_expansion(s, engine._constraint_free_labels_for_identifiability(s))
              for s in specs]
    for spec in (cfg.get("interaction_specs") or {}).values():
        def margin(k):
            return sparse.vstack([sparse.eye(k-1), -np.ones((1, k-1))])
        blocks.append(sparse.kron(margin(spec["n_levels_a"]), margin(spec["n_levels_b"]), format="csr"))
    step_count = loss.shape[1] - sum(b.shape[0] for b in blocks)
    expansion = sparse.block_diag([*blocks, sparse.eye(step_count)], format="csr")
    space = design_rank.RowSpace(sparse.vstack([loss, equal]), len(specs[0]["levels"]))
    return data, cfg, loss, equal, blocks, expansion, space


def point_check(prep, config, params):
    """Audit a finite, identified JMLE before any point output is released."""
    if (config.get("method") != "JMLE" or config.get("model") not in {"RSM", "PCM"}
            or config.get("facet_regularization_enabled") or config.get("jmle_separation_reason")
            or config.get("jmle_facet_boundary_review") or not config.get("theta_spec")
            or config.get("identifiability_status") != "eta_identified"):
        return "not_applicable"
    data, cfg, loss, equal, _, expansion, space = _jmle_design(prep, config)
    if data.empty or not space.available:
        return "audit_size_limit" if not space.available else "not_applicable"
    return _information(cfg, params, data, loss, expansion, space.rank - equal.shape[0], point=True)[1]


def jmle_level_errors(result):
    """Diagonal of the constrained joint covariance in fitted facet coordinates."""
    fitted = result["config"]
    if (output_qualification.identifiability_audit_state(result) != "eta_identified"
            or fitted.get("identifiability_status") != "eta_identified"
            or boundary.retained_point_check(result) != "provided"):
        return {}
    data, cfg, loss, equal, blocks, expansion, space = _jmle_design(result["prep"], fitted)
    if data.empty or not space.available:
        return {}
    inverse, _ = _information(cfg, result["params"], data, loss, expansion, space.rank - equal.shape[0])
    if inverse is None:
        return {}
    n, root = inverse
    start = blocks[0].shape[0]
    errors = {}
    for facet in cfg["facet_names"]:
        labels = cfg["facet_levels"][facet]
        end = start + len(labels)
        # Relative calibration may change the origin of a free facet when
        # dropping endpoint persons. Only differences survive that change.
        if not (facet == fitted["noncenter_facet"] and facet != cfg["noncenter_facet"]):
            se = np.linalg.norm(expansion[start:end, n:] @ root, axis=1)
            errors.update({(facet, str(k)): s for k, s in zip(labels, se, strict=True)
                           if np.isfinite(s) and s > 0})
        start = end
    return errors


def _jmle_rows(result, request):
    cfg_fitted = result["config"]
    data, cfg, loss, equal, blocks, expansion, space = _jmle_design(result["prep"], cfg_fitted)
    facet, level = request["facet"], request["level"]
    start = sum(b.shape[0] for b in blocks[:1 + cfg["facet_names"].index(facet)])
    labels = cfg["facet_levels"][facet]
    locations = result["params"]["facets"][facet]
    shifted = cfg.get("noncenter_facet") != cfg_fitted.get("noncenter_facet")
    if shifted and facet == cfg_fitted["noncenter_facet"]:
        locations = locations - np.mean(locations)
    previous = cfg_fitted.get("jmle_separation_reason")
    inverse = None
    if not space.available:
        status = "audit_size_limit"
    elif previous == boundary.UNVERIFIED:
        status = "boundary_check_unavailable"
    else:
        gain = boundary.maximum_gain(loss, equal, -np.asarray(loss.sum(axis=0)).ravel())
        # A joint separation can disappear when the relative check has
        # profiled out independent endpoint-only persons.
        if gain is None or (not shifted and previous == boundary.SEPARATION and gain <= 1e-8):
            status = "boundary_check_unavailable"
        elif gain > 1e-8:
            status = "contrast_invariant_covariance_unverified"
        elif data.empty:
            status = "unidentified_contrast"
        elif not output_qualification.optimizer_termination_established(result):
            status = "optimizer_unverified"
        else:
            inverse, status = _information(
                cfg, result["params"], data, loss, expansion, space.rank - equal.shape[0])

    rows = []
    contrasts = request.get("contrasts")
    if contrasts is None:
        a, b = request["difference"]
        contrasts = {f"{a} − {b}": {a: 1., b: -1.}}
    sign = -cfg["facet_signs"][facet] if "contrasts" in request else 1.
    for name, terms in contrasts.items():
        weights = np.array([terms.get(label, 0.) for label in labels]) * sign
        target = np.zeros(loss.shape[1])
        target[start:start + len(labels)] = weights
        free = target @ expansion
        direction = target / np.max(np.abs(weights))
        state = status
        if not np.any(free):
            state = "fixed_by_design"
        elif space.contains(direction) is False:
            state = "unidentified_contrast"
        elif status == "contrast_invariant_covariance_unverified":
            for orientation in (1, -1):
                change = boundary.maximum_gain(loss, equal, orientation * direction)
                if change is None:
                    state = "boundary_check_unavailable"
                    break
                if change > 1e-8:
                    state = "no_finite_contrast_mle"
                    break
        estimate = se = lower = upper = np.nan
        if state in {"provided", "fixed_by_design"}:
            estimate = float(weights @ locations)
        if state == "provided":
            n, root = inverse
            se = float(np.linalg.norm(free[n:] @ root))
            half = norm.isf((1 - level) / 2) * se
            lower, upper = estimate - half, estimate + half
            if not (se > 0 and np.isfinite([estimate, se, lower, upper]).all()):
                state = "covariance_unavailable"
                estimate = se = lower = upper = np.nan
        rows.append(dict(Facet=facet, Target=name, Weights=json.dumps(terms, ensure_ascii=False),
                         Estimate=estimate, SE=se, Lower=lower, Upper=upper, IntervalLevel=level,
                         Status=state, Reason=REASONS[state], SupportsFormalInference=False,
                         CIUse="screening_only" if state == "provided" else "withheld"))
    return rows


def _mml_rows(result, request, *, directions=None, hold_reason=""):
    """Collect only explicit comparisons when checking their fine-grid variances."""
    from . import mml_fixed_sd_review, numerical_qualification

    cfg = result["config"]
    facet, level = request["facet"], request["level"]
    labels = cfg["facet_levels"][facet]
    # Preserve the existing MML level and A-minus-B coefficient orientation.
    # Named contrasts use severity weights, as in check_rater_contrast().
    targets = []
    if "contrasts" in request:
        targets.extend((name, terms, -cfg["facet_signs"][facet]) for name, terms in request["contrasts"].items())
    else:
        if directions is None:
            targets.extend((label, {label: 1.}, 1.) for label in labels)
        if request["difference"]:
            a, b = request["difference"]
            targets.append((f"{a} − {b}", {a: 1., b: -1.}, 1.))
    # Legacy fixed-SD named entries have no request-specific structural record.
    # Never use the general covariance to release their intervals on display.
    record = numerical_qualification.valid_record(result) if derived(cfg) else None
    reason = (output_qualification.calibration_screening_block_reason(result)
              or output_qualification.boundary_and_support_hold_reason(result))
    covariance = None
    if not reason and record and record["passed"]:
        covariance = (engine._reviewed_sd_covariance(result) if cfg.get("estimate_population_sd")
                      else np.asarray(record["covariance"]))
    if not derived(cfg):
        reason = hold_reason or "Repeat this interval request with diagnose() to check the saved estimates."
    if covariance is None:
        reason = reason or (record or {}).get("reason") or "Joint information is unavailable."
    else:
        indices, jac = mml_fixed_sd_review._targets(cfg, engine.build_param_sizes(cfg))
        jac = jac[[i for i, row in enumerate(indices) if row["kind"] == "facet" and row["facet"] == facet]]
    rows = []
    for name, terms, sign in targets:
        weights = np.array([terms.get(label, 0.) for label in labels]) * sign
        estimate = se = lower = upper = np.nan
        hold = reason
        if not hold:
            direction = weights @ jac
            if directions is not None:
                directions[name] = direction
            variance = direction @ covariance @ direction
            point = weights @ result["params"]["facets"][facet]
            if variance > 0 and np.isfinite([point, variance]).all():
                estimate, se = float(point), np.sqrt(variance)
                half = norm.isf((1 - level) / 2) * se
                lower, upper = estimate - half, estimate + half
            else:
                hold = "Nonfinite estimate or invalid contrast variance."
        rows.append(dict(Facet=facet, Target=name, Weights=json.dumps(terms, ensure_ascii=False),
                         Estimate=estimate, SE=se, Lower=lower, Upper=upper, IntervalLevel=level,
                         Status="withheld" if hold else "provided", Reason=hold, SupportsFormalInference=False,
                         CIUse="withheld" if hold else "screening_only"))
    return rows


ASSIGNMENT_WARNINGS = {
    "population_dependent": ("This comparison requires a common population across assignments. "
                             "It is not identified with separate person locations."),
    "unverified": "Support for this comparison with separate person locations is unverified.",
    "no_matches": "No same-condition pairs. Check the work key before interpreting additive model estimates.",
    "one_matched_id": "Only one ID has direct matches. Check sensitivity before drawing conclusions.",
    "different_persons": ("The sets of rated IDs differ. Check the ability mix across assignments. "
                          "MML may attribute ability differences to the facet. "
                          "Do not use this interval as a test. Review the allocation of work."),
}


def assignment_warnings(row):
    support = getattr(row, "AssignmentSupport", "")
    if support in ASSIGNMENT_WARNINGS:
        yield support
    if getattr(row, "Review", "") in ("no_matches", "one_matched_id"):
        yield row.Review
    if getattr(row, "DifferentPersons", False):
        yield "different_persons"


def requested_rows(request, table):
    """Select targets by position, since a level may share the comparison label.

    An MML pair includes component levels before the final difference.
    A JMLE pair has only the difference. Other requests retain every target.
    """
    return table.tail(1) if request.get("difference") else table


def assignment_support(result, request, table, unit=None):
    """Test an MML contrast with a separate location per person and additive facets.

    A connected rater graph alone cannot rule out confounding with other
    facets. Level estimates use a model origin and are not comparisons.
    """
    cfg, prep = result["config"], result["prep"]
    pair, named = request.get("difference"), request.get("contrasts")
    if cfg["method"] != "MML" or not (pair or named) or "Target" not in table:
        return ""
    targets = requested_rows(request, table)
    targets = targets.loc[targets.CIEligible]
    if targets.empty:
        return ""
    facet, levels = request["facet"], prep["levels"]
    facets = ["Person", *cfg["facet_names"]]
    data = prep["data"][facets].drop_duplicates()
    matrix = design_rank.incidence_design(data, facets, levels, {"Person": 1, **cfg["facet_signs"]})
    space = design_rank.RowSpace(matrix, len(levels["Person"]), integer=True)
    start = sum(len(levels[f]) for f in facets[:facets.index(facet)])
    table["AssignmentSupport"] = ""
    people = {label: set(group.Person) for label, group in data.groupby(facet, observed=True)}
    differences = {}
    overlaps = {}
    for index, name in targets.Target.items():
        terms = {pair[0]: 1., pair[1]: -1.} if pair else named[name]
        weights = np.array([terms.get(label, 0.) for label in levels[facet]])
        direction = np.zeros(matrix.shape[1])
        direction[start:start+len(weights)] = weights
        supported = space.contains(direction)
        table.at[index, "AssignmentSupport"] = {
            True: "observed", False: "population_dependent", None: "unverified"
        }[supported]
        nonzero = [(label, weight) for label, weight in terms.items() if weight]
        compared = [people.get(label, set()) for label, _ in nonzero]
        differences[index] = any(ids != compared[0] for ids in compared[1:])
        if differences[index] and len(nonzero) == 2:
            if pair:
                overlap_pair = pair
            else:
                (la, wa), (lb, wb) = nonzero
                overlap_pair = (lb, la) if wa < 0 < wb else (la, lb)
            first, second = (people.get(label, set()) for label in overlap_pair)
            shared = len(first & second)
            noun = "person" if shared == 1 else "people"
            if unit and unit != "Person":
                noun = f"ID in {unit}" if shared == 1 else f"IDs in {unit}"
            overlaps[index] = f"{shared} shared {noun} ({len(first)} in the first level, {len(second)} in the second)."
    # Keep the original schema when no comparison needs the new caution.
    if any(differences.values()):
        table["DifferentPersons"] = [differences.get(index, "") for index in table.index]
        table["AssignmentAdvice"] = [
            ASSIGNMENT_WARNINGS["different_persons"] if differences.get(index) else ""
            for index in table.index
        ]
        if overlaps:
            table["PersonOverlap"] = [overlaps.get(index, "") for index in table.index]
    warnings = {key for row in table.itertuples() for key in assignment_warnings(row)}
    return "".join(" " + text for status, text in ASSIGNMENT_WARNINGS.items()
                   if status in warnings)


def table(analysis, request, *, structural=None, hold_reason=""):
    project.require_reportable_input(analysis)
    result = analysis["result"]
    cfg = result["config"]
    if cfg["method"] == "JMLE":
        rows = _jmle_rows(result, request)
        basis = "JMLE joint information"
    elif structural is not None:
        rows = [dict(Facet=r.Facet, Target=r.Target, Weights=json.dumps(r.Weights, ensure_ascii=False),
                     Estimate=r.Estimate, SE=r.SE, Lower=r.Lower, Upper=r.Upper, IntervalLevel=r.CI_Level,
                     Status="provided" if r.CIEligible else "withheld", Reason=r.Reason,
                     SupportsFormalInference=False, CIUse="screening_only" if r.CIEligible else "withheld")
                for r in structural.itertuples()]
        basis = "MML observed information (fixed-SD)"
    else:
        rows = _mml_rows(result, request, hold_reason=hold_reason)
        basis = "MML observed information (estimated-SD)" if cfg.get("estimate_population_sd") else "MML observed information (fixed-SD)"
    scale = "Severity" if "contrasts" in request else "Facet coefficient"
    frame = pd.DataFrame(rows)
    for column in ("Estimate", "SE", "Lower", "Upper"):
        frame[column] = frame[column].astype(float)
    frame["Scale"] = scale
    frame["Basis"] = basis
    frame["CoverageQualified"] = False
    frame["CIEligible"] = frame.Status.eq("provided")
    frame["Use"] = frame.Status.map({"provided": "Approximate", "fixed_by_design": "Fixed"}).fillna("Withheld")
    frame["Interval"] = [f"[{r.Lower:.3f}, {r.Upper:.3f}]" if r.CIEligible else "" for r in frame.itertuples()]
    caution = " With few ratings per person JMLE can exaggerate differences and intervals can miss the target frequently." if cfg["method"] == "JMLE" else ""
    if structural is not None:
        caution += " This target-specific check does not qualify individual posterior standard deviations."
    return frame, f"{scale} in logits. {basis}. {NOTE}{caution}"
