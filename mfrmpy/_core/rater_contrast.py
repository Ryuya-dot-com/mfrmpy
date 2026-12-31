"""Observation-level design support for a prespecified rater severity contrast."""
from collections import defaultdict, deque

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow

from mfrmpy._core.design_rank import RowSpace, incidence_design
from mfrmpy._core._selection import numeric_id_issue, rating_frame, validate_rating_values, warn_ignored_weight

from mfrmpy._core import basic_analysis, engine, pair_review
from mfrmpy._core.contrast_intervals import ASSIGNMENT_WARNINGS


def _finite(value, label):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value)):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def interval_landmarks(low, high, threshold):
    """Retain a signed reference even when interval membership cannot be evaluated."""
    available = low is not None and high is not None
    return dict(IncludesZero=(low <= 0 <= high) if available else None,
                ImportantDifference=threshold,
                IncludesImportantDifference=(low <= threshold <= high)
                if available and threshold is not None else None)


def _pair(values, levels, name):
    if not isinstance(values, (tuple, list)) or len(values) != 2:
        raise ValueError(f"{name} requires an ordered pair of two levels")
    if any(not isinstance(x, str) or (levels is not None and x.strip() not in levels) for x in values):
        raise ValueError(f"{name} must refer to two observed level labels")
    left, right = (x.strip() for x in values)
    if left == right:
        raise ValueError(f"{name} requires two distinct levels")
    return left, right


def _observed_assignments(data, person, facets, score, rating_min, rating_max, *, allow_empty=False):
    cols = [person, *facets, score]
    if len(set(cols)) != len(cols) or any(f in {"Person", "Score", "Weight"} for f in facets):
        raise ValueError("Select distinct roles and use facet names other than Person, Score and Weight")
    if not data.columns.is_unique or any(col not in data for col in cols):
        raise ValueError("Selected columns must exist and column names must be unique")
    data = rating_frame(data, score, [person, *facets])
    warn_ignored_weight(data, person, facets, score)
    audit = engine.build_response_data_audit(data, person_col=person, facet_cols=facets, score_col=score)
    engine.validate_rating_scores(audit["rows"])
    keep = audit["rows"]["IncludedInLikelihood"].to_numpy(dtype=bool)
    scores = audit["rows"].loc[keep, "ScoreNumeric"].round()
    if rating_min is not None or rating_max is not None:
        if not (basic_analysis._is_int(rating_min) and basic_analysis._is_int(rating_max) and rating_min < rating_max):
            raise ValueError("Specify both integer rubric endpoints with rating_min < rating_max")
        if not scores.between(rating_min, rating_max).all():
            raise ValueError("Observed scores fall outside the supplied rating range")
    rows = data.loc[keep, [person, *facets]].rename(columns={person: "Person"}).copy()
    if rows.empty and not allow_empty:
        raise ValueError("No observed ratings remain after input exclusions")
    return rows, scores.to_numpy(), keep


def _prior_scores(values, persons):
    """One pre-assignment measurement per retained person, independent of row count."""
    if values.dtype.kind in "Mmc" or values.map(lambda x: isinstance(x, (bool, np.bool_))).any():
        raise ValueError("assignment_score requires real numbers")
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.dtype.kind == "c" or not np.isfinite(numeric.to_numpy(dtype=float, na_value=np.nan)).all():
        raise ValueError("assignment_score requires finite values on all included ratings")
    prior = pd.Series(numeric.to_numpy(dtype=float), index=persons.to_numpy())
    if prior.groupby(level=0).nunique().gt(1).any():
        raise ValueError("assignment_score must be constant within each person")
    return prior[~prior.index.duplicated()]


def _person_cut(edges, rater, pair):
    """Unit capacity through each person, even when more than two raters scored them."""
    raters, names = pd.factorize(edges[rater])
    people, ids = pd.factorize(edges.Person)
    incoming = len(names) + people
    outgoing = incoming + len(ids)
    nodes = len(names) + np.arange(len(ids))
    start = np.r_[raters, outgoing, nodes]
    end = np.r_[incoming, raters, nodes + len(ids)]
    size = len(names) + 2 * len(ids)
    graph = csr_matrix((np.ones(len(start), dtype=np.int32), (start, end)), shape=(size, size))
    return int(maximum_flow(graph, *names.get_indexer(pair)).flow_value)


def _assignment(rows, rater, pair, overlap, prior):
    edges = rows[["Person", rater]].drop_duplicates()
    first, second = (edges.loc[edges[rater].eq(label), "Person"] for label in pair)
    shared = len(set(first).intersection(second))
    cut = shared
    if overlap["kind"] != "none" and shared < min(len(first), len(second)):
        cut = _person_cut(edges, rater, pair)
    result = dict(group_level=overlap["group_level"], first_persons=len(first), second_persons=len(second),
                  shared_persons=shared, min_link_persons=cut,
                  different_persons=not (len(first) == shared == len(second)))
    # Already deduplicated by all facets. Repeated scoring creates no extra matches.
    keys = [c for c in rows if c != rater]
    both = rows.loc[rows[rater].isin(pair)]
    matches = both.loc[both.duplicated(keys), "Person"]
    counts = edges["Person"].value_counts()
    result.update(matched_cells=len(matches), matched_persons=matches.nunique(),
                  single_level_ids=int(counts.eq(1).sum()), total_ids=int(counts.gt(0).sum()),
                  observed_levels=edges[rater].nunique())
    if result["different_persons"]:
        result["caution"] = ASSIGNMENT_WARNINGS["different_persons"]
    if prior is not None:
        a, b = (float(prior.loc[list(ids)].mean()) if len(ids) else None for ids in (first, second))
        result.update(first_mean=a, second_mean=b,
                      mean_difference=a-b if a is not None and b is not None else None)
    return result


def _sensitivity(data, settings, rater, pair, status, work_facets, allocation):
    from mfrmpy import fit

    request = dict(facet=rater, difference=pair)
    if work_facets is not None:
        request.update(work_facets=work_facets, allocation=allocation)
    conditional = bias = None
    rows = []
    for method, options in (("MML", dict(population_sd="estimate", quad_points="adaptive")), ("JMLE", {})):
        row = dict(Method=method, Estimate=None, SE=None, Lower=None, Upper=None, IncludesZero=None,
                   Status="withheld", Reason=status, CIUse="withheld", IntervalLevel=0.95,
                   CIEligible=False, CoverageQualified=False, SupportsFormalInference=False,
                   Converged=None)
        if status == "observed":
            try:
                model = fit(data, **settings, method=method, **options, interval_requests=[request])
            except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                row.update(Status="failed", Reason=str(exc))
            else:
                # Only the last row is the difference. A level may share its label.
                tables = model.tables("interval")
                target = tables[0][1].iloc[-1]
                if method == "JMLE":
                    from .jmle_bias import check
                    bias = check(model, tables).iloc[-1].to_dict()
                if "ConditionalStatus" in target:
                    conditional = {key: target[key] for key in (
                        "ConditionalStatus", "ConditionalUse", "CompletePairs", "IncompletePairs",
                        "DiscordantPairs", "ConditionalEstimate", "ConditionalLower", "ConditionalUpper",
                        "ZeroDecisionDiffers", "SelectionHold") if key in target}
                row["Converged"] = bool(model["result"]["convergence"].iloc[0].Converged)
                for key in ("Estimate", "SE", "Lower", "Upper", "Status", "Reason", "CIUse"):
                    if pd.notna(target.get(key)):
                        row[key] = target[key]
                row["CIEligible"] = bool(target.CIEligible)
                if target.CIEligible:
                    row["IncludesZero"] = bool(target.Lower <= 0 <= target.Upper)
        rows.append(row)
    mml, jmle = rows
    both = all(row["IncludesZero"] is not None for row in rows)
    finite = all(pd.notna(row["Estimate"]) and np.isfinite(row["Estimate"]) for row in rows)
    signed = finite and min(abs(mml["Estimate"]), abs(jmle["Estimate"])) > 1.e-10
    changed = bool(mml["Estimate"] * jmle["Estimate"] < 0) if signed else None
    decision = "reversed" if changed else "incomplete" if not both else (
        "same_sign" if signed else "undetermined")
    return dict(estimates=pd.DataFrame(rows), difference=pair, conditional=conditional, jmle_bias=bias,
                sign_changed=changed, direction=decision, hold_direction=decision != "same_sign",
                mml_minus_jmle=float(mml["Estimate"] - jmle["Estimate"]) if both else None,
                zero_inclusion_changed=mml["IncludesZero"] != jmle["IncludesZero"] if both else None)


def _overlap(rows, rater, pair, group_level):
    path = shared_unit_path(rows, "Person", rater, *pair)
    kind = "none" if not path else ("direct" if len(path) == 1 else "indirect")
    return dict(group_level=group_level, kind=kind, path=[
        dict(from_rater=a, to_rater=b, persons=ids) for a, b, ids in path])


def shared_unit_path(rows, unit, facet, left, right):
    """Shortest path between two facet levels via shared unit IDs."""
    # Traverse the bipartite graph so one commonly rated work costs O(raters) edges.
    by_rater, by_person = defaultdict(set), defaultdict(set)
    for person_id, rater_id in rows.loc[:, [unit, facet]].drop_duplicates().itertuples(index=False, name=None):
        by_person[person_id].add(rater_id)
        by_rater[rater_id].add(person_id)
    queue = deque([left])
    parent = {left: None}
    seen_people = set()
    while queue and right not in parent:
        current = queue.popleft()
        for person_id in sorted(by_rater[current] - seen_people):
            seen_people.add(person_id)
            for other in sorted(by_person[person_id]):
                if other not in parent:
                    parent[other] = current
                    queue.append(other)
    path = []
    if right in parent:
        node = right
        while node != left:
            previous = parent[node]
            path.append((previous, node, sorted(by_rater[previous] & by_rater[node])))
            node = previous
        path.reverse()
    return path


def _in_row_space(matrix, target, n_person=0):
    return RowSpace(matrix, n_person, integer=True).contains(target)


def _constraint_rows(levels, offsets, origin, fixed, means):
    indices = {f: {name: i + offsets[f] for i, name in enumerate(names)} for f, names in levels.items()}
    rows = [[indices[row["Facet"]][row["Level"]]] for row in fixed]
    by_mean = defaultdict(list)
    for row in means:
        by_mean[row["Facet"], row["Group"]].append(indices[row["Facet"]][row["Level"]])
    rows.extend(by_mean.values())
    anchored = {row["Facet"] for row in fixed + means}
    for f, names in levels.items():
        if f != origin and f not in anchored:
            rows.append(range(offsets[f], offsets[f] + len(names)))
    return rows


def _design(rows, levels, signs, rater, group, weights, origin=None, fixed=(), means=()):
    offsets = {}
    n_main = 0
    for facet, names in levels.items():
        offsets[facet] = n_main
        n_main += len(names)
    n_raters = len(levels[rater])
    n_groups = len(levels[group]) if group is not None else 0
    dimension = n_main + n_raters * n_groups
    constraints = []
    if fixed or means:
        constraints = _constraint_rows(levels, offsets, origin, fixed, means)
        if group is not None:
            constraints.extend(range(n_main+i, dimension, n_raters) for i in range(n_raters))
            for j in range(n_groups):
                first = n_main + j*n_raters
                constraints.append(range(first, first+n_raters))
    matrix = incidence_design(rows, list(levels), levels, signs, constraints,
                              interaction=(rater, group) if group is not None else None)
    target = np.zeros(dimension)
    for term in weights:
        i = levels[rater].index(term["rater_level"])
        j = levels[group].index(term["group_level"]) if group is not None else None
        col = n_main+j*n_raters+i if group is not None else offsets[rater]+i
        target[col] = term["weight"]
    return matrix, target


def _score_support(ratings, scores, bounds, levels, signs, rater, group, weights, observation_estimable):
    scored = ratings.assign(Score=scores)
    ranges = scored.groupby("Person", observed=True)["Score"].agg(["min", "max"])
    minimum, maximum = (sorted(ranges.index[ranges["min"].eq(bound) & ranges["max"].eq(bound)])
                        for bound in bounds)
    endpoint_works = set(minimum).union(maximum)
    remaining_support = observation_estimable
    if observation_estimable is True and endpoint_works:
        remaining = ratings.loc[~ratings["Person"].isin(endpoint_works)].drop_duplicates()
        matrix, target = _design(remaining, levels, signs, rater, group, weights)
        remaining_support = None if matrix is None else _in_row_space(matrix, target, len(levels["Person"]))

    keys = [rater, "Score"] if group is None else [group, rater, "Score"]
    counts = scored.groupby(keys, observed=True).size()
    return dict(rating_min=int(bounds[0]), rating_max=int(bounds[1]),
                works_at_minimum=minimum, works_at_maximum=maximum,
                observation_estimable_without_endpoint_works=remaining_support,
                category_counts=[dict(score=int(score), count=int(count)) for score, count in
                                 scored["Score"].value_counts(sort=False).sort_index().items()],
                by_rater=[dict(group_level=key[0] if group is not None else None,
                               rater_level=key[-2], score=int(key[-1]), count=int(count))
                          for key, count in counts.items()])


def _planned_rows(data, person, facets):
    cols = [person, *facets]
    if (not isinstance(data, pd.DataFrame) or data.empty or not data.columns.is_unique
            or any(col not in data for col in cols)):
        raise ValueError("planned_assignments requires a nonempty table with the work and all selected facet columns")
    validate_rating_values(data, cols, source="planned assignment")
    if any(engine._blank_or_na_mask(data[col]).any() for col in cols):
        raise ValueError("Planned assignments require complete work and facet IDs")
    return data[cols].rename(columns={person: "Person"}).copy()


def _restoring_rows(observed, missing, target, n_person=0):
    space = RowSpace(observed, n_person, integer=True)
    if not space.available:
        return [None] * missing.shape[0]
    direction = space.integer_direction(target)
    return [not direction or space.integer_direction(missing[i]) == direction
            for i in range(missing.shape[0])]


def _compare_plan(observed, planned, levels, signs, rater, group, weights, person, observed_support):
    keys = list(planned.columns)
    roster = pd.MultiIndex.from_frame(planned)
    scored = pd.MultiIndex.from_frame(observed)
    missing = planned.loc[~roster.isin(scored)].sort_values(keys)
    extra = observed.loc[~scored.isin(roster)].sort_values(keys)
    planned_support = observed_support
    if not missing.empty or not extra.empty:
        matrix, target = _design(planned, levels, signs, rater, group, weights)
        planned_support = None if matrix is None else _in_row_space(matrix, target, len(levels["Person"]))
        del matrix
    completed_support = observed_support
    repair = [None]*len(missing)
    if observed_support is not True and not missing.empty:
        completed = pd.concat([observed, missing], ignore_index=True)
        matrix, target = _design(completed, levels, signs, rater, group, weights)
        completed_support = None if matrix is None else _in_row_space(matrix, target, len(levels["Person"]))
        if observed_support is False and completed_support is not None:
            repair = (_restoring_rows(matrix[:len(observed)], matrix[len(observed):], target, len(levels["Person"]))
                      if completed_support else [False]*len(missing))
    by_group = []
    groups = list(dict.fromkeys(term["group_level"] for term in weights))
    left, right = weights[0]["rater_level"], weights[1]["rater_level"]
    for code in groups:
        rows = [part if group is None else part.loc[part[group].eq(code)]
                for part in (planned, observed, missing, extra)]
        plan_works, scored_works = (set(part.loc[part[rater].eq(left), "Person"])
                                 & set(part.loc[part[rater].eq(right), "Person"]) for part in rows[:2])
        by_group.append(dict(group_level=code, planned_cells=len(rows[0]), observed_cells=len(rows[1]),
                             missing_cells=len(rows[2]), unplanned_cells=len(rows[3]),
                             planned_shared_works=sorted(plan_works), observed_shared_works=sorted(scored_works),
                             missing_shared_works=sorted(plan_works - scored_works)))
    return dict(planned_cells=len(planned), observed_planned_cells=len(planned)-len(missing),
                planned_observation_estimable=planned_support,
                completed_observation_estimable=completed_support,
                missing=[dict(assignment=row, restores_contrast=restores) for row, restores in
                         zip(missing.rename(columns={"Person": person}).to_dict("records"), repair, strict=True)],
                unplanned=extra.rename(columns={"Person": person}).to_dict("records"), by_group=by_group)


def check_rater_contrast(data, *, person, facets, score, rater, difference,
                         group=None, group_difference=None, rating_min=None, rating_max=None, positive_facets=None,
                         rating_levels=None, missing_codes=None, selection=None,
                         noncenter_facet="Person", anchors=None, group_anchors=None, planned_assignments=None,
                         shared_work_locations=False, assignment_score=None, work_facets=None, allocation="unknown", compare_methods=False, parallel_tasks=False, additional=None):
    """Trace shared persons/works and check structural support. By default no model is fitted.

    `difference=(a, b)` always means severity of a minus severity of b.
    With `group` and `group_difference=(g, h)`, compare that difference in
    g minus h using a rater-by-group interaction. Include every modeled facet
    in `facets`. Use a work ID as `person` to trace repeated scoring of works.
    For a group comparison, each work ID belongs to one group by default.
    Use `shared_work_locations=True` when repeated IDs deliberately refer to
    the same work location across groups.
    Supply `planned_assignments` with work and facet columns to compare the
    declared roster with the scored cells, without adding any responses.
    Supply both rubric endpoints to report category use and check design
    support after excluding works whose scores are all at one endpoint.
    The assignment summary counts distinct people and the smallest number
    whose removal disconnects the raters. matched_cells counts distinct
    combinations of person and all remaining facets recorded for both
    levels. matched_persons counts people with at least one such match.
    single_level_ids counts IDs with just one observed level of the
    comparison facet across the entire group, including other raters.
    These counts cannot detect differences outside the declared columns.
    A connected path does not imply
    comparable ability distributions. Optionally name an external, pre-rating
    score column in assignment_score to compare means, first minus second.
    work_facets lists identifiers in addition to the person for one performance.
    With a work key, keep allocation unknown unless assignment is documented.
    Proficiency routing (ability) or unknown allocation with different person
    sets holds the MML interval. Independent allocation requires a study record.
    With compare_methods=True, fit estimated-SD MML and JMLE on the same
    ratings for an observed, unanchored additive RSM pair. Exploratory only.
    With work_facets, also report an exploratory matched logit interval in
    paired. Use compare_methods="paired" for this check alone. Each deletion
    drops all of one person's ratings. Requires independent people, shared
    steps across readers within a cell and a common severity difference.
    If reader errors on one work may be shared, withhold the paired interval.
    For a separate fixed-size pilot, compare_methods={"max_change": 1, "max_rate": .2}
    checks how often mean absolute grade changes exceed a prespecified limit.
    This cannot establish parallel tasks. For matched readings of the same work,
    compare_methods={"step_spacing": None} gives the observed gap. Replace None
    with externally supported (lower, upper) limits in logits on adjacent
    threshold spacings for a person-level exploratory range. Requires common
    ordered steps per matched cell and constant severity. Read result["review"].

    For experimental blind comparisons prefer mfrmpy.experimental.compare_with_reference.
    For several readers set primary_reader in advance. Supply reader_groups
    and person_order together for an independent span check.
    For one blind reference grade per performance use
    compare_methods={"independent_reference": reference_grades}.
    This explicitly assumes conditionally independent reference errors.
    Match on person, work and criterion. Add an optional Boundary group
    in the reference table and max_width in logits to check its observed
    span. Read result["reference"] and result["review"].

    Replace step_spacing with {"pilot": pilot, "pilot_reader": "A"} for experimental local calibration.
    Provide a separate planned table with person, rater and grade columns,
    one grade per reader per person. Without location evidence a single
    sample provides only lower limits. For independent benchmark banks add
    Boundary (1, 2, ...) and distance=(lower, upper) bounding all cross-bank
    location differences between neighbors. width bounds each bank's span.
    external=(lower, upper) with tolerance checks transfer only. drift
    allows change from pilot to main. All distances are in logits.
    See same_work["calibration"]. Keep the pilot reader check separate.

    Use compare_methods="crossover" with one task column in work_facets only
    for two tasks. Match the same criterion in both task orders. Report the
    observed grade gap first. Set parallel_tasks=True only with evidence of
    independent errors between tasks, stable ability, common rubric steps
    and a fixed task shift to also estimate a severity difference.
    Document allocation="independent" and selection="planned" or reconcile
    a full planned roster. Read crossover["summary"]. No model is fitted.
    For an unanchored pair, additional=4 proposes up to four new readings,
    one per person, on the same works. Read additional["assignments"] and
    check the effect of one missing return. Scores never rank candidates.
    See the package guide for the meanings of the returned support states.
    """
    if not isinstance(data, pd.DataFrame) or (data.empty and planned_assignments is None):
        raise ValueError("A nonempty long-form ratings table is required")
    if not isinstance(facets, (list, tuple)) or rater not in facets:
        raise ValueError("rater must be one of the selected facets")
    if group is not None and (work_facets is not None or allocation != "unknown"):
        raise ValueError("Use work_facets for a single pair without a group contrast.")
    if (group is None) != (group_difference is None):
        raise ValueError("Supply group and group_difference together")
    if group is not None and (group not in facets or group == rater):
        raise ValueError("group must be a selected facet distinct from rater")
    if not isinstance(shared_work_locations, (bool, np.bool_)):
        raise ValueError("shared_work_locations must be True or False")
    facets = list(facets)
    across = isinstance(compare_methods, str) and compare_methods == "crossover"
    custom = isinstance(compare_methods, dict)
    paired_only = custom or across or (isinstance(compare_methods, str) and compare_methods == "paired")
    if not isinstance(parallel_tasks, (bool, np.bool_)) or (parallel_tasks and not across):
        raise ValueError("Use parallel_tasks=True only with compare_methods='crossover'")
    if not paired_only and not isinstance(compare_methods, (bool, np.bool_)):
        raise ValueError("Use compare_methods=True, False, 'paired' or 'crossover'")
    if custom and (not compare_methods or additional is not None):
        raise ValueError("Choose a task check or spacing limits. Plan assignments separately.")
    if paired_only and work_facets is None:
        raise ValueError("For paired comparisons declare work_facets, using [] for one work per person")
    from .._rubric import prepare, retained_selection, selection_rule
    selection = retained_selection(data, selection)
    hold = selection_rule(selection, False)
    data, rating_min, rating_max, scale = prepare(data, score, rating_min, rating_max, rating_levels, missing_codes)
    if compare_methods and (group is not None or anchors is not None or group_anchors is not None
                            or positive_facets is not None or noncenter_facet != "Person" or rating_min is None):
        raise ValueError("compare_methods requires both rubric endpoints, an unanchored pair and default coding")
    ratings, scores, keep = _observed_assignments(data, person, facets, score, rating_min, rating_max,
                                                  allow_empty=planned_assignments is not None)
    included = len(ratings)
    planned = None if planned_assignments is None else _planned_rows(planned_assignments, person, facets)
    for col in ratings:
        labels = engine.normalized_rating_ids(ratings[col])
        if planned is not None:
            expected = engine.normalized_rating_ids(planned[col])
            if issue := numeric_id_issue(ratings[col], expected) or numeric_id_issue(planned[col], labels):
                raise ValueError(issue)
            # Each roster has unambiguous spelling. Whitespace may differ
            # between rosters, but a string ID cannot stand in for a numeric ID.
            originals = pd.Series(
                [v.strip() if isinstance(v, str) else v for source in (ratings[col], planned[col]) for v in source],
                dtype=object, name=col)
            normalized = pd.Series(np.concatenate([labels.to_numpy(), expected.to_numpy()]))
            engine.validate_rating_id_mapping(originals, normalized)
            planned[col] = expected
        ratings[col] = pd.Categorical(labels)
    if planned is not None:
        planned = planned.drop_duplicates().reset_index(drop=True)
    rows = ratings.drop_duplicates()
    levels = {f: list(rows[f].cat.categories) for f in rows}
    if group is not None and not shared_work_locations:
        work_groups = rows[["Person", group]]
        if planned is not None:
            work_groups = pd.concat([work_groups, planned[["Person", group]]], ignore_index=True)
        if work_groups.drop_duplicates()["Person"].duplicated().any():
            raise ValueError(
                "Work IDs appear in multiple groups across observed and planned assignments. "
                "Use globally unique IDs for different works, for example by prefixing local IDs with the group. "
                "Set shared_work_locations=True only if repeated IDs denote the same work location across groups."
            )
    known = levels if planned is None else {f: sorted(set(levels[f]).union(planned[f])) for f in levels}
    pair = _pair(difference, known[rater], "difference")
    groups = _pair(group_difference, known[group], "group_difference") if group is not None else ()
    roles = dict(person_col=person, facet_cols=facets)
    origin, positive = basic_analysis.normalize_scale_orientation(noncenter_facet, positive_facets, **roles)
    observed = {f: set(names) for f, names in levels.items()}
    fixed = basic_analysis.normalize_anchor_records(anchors, observed_levels=observed, **roles)
    means = basic_analysis.normalize_group_anchor_records(group_anchors, observed_levels=observed,
                                                          fixed_records=fixed, **roles)
    signs = {f: 1 if f == "Person" or f in positive else -1 for f in levels}
    prior = None
    if assignment_score is not None:
        if (not isinstance(assignment_score, str) or assignment_score not in data
                or assignment_score in (person, score, *facets)):
            raise ValueError("assignment_score must name a separate pre-assignment column")
        prior = _prior_scores(data.loc[keep, assignment_score], ratings.Person)
    overlap, assignment = [], []
    for g in groups or (None,):
        subset = rows if group is None else rows.loc[rows[group].eq(g)]
        link = _overlap(subset, rater, pair, g)
        overlap.append(link)
        assignment.append(_assignment(subset, rater, pair, link, prior))
    # The joint interaction enters eta positively. Greater severity lowers eta.
    multiplier = -1 if groups else -signs[rater]
    weights = []
    for g, direction in zip(groups or (None,), (1, -1)):
        for level, side in zip(pair, (1, -1)):
            weights.append(dict(rater_level=level, group_level=g, weight=direction * side * multiplier))

    result = dict(status="audit_size_limit", person=person, rater=rater, group=group,
                  shared_work_locations=bool(shared_work_locations) if group is not None else None,
                  observation_estimable=None, fixed_by_anchors=None,
                  estimable_with_anchors=None, overlap=overlap, assignment=assignment, contrast_weights=weights,
                  facet_signs=signs, noncenter_facet=origin, anchors=fixed, group_anchors=means,
                  included_rows=included, excluded_rows=len(data) - included)

    # Planned levels only enter the observed design if a requested level has no scores.
    levels[rater] = sorted(set(levels[rater]).union(pair))
    if groups:
        levels[group] = sorted(set(levels[group]).union(groups))
    matrix, target = _design(rows, levels, signs, rater, group, weights, origin, fixed, means)
    if matrix is not None:
        obs = matrix[:len(rows)]
        data_support = _in_row_space(obs, target, len(levels["Person"]))
        constrained = matrix.shape[0] > len(rows)
        fixed_target = constrained and _in_row_space(matrix[len(rows):], target, len(levels["Person"]))
        conditional = (data_support or fixed_target or _in_row_space(matrix, target, len(levels["Person"]))) if constrained else None
        if data_support is None or fixed_target is None or (constrained and conditional is None):
            status = "audit_size_limit"
        elif fixed_target:
            status = "fixed_by_anchors"
        elif data_support:
            status = "observed"
        elif conditional:
            status = "anchor_dependent"
        else:
            start = len(levels["Person"])
            common = _in_row_space(obs[:, start:], target[start:])
            status = "audit_size_limit" if common is None else "common_location_only" if common else "unsupported"
        result.update(status=status, observation_estimable=data_support, fixed_by_anchors=fixed_target,
                      estimable_with_anchors=conditional)
        del obs
    del matrix
    if rating_min is not None:
        from .jmle_bias import record_lengths, support
        result["ratings_per_person"] = record_lengths(ratings)
        counts = result["record_support"] = support(ratings, scores, rating_min, rating_max)
        if work_facets is not None:
            work = pair_review.check_work(work_facets, facets, rater)
            # Count the whole roster. An unmatched reader can still influence
            # shared steps. Duplicated cells are reviewed separately.
            n = counts["SingleRatingPeople"] + counts["RepeatedPeople"]
            by_reader = rows.groupby(["Person", rater, *work], observed=True).size()
            multiple = rows.groupby("Person", observed=True)[rater].nunique().gt(1).sum()
            counts.update(SingleRatingShare=counts["SingleRatingPeople"]/n if n else None,
                          MultiReaderPeople=int(multiple), ReaderWorks=len(by_reader),
                          MultiMarkReaderWorks=int(by_reader.gt(1).sum()))
        result["score_support"] = _score_support(ratings, scores, (rating_min, rating_max), levels, signs,
                                                 rater, group, weights, result["observation_estimable"])
    if planned is not None:
        result["plan"] = _compare_plan(rows.astype(str), planned, known, signs, rater, group, weights, person,
                                       result["observation_estimable"])
    if scale or selection is not None:
        result.update(rating_scale=scale, selection=selection, hold_reason=hold)
    if additional is not None:
        if group is not None or fixed or means or rater in positive or origin != "Person":
            raise ValueError("Additional readings require an unanchored severity pair with default orientation")
        from .additional_ratings import _plan
        result["additional"] = _plan(additional, data, ratings, keep, person, facets,
                                     score, rater, pair, planned, hold)
    if group is None:
        paired = {} if compare_methods and not custom and not across and work_facets is not None else None
        counts = {} if work_facets is not None else None
        info = pair_review.inspect(ratings, scores, rater, pair, work_facets, person,
                                   allocation=allocation, paired=paired, counts=counts, planned=planned)
        if counts is not None:
            result["match_counts"] = counts
            # An observed sample statistic survives a selection hold. Never restore
            # a bound, a coded-scale point gap or a comparison on repeated keys.
            if hold and not scale and "MedianScoreGap" in info:
                result["observed_median"] = info["MedianScoreGap"]
        if hold or scale:
            for k in ("MedianScoreGap", "MedianLower", "MedianUpper"):
                info.pop(k, None)
        result["pair_evidence"] = info
        result["review"] = pair_review.message(info)
        roster = result.get("plan", {})
        roster_mismatch = bool(roster.get("missing") or roster.get("unplanned"))
        if across or custom:
            if across and (len(work_facets) > 1 or additional is not None):
                raise ValueError("Use one task column and plan crossover assignments separately")
            block = hold
            if roster_mismatch or not keep.all():
                block = "reconcile_roster"
            elif allocation != "independent":
                block = "allocation_review"
            elif selection != "planned" and planned is None:
                block = block or "selection_unconfirmed"
            if custom and "independent_reference" in compare_methods:
                from .reference import assess
                result["reference"] = assess(compare_methods, ratings, scores, pair,
                    (person, facets, rater, score), scale, (rating_min, rating_max),
                    block, info, _finite)
                result["review"] = result["reference"]["summary"]
                return result
            if custom:
                from .task_check import assess
                name = "task_check" if "max_change" in compare_methods else "same_work"
                local = None
                options = compare_methods
                if set(options) == {"step_spacing"} and isinstance(options["step_spacing"], dict):
                    from .local_spacing import calibrate
                    block = block or ("selection_unconfirmed" if selection != "planned" else None)
                    if not block:
                        excluded = set(data[person].dropna().astype(str).str.strip()) | set(known["Person"])
                        frame = options["step_spacing"].get("pilot")
                        if isinstance(frame, pd.DataFrame) and person in frame and frame.columns.is_unique:
                            if issue := numeric_id_issue(data[person].dropna(), frame[person].astype(str).str.strip()):
                                raise ValueError(issue)
                        local = calibrate(options["step_spacing"], pair, (person, rater, score),
                                          scale, (rating_min,rating_max), excluded, _finite)
                    options = {"step_spacing": local["step_spacing"] if local else None}
                result[name] = assess(ratings, scores-rating_min, rater, pair, work_facets,
                                      info, block, options, rating_max-rating_min, _finite, local)
                if local:
                    result[name]["calibration"] = local
                    result[name]["summary"] = local["summary"]+" Main sample. "+result[name]["summary"]
                result["review"] = result[name]["summary"]
                return result
            from .id_contrast import crossover
            result["crossover"] = crossover(ratings, scores, rater, pair,
                                             work_facets[0] if work_facets else None, info, block, parallel_tasks)
            result["review"] = result["crossover"]["summary"]
        if paired is not None:
            from .id_contrast import summarize
            # A different roster already blocks limits. Preserve a descriptive matched
            # point unless returns or selection are themselves unresolved.
            unmatched = ratings[rater].isin(pair).sum() != 2*info["MatchedCells"]
            incomplete = not keep.all() or (unmatched and not info["AllocationHold"])
            block = hold or selection_rule(selection, incomplete)
            if roster_mismatch:
                block = "reconcile_roster"
            result["paired"] = summarize(paired, pair, info, block)
            if paired_only:
                result["review"] = result["paired"]["summary"]
            else:
                result["review"] += " " + result["paired"]["summary"]
    if compare_methods and not paired_only:
        settings = dict(person=person, facets=facets, score=score, rating_min=rating_min, rating_max=rating_max)
        if selection is not None:
            settings["selection"] = selection
        comparison = result["sensitivity"] = _sensitivity(data, settings, rater, pair, hold or result["status"], work_facets, allocation)
        reasons = []
        if comparison["direction"] != "same_sign":
            reasons.append(comparison["direction"])
        if info.get("AllocationHold"):
            reasons.append("allocation_review")
        if comparison["jmle_bias"] and comparison["jmle_bias"]["DirectionReversed"]:
            reasons.append("bias_reversal")
        if comparison["zero_inclusion_changed"]:
            reasons.append("zero_inclusion_changed")
        if info["Review"] != "matched":
            reasons.append(info["Review"])
        if assignment[0]["min_link_persons"] == 1:
            reasons.append("single_link")
        if info.get("ProfileCheck"):
            reasons.append("profile_review")
        if info.get("DependenceCheck") == "size_limit":
            reasons.append("dependence_unchecked")
        if "paired" in result:
            direct = result["paired"]
            if direct["hold_direction"]:
                reasons.append(direct["reason"] or "paired_review")
            elif any(pd.notna(x) and x*direct["estimate"] < 0 for x in comparison["estimates"].Estimate):
                reasons.append("paired_sign_changed")
        # The fitted contrast uses the full roster even without a paired analysis.
        if roster_mismatch and "reconcile_roster" not in reasons:
            reasons.append("reconcile_roster")
        comparison.update(hold_direction=bool(reasons), review_reasons=reasons)
        if comparison["hold_direction"]:
            result["review"] += (" Hold the direction. MML and JMLE give opposite signs."
                                 if comparison["sign_changed"] else " Hold the direction. Review " + ", ".join(reasons) + ".")
        if assignment[0]["min_link_persons"] == 1:
            result["review"] += " Removing one ID breaks the link. Seek blind readings on other IDs."
    return result


def _check_requested_pairs(result, requests, data, *, step_facet=None, **columns):
    """Separate a whole-design check from the support for each named pair."""
    if any(not request.get("difference") for request in requests):
        raise ValueError("For check_design, give a facet and a difference pair in each interval request")
    result["design_ok"] = result["ok"]
    result["comparisons"] = []
    if not result["included_rows"] or result["status"] in {"invalid_input", "score_out_of_range"}:
        return
    for request in requests:
        facet, pair = request["facet"], request["difference"]
        if any(label != label.strip() for label in pair):
            raise ValueError("Use trimmed level labels in interval_requests")
        check = check_rater_contrast(data, rater=facet, difference=pair,
                                     work_facets=request.get("work_facets"),
                                     allocation=request.get("allocation", "unknown"), **columns)
        if result["rating_scale"]:
            check["rating_scale"] = result["rating_scale"]
        status = check["status"]
        link = check["overlap"][0]["kind"]
        shared = check["assignment"][0]["shared_persons"]
        ready = result["design_ok"] and status == "observed" and not check.get("hold_reason")
        evidence = check["pair_evidence"]
        if facet == step_facet:
            for field in ("DependenceP", "GapSize", "GapCells", "DependenceCheck"):
                evidence.pop(field, None)
            if evidence["Review"] == "within_work_dependence":
                evidence["Review"] = "matched" if evidence["MatchedIDs"] > 1 else "one_matched_id"
            check["review"] = pair_review.message(evidence)
        if pair_review.interval_issue(evidence):
            ready = False
            advice = check["review"].split("shared IDs. ", 1)[-1]
        elif check.get("hold_reason"):
            advice = "Review second-rating selection and losses before interpreting this comparison."
        elif status == "common_location_only" and link == "none":
            advice = ("Withhold the difference. A common population cannot supply missing ratings. "
                      "Check assignment records or arrange independent ratings of the same work across groups.")
        elif status in {"common_location_only", "unsupported"}:
            advice = "Check missing shared assignments and confounding with other facets."
        elif status == "audit_size_limit":
            advice = "Structural support could not be verified."
        elif status != "observed":
            advice = "Review the constraints determining this comparison."
        elif check.get("score_support", {}).get("observation_estimable_without_endpoint_works") is False:
            advice = "The link depends on extreme scores. Check JMLE calibration."
            ready = False
        elif not result["design_ok"]:
            advice = "Review the overall design warning before fitting."
        elif link == "indirect":
            path = check["overlap"][0]["path"]
            route = " → ".join([pair[0], *(edge["to_rater"] for edge in path)])
            advice = (f"The pair is connected indirectly via {route}. Verify work IDs and the ability mix across assignments. "
                      "A link alone cannot establish precision.")
        elif check["assignment"][0]["different_persons"]:
            advice = "Review the allocation of work and whether the sampled populations differ."
        else:
            advice = "Check the fitted interval and its permitted use."
        check.update(facet=facet, difference=pair, ready=ready, advice=advice)
        if "work_facets" in request and check.get("ratings_per_person"):
            check["estimator_guidance"] = _estimator_guidance(check, columns, step_facet)
        result["comparisons"].append(check)
        if not ready and result["ok"]:
            result.update(ok=False, status="comparison_review")
        if len(result["comparisons"]) <= 3:
            result["summary"] += f" {facet} {pair[0]} − {pair[1]} · {link} · {shared} shared IDs. {advice}"
            a = check["assignment"][0]
            if ready and ("work_facets" in request or evidence.get("ProfileCheck")):
                result["summary"] += " " + check["review"].split("shared IDs. ", 1)[-1]
            if a["observed_levels"] == 2 and shared:
                result["summary"] += (f" Only the two requested {facet} levels are present."
                                      " If the study includes more eligible levels, keep them in the data"
                                      " and specify the pair in interval_requests.")
            if a["single_level_ids"]:
                result["summary"] += (f" Across all levels, {a['single_level_ids']} of {a['total_ids']} "
                                      f"{columns['person']} IDs occur with only one {facet} level.")
            if shared and len(columns["facets"]) > 1 and "work_facets" not in request:
                others = ", ".join(c for c in columns["facets"] if c != facet)
                result["summary"] += (f" Matching on {columns['person']} and {others} gives "
                                      f"distinct combinations = {a['matched_cells']}, "
                                      f"IDs with matches = {a['matched_persons']}.")
                if not a["matched_cells"]:
                    result["summary"] += " No same-condition pairs. Interpret the model adjustment separately."
                result["summary_ja"] += (f" {columns['person']} と {others} の組合せまで共通するのは"
                                         f"{a['matched_cells']}組（{a['matched_persons']} ID）です。")
            result["summary_ja"] += (f" {facet} {pair[0]} − {pair[1]} の共通IDは{shared}件です。"
                                     + ("推定後に区間の用途を確認してください。" if ready else "比較の根拠を確認してください。"))
    if len(requests) > 3:
        held = sum(not pair["ready"] for pair in result["comparisons"])
        result["summary"] += f" {held} of {len(requests)} pairs need review. See comparisons for all pairs."
        result["summary_ja"] += f"全{len(requests)}組中{held}組は要確認です。comparisons を確認してください。"


def record_advice(counts):
    """Describe the design even when no matching gap can be checked."""
    parts = []
    if counts.get("SingleRatingShare"):
        parts.append(f"{counts['SingleRatingShare']:.1%} have one rating. "
                     f"{counts['MultiReaderPeople']} people have multiple readers. "
                     "People with one rating contribute no conditional information at a fixed person total.")
    elif counts.get("MultiMarkReaderWorks"):
        parts.append(f"All {counts['RepeatedPeople']} people have multiple marks. "
                     f"People with multiple readers · {counts['MultiReaderPeople']}.")
    if counts.get("MultiMarkReaderWorks"):
        parts.append(f"{counts['MultiMarkReaderWorks']} of {counts['ReaderWorks']} reader-work combinations "
                     "have multiple marks. Check dependence across criteria even without a diagnostic flag.")
    return " ".join(parts)


def _estimator_guidance(check, columns, step_facet):
    """Questions to settle before fitting a pair, independent of fitted effect sizes."""
    info = check["pair_evidence"]
    from .jmle_bias import length_summary, support_text
    counts = check["record_support"]
    note = " ".join(filter(None, [support_text(counts), record_advice(counts)]))
    prefix = note + " " if note else ""
    if counts.get("MultiMarkReaderWorks"):
        prefix += ("If dependence is possible, specify criterion_errors in compare_raters. "
                   "Plan one criterion per work or check matched ratings by person if pair assumptions hold. ")
        if len(columns["facets"]) == 2 and info.get("Allocation") == "independent" and not step_facet:
            prefix += ("Consider MML-impression only with one work per person and a defensible "
                       "normal reader-by-work shift. ")
        if len(columns["facets"]) == 3 and info.get("Allocation") == "independent" and not step_facet:
            prefix += ("With a task and a criterion, consider MML-impression for temporary shifts only. "
                       "Pairwise-impression also models persistent shifts if the same readers return across tasks. ")
    if not check["ready"]:
        return prefix + check["advice"]
    if check["excluded_rows"] or info.get("ProfileCheck") or info.get("DependenceCheck") == "size_limit":
        return prefix + "Review excluded ratings and within-work dependence before choosing a model."
    if info.get("AllocationHold") and info["Allocation"] == "unknown":
        return prefix + "Readers saw different people. Check assignment before choosing a population model."
    guidance = ("Ability-based assignment. Hold the common-population MML comparison."
                if info.get("AllocationHold") else
                "Consider MML with estimated SD if one normal population and ignorable assignment are defensible.")
    lengths = check["ratings_per_person"]
    guidance += f" {length_summary(lengths)} With short records JMLE contrasts can be biased."
    if counts["InteriorSingleRatingPeople"] and not step_facet:
        guidance += (" Single ratings can alter shared steps and the JMLE adjustment."
                     " Plan a sensitivity check on people with multiple ratings.")
    if (info["Review"] == "matched" and not step_facet and not check.get("rating_scale")
            and not check["anchors"] and not check["group_anchors"]
            and check["noncenter_facet"] == "Person" and all(check["facet_signs"][k] == -1 for k in columns["facets"])):
        k = int(columns["rating_max"])-int(columns["rating_min"])+1
        n = lengths["maximum"]
        if counts["NonExtremeRepeatedPeople"] and n <= 16 and k**n <= 100_000:
            guidance += (" For planned independent marks with shared steps and ignorable selection "
                         "within person totals, consider CML in compare_raters.")
    if counts.get("MultiMarkReaderWorks"):
        guidance = "The following pooled options require conditional independence across criteria. " + guidance
    return prefix + guidance
