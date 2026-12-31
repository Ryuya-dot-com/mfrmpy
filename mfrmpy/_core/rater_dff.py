"""One retained, observation-supported group contrast from a school–rater RSM."""
import json

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import basic_analysis, engine, output_qualification, project, structural_intervals
from .._rubric import selection_rule
from ._selection import validate_rating_values
from .rater_contrast import _finite, _overlap, _pair, check_rater_contrast, interval_landmarks


TITLE = "Prespecified group DFF contrast"
OVERLAP = "Group DFF shared works"
SCORES = "Group DFF category use"
PLAN = "Group DFF assignment coverage"
GAPS = "Group DFF assignment discrepancies"
NOTE = ("Severity logits for one prespecified contrast. Positive means the first rater is relatively "
        "stricter in the first group. When shown, the interval and Wald test are fixed-SD model approximations. "
        "An interval spanning zero can include differences large enough to matter. Coverage evidence is specific "
        "to the simulated models and assignments. Inspect shared works, tasks and rubric use. "
        "Conditional bias diagnostics are exploratory.")


def cell_label(rater, group):
    return json.dumps([rater, group], ensure_ascii=False)


def prepare_rater_dff_data(data, *, rater, group, cell_facet):
    """Add validated composite levels and preserve missing rater or group IDs."""
    if (not isinstance(data, pd.DataFrame) or not data.columns.is_unique or rater == group
            or any(col not in data for col in (rater, group))
            or not isinstance(cell_facet, str) or not cell_facet.strip() or cell_facet in data
            or cell_facet in {"Person", "Score", "Weight"}):
        raise ValueError("Select distinct rater and group columns and a new composite facet name")
    keys = data[[rater, group]]
    validate_rating_values(keys, [rater, group])
    complete = ~keys.apply(engine._blank_or_na_mask).any(axis=1).to_numpy()
    labels = np.full(len(data), None, dtype=object)
    normalized = keys.iloc[complete].apply(engine.normalized_rating_ids)
    labels[complete] = [cell_label(*row) for row in normalized.itertuples(index=False, name=None)]
    return data.assign(**{cell_facet: pd.array(labels, dtype="string")})


def _comparison_options(important_difference=None, interval_level=None, min_ratings=None):
    values = {}
    if min_ratings is not None:
        if not basic_analysis._is_int(min_ratings) or min_ratings < 1:
            raise ValueError("min_ratings must be a positive integer")
        values["min_ratings"] = int(min_ratings)
    if important_difference is not None:
        values["important_difference"] = _finite(important_difference, "important_difference")
    if interval_level is not None:
        values["interval_level"] = _finite(interval_level, "interval_level")
        if not 0 < values["interval_level"] < 1:
            raise ValueError("interval_level must be between zero and one")
    return values


def with_rater_dff(analysis, *, rater, group, difference, group_difference, cell_facet, planned_assignments=None,
                   important_difference=None, interval_level=None, min_ratings=None):
    """Retain one ordered severity contrast on a fitted composite-facet analysis.

    The composite facet uses JSON arrays [rater, group] as level labels. The
    original columns must be retained. An existing interval request on the
    composite facet supplies the information for a model-based interval.
    An optional planned roster is retained as assignment diagnostics.
    Creating or displaying this record never refits the model.
    """
    project.validate_analysis(analysis)
    _validate_model(analysis, cell_facet)
    options = _comparison_options(important_difference, interval_level, min_ratings)
    fit = analysis.get("fit_settings", {})
    facets = fit.get("facet_cols", [])
    raw = _fitted_input(analysis)
    if cell_facet not in facets or rater == group or any(
        col not in raw or col in [*facets, fit["person_col"], fit["score_col"]] for col in (rater, group)
    ):
        raise ValueError("Select a fitted composite facet and the original, distinct rater and group columns")
    settings = dict(rater=rater, group=group, cell_facet=cell_facet,
                    difference=list(_pair(difference, None, "difference")),
                    group_difference=list(_pair(group_difference, None, "group_difference")))
    previous = analysis.get("rater_dff", {})
    if planned_assignments is None and previous.get("settings") == settings and "plan" in previous["audit"]:
        # A requested level can exist only in the roster, not in the fitted scores.
        audit = previous["audit"]
        try:
            _check_assignments(analysis)
        except ValueError as exc:
            raise ValueError("Resupply planned_assignments to compare the roster with the fitted rows") from exc
    else:
        audit = check_rater_contrast(
            raw, person=fit["person_col"], score=fit["score_col"], rating_min=fit["rating_min"],
            rating_max=fit["rating_max"], facets=[f for f in facets if f != cell_facet] + [rater, group],
            rater=rater, group=group, difference=difference, group_difference=group_difference,
            planned_assignments=planned_assignments,
        )
        audit["excluded_rows"] += len(analysis["input_data"]) - len(raw)
    out = dict(analysis, rater_dff=dict(version=1, analysis_id=analysis["analysis_id"], settings=settings,
                                       audit=audit, **options))
    out["content_fingerprint"] = project.content_fingerprint(out)
    project.validate_analysis(out)
    return out


def validate_entry(analysis, entry):
    if not isinstance(entry, dict) or not isinstance(entry.get("settings"), dict) or not isinstance(entry.get("audit"), dict):
        raise project.ProjectError("Group DFF requires a retained request and assignment evidence")
    settings = entry.get("settings", {})
    audit = entry.get("audit", {})
    try:
        _comparison_options(entry.get("important_difference"), entry.get("interval_level"), entry.get("min_ratings"))
    except ValueError as exc:
        raise project.ProjectError(str(exc)) from exc
    fit = analysis.get("fit_settings", {})
    if (entry.get("version") != 1 or entry.get("analysis_id") != analysis["analysis_id"]
            or set(settings) != {"rater", "group", "difference", "group_difference", "cell_facet"}
            or settings["cell_facet"] not in fit.get("facet_cols", [])
            or any(settings[key] != audit.get(key) for key in ("rater", "group"))
            or audit.get("person") != fit.get("person_col")):
        raise project.ProjectError("Group DFF request or assignment evidence does not match the calibration")
    raters, groups = settings["difference"], settings["group_difference"]
    if (any(not isinstance(pair, list) or len(pair) != 2 or any(not isinstance(x, str) for x in pair)
            or pair[0] == pair[1] for pair in (raters, groups))
            or [g["group_level"] for g in audit.get("overlap", [])] != groups
            or [(t["rater_level"], t["group_level"], t["weight"]) for t in audit.get("contrast_weights", [])]
            != [(r, g, w) for g, weights in zip(groups, [(-1, 1), (1, -1)], strict=True)
                for r, w in zip(raters, weights, strict=True)]):
        raise project.ProjectError("Group DFF order or weights disagree with the assignment evidence")
    plan = audit.get("plan")
    if "plan" in audit and (not isinstance(plan, dict)
            or any(not isinstance(plan.get(k), list) for k in ("by_group", "missing", "unplanned"))
            or [row["group_level"] for row in plan["by_group"]] != groups):
        raise project.ProjectError("Planned assignment evidence does not match the requested groups")
    if plan is not None:
        columns = {fit["person_col"], settings["group"], settings["rater"],
                   *(f for f in fit["facet_cols"] if f != settings["cell_facet"])}
        seen = set()
        for item in plan["missing"]:
            assignment = item.get("assignment") if isinstance(item, dict) else None
            if (not isinstance(assignment, dict) or set(assignment) != columns
                    or not all(isinstance(v, str) and v.strip() for v in assignment.values())
                    or "restores_contrast" not in item
                    or (item["restores_contrast"] is not None and (
                        not isinstance(item["restores_contrast"], bool) or audit.get("observation_estimable") is not False))
                    or frozenset(assignment.items()) in seen):
                raise project.ProjectError("Invalid missing assignment or restoration result")
            seen.add(frozenset(assignment.items()))
        for g in plan["by_group"]:
            count = sum(item["assignment"][settings["group"]] == g["group_level"] for item in plan["missing"])
            if count != g.get("missing_cells"):
                raise project.ProjectError("Missing assignment counts disagree with the planned coverage")
    support = audit.get("score_support")
    if "score_support" in audit and (not isinstance(support, dict)
            or any(not isinstance(support.get(k), list) for k in ("works_at_minimum", "works_at_maximum", "by_rater"))
            or (support.get("rating_min"), support.get("rating_max")) != (fit.get("rating_min"), fit.get("rating_max"))):
        raise project.ProjectError("Group DFF category evidence does not match the rubric")


def _validate_model(analysis, cell):
    result = analysis.get("result", {})
    cfg = result.get("config", {})
    if (cfg.get("model") != "RSM" or cfg.get("method") != "MML" or cfg.get("estimate_population_sd")
            or cell not in cfg.get("facet_names", []) or cfg["facet_signs"].get(cell) != -1
            or analysis["fit_settings"].get("anchors") or analysis["fit_settings"].get("group_anchors")):
        raise ValueError("Group DFF requires an unanchored fixed-SD MML RSM and a negative composite facet")


def _fitted_input(analysis):
    prep = analysis["result"]["prep"]
    row_audit = prep.get("row_audit")
    if not isinstance(row_audit, pd.DataFrame) or "IncludedInLikelihood" not in row_audit:
        raise ValueError("No retained row audit matches the fitted ratings to the assignments")
    used = row_audit["IncludedInLikelihood"].to_numpy(dtype=bool)
    if len(used) != len(analysis["input_data"]) or used.sum() != len(prep["data"]):
        raise ValueError("Fitted ratings and assignment evidence are different")
    return analysis["input_data"].iloc[used]


def _check_assignments(analysis):
    entry = analysis["rater_dff"]
    settings = entry["settings"]
    cell = settings["cell_facet"]
    raw = _fitted_input(analysis)
    validate_rating_values(raw, [settings["rater"], settings["group"]])
    fitted = analysis["result"]["prep"]["data"]
    if len(raw) != entry["audit"]["included_rows"]:
        raise ValueError("Fitted ratings and assignment evidence are different. Repeat with_rater_dff().")
    labels = [engine.normalized_rating_ids(raw[k]).tolist() for k in (settings["rater"], settings["group"])]
    if (any(not label for values in labels for label in values)
            or [cell_label(*pair) for pair in zip(*labels, strict=True)] != fitted[cell].astype(str).tolist()):
        raise ValueError("Composite levels disagree with the original rater and group labels")
    owners = pd.DataFrame(dict(Person=fitted["Person"].tolist(), rater=labels[0], group=labels[1]))
    groups = settings["group_difference"]
    if not set(labels[1]) <= set(groups) or owners.groupby("Person").group.nunique().gt(1).any():
        raise ValueError("Group DFF requires two groups with each work belonging to one group")
    # A path is necessary, but cannot replace the original full design check.
    paths = [_overlap(owners.loc[owners.group.eq(g)], "rater", settings["difference"], g) for g in groups]
    audit = entry["audit"]
    observed = audit["status"] == "observed"
    if (paths != audit["overlap"] or observed != (audit.get("observation_estimable") is True)
            or (observed and not all(p["path"] for p in paths))):
        raise ValueError("Shared works or assignment support disagree with the fitted ratings. Repeat with_rater_dff().")


def _model_point(analysis, cell, weights):
    _validate_model(analysis, cell)
    result = analysis["result"]
    cfg = result["config"]
    if cell in cfg.get("dummy_facets", ()):
        raise ValueError("The model fixes the composite facet at zero. No group DFF effect was estimated.")
    support = output_qualification.audit_boundary_and_support(result)
    if not support["active"] or support["hypergraph_components"] != 1 or support["disconnected_facets"] - {cell}:
        raise ValueError("Connectivity review failed outside the composite facet")
    reason = project.input_refit_reason(analysis) or output_qualification.calibration_screening_block_message(result)
    if reason:
        raise ValueError(reason)
    cells = cfg["facet_levels"][cell]
    if not weights.keys() <= set(cells):
        raise ValueError("The fitted levels do not include all four contrast cells")
    point = np.array([weights.get(level, 0) for level in cells]) @ result["params"]["facets"][cell]
    if not np.isfinite(point):
        raise ValueError("Nonfinite group DFF estimate")
    return float(point)


def _interval(analysis, cell, weights, estimate):
    level = analysis["rater_dff"].get("interval_level")
    matches = [e for e in analysis.get("interval_analyses", [])
               if e["settings"]["facet"] == cell and e["settings"].get("difference") is None
               and "contrasts" not in e["settings"] and e["status"] != "derived"
               and (level is None or e["settings"]["level"] == level)]
    if not matches:
        if level is not None:
            raise ValueError(f"No retained information review for the composite facet levels at {100*level:g}%")
        raise ValueError("No retained information review for the composite facet levels")
    if len(matches) > 1:
        raise ValueError("Multiple composite-facet intervals retained. Specify interval_level in with_rater_dff().")
    entry = matches[0]
    if entry["status"] != "computed":
        raise ValueError(entry["reason"])
    record = entry["record"]
    structural_intervals.read_structural_intervals(analysis["result"], record)
    checks, covariance = structural_intervals._assess(record)
    # A group location shift cancels for this observation-supported contrast.
    failed = [c["check"] for c in checks if not c["passed"] and c["check"] != "person_facet_connectivity"]
    if failed:
        raise ValueError(", ".join(failed))
    cells = [t["Level"] for t in record["targets"]]
    if cells != analysis["result"]["config"]["facet_levels"][cell]:
        raise ValueError("Retained information levels disagree with the fitted composite facet")
    linear = np.array([weights.get(level, 0) for level in cells]) @ np.asarray(record["target_jacobian"])
    variance = float(linear @ covariance @ linear)
    if not np.isfinite(variance) or variance <= 0 or not np.isclose(
        linear @ record["coordinates"], estimate, rtol=0, atol=1e-12
    ):
        raise ValueError("Invalid contrast variance or inconsistent retained estimate")
    se = float(np.sqrt(variance))
    level = record["level"]
    half = float(norm.ppf(.5 + level/2) * se)
    return dict(SE=se, Lower=estimate-half, Upper=estimate+half, CI_Level=level,
                WaldP=float(2*norm.sf(abs(estimate)/se)), Status="model_approximation", Reason="")


def report(analysis):
    entry = analysis["rater_dff"]
    s, audit = entry["settings"], entry["audit"]
    r1, r2 = s["difference"]
    g1, g2 = s["group_difference"]
    target = f"({r1} − {r2}) in {g1} minus {g2}"
    row = dict(Target=target, RaterFacet=s["rater"], GroupFacet=s["group"], WorkColumn=audit["person"],
               Rater1=r1, Rater2=r2, Group1=g1, Group2=g2, Unit="severity logits",
               AssignmentSupport=audit["status"], Estimate=None, SE=None, Lower=None, Upper=None,
               CI_Level=None, WaldP=None, Status="withheld", Reason=audit["status"],
               CoverageQualified=False, SupportsFormalInference=False)
    try:
        _check_assignments(analysis)
    except ValueError as exc:
        row.update(AssignmentSupport="unverified", Reason=str(exc))
    if row["AssignmentSupport"] == "observed":
        weights = {cell_label(t["rater_level"], t["group_level"]): -t["weight"] for t in audit["contrast_weights"]}
        try:
            row.update(Estimate=_model_point(analysis, s["cell_facet"], weights), Status="point_only")
            if hold := selection_rule(analysis.get("rating_selection"), False):
                row["Reason"] = hold
            else:
                row.update(_interval(analysis, s["cell_facet"], weights, row["Estimate"]))
        except ValueError as exc:
            row["Reason"] = str(exc)
    elif row["AssignmentSupport"] != "unverified":
        row["Reason"] = {
            "common_location_only": "Observed assignments do not support the contrast with separate work locations.",
            "unsupported": "Observed assignments do not identify the requested group contrast.",
            "audit_size_limit": "Assignment review exceeds the supported calculation size.",
        }.get(audit["status"], audit["status"])
    if "interval_level" in entry:
        row["RequestedIntervalLevel"] = entry["interval_level"]
    if "important_difference" in entry:
        row.update(interval_landmarks(row["Lower"], row["Upper"], entry["important_difference"]))
    if row["AssignmentSupport"] == "unverified":
        return row, []
    scores = audit.get("score_support")
    if scores is not None:
        row["AssignmentSupportWithoutEndpointWorks"] = scores["observation_estimable_without_endpoint_works"]
        endpoint_works = set(scores["works_at_minimum"]).union(scores["works_at_maximum"])
    overlap = []
    for group in audit["overlap"]:
        for link in group["path"] or [dict(from_rater=r1, to_rater=r2, persons=[])]:
            overlap.append(dict(Group=group["group_level"], Path=group["kind"], FromRater=link["from_rater"],
                                ToRater=link["to_rater"], SharedWorks=len(link["persons"]),
                                WorkIDs=json.dumps(link["persons"], ensure_ascii=False)))
            if scores is not None:
                overlap[-1]["EndpointWorks"] = len(endpoint_works.intersection(link["persons"]))
    return row, overlap


def _group_counts(analysis, categories):
    """Count distinct work IDs in each group, independently of task repetitions."""
    entry = analysis["rater_dff"]
    settings = entry["settings"]
    raw = _fitted_input(analysis)
    cols = [settings["group"], settings["rater"], analysis["fit_settings"]["person_col"]]
    works = raw[cols].reset_index(drop=True).apply(engine.normalized_rating_ids)
    works.columns = ["Group", "Rater", "Work"]
    group = works.groupby("Group")
    summary = group.Work.agg(GroupRatings="size", GroupWorks="nunique")
    by_rater = works.groupby(["Group", "Rater"]).Work.agg(RaterRatings="size", RaterWorks="nunique")
    unique = works.drop_duplicates()
    shared = unique.groupby(["Group", "Work"]).Rater.transform("size").gt(1)
    counts = unique.loc[shared].groupby(["Group", "Rater"]).size()
    by_rater["SharedWorks"] = counts.reindex(by_rater.index, fill_value=0)
    pair = unique.loc[unique.Rater.isin(settings["difference"])]
    direct = pair.groupby(["Group", "Work"]).size().eq(2).groupby(level=0).sum()
    summary["PairSharedWorks"] = direct.reindex(summary.index, fill_value=0)
    raters = set(works.Rater).union(settings["difference"])
    for item in entry["audit"].get("plan", {}).get("missing", []):
        raters.add(item["assignment"][settings["rater"]])
    groups = sorted(settings["group_difference"])
    summary = summary.reindex(groups, fill_value=0)
    raters = sorted(raters)
    pairs = pd.MultiIndex.from_product([groups, raters], names=["Group", "Rater"])
    by_rater = by_rater.reindex(pairs, fill_value=0)
    ratings = by_rater.RaterRatings
    by_rater["CountStatus"] = np.where(ratings.eq(0), "no_ratings", "observed")
    if (minimum := entry.get("min_ratings")) is not None:
        by_rater["MinRatings"] = minimum
        by_rater.loc[ratings.gt(0), "CountStatus"] = "below_min_obs"
        by_rater.loc[ratings.ge(minimum), "CountStatus"] = "met"
        by_rater["MeetsBothGroups"] = ratings.ge(minimum).groupby(level="Rater").transform("all")
    scores = entry["audit"]["score_support"]
    levels = range(scores["rating_min"], scores["rating_max"] + 1)
    keys = ["Group", "Rater", "Score"]
    index = pd.MultiIndex.from_product([groups, raters, levels], names=keys)
    categories = categories.set_index(keys).reindex(index, fill_value=0).reset_index()
    return categories.join(summary, on="Group").join(by_rater, on=["Group", "Rater"])


def tables(analysis):
    row, overlap = report(analysis)
    if row["AssignmentSupport"] == "unverified":
        return [(TITLE, pd.DataFrame([row]), NOTE)]
    audit = analysis["rater_dff"]["audit"]
    scores = audit.get("score_support")
    overlap_note = "Shared work IDs on each observed link of the specified comparison."
    if scores is not None:
        overlap_note += " EndpointWorks counts shared works whose full ratings are all at one rubric endpoint."
        overlap_note += " The contrast table checks assignment support after dropping endpoint works for CML review."
    tables = [(TITLE, pd.DataFrame([row]), NOTE),
              (OVERLAP, pd.DataFrame(overlap), overlap_note)]
    if scores is not None:
        rows = [dict(Group=item["group_level"], Rater=item["rater_level"], Score=item["score"], Ratings=item["count"])
                for item in scores["by_rater"]]
        categories = _group_counts(analysis, pd.DataFrame(rows, columns=["Group", "Rater", "Score", "Ratings"]))
        tables.append((SCORES, categories,
                       f"Ratings counts observations in each score category from {scores['rating_min']} to "
                       f"{scores['rating_max']}. No ratings in a group is distinct from an unused score. "
                       "The optional minimum counts ratings per rater in each group. It only describes coverage. "
                       "Group and rater totals "
                       "repeat across scores. Count each total once. Works are distinct work IDs. SharedWorks "
                       "counts works shared with any other rater in the group. PairSharedWorks counts works "
                       "scored by both raters in the requested pair."))
    plan = audit.get("plan")
    if plan is not None:
        group = audit["group"]
        outcomes = [(e["assignment"][group], e["restores_contrast"]) for e in plan["missing"]]
        summary = [dict(Group=g["group_level"], PlannedCells=g["planned_cells"], ObservedCells=g["observed_cells"],
                        MissingCells=g["missing_cells"], UnplannedCells=g["unplanned_cells"],
                        RestoringCells=outcomes.count((g["group_level"], True)),
                        InsufficientCells=outcomes.count((g["group_level"], False)),
                        UncheckedCells=outcomes.count((g["group_level"], None)),
                        PlannedSharedWorks=len(g["planned_shared_works"]),
                        ObservedSharedWorks=len(g["observed_shared_works"]),
                        MissingSharedWorkIDs=json.dumps(g["missing_shared_works"], ensure_ascii=False),
                        PlannedSupport=plan["planned_observation_estimable"],
                        SupportIfAllMissingCompleted=plan["completed_observation_estimable"])
                   for g in plan["by_group"]]
        gaps = [dict(Kind="planned_missing", Assignment=json.dumps(e["assignment"], ensure_ascii=False),
                     RestoresContrastOnItsOwn=e["restores_contrast"]) for e in plan["missing"]]
        gaps.extend(dict(Kind="observed_unplanned", Assignment=json.dumps(e, ensure_ascii=False),
                         RestoresContrastOnItsOwn=None) for e in plan["unplanned"])
        tables.extend([
            (PLAN, pd.DataFrame(summary), "Counts of unique work-by-facet cells and directly shared works. "
             "RestoringCells, InsufficientCells and UncheckedCells split missing cells by the effect of "
             "adding each one alone. Plan and completion support apply to the whole contrast without anchors."),
            (GAPS, pd.DataFrame(gaps, columns=["Kind", "Assignment", "RestoresContrastOnItsOwn"]),
             "Restoration checks structural support for the contrast if this cell alone were scored. "
             "This check makes no claim about precision or what score would be obtained."),
        ])
    return tables
