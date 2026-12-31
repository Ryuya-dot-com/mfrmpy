"""One prespecified question, original estimates and a common reporting direction."""
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import pandas as pd

from ._core.jmle_bias import length_summary, support_text
from ._core.rater_contrast import check_rater_contrast, record_advice
from ._rubric import selection_rule
from ._core.interval_reporting import brief_number, interval_text


@dataclass
class RaterComparison:
    """Positive evidence values mean higher scores by the first reader. See details for native signs."""
    target: str
    difference: tuple[str, str]
    status: str
    less_severe_reader: str | None
    reasons: tuple[str, ...]
    summary: str
    evidence: pd.DataFrame
    details: dict

    @property
    def coverage(self) -> pd.DataFrame:
        """Distinct units in reader order. Completed counts only the exact planned matches returned."""
        return pd.DataFrame.from_dict(self.details["match_counts"], orient="index").astype("Int64")

    @property
    def criterion_returns(self) -> pd.DataFrame:
        """Planned grade bounds and other observed marks, when roster keys are verified."""
        return pd.DataFrame(self.details.get("returns_by_criterion", ()))

    @property
    def criterion_ties(self) -> pd.DataFrame:
        """Observed and expected ties by criterion pair and eligible raw total."""
        return pd.DataFrame(self.details.get("impression", {}).get("tie_cells", ()))

    @property
    def centered_steps(self) -> pd.DataFrame:
        """Adjacent step locations relative to each center, in rubric order."""
        table = pd.DataFrame(self.details.get("impression", {}).get("centered_steps", {}))
        table.index = pd.RangeIndex(1, len(table)+1, name="Step")
        return table

    @property
    def variance_components(self) -> pd.DataFrame:
        """SD, boundary flags and local loss slope per variance for the four-component fit."""
        return pd.DataFrame(self.details.get("impression", {}).get("variance_diagnostics", ()))

    def __repr__(self):
        return self.summary


_ADVICE = {
    "unsupported": "The observed assignment does not identify this difference. Check shared work and confounding.",
    "common_location_only": "Identification would require common population locations. Review the allocation.",
    "audit_size_limit": "The design check exceeded its size limit. Identification is unresolved.",
    "reader_errors": "Check blind independent scoring before interpreting severity.",
    "variance_boundary": "A variance is near zero. Keep the point as sensitivity only. No interval.",
    "no_returning_reader": "No reader rated the same person on different tasks. "
                           "Repeat some reader assignments to separate persistent and temporary shifts.",
    "no_cross_link": "Link different tasks for one person through different readers.",
    "single_replication": "One person alone supports a pair type. Keep only the sensitivity point.",
    "few_clusters": "Too few independent person scores for joint uncertainty. Keep only the sensitivity point.",
    "no_shared_works": "Separating work and reader-by-work requires works with multiple readers.",
    "no_repeated_criteria": "Use multiple criteria scored by the same reader on the same work.",
    "no_repeated_people": "Separating person and work requires people observed on multiple tasks.",
    "insufficient_blocks": "Use multiple readers per work and multiple criteria per reader to separate variances.",
    "impression_limit": "An estimate reached the search limit. Inspect category and reader support.",
    "impression_convergence": "The reader-by-work optimization did not converge.",
    "impression_quadrature": "The integrated likelihood or curvature changed with quadrature order.",
    "impression_size": "The design exceeds the supported reader-by-work calculation size.",
    "unused_criterion_category": "A criterion lacks a grade. Inspect category support before fitting separate steps.",
    "binary_steps": "Binary grades have no separate step spacing. Use shared steps.",
    "unused_category": "Check the unused rubric category. No adjacent step is inferred across it.",
    "criterion_errors": "Check how one reader scored several criteria on a work. "
                        "Use a prespecified criterion or justify the dependence model.",
    "conditional_bias_reversal": "The conditional sensitivity point reverses direction. Review sparse support.",
    "unverified_returns": "Resolve blank identifiers, duplicate or unexpected assignments before fitting.",
    "reconcile_roster": "Check missing or unexpected ratings against the planned roster.",
    "allocation_review": "Review how the two readers were assigned.",
    "profile_review": "Check similar criterion columns against the original records.",
    "dependence_unchecked": "The within-work diagnostic exceeded its size limit. Review dependent marks.",
    "within_work_dependence": "Check clustered marks within performances.",
    "identical_profiles": "Check copied criteria against the original records.",
    "repeated_cells": "Resolve repeated scoring occasions.",
    "no_matches": "Arrange blind ratings of the same work and criterion.",
    "single_link": "Removing one person breaks the link. Add shared work from other people.",
    "one_matched_id": "Add matched ratings from more people.",
    "reversed": "The MML and JMLE point estimates point in opposite directions. Review the assignment and population model.",
    "paired_sign_changed": "Matched and full-model estimates point in different directions. Check the matched subset.",
    "different_patterns": "Observed scores and the model point in different directions. Check task mix and weighting.",
    "incomplete": "Check the missing model interval and its reason in the evidence table.",
    "includes_zero": "The primary interval includes zero.",
    "all_tied": "All matched marks agree. Obtain independent performances before comparing severity.",
    "one_direction": "All disagreements point one way. A finite paired estimate is unavailable.",
    "few_informative_ids": "Fewer than six people have unequal marks. Seek shared work from more people.",
    "unstable_deletion": "Removing one person removes a direction of disagreement. Seek more shared work.",
    "no_spread": "Deleting a person does not change the estimate. Check for repeated profiles.",
    "undetermined": "The model estimates do not establish a common direction.",
    "paired_review": "The matched comparison does not resolve the direction.",
    "zero_inclusion_changed": "The fitted intervals differ on whether they include zero.",
    "pattern_limit": "Exact enumeration exceeds the short-record limit. Keep the observed scores.",
    "no_informative_totals": "No record permits a different pattern with the same person total.",
    "rank_deficient": "Person totals leave this contrast unidentified. Check the task and reader links.",
    "separation": "The conditional contrast has no finite estimate. Seek independent, overlapping marks.",
    "reduced_support": "Some compatible patterns have zero fitted mass. Review separation.",
    "bias_reversal": "The first-order adjustment reverses the JMLE direction. Review short records.",
    "selection_unconfirmed": "Check how the retained ratings were selected.",
    "score_selection": "Ratings were selected by score. Obtain independently selected work.",
    "fixed_quota": "Review quota sampling before generalizing.",
}


def _row(name, scope, value, se, lo, hi, use, reason="", *, scores=False):
    # Both endpoints must change places when severity is expressed toward higher scores.
    if not scores:
        value = -value if pd.notna(value) else None
        lo, hi = (-hi, -lo) if pd.notna(lo) and pd.notna(hi) else (None, None)
    return dict(Method=name, Target=scope, Unit="points" if scores else "logits",
                Estimate=value, SE=se, Lower=lo, Upper=hi, Use=use, Reason=reason or "")


def _scores(audit):
    info = audit["pair_evidence"]
    gap = info.get("MedianScoreGap", audit.get("observed_median"))
    counts = audit["match_counts"]["Marks"]
    unmatched = counts["First"] + counts["Second"] != 2 * counts["Matched"]
    plan = audit.get("plan", {})
    reasons = []
    if plan.get("missing") or plan.get("unplanned") or audit["excluded_rows"]:
        reasons.append("reconcile_roster")
    if info["AllocationHold"] and info["MatchedCells"]:
        reasons.append("allocation_review")
    if block := selection_rule(audit.get("selection"), unmatched and gap is not None):
        reasons.append(block)
    if info.get("ProfileCheck") and info["Review"] != "identical_profiles":
        reasons.append("profile_review")
    if gap is None:
        if not info["MatchedCells"]:
            reasons.append("no_matches")
        reasons.append(info["Review"])
    # Separate the observed median from population bounds and the logit decision.
    reason = info["Review"] if gap is None else (reasons[0] if reasons else "")
    if gap is not None and not reason and "MedianLower" not in info:
        reason = "few_matched_people"
    row = _row("Median", "Per-person matched gap", gap, None,
               None if reason else info["MedianLower"], None if reason else info["MedianUpper"],
               "descriptive" if gap is not None else "withheld", reason, scores=True)
    return row, reasons


def _support_lines(audit):
    info = audit["pair_evidence"]
    marks = audit["match_counts"]["Marks"]
    lines = []
    if (info["SharedIDs"] != info["MatchedIDs"] or info["SharedWorks"] != info["MatchedWorks"]
            or marks["First"] != marks["Matched"] or marks["Second"] != marks["Matched"]):
        lines.append(f"People in common {info['SharedIDs']} · shared works {info['SharedWorks']} "
                     f"({info['WorkKey']}) · unmatched marks in reader order "
                     f"{marks['First']-marks['Matched']} and {marks['Second']-marks['Matched']}.")
    if "plan" in audit:
        plan = audit["plan"]
        lines.append(f"Returned {marks['Completed']} of {marks['Planned']} planned pairs of marks. "
                     f"Full roster · {len(plan['missing'])} missing · {len(plan['unplanned'])} unplanned.")
    if audit["excluded_rows"]:
        lines.append(f"Excluded input rows {audit['excluded_rows']}. Check the original records.")
    if not info["MatchedCells"] and audit["status"] == "observed":
        lines.append("The additive design links the readers. There is no direct same-condition comparison.")
    if info["Review"] == "repeated_cells":
        lines.append("Counts refer to distinct keys. A repeated key does not identify a unique grade.")
    return lines


def _conditional_row(data, audit, reasons, person, facets, score, rater, pair, low, high):
    from ._person_total import estimate

    info = audit["pair_evidence"]
    # Conditioning removes person location, not selection on realised grades.
    if audit.get("selection") != "planned" and "plan" not in audit:
        reasons.append("selection_unconfirmed")
    if "plan" in audit and audit.get("selection") is None and "reconcile_roster" not in reasons:
        reasons[:] = [r for r in reasons if r != "selection_unconfirmed"]
    if info["Allocation"] == "ability":
        reasons[:] = [r for r in reasons if r != "allocation_review"]
    if info["Review"] in ("repeated_cells", "within_work_dependence", "identical_profiles"):
        reasons.append(info["Review"])
    if info.get("DependenceCheck") == "size_limit":
        reasons.append("dependence_unchecked")
    out = (dict(reason=reasons[0]) if reasons else
           estimate(data, person, facets, score, rater, pair, low, high))
    audit["person_total"] = out
    if out["reason"]:
        reasons.append(out["reason"])
    else:
        if out["removed_patterns"]:
            reasons.append("reduced_support")
        if info["Review"] != "matched":
            reasons.append(info["Review"])
        if audit["assignment"][0]["min_link_persons"] == 1:
            reasons.append("single_link")
    return _row("CML", "Conditional on person totals", out.get("estimate"),
                out.get("expected_information_se"), out.get("lower"), out.get("upper"),
                "withheld" if out["reason"] else "screening_only", out["reason"])


_SHIFT_TARGET = {
    "MML-impression": "Conditional severity with normal reader-by-work effects",
    "Pairwise-impression": "Conditional severity with persistent and temporary reader shifts",
}


def _impression_row(data, audit, reasons, person, facets, score, rater, pair, low, high, task, method):
    from ._impression import estimate

    info = audit["pair_evidence"]
    if info["Allocation"] != "independent":
        reasons.append("allocation_review")
    if audit.get("selection") != "planned":
        reasons.append("selection_unconfirmed")
    if info["Review"] in ("identical_profiles", "repeated_cells"):
        reasons.append(info["Review"])
    if audit["criterion_errors"] == "unknown":
        reasons.append("criterion_errors")
    # The model can use indirect links. Never infer a matched difference from them.
    blocks = [r for r in reasons if r != "no_matches"]
    out = (dict(reason=blocks[0]) if blocks else
           estimate(data, person, facets, score, rater, pair, low, high, task,
                    crossed=method == "Pairwise-impression", weighting=audit.get("pair_weighting", "person"),
                    steps=audit.get("step_structure", "shared")))
    audit["impression"] = out
    if out["reason"]:
        reasons.append(out["reason"])
    elif audit["assignment"][0]["min_link_persons"] == 1:
        reasons.append("single_link")
    use = "screening_only" if not out["reason"] else (
        "sensitivity_only" if "estimate" in out else "withheld")
    row = _row(method, _SHIFT_TARGET[method],
               out.get("estimate"), out.get("se"), out.get("lower"), out.get("upper"), use, out["reason"])
    if task is not None:
        sd_se = out.get("sd_se", {})
        row.update(PersonSD=out.get("person_sd"), WorkFacet=task, PersonSD_SE=sd_se.get("person"),
                   WorkSD_SE=sd_se.get("work"), ImpressionSD_SE=sd_se.get("impression"))
    if method == "Pairwise-impression":
        losses = audit.get("returns", {})
        row.update(StepStructure=audit["step_structure"], PairWeighting=audit["pair_weighting"], MissingPolicy=audit["missing"],
                   LostPeople=losses.get("lost_people"), LostReaderWorks=losses.get("lost_reader_works"),
                   PartialReaderWorks=losses.get("partial_reader_works"),
                   LostReturningPeople=losses.get("lost_returning_people"),
                   ReturningReaders=sum(n>0 for n in out["returning_by_reader"].values())
                   if "returning_by_reader" in out else None,
                   PersistentSD=out.get("persistent_sd"),
                   PersistentSD_SE=out.get("sd_se", {}).get("persistent"),
                   ReturningReaderPeople=out.get("support", {}).get("returning_reader", {}).get("people"),
                   SEType="person_cluster_sandwich" if "se" in out else None)
    row.update(WorkSD=out.get("work_sd"), ImpressionSD=out.get("impression_sd"),
               VarianceBoundary=", ".join(out.get("boundary", ())),
               TieOpportunities=out.get("eligible_pairs"), ObservedTies=out.get("ties"),
               ExpectedTies=out.get("expected_ties"))
    return row


def compare_raters(data: pd.DataFrame, *, person: str, facets: Sequence[str], score: str,
                   rater: str, difference: Sequence[str], work_facets: Sequence[str],
                   rating_min: int, rating_max: int,
                   target: Literal["scores", "severity", "matched_severity"] = "scores",
                   estimator: Literal["MML", "CML", "MML-impression", "Pairwise-impression"] | None = None,
                   reader_errors: Literal["independent", "shared", "unknown"] = "unknown",
                   criterion_errors: Literal["independent", "dependent", "unknown"] | None = None,
                   allocation: Literal["unknown", "independent", "ability"] = "unknown",
                   selection: Literal["planned", "score", "quota", "unknown"] | None = None,
                   planned_assignments: pd.DataFrame | None = None,
                   missing: Literal["hold", "independent"] = "hold",
                   pair_weighting: Literal["person", "rating"] = "person",
                   step_structure: Literal["shared", "criterion"] = "shared") -> RaterComparison:
    """Compare two readers in the order given. Positive means higher scores by the first.

    scores gives the median matched grade gap per person, without fitting.
    Read coverage for matches at each level. With selective retention the
    median describes the observed subset only and has no population bounds.
    For severity, prespecify MML (default, common normal population,
    estimated SD) or CML (short planned records, conditioning on person
    totals, no population model). CML assumes ignorable selection within
    totals and conditionally independent grades under a shared-step RSM.
    For full conditional support CML adds a first-order sensitivity
    point without changing the profile interval.
    MML includes JMLE and matched sensitivity checks. matched_severity
    conditions on paired grades and deletes whole people for uncertainty.
    Both severity targets require independent reader errors given performance.
    criterion_errors describes multiple marks from one reader on one work.
    With dependent or unknown errors there, hold ordinary pooled fits. An explicitly
    requested paired check remains sensitivity only. Omitting this argument
    keeps the earlier conditional independence assumption for pooled fits.
    MML-impression explicitly assumes an independent normal shift per
    reader and work shared by all its criteria. With one task facet,
    separate normal person and within-person work intercepts and fixed
    task difficulties. Use one work per person or per person-task,
    planned retention and independent assignment. Unknown errors hold this fit.
    Pairwise-impression adds persistent reader-by-person shifts across tasks.
    It uses person-weighted pairwise likelihood and person-clustered SEs.
    Use missing="independent" only for documented losses independent of
    scores and latent effects under a complete planned roster. No imputation.
    The default holds mismatches. For Pairwise-impression, pair_weighting
    gives each person's mean pair log likelihood equal weight ("person")
    or weight proportional to observed mark count ("rating").
    Pairwise-impression uses shared steps by default. Choose step_structure="criterion"
    to estimate centered step locations separately on each criterion of the same scale.
    Inspect criterion_ties, centered_steps and variance_components on the result.
    With verified planned keys, criterion_returns bounds the
    planned mean grade and describes other marks on the same reader-work.
    Designate a task facet. Repeated readers and multiple readers per work
    are needed. ImpressionSD is the temporary SD, PersistentSD the persistent SD.
    Use one row per grade, integer rubric endpoints and a declared work key.
    All logit comparisons are exploratory. No fallback to a more favorable estimate.
    """
    if target not in ("scores", "severity", "matched_severity"):
        raise ValueError("Choose scores, severity or matched_severity before inspecting the results")
    if reader_errors not in ("independent", "shared", "unknown"):
        raise ValueError("Specify independent, shared or unknown reader_errors")
    if criterion_errors not in (None, "independent", "dependent", "unknown"):
        raise ValueError("Specify independent, dependent or unknown criterion_errors")
    if work_facets is None or rating_min is None or rating_max is None:
        raise ValueError("Declare both rubric endpoints and work_facets, using [] for one work per person")
    if estimator is not None and (target != "severity" or estimator not in ("MML", "CML", *_SHIFT_TARGET)):
        raise ValueError("Choose estimator='MML', 'CML', 'MML-impression' or 'Pairwise-impression' only for target='severity'")
    impression = estimator in _SHIFT_TARGET
    crossed = estimator == "Pairwise-impression"
    if step_structure not in ("shared", "criterion") or (not crossed and step_structure != "shared"):
        raise ValueError("Use shared steps or specify step_structure='criterion' for Pairwise-impression")
    if missing not in ("hold", "independent") or pair_weighting not in ("person", "rating"):
        raise ValueError("Choose missing='hold' or 'independent' and pair_weighting='person' or 'rating'")
    if not crossed and (missing != "hold" or pair_weighting != "person"):
        raise ValueError("Missingness and pair weighting options require Pairwise-impression")
    if missing == "independent" and planned_assignments is None:
        raise ValueError("Independent losses require complete planned_assignments")
    if impression:
        if (not isinstance(work_facets, (list, tuple)) or len(work_facets) > 1 or
                not isinstance(facets, (tuple, list)) or len(facets) != 2 + len(work_facets)):
            raise ValueError(f"{estimator} requires one work per person or person-task, "
                             "reader and criterion facets and at most one task facet")
        if crossed and not work_facets:
            raise ValueError("Pairwise-impression requires one task facet in work_facets")
        if criterion_errors == "independent":
            if work_facets:
                raise ValueError("Independent criterion_errors exclude a shared reader-by-work shift. "
                                 "Check work differences separately before choosing ordinary MML.")
            raise ValueError("Use ordinary MML for independent criterion_errors")
    conditional = estimator == "CML"
    severity = target != "scores"
    run = severity and reader_errors == "independent"
    settings = dict(person=person, facets=facets, score=score, rater=rater, difference=difference,
                    work_facets=work_facets, rating_min=rating_min, rating_max=rating_max,
                    allocation=allocation, selection=selection, planned_assignments=planned_assignments)
    review = not impression and criterion_errors in ("dependent", "unknown")
    pooled = target == "severity"
    # With a declared concern check normalized work keys before fitting.
    methods = False
    if run and not conditional and not impression:
        methods = not review if pooled else "paired"
    audit = check_rater_contrast(data, **settings, compare_methods=methods)
    records = audit["record_support"]
    concern = review and bool(records["MultiMarkReaderWorks"])
    if review and pooled and run and not conditional and not concern:
        audit = check_rater_contrast(data, **settings, compare_methods=True)
    audit["criterion_errors"] = criterion_errors
    a, b = (term["rater_level"] for term in audit["contrast_weights"])
    info = audit["pair_evidence"]
    observed, reasons = _scores(audit)
    if crossed:
        audit.update(missing=missing, pair_weighting=pair_weighting, step_structure=step_structure)
        if planned_assignments is not None:
            from ._crossed import returns
            losses = audit["returns"] = returns(data, planned_assignments, person, facets, score,
                                                rater, work_facets[0], audit, rating_min, rating_max)
            if not losses["verified"]:
                reasons.append("unverified_returns")
            elif (missing == "independent" and not audit["plan"]["unplanned"]
                  and audit["plan"]["missing"] and audit.get("selection") == "planned"
                  and "reconcile_roster" in reasons):
                # Keep the raw median descriptive. Only the explicit model
                # can proceed under the declared missingness assumption.
                reasons.remove("reconcile_roster")
                from ._core.engine import _blank_or_na_mask
                data = data.loc[~_blank_or_na_mask(data[score])]
    gap = observed["Estimate"]
    rows = [observed]
    if audit["status"] != "observed" and (run or gap is None):
        reasons.append(audit["status"])
    primary = {"scores":"Median", "severity":estimator or "MML", "matched_severity":"Paired"}[target]
    if severity and concern:
        reasons.append("criterion_errors")
        if info["Review"] in ("identical_profiles", "repeated_cells", "within_work_dependence"):
            reasons.append(info["Review"])
    if impression and run:
        rows.append(_impression_row(data, audit, reasons, person, facets, score, rater, (a, b),
                                    rating_min, rating_max, work_facets[0] if work_facets else None, primary))
    if conditional and run and not concern:
        rows.append(_conditional_row(data, audit, reasons, person, facets, score, rater, (a, b),
                                     rating_min, rating_max))
    if severity and not run:
        reasons.append("reader_errors")
    if "sensitivity" in audit:
        models = audit["sensitivity"]
        reasons.extend(models["review_reasons"])
        for r in models["estimates"].itertuples():
            scope = "Full roster, normal population" if r.Method == "MML" else "Full roster, fixed persons"
            rows.append(_row(r.Method, scope, r.Estimate, r.SE, r.Lower, r.Upper, r.CIUse, r.Reason))
    if "paired" in audit:
        p = audit["paired"]
        if p["hold_direction"]:
            if info["Review"] == "within_work_dependence":
                reasons.append("within_work_dependence")
            reasons.append(p["reason"] or "paired_review")
        rows.append(_row("Paired", "Matched conditional contrast", p["estimate"], p["se"],
                         p["lower"], p["upper"], p["use"], p["reason"]))
    if severity and (not run or (pooled and concern)):
        scope = {"MML": "Full roster, normal population", "CML": "Conditional on person totals",
                 **_SHIFT_TARGET,
                 "Paired": "Matched conditional contrast"}
        reason = "criterion_errors" if run else "reader_errors"
        rows.append(_row(primary, scope[primary], None, None, None, None, "withheld", reason))
    evidence = pd.DataFrame(rows).set_index("Method")
    bias = audit.get("sensitivity", {}).get("jmle_bias")
    if bias is not None:
        # Keep the adjustment away from the original SE and interval.
        evidence.loc["JMLE", "SensitivityPointOnly"] = -bias["AdjustedJMLE"]
        evidence.loc["JMLE", "AdjustmentUse"] = bias["Use"]
        evidence.loc["JMLE", "AdjustmentReason"] = bias["Reason"]
        evidence.loc["JMLE", "SingleRatingContribution"] = -bias["SingleRatingContribution"]
        evidence.loc["JMLE", "MultipleRatingContribution"] = -bias["MultipleRatingContribution"]
    cml = audit.get("person_total", {})
    adjusted = cml.get("adjusted_point")
    if cml:
        evidence.loc["CML", "AdjustmentReason"] = cml["reason"] or cml["adjustment_reason"]
        evidence.loc["CML", "AdjustmentUse"] = "sensitivity_only" if adjusted is not None else "withheld"
        evidence.loc["CML", "SensitivityPointOnly"] = -adjusted if adjusted is not None else float("nan")
        if adjusted is not None and min(abs(cml["estimate"]), abs(adjusted)) > 1e-10 and cml["estimate"]*adjusted < 0:
            reasons.append("conditional_bias_reversal")
    lengths = audit.get("ratings_per_person")
    if lengths:
        for name, count in lengths.items():
            evidence[name.title()+"RatingsPerPerson"] = count
    if severity:
        default = "normal_reader_person_and_work" if crossed else "normal_reader_work"
        evidence["CriterionErrors"] = criterion_errors or (default if impression else "undeclared")
        for name, count in records.items():
            evidence[name] = count
    evidence["FirstReader"] = a
    evidence["SecondReader"] = b
    evidence["MatchedPeople"] = info["MatchedIDs"]
    evidence["MatchedWorks"] = info["MatchedWorks"]
    evidence["MatchedMarks"] = info["MatchedCells"]
    evidence["PlannedMatches"] = audit["match_counts"]["Marks"]["Planned"]
    evidence["CompletedMatches"] = audit["match_counts"]["Marks"]["Completed"]
    evidence["Selection"] = audit.get("selection") or "undeclared"
    evidence["PositiveMeans"] = f"{a} scores higher than {b}"
    evidence["Role"] = ["primary" if key == primary else "context" if key == "Median" else "sensitivity"
                        for key in evidence.index]
    main = evidence.loc[primary]
    value = main.Estimate
    if run:
        if pd.notna(main.Lower) and main.Lower <= 0 <= main.Upper:
            reasons.append("includes_zero")
        if gap is not None and pd.notna(value) and gap * value < 0:
            reasons.append("different_patterns")
    reasons = tuple(dict.fromkeys(reasons))
    available = pd.notna(value)
    resolved = severity and available and not reasons and pd.notna(main.Lower) and main.Lower * main.Upper > 0
    higher = (a if value > 0 else b) if resolved else None
    status = ("descriptive" if not severity and available else "exploratory" if resolved else
              "direction_held" if severity and pd.notna(main.Lower) else "withheld")
    # Carry the overall decision through filtering and CSV export, even on a
    # sensitivity row whose own interval may look more decisive.
    evidence["ComparisonStatus"] = status
    evidence["ComparisonReasons"] = ", ".join(reasons)
    evidence["LessSevereReader"] = higher
    people, works, marks = info["MatchedIDs"], info["MatchedWorks"], info["MatchedCells"]
    counts = (f"{people} matched {'person' if people == 1 else 'people'} · "
              f"{works} {'work' if works == 1 else 'works'} · "
              f"{marks} matched {'mark' if marks == 1 else 'marks'}")
    lines = [f"{a} vs {b} · {counts}", *_support_lines(audit)]
    if crossed:
        loss = audit.get("returns", {})
        if loss.get("verified"):
            lines.append(f"Lost {loss['lost_people']} people and {loss['lost_reader_works']} reader-work blocks. "
                         f"Partial blocks {loss['partial_reader_works']}. "
                         f"Lost repeat coverage for {loss['lost_returning_people']} people.")
            if audit["plan"]["missing"]:
                lines.append("Check criterion_returns for missing grades and possible roster means. "
                             "Observed marks cannot establish why a grade is missing.")
            if missing == "independent" and audit["plan"]["missing"]:
                lines.append("Assumes independent losses. No grades imputed. Verify the reason for every loss.")
        if pair_weighting == "rating":
            lines.append("Person weights proportional to observed marks. Check whether record length is informative.")
    if gap is None:
        lines.append("Matched score gap unavailable.")
    else:
        phrase = f"{a} scored higher" if gap > 0 else f"{b} scored higher" if gap < 0 else "No median gap"
        signed_gap = f"{gap:+g}" if gap else "0"
        unit = "point" if abs(gap) == 1 else "points"
        lines.append(f"{phrase} on matched work (median per-person gap {signed_gap} {unit}, {a} minus {b}).")
        if observed["Reason"] == "few_matched_people":
            lines.append("Fewer than six matched people. No finite 95% median bounds.")
        elif observed["Reason"]:
            lines.append("Observed matches only. Hold the population median bounds.")
        elif not severity:
            lines.append("Median bounds require independently sampled people with representative matches.")
    if severity and (advice := record_advice(records)):
        lines.append(advice)
        if pooled and not impression and records["MultiMarkReaderWorks"] and criterion_errors is None:
            lines.append("Pooled models assume conditional independence across criteria. "
                         "Set criterion_errors='unknown' if unsure.")
        if not pooled and concern:
            lines.append("Paired sensitivity only. Deleting people cannot correct a reader-specific impression.")
    if pooled and lengths:
        lines.append(length_summary(lengths))
        if note := support_text(records):
            lines.append(note)
            if not conditional and not impression and run and not concern and records["InteriorSingleRatingPeople"]:
                lines.append("Single ratings can move shared steps and the JMLE adjustment. "
                             "Check sensitivity on a planned set of multiply rated people.")
        if conditional:
            n = audit.get("person_total", {}).get("informative_people")
            if n:
                lines.append(f"CML · {n} informative people. Limits use a profile approximation.")
        elif impression:
            fit = audit.get("impression", {})
            if crossed:
                lines.append("Normal person, work, reader-by-person and reader-by-work shifts. "
                             "Pairwise likelihood with independent people. Other dependence can exaggerate the contrast.")
                if step_structure == "criterion":
                    lines.append("Separate centered steps for each criterion. Residual ties cannot establish a cause.")
                if "support" in fit:
                    count = fit["support"]["returning_reader"]["people"]
                    repeated = fit["returning_by_reader"]
                    lines.append(f"Same reader across tasks for {count} people. "
                                 f"Returning readers {sum(n > 0 for n in repeated.values())} of {len(repeated)}. "
                                 f"Most people revisited by one reader {max(repeated.values())}.")
            else:
                lines.append("Assumes normal work locations and independent normal reader-by-work shifts. "
                             "Other dependence can exaggerate the contrast.")
            if "work_sd" in fit:
                def spread(name):
                    if name in fit.get("boundary", ()):
                        return "at boundary"
                    return brief_number(fit[name + "_sd"])

                label = "Work SD"
                if "person_sd" in fit:
                    unit = "" if "person" in fit.get("boundary", ()) else " logits"
                    lines.append(f"Person SD {spread('person')}{unit} over "
                                 f"{fit['people']} people and {fit['works']} works. Fixed task difficulties.")
                    lines.append(f"Multiple tasks for {fit['repeated_people']} people · "
                                 f"{fit['shared_works']} works with multiple readers · "
                                 f"{fit['multi_criterion_blocks']} reader-work pairs with multiple criteria.")
                    label = "Within-person work SD"
                unit = "" if "impression" in fit.get("boundary", ()) else " logits"
                lines.append(f"{label} {spread('work')} · reader-by-work SD {spread('impression')}{unit}.")
                if crossed:
                    if fit.get("boundary"):
                        lines.append("A near-zero estimate can reflect sparse repetition. Check variance_components "
                                     "before dropping a component.")
                    unit = "" if "persistent" in fit.get("boundary", ()) else " logits"
                    lines.append(f"Persistent reader-by-person SD {spread('persistent')}{unit}. "
                                 "The reader-by-work SD is temporary. These shifts cannot establish a cause.")
                if fit["eligible_pairs"]:
                    lines.append(f"Same-reader ties at eligible pair totals · {fit['ties']} observed, "
                                 f"{fit['expected_ties']:.1f} expected in {fit['eligible_pairs']} pairs. "
                                 "Check discrepancies against the rubric.")
                    if crossed:
                        lines.append("Inspect criterion_ties by criterion pair and total. Overlapping pairs are dependent.")
        elif not concern:
            lines.append("MML assumes one normal population. Few ratings per person can bias JMLE.")
            if info.get("AllocationHold"):
                lines.append("Hold the common-population MML comparison. Check assignment and score selection. "
                             "For planned short records, consider CML before analysis.")
    if pooled and concern and run:
        lines.append(f"{primary} withheld. Reported criterion errors · {criterion_errors}.")
    if severity and not available and main.Reason and main.Reason not in reasons:
        lines.append(f"{primary} unavailable. {main.Reason}")
    if severity and available and not (primary == "MML" and info["AllocationHold"]):
        bounds = f" · 95% {interval_text(main.Lower, main.Upper)}" if pd.notna(main.Lower) else " · interval withheld"
        se = f" · SE {brief_number(main.SE)}" if pd.notna(main.SE) else ""
        lines.append(f"{primary} · {main.Target} · {brief_number(value)} logits{se}{bounds}. Positive means higher ratings by {a}.")
    if adjusted is not None:
        lines.append(f"CML sensitivity only · {brief_number(-adjusted)} logits after first-order adjustment. "
                     "The interval belongs to ordinary CML.")
    if bias is not None and pd.notna(bias["AdjustedJMLE"]):
        lines.append(f"JMLE sensitivity only · {brief_number(-bias['JMLE'])} to "
                     f"{brief_number(-bias['AdjustedJMLE'])} logits after first-order adjustment. "
                     f"Positive means higher ratings by {a}. No adjusted interval.")
    if severity:
        lines.append((f"{higher} appears less severe. Check on independent work." if higher else
                      "Hold the severity direction.") + " Exploratory only.")
    elif gap is not None:
        lines.append("Observed score points only. This does not establish severity.")
    lines.extend(_ADVICE.get(r, "Review " + r.replace("_", " ") + ".") for r in reasons)
    return RaterComparison(target, (a, b), status, higher, reasons, "\n".join(lines), evidence, audit)
