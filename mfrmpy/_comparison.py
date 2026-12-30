"""One prespecified question, original estimates and a common reporting direction."""
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import pandas as pd

from ._core.rater_contrast import check_rater_contrast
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

    def __repr__(self):
        return self.summary


_ADVICE = {
    "unsupported": "The observed assignment does not identify this difference. Check shared work and confounding.",
    "common_location_only": "Identification would require common population locations. Review the allocation.",
    "audit_size_limit": "The design check exceeded its size limit. Identification is unresolved.",
    "reader_errors": "Check blind independent scoring before interpreting severity.",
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


def compare_raters(data: pd.DataFrame, *, person: str, facets: Sequence[str], score: str,
                   rater: str, difference: Sequence[str], work_facets: Sequence[str],
                   rating_min: int, rating_max: int,
                   target: Literal["scores", "severity", "matched_severity"] = "scores",
                   reader_errors: Literal["independent", "shared", "unknown"] = "unknown",
                   allocation: Literal["unknown", "independent", "ability"] = "unknown",
                   selection: Literal["planned", "score", "quota", "unknown"] | None = None,
                   planned_assignments: pd.DataFrame | None = None) -> RaterComparison:
    """Compare two readers in the order given. Positive means higher scores by the first.

    scores gives the median matched grade gap per person, without fitting.
    Read coverage for matches at each level. With selective retention the
    median describes the observed subset only and has no population bounds.
    severity uses all ratings in a common normal population (estimated-SD MML),
    with JMLE and matched comparisons as sensitivity checks. matched_severity
    conditions on paired grades and deletes whole people for uncertainty.
    Both severity targets require independent reader errors given performance.
    Use one row per grade, integer rubric endpoints and a declared work key.
    All logit comparisons are exploratory. No fallback to a more favorable estimate.
    """
    if target not in ("scores", "severity", "matched_severity"):
        raise ValueError("Choose scores, severity or matched_severity before inspecting the results")
    if reader_errors not in ("independent", "shared", "unknown"):
        raise ValueError("Specify independent, shared or unknown reader_errors")
    if work_facets is None or rating_min is None or rating_max is None:
        raise ValueError("Declare both rubric endpoints and work_facets, using [] for one work per person")
    severity = target != "scores"
    run = severity and reader_errors == "independent"
    audit = check_rater_contrast(
        data, person=person, facets=facets, score=score, rater=rater, difference=difference,
        work_facets=work_facets, rating_min=rating_min, rating_max=rating_max,
        allocation=allocation, selection=selection, planned_assignments=planned_assignments,
        compare_methods=("paired" if target == "matched_severity" else True) if run else False)
    a, b = (term["rater_level"] for term in audit["contrast_weights"])
    info = audit["pair_evidence"]
    observed, reasons = _scores(audit)
    gap = observed["Estimate"]
    rows = [observed]
    if audit["status"] != "observed" and (run or gap is None):
        reasons.append(audit["status"])
    primary = {"scores":"Median", "severity":"MML", "matched_severity":"Paired"}[target]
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
    if severity and not run:
        rows.append(_row(primary, "Full roster, normal population" if primary == "MML"
                         else "Matched conditional contrast", None, None, None, None, "withheld", "reader_errors"))
    evidence = pd.DataFrame(rows).set_index("Method")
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
    if severity and not available and main.Reason and main.Reason not in reasons:
        lines.append(f"{primary} unavailable. {main.Reason}")
    if severity and available:
        bounds = f" · 95% {interval_text(main.Lower, main.Upper)}" if pd.notna(main.Lower) else " · interval withheld"
        se = f" · SE {brief_number(main.SE)}" if pd.notna(main.SE) else ""
        lines.append(f"{primary} · {main.Target} · {brief_number(value)} logits{se}{bounds}. Positive means higher ratings by {a}.")
    if severity:
        lines.append((f"{higher} appears less severe. Check on independent work." if higher else
                      "Hold the severity direction.") + " Exploratory only.")
    elif gap is not None:
        lines.append("Observed score points only. This does not establish severity.")
    lines.extend(_ADVICE.get(r, "Review " + r.replace("_", " ") + ".") for r in reasons)
    return RaterComparison(target, (a, b), status, higher, reasons, "\n".join(lines), evidence, audit)
