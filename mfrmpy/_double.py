"""Prospective double scoring and conditional comparisons on independent works."""
import math
from collections.abc import Sequence
from ._rubric import Selection, encode, selection_rule
from numbers import Integral
from typing import TYPE_CHECKING, overload

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import gammaln

from ._core.presentation_order import _flags, schedule_ids
from ._paired import _number, _score

if TYPE_CHECKING:
    from ._review import _Review
    from ._roster import _Plan
    from ._rubric_review import _RubricReview
    from ._coaching import _Coaching
    from ._revision import _RevisionReview
    from ._panel import _PanelReview
    from ._evidence import _EvidenceReview
    _ReviewSpec = _Review | _RubricReview | _Coaching | _RevisionReview | _PanelReview | _EvidenceReview
else:
    _ReviewSpec = _Plan = dict


def _columns(frame, *names):
    if (not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique
            or isinstance(frame.columns, pd.MultiIndex)
            or not all(isinstance(s, str) and s.strip() and s in frame for s in names)
            or len(set(names)) != len(names)):
        raise ValueError("Supply a table with distinct ID and measurement columns")


def _pair(names):
    if not isinstance(names, (list, tuple)) or len(names) != 2:
        raise ValueError("Specify two columns in subtraction order")
    return tuple(names)


def _label(x):
    return isinstance(x, str) and bool(x) and x.strip() == x


def _strings(frame, *cols):
    _columns(frame, *cols)
    if any(not all(map(_label, frame[c])) for c in cols):
        raise ValueError("Use nonblank string IDs with no surrounding spaces")


def _ids(frame, work):
    ids = schedule_ids(frame[work]).reset_index(drop=True)
    if ids.duplicated().any() or frame[work].duplicated().any():
        raise ValueError("Use one row per independent work, with unique IDs")
    return ids


def _integer(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"Use an integer >= {minimum} for {name}")
    return int(value)


def _confidence(level):
    level = _number(level, "level")
    if not 0 < level < 1:
        raise ValueError("Use 0 < level < 1")
    return level


@overload
def allocate_double_ratings(works: pd.DataFrame, *, work: str, n: int,
                            seed: int, strata: str | None = None,
                            first: str | None = None, review: None = None,
                            plan: None = None) -> pd.DataFrame: ...


@overload
def allocate_double_ratings(works: pd.DataFrame, *, work: str, n: int,
                            seed: int, strata: None = None, first: None = None,
                            review: None = None, plan: _Plan) -> dict: ...


@overload
def allocate_double_ratings(works: pd.DataFrame, *, work: str, n: int,
                            seed: int, strata: None = None,
                            first: None = None, review: _ReviewSpec) -> dict: ...


def allocate_double_ratings(works: pd.DataFrame, *, work: str, n: int,
                            seed: int, strata: str | None = None,
                            first: str | None = None,
                            review: _ReviewSpec | None = None,
                            plan: _Plan | None = None) -> pd.DataFrame | dict:
    """Randomly select n independent works per stratum for double scoring.

    Supply the full roster, its unique work ID column and a seed before
    scoring. Keep the returned roster with DoubleScore and InclusionProbability.
    Use audit_double_ratings to reconcile the separate scoring log. Set
    first to identify the initial reader when the scoring order matters.

    To plan n extra readings in total before scoring, give one row per
    assigned reader with work ID, Unit, Task and Rater. Use
    plan={"difference": ("A", "B")}. Add practice=("Essay", 1, 2)
    inside plan for an example graded 1 by A and 2 by B. Keep the entire
    result for audit_double_ratings and send only assignments to readers.

    For two comparable tasks and two unrestricted readers, supply unassigned
    work ID, Unit and Task only. With plan={"difference": ("A", "B"),
    "crossover": True}, n is the extra budget after one reading per work.
    Use the whole roster. Each extra pair covers both works of one person.
    Use "crossover": "spread" to share one work per person before repeating
    anyone when you plan to compare both readers on the same performance.

    For rubric feedback only, use n=0 and review={"rubric": {"levels": 5,
    "boundary": 2}} with the work ID, Probe, Rater and Grade columns.

    For workshop priorities use n=0 and review={"coaching": {"levels": 5}}.
    Print the result for a short summary. To check the selected patterns, add
    an independent table as confirm inside coaching. Supply stable Source IDs
    from one roster in both tables. Without these, confirmation stays on hold.
    Keep the initial practice IDs in examples private. To find a missing
    higher/lower example, add additional=4 inside coaching for up to four
    blind readings. Request only the next assignment, then log the grade.

    Individual decision protocols in review are retained for research
    reproduction. They do not establish pass/fail validity for a new site.
    See the decision study archive for calibration and blinding requirements.
    """
    if plan is not None:
        if any(v is not None for v in (review, strata, first)):
            raise ValueError("Use plan separately from first, strata or review")
        from ._roster import propose
        return propose(works, work, n, seed, plan)
    if review is not None:
        if strata is not None or first is not None:
            raise ValueError("Use strata and first only for prospective random assignment")
        if isinstance(review, dict) and "evidence" in review:
            from ._evidence import _evidence
            return _evidence(works, work, n, seed, review)
        if isinstance(review, dict) and "panel" in review:
            from ._panel import _review_panel
            return _review_panel(works, work, n, seed, review)
        if isinstance(review, dict) and "revision" in review:
            from ._revision import _study
            return _study(works, work, n, seed, review)
        if isinstance(review, dict) and "coaching" in review:
            from ._coaching import _coaching
            return _coaching(works, work, n, seed, review)
        if isinstance(review, dict) and "rubric" in review:
            from ._rubric_review import _diagnose
            return _diagnose(works, work, n, seed, review)
        from ._review import _review
        return _review(works, work, n, seed, review)
    _columns(works, work, *([] if strata is None else [strata]))
    if works.empty or {"DoubleScore", "InclusionProbability"} & set(works):
        raise ValueError("Supply a nonempty roster without allocation columns")
    n = _integer(n, "n")
    ids = _ids(works, work)
    groups = (schedule_ids(works[strata]).reset_index(drop=True) if strata is not None
              else pd.Series("all", index=ids.index))
    rng = np.random.default_rng(_integer(seed, "seed", 0))
    chosen = np.zeros(len(ids), dtype=bool)
    probability = np.empty(len(ids))
    for _, block in ids.groupby(groups, sort=True, observed=True):
        if n > len(block):
            raise ValueError("n exceeds the available works in a stratum")
        index = block.sort_values().index.to_numpy()
        chosen[rng.choice(index, n, replace=False)] = True
        probability[index] = n / len(index)
    if first is not None:
        if not isinstance(first, str) or not first.strip() or "FirstRater" in works:
            raise ValueError("Specify the first rater once")
        works = works.assign(FirstRater=first)
    return works.assign(DoubleScore=chosen, InclusionProbability=probability)


def audit_double_ratings(plan: pd.DataFrame | dict, scores: pd.DataFrame, *, work: str,
                         difference: tuple[str, str], retained: str | None = None,
                         first: str | None = None, first_score: str | None = None,
                         selection: Selection | None = None,
                         rating_levels: Sequence[float] | None = None,
                         missing_codes: float | Sequence[float] | None = None) -> dict:
    """Reconcile a frozen roster with a separate scoring log, including omitted rows.

    For a score-free reader plan, pass the complete result and the
    pre-exclusion long log with work ID, Rater and Grade. Missing rows
    stay outstanding. An exact practice example is for discussion only.

    Set retained to the pair-level inclusion flag in a pre-exclusion log to
    observe directional losses. Read summary first. The score-free follow_up
    lists missing entries on selected works for log reconciliation. It is
    not permission to reassign or replace an excluded rating.
    FirstRater in the plan or first names the
    initial scorer independently of subtraction order. For score-based
    selection give the frozen initial score column in first_score and each
    work's InclusionProbability in the full plan. Unrecorded scores cannot reveal their direction.
    """
    a, b = _pair(difference)
    if isinstance(plan, dict):
        if any(v is not None for v in (retained, first, first_score, selection, rating_levels, missing_codes)):
            raise ValueError("Use a pre-exclusion log with actual integer grades only for reader plans")
        from ._roster import reconcile
        return reconcile(plan, scores, work, (a, b))
    _columns(plan, work, "DoubleScore")
    _columns(scores, work, a, b, *([] if retained is None else [retained]))
    if plan.empty or {a, b} & set(plan) or {work, a, b} & {"Recorded", "PairStatus", "Direction"}:
        raise ValueError("Use a separate, nonempty plan without score or audit columns")
    if {"Recorded", "PairStatus", "Direction", "FirstScoreMatched"} & set(plan):
        raise ValueError("Remove reserved audit columns from the plan")
    if {work, a, b} & {"FirstScoreMatched", "FirstRater", "InclusionProbability", "DoubleScore"}:
        raise ValueError("Use distinct score and allocation columns")
    selection_rule(selection, False)
    if first is not None and (not isinstance(first, str) or first not in (a,b)):
        raise ValueError("first must name one of the score columns")
    if "FirstRater" in plan:
        roles = plan["FirstRater"]
        if first is not None and not roles.eq(first).fillna(False).all():
            raise ValueError("first conflicts with FirstRater in the plan")
    else:
        roles = pd.Series(first, index=plan.index, dtype=object)
    if (roles.notna() & ~roles.isin([a, b])).any():
        raise ValueError("FirstRater must name one of the score columns")
    if first_score is not None:
        _columns(plan, work, "DoubleScore", first_score)
        if first_score in ("FirstRater", "InclusionProbability"):
            raise ValueError("Supply a separate initial score column")
    raw = scores
    scores, scale = encode(scores, (a, b), rating_levels, missing_codes, infer=True)
    keys = _ids(plan, work)
    observed = _ids(scores, work)
    if not observed.isin(keys).all():
        raise ValueError("Scoring log includes works outside the plan")
    planned = _flags(plan.DoubleScore).to_numpy()
    keep = _flags(scores[retained]).to_numpy() if retained else np.ones(len(scores), bool)
    # Preserve integer ratings and distinguish a missing log row from missing scores.
    ix = pd.Index(observed).get_indexer(keys)
    logged = ix >= 0
    kept = np.zeros(len(plan), bool)
    kept[logged] = keep[ix[logged]]
    rows = plan.copy()
    rows["Recorded"] = logged
    for name in (a, b):
        values = [_score(x) for x in scores[name]]
        rows[name] = pd.array([values[j] if j >= 0 else None for j in ix], dtype="Int64")
    complete = rows[[a, b]].notna().all(axis=1).to_numpy()
    if first is not None:
        rows["FirstRater"] = first
    initial = rows[a].where(roles.eq(a), rows[b]).mask(roles.isna())
    second = complete | (roles.eq(a).fillna(False).to_numpy(bool) & rows[b].notna().to_numpy()) | (
        roles.eq(b).fillna(False).to_numpy(bool) & rows[a].notna().to_numpy())
    unresolved = ~planned & roles.isna().to_numpy() & ~complete & rows[[a, b]].notna().any(axis=1).to_numpy()
    rows["PairStatus"] = np.select(
        [~planned & second, unresolved, ~planned, ~logged, ~complete, ~kept],
        ["off_plan", "unknown_role", "not_selected", "unrecorded", "incomplete", "excluded"], default="retained")
    rows["Direction"] = np.select(
        [~complete, (rows[a] < rows[b]).fillna(False).to_numpy(bool),
         (rows[a] > rows[b]).fillna(False).to_numpy(bool)],
        ["unknown", "first_lower", "second_lower"], default="tie")
    audit = rows.loc[planned]
    directions = pd.crosstab(audit.Direction, audit.PairStatus).reindex(
        index=["first_lower", "second_lower", "tie", "unknown"],
        columns=["retained", "excluded", "incomplete", "unrecorded"], fill_value=0)
    pairs = audit.copy()
    pairs.loc[pairs.PairStatus != "retained", [a, b]] = pd.NA
    problems = []
    min_ratio = None
    if first_score is not None:
        frozen, _ = encode(plan, [first_score], rating_levels, missing_codes)
        expected = pd.array([_score(v) for v in frozen[first_score]], dtype="Int64")
        matched = initial.eq(expected).fillna(False)
        rows["FirstScoreMatched"] = matched
        if not matched.all():
            problems.append("first_score_mismatch")
    if "InclusionProbability" in plan:
        prob = pd.to_numeric(plan.InclusionProbability, errors="coerce")
        if not prob.between(0, 1).fillna(False).all():
            raise ValueError("InclusionProbability must lie in [0, 1]")
        if ((prob.eq(0) & planned) | (prob.eq(1) & ~planned)).any():
            problems.append("allocation_conflict")
        if selection == "score":
            if prob.eq(0).any():
                problems.append("zero_probability")
            elif prob.groupby(initial).nunique().gt(1).any():
                problems.append("inconsistent_score_rule")
            else:
                min_ratio = float(prob.max()/prob.min())
    elif selection == "score":
        problems.append("missing_probability")
    if selection == "quota" and (~planned).any() and planned.any() and not initial.isna().any():
        low, high = initial[planned], initial[~planned]
        if low.max() > high.min() and low.min() < high.max():
            problems.append("quota_order_conflict")
    if selection in ("score", "quota"):
        if initial.isna().any() or first_score is None:
            problems.append("missing_first_score")
    if (~planned & second).any():
        problems.append("off_plan")
    if unresolved.any():
        problems.append("unknown_role")
    lost = bool((planned & ~(complete & kept)).any())
    rule = "invalid" if problems else selection or ("unknown" if lost or not planned.all() else None)
    if lost and rule == "planned":
        rule = "unknown"
    if scale["rating_levels"]:
        initial = initial.map(dict(enumerate(scale["rating_levels"])))
        # Return original grades to callers so one rubric can be reused.
        for name in (a, b):
            pairs[name] = pairs[name].map(dict(enumerate(scale["rating_levels"])))
        pairs.attrs["mfrmpy_levels"] = scale["rating_levels"]
    if min_ratio is not None:
        pairs.attrs["mfrmpy_ratio"] = min_ratio
    if rule:
        pairs.attrs["mfrmpy_selection"] = rule
    hold = selection_rule(None, lost, audit=rule)
    by_score = pd.DataFrame(dict(initial=initial, selected=planned, retained=planned & complete & kept))
    by_score = by_score.groupby("initial", dropna=False).agg(works=("selected","size"),
        selected=("selected","sum"), retained=("retained","sum")).reset_index()
    advice = dict(
        conditional="withheld" if hold else "check_exchange_symmetry",
        jmle="withheld" if hold else "review_ratings_per_work",
        mml="withheld" if hold else "check_population_and_assignment",
    )
    if hold == "score_selection" and min_ratio is not None:
        advice["conditional"] = "sensitivity_only"
    # A missing log entry is not evidence that the work was never rated.
    gaps = audit.loc[audit.PairStatus.isin(["incomplete", "unrecorded"]), [work, "PairStatus", a, b]]
    follow_up = [dict(work=key, status=status, missing=[r for r, v in ((a, x), (b, y)) if pd.isna(v)])
                 for key, status, x, y in gaps.itertuples(index=False, name=None)]
    count = int((planned & complete & kept).sum())
    summary = (f"{count}/{int(planned.sum())} planned pairs retained. "
               f"{len(gaps)} missing or incomplete. {int((audit.PairStatus == 'excluded').sum())} excluded.")
    if hold:
        summary += f" Comparison withheld ({hold}). Check assignment and losses."
    elif planned.any():
        summary += " Verify independent works and symmetric retention before comparing."
    else:
        summary += " No planned pairs to compare."
    return dict(summary=summary, follow_up=follow_up, rows=rows, pairs=pairs, method_review=advice,
                directions=directions, selected=int(planned.sum()),
                original_scores=raw[[work, a, b]].copy(), rating_scale=scale, by_first_score=by_score,
                selection=selection, minimum_ratio=min_ratio, selection_issues=problems, hold_reason=hold,
                unknown_role=int(unresolved.sum()),
                retained=count, off_plan=int((~planned & second).sum()),
                unknown_direction=int((planned & ~complete).sum()),
                retention_recorded=retained is not None, symmetric_retention_verified=False)


def check_first_marks(analysis, ledger, rater, first, second):
    """Reconcile a separate ledger against all fitted cells, including single ratings."""
    rule = analysis.get("rating_selection")
    if rule not in ("score", "quota", "unknown") or "result" not in analysis:
        raise ValueError("Declare selection='score', 'quota' or 'unknown' at fit time before ledger review")
    res, fit = analysis["result"], analysis["fit_settings"]
    data = res["prep"]["data"]
    if (rater not in fit["facet_cols"] or not all(map(_label, (first, second))) or first == second
            or set(data[rater].astype(str)) != {first, second}):
        raise ValueError("Specify the two fitted raters in initial and second reading order")
    other = [f for f in fit["facet_cols"] if f != rater]
    keys = [fit["person_col"], *other]
    _columns(ledger, *keys, "FirstScore", "DoubleScore", "InclusionProbability")
    if ledger[keys].isna().any().any():
        raise ValueError("Missing initial ledger IDs")
    if "FirstRater" in ledger and not ledger.FirstRater.eq(first).fillna(False).all():
        raise ValueError("FirstRater disagrees with the initial reader")
    if "SecondRater" in ledger and not ledger.SecondRater.eq(second).fillna(False).all():
        raise ValueError("SecondRater disagrees with the second reader")
    source = ["Person", *other]
    if data.duplicated([*source, rater]).any():
        raise ValueError("Repeated readings require a unique work and occasion key")
    wide = data.pivot(index=source, columns=rater, values="Score")[[first, second]]
    wide.columns = ["Initial", "FollowUp"]
    ids = ledger[keys].astype(str).apply(lambda col: col.str.strip())
    index = pd.MultiIndex.from_frame(ids) if other else pd.Index(ids.iloc[:, 0])
    if (not index.is_unique or len(index) != len(wide) or not wide.index.isin(index).all()
            or wide.Initial.isna().any()):
        raise ValueError("Require exactly one initial record per fitted work, including all unselected works")
    plan = ledger[["FirstScore", "DoubleScore", "InclusionProbability"]].copy()
    if any(isinstance(value, (bool, np.bool_)) for col in ("FirstScore", "InclusionProbability")
           for value in plan[col]):
        raise ValueError("Use numeric scores and probabilities")
    plan.index = index
    plan = plan.reindex(wide.index).reset_index(drop=True)
    plan["Work"] = wide["Work"] = [str(i) for i in range(len(plan))]
    original = (analysis.get("rating_scale") or {}).get("rating_levels")
    levels = original or list(range(fit["rating_min"], fit["rating_max"]+1))
    if original:
        for col in ("Initial", "FollowUp"):
            wide[col] = wide[col].map(dict(enumerate(original)))
    audit = audit_double_ratings(plan, wide.reset_index(drop=True), work="Work",
                                 difference=("Initial", "FollowUp"), first="Initial",
                                 first_score="FirstScore", selection=rule, rating_levels=levels)
    problems = set(audit["selection_issues"]) - {"zero_probability"}
    prob = pd.to_numeric(plan.InclusionProbability)
    if rule == "score" and prob.groupby(wide.Initial.reset_index(drop=True)).nunique().gt(1).any():
        problems.add("inconsistent_score_rule")
    if problems or audit["selected"] != audit["retained"]:
        raise ValueError("Check first marks, inclusion probabilities and actual second readings: "
                         + ", ".join(sorted(problems or {"missing_second_rating"})))
    return dict(rater=rater, first=first, second=second, selection=rule, works=len(plan),
                selected=audit["selected"], zero=int(pd.to_numeric(plan.InclusionProbability).eq(0).sum()))


def _log_multiplicities(x, m, n, k):
    """Log choose(m,x) choose(n,k-x), up to an additive constant."""
    return -sum(gammaln(v+1) for v in (x, m-x, k-x, n-k+x))


def _conditional(a, b, c, d, level, ratio):
    """Noncentral hypergeometric likelihood given both discordance totals and a+c."""
    m, n, k = a+b, c+d, a+c
    left, right = max(0, k-n), min(m, k)
    if left == right:
        return dict(status="fixed_margins", estimate=None, lower=None, upper=None, p_value=None)
    x = np.arange(left, right+1, dtype=float)
    logw = _log_multiplicities(x, m, n, k)
    x -= a
    def tail(theta, upper):
        w = logw + theta*x
        return np.logaddexp.reduce(w[x >= 0 if upper else x <= 0])-np.logaddexp.reduce(w)
    shift = math.log(ratio)
    p = min(1., 2*math.exp(min(tail(-shift, False), tail(shift, True))))
    # Adjacent weight ratios are bounded by (m+n)^2. Leave room for both tails.
    alpha = math.log((1-level)/2)
    bound = 3*math.log(m+n+1)-alpha+4
    lo = -math.inf if a == left else brentq(lambda v: tail(v, True)-alpha, -bound, bound)
    hi = math.inf if a == right else brentq(lambda v: tail(v, False)-alpha, -bound, bound)
    estimate = None
    if left < a < right and ratio == 1:
        def score(v):
            w = logw + v*x
            return x @ np.exp(w-w.max())
        estimate = float(brentq(score, -bound, bound))
    return dict(status="bounded" if left < a < right else "one_sided", estimate=estimate,
                lower=lo-shift, upper=hi+shift, p_value=p)


def paired_task_contrast(data: pd.DataFrame, *, work: str, difference: tuple[str, str],
                         task: str, tasks: tuple[str, str], level: float = .95,
                         retention_ratio: float = 1., selection: Selection | None = None,
                         rating_levels: Sequence[float] | None = None,
                         missing_codes: float | Sequence[float] | None = None) -> dict:
    """Exact binary contrast (first minus second severity) on task 1 minus task 2.

    Use independent works, two raters, common logit slopes, and one row per
    planned work. The bound applies to the *between-task ratio* of directional
    retention odds multipliers. Tests use inclusive equal tails, unadjusted.
    """
    a, b = _pair(difference)
    _columns(data, work, task, a, b)
    _ids(data, work)
    names = _pair(tasks)
    labels = schedule_ids(data[task])
    if (not all(isinstance(t, str) and t == t.strip() and t for t in names)
            or len(set(names)) != 2 or set(labels) != set(names)):
        raise ValueError("Specify both distinct task labels in order and include only these tasks")
    level = _confidence(level)
    ratio = _number(retention_ratio, "retention_ratio")
    if ratio < 1:
        raise ValueError("retention_ratio must be at least one")
    data, scale = encode(data, (a, b), rating_levels, missing_codes)
    if scale and not scale["rating_levels"] and any(v in (0, 1) for v in scale["missing_codes"]):
        raise ValueError("missing_codes overlap the binary rating scale")
    if scale and len(scale["rating_levels"]) not in (0, 2):
        raise ValueError("Use a binary rubric")
    counts = []
    for name in names:
        block = data.loc[labels == name, [a, b]]
        lower = higher = ties = 0
        for u, v in block.itertuples(index=False, name=None):
            x, y = _score(u), _score(v)
            if x not in (0, 1, None) or y not in (0, 1, None):
                raise ValueError("Use binary 0/1 scores or missing values")
            if x is not None and y is not None:
                lower += x < y
                higher += x > y
                ties += x == y
        counts.append((lower, higher, ties, len(block)-lower-higher-ties))
    hold = selection_rule(selection, any(c[-1] for c in counts), ratio, data.attrs.get("mfrmpy_selection"))
    # Without a task-specific bound both directional factors can vary.
    if not hold and math.sqrt(ratio) < data.attrs.get("mfrmpy_ratio", 1.):
        hold = "insufficient_retention_bound"
    result = (dict(status=hold, estimate=None, lower=None, upper=None, p_value=None) if hold else
              _conditional(*counts[0][:2], *counts[1][:2], level, ratio))
    return dict(**result, level=level, retention_ratio=ratio, difference=(a, b), tasks=names,
                counts=pd.DataFrame(counts, index=names,
                                    columns=["first_lower", "second_lower", "ties", "incomplete"]))
