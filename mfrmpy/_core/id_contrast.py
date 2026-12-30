"""Matched rating-scale contrast. One deletion removes the person's entire record."""
from collections import Counter
from math import log

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, stdtrit


def _roots(groups):
    # For an unordered pair at distance d, P(B>A) = expit(d * (severity A - B)).
    # Use counts so that deleting a person does not require refitting the other facets.
    cells = [Counter(row) for row in groups]
    pooled = Counter()
    for row in cells:
        pooled.update(row)
    sizes = sorted({abs(x) for x in pooled if x})
    d = np.asarray(sizes, dtype=float)

    def estimate(omit):
        wins = np.array([pooled[x] - omit[x] for x in sizes]) @ d
        losses = np.array([pooled[-x] - omit[-x] for x in sizes]) @ d
        if not min(wins, losses):
            return None
        if wins == losses:
            return 0.
        count = np.asarray([pooled[x] + pooled[-x] - omit[x] - omit[-x] for x in sizes])
        # The minority side is at least one unit. Solve on that side to avoid cancellation.
        target = min(wins, losses)
        root = brentq(lambda z: expit(-z*d) @ (d*count) - target,
                      0., log(2*(wins+losses)), xtol=1e-13)
        return float(root if wins > losses else -root)

    return estimate(Counter()), [estimate(row) for row in cells]


def summarize(groups, pair, evidence, hold):
    """No data-dependent choice between independent and grouped intervals."""
    informative = [row for row in groups.values() if any(row)]
    k = len(informative)
    result = dict(difference=pair, matched_ids=evidence["MatchedIDs"], informative_ids=k,
                  matched_cells=evidence["MatchedCells"], estimate=None, lower=None, upper=None,
                  se=None, level=.95, width=None, lost_deletions=None, deletion_range=None,
                  hold_direction=True, supports_formal_inference=False, use="withheld")
    lead = (f"{pair[0]} − {pair[1]} severity. {result['matched_cells']} paired marks across "
            f"{result['matched_ids']} IDs. {k} IDs with unequal marks. ")

    def stop(code, action):
        point = result["estimate"]
        label = "" if point is None else f"Descriptive paired estimate {point:.3f} logits. "
        return dict(result, reason=code, summary=lead + label + "Hold the interval and direction. " + action)

    review = evidence["Review"]
    if review == "repeated_cells":
        result["informative_ids"] = None
        lead = f"{pair[0]} − {pair[1]} severity. Unequal marks cannot be counted until repeated records are resolved. "
    if review in ("repeated_cells", "identical_profiles"):
        return stop(review, "Check repeated records and copied criteria against the original rubric.")
    if not groups:
        return stop("no_matches", "Obtain ratings of the same performance on the same criterion.")
    if hold:
        return stop(hold, "Check selection and outstanding or unplanned readings against the roster.")
    if not k:
        return stop("all_tied", "All matched scores agree. Obtain independent performances.")
    point, deleted = _roots(informative)
    result.update(estimate=point, lost_deletions=deleted.count(None))
    if None not in deleted:
        result["deletion_range"] = (min(deleted), max(deleted))
    if evidence.get("AllocationHold"):
        return stop("allocation_review", "Check how readers were assigned. Do not generalize the overlap.")
    if point is None:
        return stop("one_direction", "All disagreements point one way. A finite estimate is unavailable.")
    if k < 6:
        return stop("few_informative_ids", "Seek matched ratings from more independent people, not extra criteria.")
    if result["lost_deletions"]:
        return stop("unstable_deletion", "One person alone supports a direction. Seek more independent people.")
    if np.ptp(deleted) <= 1.e-10:
        return stop("no_spread", "Deleting a person shows no variation. Check for duplicate profiles.")

    values = np.asarray(deleted)
    se = float(np.sqrt((k-1)/k * np.sum((values-values.mean())**2)))
    radius = float(stdtrit(k-1, .975))*se
    lo, hi = point-radius, point+radius
    uncertain = lo <= 0 <= hi or review == "within_work_dependence" or "ProfileCheck" in evidence
    advice = ("Hold the direction. Check common ratings and the rubric." if uncertain else
              "Check the direction on independent performances.")
    if review == "within_work_dependence":
        advice = "Hold the direction. Signs cluster within works. Do not restore the model interval."
    text = (f"Paired estimate {point:.3f} logits. Exploratory 95% ID jackknife interval "
            f"[{lo:.3f}, {hi:.3f}], width {2*radius:.3f}. {advice} "
            "Assumes independent people, independent reader errors and a common severity difference. If reader errors may be shared, withhold this interval. No formal inference.")
    return dict(result, se=se, lower=lo, upper=hi, width=2*radius, use="screening_only",
                reason=None, hold_direction=uncertain, summary=lead + text)


def crossover(rows, scores, rater, pair, task, evidence, block, parallel):
    """Average two opposing task contrasts. Keep correlated scores together by person."""
    a, b = pair
    result = dict(difference=pair, tasks=(), observed_gap=None, matched_ids=0, matched_cells=(0, 0),
                  informative_ids=(0, 0), estimates=(None, None), estimate=None, se=None,
                  lower=None, upper=None, width=None, df=None, level=.95, hold_direction=True,
                  supports_formal_inference=False, use="withheld")
    lead = f"{a} − {b} severity across tasks. "

    def stop(code, why):
        return dict(result, reason=code, summary=lead + "Hold the interval and direction. " + why)

    if block:
        return stop(block, "Verify planned selection, independent allocation and all returns.")
    if evidence["Review"] in ("repeated_cells", "identical_profiles"):
        return stop(evidence["Review"], "Check duplicate marks and copied criteria against the rubric.")
    if not task or task.casefold() in {"criterion", "criteria", "trait", "dimension"}:
        note = "Use two distinct tasks per person. Keep same-work gaps in score points."
        if "MedianScoreGap" in evidence:
            note += f" Observed same-work median gap {evidence['MedianScoreGap']:+.3f} points."
        return stop("two_tasks", note)
    other = [f for f in rows if f not in ("Person", task, rater)]
    cells = {}
    for (person, reader, t, *key), y in zip(
            rows[["Person", rater, task, *other]].itertuples(index=False, name=None), scores, strict=True):
        if reader in pair:
            cells[person, reader, t, *key] = int(y)
    tasks = sorted({k[2] for k in cells})
    if len(tasks) != 2:
        return stop("two_tasks", "Use exactly two prespecified tasks with a common rubric.")
    result["tasks"] = tuple(tasks)
    groups = [{}, {}]
    for (person, reader, t, *key), y in sorted(cells.items()):
        if reader != a:
            continue
        j = tasks.index(t)
        peer = cells.get((person, b, tasks[1-j], *key))
        if peer is not None:
            groups[j].setdefault(person, []).append(peer-y)
    matched = len(groups[0].keys() | groups[1].keys())
    counts = tuple(sum(map(len, part.values())) for part in groups)
    active = [{u: d for u, d in part.items() if any(d)} for part in groups]
    k = tuple(map(len, active))
    result.update(matched_ids=matched, matched_cells=counts, informative_ids=k)
    lead += (f"{matched} people. {a} on {tasks[0]} vs {b} on {tasks[1]} and the reverse task order "
             f"have {k[0]} and {k[1]} people with unequal marks. ")
    if not min(counts):
        return stop("missing_order", "Arrange both reader orders on different tasks. Match the same criterion.")
    # First average criteria within each person, then people within each order.
    # Score A minus B has the opposite orientation to severity A minus B.
    observed = -sum(sum(sum(d)/len(d) for d in part.values())/len(part) for part in groups)/2
    result["observed_gap"] = observed
    if not parallel:
        return stop("task_assumptions", f"Observed {a} minus {b} score gap {observed:+.3f} grade steps. "
                    "Check evidence for stable performance, common steps and independent errors across tasks.")
    if min(k) < 6:
        return stop("few_informative_ids", "Seek more independent people in the weaker task order.")
    influence = Counter()
    estimates = []
    for part in active:
        point, deleted = _roots(part.values())
        if point is None or None in deleted:
            return stop("unstable_order", "One order has too little support. Seek independent performances.")
        estimates.append(point)
        # For each order the score changes by g_i and the information loses h_i.
        # Accumulate signed changes before squaring to retain cross-order covariance.
        gaps = np.asarray([x for d in part.values() for x in d], dtype=float)
        unit = np.repeat(np.arange(len(part)), [len(d) for d in part.values()])
        prob = expit(-point*gaps)
        g = np.bincount(unit, weights=gaps*prob)
        h = np.bincount(unit, weights=gaps**2*prob*(1-prob))
        if h.sum() <= h.max():
            return stop("unstable_order", "An order depends on one person.")
        for person, value in zip(part, g/(h.sum()-h), strict=True):
            influence[person] += value/2
    delta = sum(estimates)/2
    result.update(estimate=delta, estimates=tuple(estimates))
    se = float(np.linalg.norm(list(influence.values())))
    if not np.isfinite(se) or se <= 1.e-10:
        return stop("no_spread", "No stable variation across people. Check tasks and scoring records.")
    df = min(k)-1
    radius = float(stdtrit(df, .975))*se
    lo, hi = delta-radius, delta+radius
    uncertain = lo <= 0 <= hi or bool(evidence.get("ProfileCheck"))
    advice = ("Hold the direction." if uncertain else "Check the direction on independent performances.")
    text = (f"Exploratory crossover estimate {delta:.3f} logits. Approximate 95% interval "
            f"[{lo:.3f}, {hi:.3f}], width {2*radius:.3f}. {advice} "
            "Requires stable performance apart from task difficulty, common rubric steps and "
            "independent errors across tasks. If unsure, report observed gaps only.")
    return dict(result, lower=lo, upper=hi, width=2*radius, se=se, df=df,
                use="screening_only", hold_direction=uncertain, reason=None, summary=lead + text)
