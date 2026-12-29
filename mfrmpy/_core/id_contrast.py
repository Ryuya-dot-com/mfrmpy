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
            "Assumes independent people, blind scoring and a common severity difference. No formal inference.")
    return dict(result, se=se, lower=lo, upper=hi, width=2*radius, use="screening_only",
                reason=None, hold_direction=uncertain, summary=lead + text)
