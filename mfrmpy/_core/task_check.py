"""Operational task checks and a same-work interval from marginal category use."""
from collections import defaultdict
from math import asinh, atanh, ceil, exp, log, log1p, sqrt

import numpy as np
from scipy.optimize import brentq
from scipy.special import betaincinv, stdtrit


def _pilot(groups, change, rate):
    n = len(groups)
    k = int(sum(np.mean(values) > change for values in groups.values()))
    low = float(betaincinv(k, n-k+1, .05)) if k else 0.
    high = float(betaincinv(k+1, n-k, .95)) if k < n else 1.
    needed = ceil(log(.05)/log1p(-rate)) if rate > 1.e-300 else None
    if high <= rate:
        status, action = "within_limit", "Within this operational limit for the sampled design."
    elif low > rate:
        status, action = "above_limit", "Above this limit. Review the tasks and scoring process."
    else:
        status, action = "inconclusive", "Inconclusive. Plan a separate pilot or compare readers on the same work."
    return dict(people=n, exceeded=k, max_change=change, max_rate=rate, rate=k/n,
                lower=low, upper=high, one_sided_level=.95, zero_event_n=needed,
                status=status, use="pilot_only", summary=(
                    f"{k} of {n} people exceeded the {change:g}-step limit on mean absolute change. "
                    f"One-sided 95% limits {low:.1%} and {high:.1%} against {rate:.1%}. "
                    f"{action} "
                    + (f"Even with no exceedances a fixed pilot needs {needed} people. " if needed and n < needed else "")
                    + "This does not establish parallel tasks or release a severity interval."))


def _envelope(delta, top, spacing):
    # Group products of two category weights by the sum of their indices.
    # At fixed sum, larger spacings downweight the more distant pairs.
    i, j = np.triu_indices(top+1)
    take = (i+j > 0) & (i+j < 2*top)
    i, j = i[take], j[take]
    d, s = j-i, i+j
    z = d*delta/2
    logw = -spacing*d*d/4 + np.logaddexp(z, -z)
    # Stabilize each coefficient independently, including the tails.
    peak = np.full(2*top, -np.inf)
    np.maximum.at(peak, s, logw)
    w = np.exp(logw-peak[s]) * np.where(d == 0, .5, 1.)
    num = np.bincount(s, w*d*np.tanh(z))[1:]
    den = np.bincount(s, w*((i > 0).astype(int)+(j < top)))[1:]
    return num/den


def _inverse(r, top, limits, upper):
    """Invert the lower or upper envelope, reversing endpoints for negative ratios."""
    if r < 0:
        return -_inverse(-r, top, limits, not upper)
    if r == 0:
        return 0.
    spacing = limits[int(upper)]
    if top == 2:
        # The extrema occur at the rubric centre and in the limit at a tail.
        return (max if upper else min)(2*atanh(r), 2*asinh(r*exp(spacing/2)/2))
    def residual(delta):
        values = _envelope(delta, top, spacing)
        return (values.min() if upper else values.max())-r
    return brentq(residual, 0., 2*atanh(r)+spacing*(top+1)+10.)


def _ratio(d, m, critical=.975):
    # Invert the paired person-level t test for E[D - r M] = 0.
    n = len(d)
    x, y = d.mean(), m.mean()
    vx, cov, vm = (np.cov(d, m)*stdtrit(n-1, critical)**2/n).flat[[0, 1, 3]]
    a, b, c = y*y-vm, x*y-cov, x*x-vx
    disc = b*b-a*c
    if a <= 0 or disc <= 1.e-20:
        return None
    lo, hi = (b-sqrt(disc))/a, (b+sqrt(disc))/a
    if lo <= -1 or hi >= 1:
        return None
    return lo, hi


def assess(rows, scores, rater, pair, tasks, evidence, block, options, top, finite, local=None):
    pilot = set(options) == {"max_change", "max_rate"}
    if pilot:
        change = finite(options["max_change"], "max_change")
        rate = finite(options["max_rate"], "max_rate")
        if not (0 <= change < top and 0 < rate < 1):
            raise ValueError("Choose max_change below the scale span and max_rate strictly between 0 and 1")
    elif set(options) == {"step_spacing"}:
        bounds = options["step_spacing"]
        if bounds is not None:
            if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
                raise ValueError("Specify step_spacing as (lower, upper) in logits or None")
            bounds = tuple(finite(x, "step_spacing") for x in bounds)
            if not 0 <= bounds[0] <= bounds[1] <= 50:
                raise ValueError("Use ordered step spacing limits between 0 and 50 logits")
    else:
        raise ValueError("Choose max_change with max_rate for a pilot, or step_spacing for the same work")
    out = dict(use="withheld", people=0, lower=None, upper=None, hold_direction=True,
               supports_formal_inference=False, reason=None)
    def stop(reason, advice):
        return dict(out, status="withheld", reason=reason, summary="Hold this comparison. "+advice)
    if block:
        return stop(block, "Verify independent assignment, planned selection and all returns.")
    if evidence["Review"] in ("repeated_cells", "identical_profiles"):
        return stop(evidence["Review"], "Check repeated records and copied criteria first.")
    if pilot and (len(tasks) != 1 or tasks[0].casefold() in {"criterion", "criteria", "trait", "dimension"}):
        return stop("two_tasks", "Identify two actual tasks, keeping criteria separate.")
    cols = [f for f in rows if f not in ("Person", rater)]
    levels, cells = set(), defaultdict(dict)
    for (person, reader, *key), y in zip(
            rows[["Person", rater, *cols]].itertuples(index=False, name=None), scores, strict=True):
        if reader not in pair:
            continue
        level = reader
        if pilot:
            level = key.pop(cols.index(tasks[0]))
            levels.add(level)
            key.append(reader)
        cells[person, *key][level] = int(y)
    groups = defaultdict(list)
    if pilot:
        if len(levels) != 2 or not cells or any(len(c) != 2 for c in cells.values()):
            return stop("unmatched_tasks", "Have each assigned reader score both tasks on the same criteria.")
        for (person, *_), c in cells.items():
            left, right = c.values()
            groups[person].append(abs(left-right))
        profiles = defaultdict(list)
        for person, *key in cells:
            profiles[person].append(tuple(key[:-1]))
        if len({tuple(sorted(keys)) for keys in profiles.values()}) > 1:
            return stop("unequal_design", "Use the same scoring design for each pilot participant.")
        return out | _pilot(groups, change, rate)
    for (person, *_), c in cells.items():
        if len(c) == 2:
            a, b = (c[r] for r in pair)
            groups[person].append((b-a, int(0 < a < top)+int(0 < b < top)))
    n = out["people"] = len(groups)
    if not n:
        return stop("no_matches", "Arrange readings of the same work and criterion by both readers.")
    d, m = np.array([np.mean(g, axis=0) for g in groups.values()]).T
    out.update(observed_gap=float(-d.mean()), matched_cells=sum(map(len, groups.values())),
               step_spacing=bounds)
    label = f"{pair[0]} minus {pair[1]}"
    gap = f"{n} people. Observed {label} gap {out['observed_gap']:+.3f} grade steps. "
    if local and bounds is None:
        return stop("local_spacing_unresolved", gap+"Report only the observed gap. The local calibration is incomplete.")
    if bounds is None or not 2 <= top <= 50:
        return stop("spacing_required", gap+"Report the observed gap only. A severity range needs supported spacing limits and 3 to 51 grades.")
    if n < 10:
        return stop("few_people", gap+"Seek at least ten independent people with shared work.")
    # A descriptive conflict, not a test of the calibration or a guarantee of transfer.
    if top == 2 and m.mean()/2 > 1/(1+2*exp(-bounds[1]/2)):
        return stop("spacing_conflict", gap+"Middle grade use exceeds the model maximum in this sample. Recheck the spacing evidence.")
    interval = _ratio(d, m, .98 if local else .975)
    if interval is None:
        return stop("weak_support", gap+"No stable finite range. Seek more independent people and check intermediate grade use.")
    lo, hi = (_inverse(x, top, bounds, upper) for x, upper in zip(interval, (False, True)))
    uncertain = lo <= 0 <= hi or bool(evidence.get("ProfileCheck"))
    caution = "Hold the direction." if uncertain else "Check direction in an independent sample."
    note = ("Includes local calibration uncertainty under the stated location and drift bounds."
            if local else "Sensitivity only. Report only the grade gap if these limits lack independent support.")
    assumed = "" if local else f"assuming common thresholds spaced {bounds[0]:g} to {bounds[1]:g} logits apart"
    return dict(out, status="bounded", lower=lo, upper=hi, width=hi-lo, ratio_limits=interval,
                level=.95, hold_direction=uncertain, use="screening_only", summary=(
                    gap+f"Exploratory {label} severity. Approximate 95% range [{lo:.3f}, {hi:.3f}] logits"
                    + (f" {assumed}" if assumed else "") + f". {note} {caution} Keep the whole range. "
                    "Its midpoint is not an estimate."))
