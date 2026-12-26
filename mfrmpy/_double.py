"""Prospective double scoring and conditional comparisons on independent works."""
import math
from numbers import Integral

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import gammaln

from ._core.presentation_order import _flags, schedule_ids
from ._paired import _number, _score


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


def allocate_double_ratings(works: pd.DataFrame, *, work: str, n: int,
                            seed: int, strata: str | None = None) -> pd.DataFrame:
    """Draw n works without replacement per stratum before scoring.

    Keep the complete returned roster. IDs and the seed, not scores or row
    order, determine selection. The two raters are fixed by the investigator.
    """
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
    return works.assign(DoubleScore=chosen, InclusionProbability=probability)


def audit_double_ratings(plan: pd.DataFrame, scores: pd.DataFrame, *, work: str,
                         difference: tuple[str, str], retained: str | None = None) -> dict:
    """Reconcile a frozen roster with a separate scoring log, including omitted rows.

    Set retained to the pair-level inclusion flag in a pre-exclusion log to
    observe directional losses. Unrecorded scores cannot reveal their direction.
    """
    a, b = _pair(difference)
    _columns(plan, work, "DoubleScore")
    _columns(scores, work, a, b, *([] if retained is None else [retained]))
    if plan.empty or {a, b} & set(plan) or {work, a, b} & {"Recorded", "PairStatus", "Direction"}:
        raise ValueError("Use a separate, nonempty plan without score or audit columns")
    if {"Recorded", "PairStatus", "Direction"} & set(plan):
        raise ValueError("Remove reserved audit columns from the plan")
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
    second = rows[b].notna().to_numpy()
    rows["PairStatus"] = np.select(
        [~planned & second, ~planned, ~logged, ~complete, ~kept],
        ["off_plan", "not_selected", "unrecorded", "incomplete", "excluded"], default="retained")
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
    return dict(rows=rows, pairs=pairs, directions=directions, selected=int(planned.sum()),
                retained=int((planned & complete & kept).sum()), off_plan=int((~planned & second).sum()),
                unknown_direction=int((planned & ~complete).sum()),
                retention_recorded=retained is not None, symmetric_retention_verified=False)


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
                         retention_ratio: float = 1.) -> dict:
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
    result = _conditional(*counts[0][:2], *counts[1][:2], level, ratio)
    return dict(**result, level=level, retention_ratio=ratio, difference=(a, b), tasks=names,
                counts=pd.DataFrame(counts, index=names,
                                    columns=["first_lower", "second_lower", "ties", "incomplete"]))
