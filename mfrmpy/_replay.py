"""Precision planning for two presentations of independent binary reference works."""
import math

import pandas as pd

from ._double import _integer, _pair
from ._paired import _number


def _rates(values):
    p, q = (_number(x, "discordance probability") for x in _pair(values))
    if min(p, q) < 0 or p+q > 1:
        raise ValueError("Use two nonnegative discordance probabilities summing to at most one")
    return p, q


def _support(n, p, q):
    if n < 2 or not p or not q:
        return 0.
    # Inclusion-exclusion. expm1 retains small probabilities.
    def seen(x):
        return 1. if x >= 1 else -math.expm1(n*math.log1p(-x))
    return min(1., max(0., math.fsum([seen(p), seen(q), -seen(p+q)])))


def _precision(within, across, same, cross):
    info = [n*p*q/(p+q) if p and q else 0.
            for n, (p, q) in ((within, same), (across, cross))]
    return dict(within=within, across=across,
                finite_probability=_support(within, *same)*_support(across, *cross),
                expected_information_se=(math.sqrt(1/info[0]+1/info[1]) if min(info) > 0 else math.inf))


def plan_replay(references: int, *, within: tuple[float, float] = (.25, .25),
                across: tuple[float, float] = (.25, .25)) -> pd.DataFrame:
    """Rank two-window budgets for two presentations per independent reference.

    Give unconditional probabilities of an increase and decrease within and
    across windows. Both groups must have discordance in both directions.
    Rank by chance of finite conditional estimates, then by expected SE.
    """
    n = _integer(references, "references")
    same, cross = _rates(within), _rates(across)
    rows = []
    for first in range(2*n+1):
        k = abs(first-n)
        rows.append(dict(first=first, second=2*n-first, **_precision(k, n-k, same, cross)))
    return pd.DataFrame(rows).sort_values(
        ["finite_probability", "expected_information_se", "first"],
        ascending=[False, True, False], ignore_index=True)


def reference_pairs(rows, levels):
    refs = rows.loc[rows.reference]
    if refs.empty or len(levels["window"]) != 2:
        return None
    groups = refs.groupby("work").window
    counts = groups.size()
    ordered = rows.window[rows.window != rows.window.shift(fill_value="")].tolist()
    if counts.gt(2).any() or len(ordered) > 2 or (len(ordered) == 2 and ordered != levels["window"]):
        return dict(status="requires_two_presentations_and_ordered_windows")
    pairs = groups.nunique()[counts == 2]
    return dict(status="paired", within=int(pairs.eq(1).sum()), across=int(pairs.eq(2).sum()),
                singletons=int(counts.eq(1).sum()))
