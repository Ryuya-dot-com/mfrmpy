"""Conditional criterion ties across two prespecified scoring protocols."""
from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from ._core.engine import normalized_rating_ids
from ._core.rater_contrast import _observed_assignments, _pair


def _conditional_ties(totals, ties, first):
    """Condition on protocol counts and pooled ties separately at each pair total."""
    rows = []
    distribution = np.ones(1)
    shift = 0
    for t in np.unique(totals):
        same = totals == t
        n = int(same.sum())
        a = int(first[same].sum())
        k = int(ties[same].sum())
        x = int(ties[same & first].sum())
        low, high = max(0, a+k-n), min(a, k)
        rows.append(dict(Total=int(t), First=a, Second=n-a, FirstTies=x, SecondTies=k-x,
                         ExpectedFirst=a*k/n, Informative=high > low))
        shift += low
        if high > low:
            weights = hypergeom.pmf(np.arange(low, high+1), n, k, a)
            distribution = np.convolve(distribution, weights/weights.sum())
    strata = pd.DataFrame(rows)
    active = strata[strata.Informative]
    observed = int(active.FirstTies.sum())
    expected = float(active.ExpectedFirst.sum())
    pos = int(strata.FirstTies.sum()) - shift
    p = min(1., 2*min(distribution[:pos+1].sum(), distribution[pos:].sum()))
    return dict(strata=strata, informative_people=int((active.First+active.Second).sum()),
                observed_ties=observed, expected_ties=expected, conditional_p=float(p))


def compare_criterion_ties(data: pd.DataFrame, *, person: str, protocol: str,
                           procedures: Sequence[str], criteria: Sequence[str],
                           rating_min: int, rating_max: int,
                           design: Literal["randomized", "unknown"] = "unknown") -> dict:
    """Compare exact ties for a planned pair of criterion columns at fixed totals.

    Use one independent person per row, one work and one reader per person.
    Both marks must be complete. Declare randomized only for planned random
    assignment of people to procedures with stable rubric parameters and no
    selection. Conditional tails assume exchangeable ties within each total
    and independent rows. A difference cannot establish its cause. A common
    additive shift cancels even when its variance differs by procedure.
    """
    if design not in ("randomized", "unknown"):
        raise ValueError("Specify randomized or unknown design")
    if not isinstance(data, pd.DataFrame) or not 0 < len(data) <= 20000:
        raise ValueError("Supply a table with 1 to 20000 independent people")
    if rating_min is None or rating_max is None:
        raise ValueError("Specify both integer rubric endpoints")
    if not isinstance(criteria, (tuple, list)) or len(criteria) != 2 or criteria[0] == criteria[1]:
        raise ValueError("Supply two distinct criterion columns")
    grades = []
    for score in criteria:
        rows, values, keep = _observed_assignments(data, person, [protocol], score, rating_min, rating_max)
        if not keep.all():
            raise ValueError("Reconcile missing people, protocol labels and marks before comparing ties")
        if max(abs(int(rating_min)), abs(int(rating_max))) >= 2**52:
            raise ValueError("Use smaller integer category codes for exact totals")
        grades.append(values.astype(np.int64))
    if normalized_rating_ids(rows.Person).duplicated().any():
        raise ValueError("Use one row per independent person across both procedures")
    labels = normalized_rating_ids(rows[protocol])
    pair = _pair(procedures, set(labels), "procedures")
    if not labels.isin(pair).all():
        raise ValueError("Supply only the two planned procedures")
    x, y = grades
    result = _conditional_ties(x+y, x==y, labels.eq(pair[0]).to_numpy(dtype=bool))
    reason = ("design_unknown" if design == "unknown" else
              "no_informative_totals" if not result["informative_people"] else "")
    if reason:
        result["conditional_p"] = None
    return dict(result, procedures=pair, criteria=tuple(criteria), reason=reason,
                use="descriptive" if reason else "screening_only",
                interpretation="Compare ties at fixed totals. This cannot identify the cause or verify independence.")
