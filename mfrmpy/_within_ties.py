"""Descriptive conditional check on work scored twice with the same rubric."""
from itertools import combinations

import numpy as np
import pandas as pd

from ._core.engine import normalized_rating_ids
from ._core.rater_contrast import _observed_assignments, _planned_rows


def _exchanges(x, y, pairs):
    # A subset of swaps preserves both totals iff the selected differences
    # sum to zero. Equal marks multiply every assignment count equally.
    gaps = [int(b)-int(a) for a, b in zip(x, y, strict=True)]
    for j, k in pairs:
        same = int(x[j] == x[k]) + int(y[j] == y[k])
        mixed = int(x[j] == y[k]) + int(y[j] == x[k])
        if mixed == same or not gaps[j] or not gaps[k]:
            continue
        ways = {0: 1}
        for i, delta in enumerate(gaps):
            if i in (j, k) or not delta:
                continue
            for total, count in list(ways.items()):
                ways[total+delta] = ways.get(total+delta, 0) + count
        # Swapping exactly one of j and k changes the tie count.
        odd = ways.get(-gaps[j], 0) + ways.get(-gaps[k], 0)
        if odd:
            even = ways[0] + ways.get(-gaps[j]-gaps[k], 0)
            yield (j, k), same, (odd*mixed + even*same)/(odd+even)


def check_within_reader_ties(data: pd.DataFrame, *, person: str, task: str, rater: str,
                             criterion: str, score: str, rating_min: int, rating_max: int) -> dict:
    """Check within-reader ties on doubly scored work, holding both reader totals fixed.

    Use one row per mark and one work per person and task. Each included work
    must have exactly two readers, both covering the full set of criteria
    in the table. Audit omitted rows against the plan separately.

    Hold the two grades for each criterion fixed, allowing their assignment
    to the two readers to vary. Only count works where the pair's tie count
    can change. The conditional mean assumes exchangeable assignments under
    common criterion-specific steps, additive reader shifts and independent
    errors given these effects. Neither a test nor a diagnosis of copying.
    """
    if rating_min is None or rating_max is None:
        raise ValueError("Supply both integer rubric endpoints")
    facets = [task, rater, criterion]
    _, grades, keep = _observed_assignments(data, person, facets, score, rating_min,
                                           rating_max, allow_empty=True)
    if max(abs(int(rating_min)), abs(int(rating_max))) >= 2**52:
        raise ValueError("Use smaller integer category codes for exact totals")
    keys = _planned_rows(data, person, facets).apply(normalized_rating_ids).reset_index(drop=True)
    if keys.duplicated().any():
        raise ValueError("Use one mark per person, task, reader and criterion")
    labels, index = np.unique(keys[criterion], return_inverse=True)
    n = len(labels)
    if n < 2:
        raise ValueError("Supply at least two criteria")
    if n > 32 or (n > 16 and n*(int(rating_max)-int(rating_min)) > 4096):
        raise ValueError("The rubric is too large for the exact swap calculation")
    pairs = list(combinations(range(n), 2))
    marks = np.full(len(keys), np.nan)
    marks[keep] = grades
    stats = {(j, k): dict(First=labels[j], Second=labels[k], InformativeWorks=0,
                        ObservedTies=0, ExpectedTies=0.) for j, k in pairs}
    people = {pair: set() for pair in pairs}
    coverage = dict(Works=0, OtherReaderCount=0, Incomplete=0, Complete=0)
    reader_ids = keys[rater].to_numpy()
    for (who, _), rows in keys.groupby(["Person", task]).indices.items():
        coverage["Works"] += 1
        codes, readers = np.unique(reader_ids[rows], return_inverse=True)
        if len(codes) != 2:
            coverage["OtherReaderCount"] += 1
            continue
        if len(rows) != 2*n or not keep[rows].all():
            coverage["Incomplete"] += 1
            continue
        coverage["Complete"] += 1
        grid = np.empty((2, n), dtype=np.int64)
        grid[readers, index[rows]] = marks[rows]
        for pair, count, expected in _exchanges(*grid, pairs):
            people[pair].add(who)
            cell = stats[pair]
            cell["InformativeWorks"] += 1
            cell["ObservedTies"] += count
            cell["ExpectedTies"] += expected
    for pair, cell in stats.items():
        cell["People"] = len(people[pair])
        cell["Excess"] = cell["ObservedTies"] - cell["ExpectedTies"] if people[pair] else None
    return dict(coverage=coverage, pairs=pd.DataFrame(stats.values()), use="descriptive",
                reason="" if any(people.values()) else "no_informative_swaps",
                interpretation="Count ties only on works where the count can change. "
                               "A discrepancy cannot identify the cause.")
