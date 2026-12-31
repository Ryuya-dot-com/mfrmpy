"""Conditional checks allowing fixed reader, task and criterion category effects."""
from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.special import gammaln, softmax

from ._core.presentation_order import schedule_ids
from ._core.rater_contrast import _observed_assignments


def _cycle(counts):
    # A move from the first three cells to the last three preserves both
    # margins and every pair total. The last two cells are ties.
    a = counts[[0, 1, 2], [2, 3, 1]]
    b = counts[[0, 1, 2], [3, 1, 2]]
    low, high = -int(b.min()), int(a.min())
    observed = int(b[1]+b[2])
    if low == high:
        return 1, observed, float(observed)
    shifts = np.arange(low, high+1)
    k = shifts[:, None]
    log_mass = -(gammaln(a-k+1)+gammaln(b+k+1)).sum(axis=1)
    return len(shifts), observed, float(softmax(log_mass) @ (observed+2*shifts))


def check_reader_step_ties(data: pd.DataFrame, *, person: str, task: str, rater: str,
                           criteria: Sequence[str], rating_min: int, rating_max: int) -> dict:
    """Check ties allowing reader-specific steps on two criterion columns.

    Supply one row per person, task and reader. Within each reader and task,
    hold each criterion histogram and each work's total fixed. A window uses
    four consecutive grades. Its two orientations and adjacent windows overlap.
    Do not add their counts or interpret a zero excess as independence.
    """
    if not isinstance(criteria, (list, tuple)) or len(criteria) != 2 or criteria[0] == criteria[1]:
        raise ValueError("Supply two distinct criterion columns")
    if rating_min is None or rating_max is None:
        raise ValueError("Specify both integer rubric endpoints")
    cols = [person, task, rater]
    grades = []
    for col in criteria:
        _, values, keep = _observed_assignments(data, person, [task, rater], col,
                                               rating_min, rating_max, allow_empty=True)
        if not keep.all():
            raise ValueError("Reconcile missing grades and IDs before checking ties")
        grades.append(values)
    lo, hi = int(rating_min), int(rating_max)
    if max(abs(lo), abs(hi)) >= 2**52 or hi-lo > 20:
        raise ValueError("Use small integer grade codes on at most 21 categories")
    keys = data[cols].apply(schedule_ids).reset_index(drop=True)
    if keys.duplicated().any():
        raise ValueError("Use one row per person, task and reader")
    x, y = np.asarray(grades, dtype=np.int64)-lo
    rows = []
    for (reader, work), i in keys.groupby([rater, task]).indices.items():
        grid = np.zeros((hi-lo+1,)*2, dtype=np.int64)
        np.add.at(grid, (x[i], y[i]), 1)
        for start in range(hi-lo-2):
            part = grid[start:start+4, start:start+4]
            for first, table in zip(criteria, (part, part.T), strict=True):
                n, obs, expected = _cycle(table)
                rows.append((reader, work, len(i), start+lo, first, n, obs, expected,
                             obs-expected if n > 1 else np.nan))
    windows = pd.DataFrame(rows, columns=["Reader", "Task", "Works", "Lowest", "LowerCriterion",
                                          "Tables", "ObservedTies", "ExpectedTies", "Excess"])
    reason = ("need_four_categories" if hi-lo < 3 else
              "" if windows.Tables.gt(1).any() else "no_informative_windows")
    return dict(windows=windows, criteria=tuple(criteria), use="descriptive", reason=reason,
                interpretation="Inspect each informative window separately. The two middle "
                               "grades can contribute ties. This cannot establish a cause.")
