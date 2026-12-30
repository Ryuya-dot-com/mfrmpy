"""Conditional RSM comparison for short, prespecified person records."""
from collections import defaultdict

import numpy as np
from scipy.special import softmax

from ._conditional import _fit
from ._core import engine
from ._core.rater_contrast import _observed_assignments


def _terms(rows, scores, rater, pair, maximum):
    # The first free coordinate is severity A minus B. Fix one level of
    # each remaining facet and both endpoint category offsets to zero.
    # One mark admits exactly one pattern. A task seen only on such
    # records needs no nuisance column or enumeration budget.
    repeated = rows.Person.duplicated(keep=False).to_numpy()
    rows, scores = rows.loc[repeated], scores[repeated]
    if rows.empty:
        raise ArithmeticError("no_informative_totals")
    if not set(pair).issubset(rows[rater].unique()):
        raise ArithmeticError("rank_deficient")
    columns = [rater, *(c for c in rows if c not in ("Person", rater))]
    free = [(0, pair[0])]
    for j, col in enumerate(columns):
        levels = sorted(rows[col].unique())
        levels = [v for v in levels if v not in pair] if not j else levels[1:]
        free.extend((j, level) for level in levels)
    size = len(free) + maximum - 1
    if size**2 > 5_000_000:
        raise ArithmeticError("pattern_limit")
    people = defaultdict(list)
    for row, grade in zip(rows[["Person", *columns]].itertuples(index=False, name=None), scores, strict=True):
        people[row[0]].append((row[1:], int(grade)))
    strata = defaultdict(lambda: defaultdict(list))
    for record in people.values():
        labels, observed = zip(*sorted(record))
        total = sum(observed)
        if 0 < total < len(record)*maximum:
            strata[labels][total].append(observed)
    if not strata:
        raise ArithmeticError("no_informative_totals")

    terms = []
    cells = 0
    for labels, groups in strata.items():
        length = len(labels)
        if length > 16 or (maximum+1)**length > 100_000:
            raise ArithmeticError("pattern_limit")
        count = (maximum+1)**length
        cells += count*(size+length+1)
        if cells > 5_000_000:
            raise ArithmeticError("pattern_limit")
        shape = (maximum+1,)*length
        patterns = np.stack(np.unravel_index(np.arange(count), shape), axis=1)
        indicators = np.array([[int(label[j] == v) for j, v in free] for label in labels])
        design = np.empty((count, size))
        design[:, :len(free)] = -patterns @ indicators
        for i in range(1, maximum):
            design[:, len(free)+i-1] = (patterns == i).sum(axis=1)
        sums = patterns.sum(axis=1)
        for total, observed in groups.items():
            index = np.ravel_multi_index(np.asarray(observed).T, shape)
            observed_sum = np.bincount(index, minlength=count) @ design
            terms.append((design[sums == total], observed_sum, len(index)))
    return terms, size


def _sensitivity(terms, theta):
    """First coordinate of I^-1 grad(log det I)/2 on the full conditional support."""
    info = np.zeros((len(theta), len(theta)))
    blocks = []
    for x, _, n in terms:
        p = softmax(x @ theta)
        z = x - p @ x
        info += n * (z.T * p) @ z
        blocks.append((z, n*p))
    inv = np.linalg.inv(info)
    shift = 0.
    for z, weight in blocks:
        leverage = np.einsum("ij,ij->i", z @ inv, z)
        shift += (weight * leverage) @ (z @ inv[:, 0])
    return float(theta[0] + shift/2)


def estimate(data, person, facets, score, rater, pair, low, high):
    """Return native severity and profile limits, never an alternative estimator."""
    rows, grades, keep = _observed_assignments(data, person, facets, score, low, high)
    if not keep.all():
        return dict(reason="reconcile_roster")
    for key in rows:
        rows[key] = engine.normalized_rating_ids(rows[key])
    if rows.duplicated().any():
        return dict(reason="repeated_cells")
    try:
        terms, size = _terms(rows, grades-low, rater, pair, int(high)-int(low))
        result, theta = _fit(terms, size, .95)
    except np.linalg.LinAlgError:
        return dict(reason="weak_information")
    except ArithmeticError as error:
        return dict(reason=str(error))
    # This local approximation is unavailable at a boundary or on a reduced
    # parameter space. Neither failure changes the ordinary profile interval.
    adjusted = None
    reason = "reduced_support" if result["removed_patterns"] else "rank_deficient"
    if not result["removed_patterns"] and result["rank"] == size:
        reason = "weak_information"
        try:
            value = _sensitivity(terms, theta)
            if np.isfinite(value):
                adjusted, reason = value, ""
        except (ArithmeticError, np.linalg.LinAlgError):
            pass
    return dict(result, reason="", informative_people=sum(n for _, _, n in terms),
                adjusted_point=adjusted, adjustment_reason=reason)
