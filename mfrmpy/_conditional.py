"""Conditional rating-scale likelihood for incomplete connected rater panels."""
from collections import defaultdict
from itertools import product

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.special import softmax

from ._double import _columns, _confidence, _ids, _integer, _pair
from ._linked import _component
from ._paired import _score
from ._profile import profile


def _strata(rows, raters, maximum):
    # B has severity zero. Category offsets are zero at both end scores,
    # leaving one common shape coefficient per interior category.
    free = [i for i in raters if i != 1]
    strata = defaultdict(list)
    for labels, scores in rows:
        strata[labels, sum(scores)].append(scores)
    designs = {}
    cells = 0
    terms = []
    for (labels, total), observed in strata.items():
        if labels not in designs:
            count = (maximum+1)**len(labels)
            cells += count*(len(free)+maximum)
            if count > 100_000 or cells > 5_000_000:
                raise ValueError("Too many possible rating patterns in a work")
            patterns = np.array(list(product(range(maximum+1), repeat=len(labels))))
            shape = [(patterns == k).sum(1) for k in range(1, maximum)]
            severity = [-patterns[:, labels.index(i)] if i in labels else np.zeros(len(patterns))
                        for i in free]
            designs[labels] = patterns, np.column_stack(severity+shape).astype(float)
        patterns, design = designs[labels]
        # The observed sufficient sum can be computed without pattern lookup.
        scores = np.asarray(observed)
        totals = [-scores[:, labels.index(i)].sum() if i in labels else 0 for i in free]
        totals.extend((scores == k).sum() for k in range(1, maximum))
        terms.append((design[patterns.sum(1) == total], np.array(totals), len(scores)))
    return terms


def conditional_rater_contrast(data: pd.DataFrame, *, work: str, difference: tuple[str, str],
                                rating_max: int, additional_raters: tuple[str, ...] = (),
                                level: float = .95) -> dict:
    """Profile first minus second severity conditional on each work total.

    Use independent works, ignorable assignments and one common 0..rating_max
    rating scale. Missing scores are absent edges. Limits are asymptotic.
    """
    pair = _pair(difference)
    if not isinstance(additional_raters, (list, tuple)):
        raise ValueError("Specify additional rater columns as a sequence")
    columns = (*pair, *additional_raters)
    _columns(data, work, *columns)
    _ids(data, work)
    level = _confidence(level)
    maximum = _integer(rating_max, "rating_max")
    rows = []
    for values in data[list(columns)].itertuples(index=False, name=None):
        scores = tuple(map(_score, values))
        labels = tuple(i for i, s in enumerate(scores) if s is not None)
        observed = tuple(scores[i] for i in labels)
        if any(s < 0 or s > maximum for s in observed):
            raise ValueError("Ratings must be in the declared range")
        if len(labels) >= 2 and 0 < sum(observed) < maximum*len(labels):
            rows.append((labels, observed))
    rows = _component(rows)
    out = dict(difference=pair, level=level, linked_works=len(rows), estimate=None,
               lower=None, upper=None, method="conditional_profile")
    if not rows:
        return dict(out, status="disconnected")
    raters = sorted({i for labels, _ in rows for i in labels})
    terms = _strata(rows, raters, maximum)
    size = len(raters)-1 + maximum-1
    start = np.zeros(size)

    def likelihood(theta):
        loss, score, info = 0., np.zeros(size), np.zeros((size, size))
        for design, observed, n in terms:
            logits = design @ theta
            probs = softmax(logits)
            mean = probs @ design
            centered = design-mean
            info += n*(centered.T*probs) @ centered
            score += n*mean-observed
            loss += n*np.logaddexp.reduce(logits) - observed @ theta
        return loss, score, info

    if np.linalg.matrix_rank(likelihood(start)[2]) < size:
        return dict(out, status="rank_deficient")
    # A supporting hyperplane through all observed stratum means implies
    # separation. Tiny terminal gradients alone cannot rule it out.
    directions = np.vstack([design-observed/n for design, observed, n in terms])
    support = linprog(directions.sum(0), A_ub=directions, b_ub=np.zeros(len(directions)),
                      bounds=(-1, 1), method="highs")
    if not support.success:
        return dict(out, status="support_unresolved")
    if support.fun < -1e-7:
        return dict(out, status="separation")
    unit = np.zeros(size)
    unit[0] = 1.
    limit = np.full(size, 25.)
    try:
        result, points = profile(likelihood, start, (-limit, limit), unit, level)
    except np.linalg.LinAlgError:
        return dict(out, status="weak_information")
    except ArithmeticError as exc:
        return dict(out, status=str(exc))
    theta = points[0]
    locations = {columns[i]: float(x) for i, x in zip(raters, np.insert(theta[:len(raters)-1], 1, 0.),
                                                       strict=True)}
    return dict(out, status="estimated", **result, severities=locations,
                category_offsets=[0., *theta[len(raters)-1:].tolist(), 0.])
