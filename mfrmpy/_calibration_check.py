"""Predeclared checks of pair response patterns given their sum."""
from functools import lru_cache
from itertools import combinations
import math

import numpy as np
from scipy.special import expit
from scipy.stats import binom

from ._calibrated_score import _family, kernel


# Under the model the familywise probability of an extra hold is at most
# this much, without independence between tests. Also charged in planning.
SCREEN_ALPHA = .01


def check_patterns(scores, tasks, labels, names):
    tests = []
    for i, j in combinations(range(len(tasks)), 2):
        left, right = list(tasks)[i], list(tasks)[j]
        b, t = tasks[left]
        c, u = tasks[right]
        # Log weights after conditioning on the pair total. Ability and
        # its distribution cancel, even under the contamination model.
        weights = np.add.outer([0., t-b, -2*b], [0., u-c, -2*c]).ravel()
        for name in names:
            counts = np.bincount((3*scores[i]+scores[j])[labels == name], minlength=9)
            for a, others in ((3, [1]), (6, [2]), (7, [5]), (4, [2, 6])):
                odds = weights[a]-np.logaddexp.reduce(weights[others])
                count, other = int(counts[a]), int(counts[others].sum())
                n = count+other
                # Evaluate the less probable category directly to avoid
                # rounding probabilities to one in extreme calibrations.
                k, prob = (count if odds <= 0 else other), expit(-abs(odds))
                p = min(1., 2*binom.cdf(k, n, prob), 2*binom.sf(k-1, n, prob))
                tests.append(dict(group=name, tasks=(left, right), pattern=divmod(a, 3),
                                  alternatives=[divmod(x, 3) for x in others],
                                  count=count, total=n, expected_fraction=float(expit(odds)),
                                  p_value=float(p)))
    for test in tests:
        test["adjusted_p"] = min(1., test["p_value"]*len(tests))
    conflict = any(test["adjusted_p"] <= SCREEN_ALPHA for test in tests)
    status = ("single_task" if not tests else "no_information" if not any(t["total"] for t in tests)
              else "conflict" if conflict else "no_conflict_detected")
    return dict(status=status, alpha=SCREEN_ALPHA, tests=tests)


@lru_cache(maxsize=64)
def _cumulative_envelope(tasks, model):
    """Outer CDF bounds at each core location, in increasing location order."""
    bounds, core, eps = model
    if core is None:
        # Duplicate the single feasible band for the cell search below.
        p = kernel(tasks, bounds).cumsum(axis=1)[:, :-1]
        high, low = (np.stack([row, row]) for row in p)
        pad = 1.e-10
    else:
        mass, _, pad = _family(tasks, core[:2], core[2])
        low = high = mass.cumsum(axis=1)[:, :-1]
        if eps:
            left, right = kernel(tasks, bounds).cumsum(axis=1)[:, :-1]
            low = np.minimum(low, (1-eps)*low+eps*right)
            high = np.maximum(high, (1-eps)*high+eps*left)
    # For each location cell, the right endpoint supplies the smallest
    # CDF, the left the largest. Monotonize outwards for roundoff.
    return (np.minimum.accumulate(low, axis=0)[1:]-pad,
            np.maximum.accumulate(high[::-1], axis=0)[::-1][:-1]+pad)


def incompatible_totals(tasks, model, frequencies, n, *, calibration_pad=0.):
    """Is every core location ruled out by at least one cumulative probability?"""
    low, high = _cumulative_envelope(tasks, model)
    cdf = np.cumsum(frequencies, axis=-1)[..., :-1]
    # Two groups, 2J cumulative proportions, two tails. No independence
    # between thresholds or between this check and the interval is needed.
    radius = math.sqrt(math.log(8*len(tasks)/SCREEN_ALPHA)/(2*n)) + calibration_pad
    first, last = 0, len(low)
    for j in range(cdf.shape[-1]):
        x = cdf[..., j]
        first = np.maximum(first, np.searchsorted(-low[:, j], -x-radius))
        last = np.minimum(last, np.searchsorted(-high[:, j], -x+radius, side="right"))
    return first >= last
