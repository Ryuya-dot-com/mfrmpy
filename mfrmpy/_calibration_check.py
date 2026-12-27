"""Predeclared checks of pair response patterns given their sum."""
from itertools import combinations

import numpy as np
from scipy.special import expit
from scipy.stats import binom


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
