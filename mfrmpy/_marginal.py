"""Two one-sided e-tests for selective retention on a fixed roster."""
import math

import numpy as np
from scipy.optimize import brentq

# Fixed before observing scores. Each stake gives a valid test on its own.
_STAKES = np.array([.25, .5, .75, .95])[:, None]


def _log_e(blocks, ratio):
    """Return log evidence against a candidate severity in one direction.

    Each block contains a planned size and nonzero B - A differences.
    Incomplete pairs and ties contribute one to the within-unit average.
    """
    sizes = np.asarray([n for n, _ in blocks])
    losses = np.asarray([sum(d < 0 for d in gaps) for _, gaps in blocks])
    counts = np.asarray([len(g) for _, g in blocks])
    index = np.repeat(np.arange(len(blocks)), counts-losses)
    wins = np.array([d for _, gaps in blocks for d in gaps if d > 0], dtype=float)
    base = np.log1p(-_STAKES*(losses/sizes))
    scale = np.log(_STAKES/sizes) - math.log(ratio)

    def log_e(delta):
        # Sum exp(-delta*d) per unit in log space even for very large gaps.
        total = np.full(len(blocks), -np.inf)
        np.logaddexp.at(total, index, -delta*wins)
        products = np.logaddexp(base, scale+total).sum(axis=1)
        return float(np.logaddexp.reduce(products) - math.log(len(_STAKES)))

    return log_e


def limits(groups, codes, level, ratio):
    """Invert after averaging within independent units and over stakes."""
    sizes = np.bincount(codes)
    threshold = math.log(2/(1-level))
    # A single win at the negative bracket suffices at stake .5, even
    # when every other unit contributes only .5. All gaps are at least one.
    bound = (math.log(ratio) + math.log(int(sizes.max())) + threshold
             + len(groups)*math.log(2) + math.log(len(_STAKES)) + 1)

    def lower(direction):
        blocks = sorted((int(sizes[i]), tuple(sorted(direction*d for d in gaps)))
                        for i, gaps in groups.items())
        if all(gaps[-1] < 0 for _, gaps in blocks):
            return -math.inf
        log_e = _log_e(blocks, ratio)
        return float(brentq(lambda x: log_e(x)-threshold, -bound, bound, xtol=1e-13))

    lo, hi = lower(1), -lower(-1)
    return (None, None) if lo > hi else (lo, hi)
