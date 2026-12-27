"""Conditional support for common category offsets and arbitrary auxiliary totals."""
from collections import Counter
from functools import lru_cache
from itertools import product
import math

from ._linked import _MAX_STATES, _MAX_TRANSITIONS


def _advance(states, choices, target, remaining, budget, start=1):
    # Each key is (target B score, nuisance totals...). Keep only states
    # whose remaining work could still complete every observed margin.
    budget[0] -= len(states)*len(choices)
    if budget[0] < 0:
        raise ValueError("Shared-step transition limit exceeded")
    result = Counter()
    for state, count in states.items():
        for step, ways in choices.items():
            key = tuple(a+b for a, b in zip(state, step, strict=True))
            if all(k <= t <= k+r for k, t, r in zip(key[start:], target, remaining, strict=True)):
                result[key] += count*ways
                if len(result) > _MAX_STATES:
                    raise ValueError("Shared-step state limit exceeded")
    return result


@lru_cache(maxsize=64)
def _patterns(size, total, maximum):
    if (maximum+1)**size > 100_000:
        raise ValueError("Too many patterns per work for shared-step conditioning")
    return tuple(p for p in product(range(maximum+1), repeat=size) if sum(p) == total)


def _block(block, maximum, budget):
    # First eliminate every auxiliary rater inside this independent block.
    aux = sorted({k for labels, _ in block for k in labels if k > 1})
    if len(aux) > 10 or max(len(labels) for labels, _ in block) > 6:
        raise ValueError("Use up to ten auxiliary raters per block and six ratings per work")
    totals = Counter()
    remaining = Counter()
    for labels, scores in block:
        totals.update(dict(zip(labels, scores)))
        remaining.update(labels)
    target = tuple(totals[k] for k in aux)
    states = Counter({(0,)*(maximum+len(aux)): 1})
    # Order state as B, pooled interior counts, auxiliary totals. The pooled
    # counts are not constrained until the blocks have been combined.
    for labels, scores in block:
        remaining.subtract(labels)
        choices = Counter()
        patterns = _patterns(len(labels), sum(scores), maximum)
        for p in patterns:
            score = dict(zip(labels, p))
            key = (score.get(1, 0),) + tuple(p.count(j) for j in range(1, maximum))
            choices[key + tuple(score.get(k, 0) for k in aux)] += 1
        states = _advance(states, choices, target, [maximum*remaining[k] for k in aux],
                          budget, start=maximum)
    return tuple(sorted((s[:maximum], n) for s, n in states.items()))


def shared_distribution(rows, blocks, maximum):
    """Condition on each work sum, auxiliary sums and *pooled* step counts."""
    if maximum > 12 or len(rows) > 4096:
        raise ValueError("Shared-step conditioning supports up to 13 categories and 4096 works")
    target = Counter(v for _, scores in rows for v in scores)
    totals = tuple(target[k] for k in range(1, maximum))
    hits = sum(s[labels.index(1)] for labels, s in rows if 1 in labels)
    budget = [_MAX_TRANSITIONS]
    factors = Counter(_block(block, maximum, budget) for block in blocks)
    parts = []
    for factor, n in factors.items():
        # Compress repeated two-outcome factors in sparse bridge designs.
        if len(factor) == 2 and n > 1:
            (a, x), (b, y) = factor
            parts.append({tuple(k*u+(n-k)*v for u, v in zip(a, b)):
                          math.comb(n, k)*x**k*y**(n-k) for k in range(n+1)})
        else:
            parts.extend([dict(factor)]*n)
    remaining = [0]*(maximum-1)
    maxima = []
    for part in parts:
        maxima.append([max(s[j] for s in part) for j in range(1, maximum)])
        remaining = [x+y for x, y in zip(remaining, maxima[-1])]
    states = Counter({(0,)*maximum: 1})
    for part, top in zip(parts, maxima):
        remaining = [x-y for x, y in zip(remaining, top)]
        states = _advance(states, part, totals, remaining, budget)
    return hits, {key[0]: n for key, n in states.items()}
