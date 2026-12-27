"""Exact conditional distribution for one contrast in a small rater panel."""
from itertools import permutations
import math

import numpy as np
from scipy.optimize import brentq

# Deterministic cost limits. Exact counts are Python integers, never sampled.
_MAX_STATES = 100_000
_MAX_TRANSITIONS = 2_000_000


def components(panels):
    """Assign one location origin per connected component of the supplied panels."""
    graph = {}
    for labels in panels:
        if not labels:
            continue
        graph.setdefault(labels[0], set()).update(labels[1:])
        for label in labels[1:]:
            graph.setdefault(label, set()).add(labels[0])
    ids = {}
    for r in sorted(graph):
        if r in ids:
            continue
        stack = [r]
        while stack:
            k = stack.pop()
            if k not in ids:
                ids[k] = r
                stack.extend(graph[k]-ids.keys())
    return ids


def _component(rows):
    """Find works in the informative component connecting A (0) to B (1)."""
    ids = components(labels for labels, _ in rows)
    if ids.get(1) != 0:
        return []
    return [(labels, values) for labels, values in rows if ids[labels[0]] == 0]


def distribution(rows):
    """Return B's observed score and conditional multiplicities by possible score.

    Each input is (observed rater indices, scores minus the work minimum).
    Constant works have already been removed. At a fixed set of auxiliary
    totals, A's score is determined by B's and the fixed overall total.
    """
    raters = sorted({k for labels, _ in rows for k in labels})
    if len(raters) > 12 or any(len(labels) > 6 for labels, _ in rows):
        raise ValueError("Exact comparison supports up to 12 connected raters and 6 scores per informative work")
    if sum(max(values) for _, values in rows) > 4096:
        raise ValueError("Exact comparison supports a sum of work score ranges up to 4096")
    # Process works with the same auxiliary raters together, direct pairs last.
    rows = sorted(rows, key=lambda r: (max(r[0]) < 2, r[0], sorted(r[1])))
    pos = {k: i for i,k in enumerate(raters[1:])}
    size = len(pos)
    target = [0]*size
    remaining = [0]*size
    for labels, values in rows:
        for k, score in zip(labels, values, strict=True):
            if k != 0:
                target[pos[k]] += score
                remaining[pos[k]] += max(values)
    counts = {(0,)*size: 1}
    transitions = 0
    for labels, values in rows:
        slots = [(j, pos[k]) for j,k in enumerate(labels) if k != 0]
        for _, idx in slots:
            remaining[idx] -= max(values)
        # Equal scores are interchangeable within a work.
        choices = sorted(set(permutations(values)))
        transitions += len(counts)*len(choices)
        if transitions > _MAX_TRANSITIONS:
            raise ValueError("Exact comparison exceeds the transition limit for this panel")
        new = {}
        for choice in choices:
            changes = [(idx, choice[j]) for j,idx in slots]
            for state, multiplicity in counts.items():
                updated = list(state)
                for idx, increment in changes:
                    updated[idx] += increment
                    # Only later works can fill an outstanding auxiliary total.
                    if idx and not target[idx]-remaining[idx] <= updated[idx] <= target[idx]:
                        break
                else:
                    key = tuple(updated)
                    new[key] = new.get(key, 0) + multiplicity
                    if len(new) > _MAX_STATES:
                        raise ValueError("Exact comparison exceeds the state limit for this panel")
        counts = new
    return target[0], {state[0]: count for state,count in counts.items()}


def limits(target, counts, level):
    """Solve the mean equation and invert inclusive tails on the actual support."""
    if len(counts) == 1:
        return None, None, None
    support = sorted(counts)
    return log_limits(target, support, np.array([math.log(counts[t]) for t in support]), level)


def log_limits(target, support, log_count, level):
    """Invert a finite exponential tilt, allowing an arbitrary common log offset."""
    offset = np.asarray(support, dtype=float) - target
    cut = support.index(target)
    tail = (1-level)/2
    log_odds = math.log(tail) - math.log1p(-tail)
    # Distinct support points are at least one unit apart. At these finite
    # brackets the extreme mass dominates both tails and the score equation.
    bound = float(np.ptp(log_count)) + math.log(len(support)) + math.log((support[-1]-support[0])/tail) + 2

    def root(left, right, goal, weights=log_count):
        def equation(delta):
            w = weights + delta*offset
            return np.logaddexp.reduce(w[right:]) - np.logaddexp.reduce(w[:left]) - goal
        return float(brentq(equation, -bound, bound, xtol=1e-13))

    lower = root(cut, cut, log_odds) if cut else -math.inf
    upper = root(cut+1, cut+1, -log_odds) if cut+1 < len(support) else math.inf
    estimate = None
    if 0 < cut < len(support)-1:
        weighted = log_count + np.log(np.maximum(1., abs(offset)))
        estimate = root(cut, cut+1, 0., weighted)
    return estimate, lower, upper
