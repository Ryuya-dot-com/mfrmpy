"""Prospective reader exchanges at fixed reader loads and work counts."""
from collections.abc import Sequence
from itertools import combinations, islice
from typing import TypedDict

import numpy as np
import pandas as pd

from ._core.additional_ratings import _eligible
from ._core.presentation_order import schedule_ids
from ._core.rater_contrast import _pair
from ._double import _integer


class OverlapPlan(TypedDict):
    plan: pd.DataFrame
    metrics: pd.DataFrame
    difference: tuple[str, str] | None
    seed: int
    swaps: pd.DataFrame
    limit_reached: bool
    use: str


def _edges(x):
    return np.diag(x) - np.outer(x, x)/x.sum()


def _metric(laplacians, target):
    # Profile a separate work location out of an equal-variance linear design.
    e, q = np.linalg.eigh(laplacians)
    valid = e[:, 1] > 1.e-9
    inv = (q[:, :, 1:] / np.maximum(e[:, None, 1:], 1.e-9)) @ q[:, :, 1:].transpose(0, 2, 1)
    v = np.diagonal(inv, axis1=1, axis2=2)
    resistance = v[:, :, None] + v[:, None, :] - 2*inv
    i, j = np.triu_indices(v.shape[1], k=1)
    pairs = resistance[:, i, j]
    mean = pairs.mean(axis=1)
    focus = mean if target is None else resistance[:, target[0], target[1]]
    result = np.column_stack((focus, mean, pairs.max(axis=1)))
    result[~valid] = np.inf
    return result.round(11)


def _summary(x, lap, target):
    focus, mean, worst = _metric(lap[None], target)[0]
    if not np.isfinite(mean):
        raise ValueError("Start with a connected roster. Link isolated readers before exchanging works.")
    patterns = np.unique(x, axis=0)
    loss = max(_metric(lap - np.stack([_edges(a) for a in patterns[i:i+256]]), target)[:, 2].max()
               for i in range(0, len(patterns), 256))
    return dict(Assignments=int(x.sum()), Works=len(x), Readers=x.shape[1],
                SharedWorks=int(x[:, target].prod(axis=1).sum()) if target is not None else None,
                TargetResistance=focus if target is not None else None,
                MeanResistance=mean, WorstResistance=worst,
                WorstAfterOneWorkLost=loss, Fragile=bool(np.isinf(loss)))


def _moves(x, allowed, order):
    # Interchangeable works share their panel and eligibility set.
    first = {}
    for i in order:
        first.setdefault((x[i].tobytes(), allowed[i].tobytes()), i)
    for i, j in combinations(first.values(), 2):
        a, b = x[i], x[j]
        left = np.flatnonzero((a > b) & allowed[j])
        right = np.flatnonzero((b > a) & allowed[i])
        for r in left:
            for s in right:
                u, v = a.copy(), b.copy()
                u[r], u[s] = 0, 1
                v[s], v[r] = 0, 1
                yield (i, j, r, s), _edges(u)+_edges(v)-_edges(a)-_edges(b)


def plan_overlap(roster: pd.DataFrame, *, work: str, rater: str,
                 difference: Sequence[str] | None = None, eligible: pd.DataFrame | None = None,
                 seed: int = 0, max_swaps: int = 100) -> OverlapPlan:
    """Exchange assignments before grading, preserving both margins.

    Supply exactly two columns, one row per reader and work. All readers
    may read all works unless eligible lists the allowed assignments.
    Minimize mean pair resistance, or resistance for difference, without
    exceeding the original worst pair. This local search uses no grades.
    Randomize input assignment independently of performance. The seed
    breaks ties among works. The returned plan is not randomized sampling.
    """
    if not all(isinstance(k, str) and k.strip() for k in (work, rater)):
        raise ValueError("Name the work and rater columns")
    seed = _integer(seed, "seed", 0)
    limit = _integer(max_swaps, "max_swaps")
    def ids(frame):
        if (not isinstance(frame, pd.DataFrame) or frame.empty or not frame.columns.is_unique
                or work == rater or set(frame) != {work, rater}):
            raise ValueError("Supply just the work and rater columns of a nonempty roster")
        w, a = (schedule_ids(frame[k]).to_numpy() for k in (work, rater))
        if len(set(zip(w, a))) != len(w):
            raise ValueError("Use one row per work and reader, with all criteria scored together")
        return w, a
    w, a = ids(roster)
    docs, names = pd.unique(w).tolist(), pd.unique(a).tolist()
    if not 2 <= len(names) <= 32:
        raise ValueError("Use 2 to 32 readers")
    pair = None if difference is None else _pair(difference, names, "difference")
    target = None if pair is None else [names.index(v) for v in pair]
    wi = {v:i for i,v in enumerate(docs)}
    ri = {v:i for i,v in enumerate(names)}
    slots = {(wi[t], ri[u]): i for i, (t,u) in enumerate(zip(w,a))}
    x = np.zeros((len(docs), len(names)))
    x[tuple(zip(*slots))] = 1.
    allowed = np.ones_like(x, dtype=bool)
    if eligible is not None:
        ew, ea = ids(eligible)
        # Match the cross-roster ID rules used when adding second readers.
        _eligible(eligible, roster, [work, rater])
        if not set(ew) <= wi.keys() or not set(ea) <= ri.keys():
            raise ValueError("Eligibility uses unknown works or readers")
        allowed[:] = False
        allowed[[wi[v] for v in ew], [ri[v] for v in ea]] = True
        if not allowed[x > 0].all():
            raise ValueError("Each original assignment must be eligible")
    lap = np.diag(x.sum(axis=0)) - x.T @ (x/x.sum(axis=1, keepdims=True))
    before = _summary(x, lap, target)
    rng = np.random.default_rng(seed)
    permutation = np.arange(len(roster))
    swaps = []
    for _ in range(limit):
        best = tuple(_metric(lap[None], target)[0])
        choice = None
        moves = _moves(x, allowed, rng.permutation(len(x)))
        while batch := list(islice(moves, 256)):
            scores = _metric(lap + np.stack([d for _, d in batch]), target)
            for score, move in zip(scores, batch):
                if score[2] <= before["WorstResistance"] and tuple(score) < best:
                    best, choice = tuple(score), move
        if choice is None:
            break
        (i,j,r,s), delta = choice
        u,v = slots.pop((i,r)), slots.pop((j,s))
        permutation[u], permutation[v] = permutation[v], permutation[u]
        slots[i,s], slots[j,r] = u, v
        x[i,r], x[j,s], x[i,s], x[j,r] = 0,0,1,1
        lap += delta
        swaps.append((docs[i], docs[j], names[r], names[s]))
    plan = roster.copy()
    plan[rater] = roster[rater].array.take(permutation)
    metrics = pd.DataFrame([before, _summary(x, lap, target)], index=["Before","After"])
    return dict(plan=plan, metrics=metrics, difference=pair, seed=seed,
                swaps=pd.DataFrame(swaps, columns=["Work1","Work2","Reader1","Reader2"]),
                limit_reached=len(swaps)==limit,
                use="Equal-weight planning only. Review eligibility and single-work losses before assignment.")
