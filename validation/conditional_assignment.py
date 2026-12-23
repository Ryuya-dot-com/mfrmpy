"""Indirect rater links under assignment by proficiency. Run from the source root.

python -m validation.conditional_assignment
Uses synthetic data only. Each replication shares abilities and potential
ratings across conditions, including the same uniforms at both true effects.
"""
from itertools import product

import numpy as np
import pandas as pd

from mfrmpy import paired_rater_interval


def cases(rep):
    seed = [2026122402, 2, rep]
    rng = np.random.default_rng(seed)
    ability = rng.normal(size=30)
    # Keep the first of two tasks and first of four criteria per work.
    u = rng.random((30, 4, 2, 4))[:, :, 0, 0]
    roster = np.random.default_rng([*seed, 71])
    placement = 0.5 * ability + np.sqrt(0.75) * roster.normal(size=30)
    pairs = np.argsort(-placement).reshape(15, 2)
    balanced = pairs[np.arange(15), roster.integers(2, size=15)]
    for truth in (0., 0.5):
        severity = np.array([-truth / 2, -0.2, 0.2, truth / 2])
        # Adjacent-category odds. The two retained facet effects are -0.25 and -0.30.
        loc = ability[:, None] - severity + 0.25 + 0.30
        steps = np.linspace(-1.6, 1.6, 5)
        ratios = np.exp(loc[:, :, None] - steps)
        mass = np.concatenate([np.ones((30, 4, 1)), ratios.cumprod(axis=2)], axis=2)
        cdf = mass.cumsum(axis=2) / mass.sum(axis=2, keepdims=True)
        scores = (u[:, :, None] > cdf[:, :, :-1]).sum(axis=2)
        for order, k in product(("sorted", "balanced"), (1, 7)):
            group = pairs.ravel()[:15] if order == "sorted" else balanced
            ids = np.argsort(~np.isin(np.arange(30), group), kind="stable")
            columns = [(0, 2)]*(15-k) + [(0, 1)]*k + [(2, 3)]*k + [(1, 3)]*(15-k)
            mask = np.zeros((30, 4), dtype=bool)
            mask[ids[:, None], columns] = True
            data = pd.DataFrame(np.where(mask, scores, np.nan), columns=["R1", "R2", "R3", "R4"])
            yield order, k, truth, data.reset_index(names="Work")


def simulate(repetitions):
    for rep in repetitions:
        for order, k, truth, ratings in cases(rep):
            fit = paired_rater_interval(ratings, work="Work", difference=("R4", "R1"),
                                        additional_raters=["R2", "R3"])
            lo, hi = fit.lower, fit.upper
            returned = lo is not None and hi is not None
            yield dict(rep=rep, assignment=order, exchanged=k, truth=truth,
                       returned=returned, bounded=fit.status == "bounded",
                       misses_truth=returned and not lo <= truth <= hi,
                       excludes_zero=returned and not lo <= 0 <= hi,
                       width=hi-lo if fit.status == "bounded" else None)


def summarize(rows):
    return rows.groupby(["assignment", "exchanged", "truth"]).agg(
        runs=("rep", "size"), returned=("returned", "sum"), bounded=("bounded", "sum"),
        misses_truth=("misses_truth", "sum"), excludes_zero=("excludes_zero", "sum"),
        median_bounded_width=("width", "median"),
    )


if __name__ == "__main__":
    print(summarize(pd.DataFrame(simulate(range(1, 2001)))).to_string())
