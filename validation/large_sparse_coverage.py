"""Prespecified R01 minus R00, sparse binary RSM, 500 independent replicates per design.

Use an installed candidate in a separate environment. Run with one BLAS thread
per worker. Results resume by design/replicate and retain unavailable intervals.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import binomtest

import mfrmpy


SEED = 2026121501
REPS = 500
DESIGNS = {"direct": (1500, (0, 1)), "indirect": (1500, (0, 7)), "large": (10000, (0, 1, 7))}
SEVERITY = np.r_[-.6, .6, np.linspace(-.75, .75, 58)]
TRUTH = 1.2
COLUMNS = ["design", "rep", "estimate", "se", "lower", "upper", "reason", "points"]


def dataset(name, rep):
    n, offsets = DESIGNS[name]
    people = np.arange(n)
    streams = np.random.SeedSequence([SEED, rep, n]).spawn(4)
    theta = np.random.default_rng(streams[0]).normal(size=n)
    # Couple the primary ratings and the potential ratings of the two panels.
    scores = []
    for offset in offsets:
        rng = np.random.default_rng(streams[(0, 1, 7).index(offset)+1])
        rater = (people+offset) % 60
        scores.append(pd.DataFrame(dict(Person=people.astype(str), Rater=[f"R{x:02}" for x in rater],
                                        Score=(rng.random(n) < expit(theta-SEVERITY[rater])).astype(int))))
    return pd.concat(scores, ignore_index=True)


def fit(data):
    return mfrmpy.fit(data, person="Person", facets=["Rater"], score="Score", rating_min=0,
                      rating_max=1, method="MML", noncenter_facet="Person", population_sd="fixed", population_prior_sd=1.,
                      quad_points="auto", mml_engine="Direct", reltol=1e-11,
                      interval_requests=[dict(facet="Rater", difference=("R01", "R00"), level=.95)])


def run_one(job):
    name, rep = job
    a = fit(dataset(name, rep))
    entry, = a["interval_analyses"]
    q = a["fit_settings"]["quad_points"]
    if entry["status"] != "computed":
        return [name, rep, None, None, None, None, entry["reason"], q]
    row, = (x for x in entry["record"]["table"] if x["Kind"] == "difference")
    assert row["Level"] == "R01" and row["Reference"] == "R00"
    assert row["CIEligible"] == (row["SE"] is not None)
    return [name, rep, row["Estimate"], row["SE"], row["Lower"], row["Upper"], row["Reason"], q]


def wilson(x, n):
    if not n:
        return (np.nan, np.nan)
    return tuple(binomtest(int(x), int(n)).proportion_ci(method="wilson"))


def summary(path):
    df = pd.read_csv(path)
    assert set(zip(df.design, df.rep)) == {(d, r) for d in DESIGNS for r in range(1, REPS+1)}
    assert len(df) == REPS*len(DESIGNS)
    assert df.lower.notna().equals(df.upper.notna()) and df.lower.notna().equals(df.reason.isna())
    for name, rows in df.groupby("design"):
        valid = rows.dropna(subset=["lower"])
        assert (valid.lower < valid.upper).all()
        m = len(valid)
        c = ((valid.lower <= TRUTH) & (TRUTH <= valid.upper)).sum()
        rl, rh = wilson(m, len(rows))
        cl, ch = wilson(c, m)
        print(name, "returned", m, len(rows), rl, rh, "covered", c, m, cl, ch,
              "width", (valid.upper-valid.lower).median(), "bias", valid.estimate.mean()-TRUTH,
              "meets M2 thresholds", rl >= .8 and cl >= .92 and ch <= .98,
              "orders", rows.points.value_counts().to_dict(), "holds", rows.reason.value_counts().to_dict())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if not args.summary:
        done = set()
        if args.path.exists():
            old = pd.read_csv(args.path)
            assert old.columns.tolist() == COLUMNS
            done = set(zip(old.design, old.rep))
            assert len(done) == len(old)
        jobs = [(d, r) for r in range(1, REPS+1) for d in DESIGNS if (d, r) not in done]
        print(mfrmpy.__file__, "pending", len(jobs), flush=True)
        with args.path.open("a", newline="") as stream, ProcessPoolExecutor(args.workers) as pool:
            writer = csv.writer(stream)
            if not stream.tell():
                writer.writerow(COLUMNS)
            for index, result in enumerate(pool.map(run_one, jobs), 1):
                writer.writerow(result)
                stream.flush()
                if index % 30 == 0:
                    print(index, result[:2], flush=True)
    summary(args.path)
