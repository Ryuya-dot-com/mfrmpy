"""Pointwise adaptive MML intervals for R01 minus R00 under seven sparse designs.

Run with the installed candidate and one BLAS thread per process. The binary
designs reuse the original generator and replicate IDs for paired comparisons.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
from pathlib import Path
import runpy
import sys

import numpy as np
import pandas as pd
import scipy
from scipy.special import softmax
from scipy.stats import norm

import mfrmpy


HERE = Path(__file__).resolve().parent
BASE = runpy.run_path(str(HERE / "large_sparse_coverage.py"))
REPS, TRUTH = BASE["REPS"], BASE["TRUTH"]
SEED = 2026121502
# Number of raters, generating population SD, fitted SD mode.
DESIGNS = {
    "direct": (60, 1., "fixed"),
    "indirect": (60, 1., "fixed"),
    "fixed": (60, 1.5, "fixed"),
    "estimated": (60, 1.5, "estimate"),
    "more_raters": (90, 1.5, "estimate"),
    "wide": (60, 2.5, "estimate"),
    "pcm": (60, 1.5, "estimate"),
}
BINARY = ("direct", "indirect")
COLUMNS = ["design", "rep", "estimate", "se", "lower", "upper", "reason",
           "population_sd", "points", "attempts", "first_reason", "review_passed"]


def dataset(name, rep):
    if name in BINARY:
        return BASE["dataset"](name, rep)
    raters, sd, _ = DESIGNS[name]
    n = 900
    person = np.tile(np.arange(n), 2)
    panel = np.repeat([0, 1], n)
    rater = (person + panel) % raters
    severity = np.r_[-.6, .6, np.linspace(-.75, .75, raters-2)]
    z, u = (np.random.default_rng(s) for s in np.random.SeedSequence([SEED, rep]).spawn(2))
    eta = sd*z.normal(size=n)[person] - severity[rater]
    df = pd.DataFrame(dict(Person=person.astype(str), Rater=[f"R{i:02}" for i in rater]))
    steps = np.array([-.9, 0., .9])
    if name == "pcm":
        criterion = (person // raters + panel) % 2
        df["Criterion"] = np.array(["A", "B"])[criterion]
        eta -= np.array([-.2, .2])[criterion]
        steps = np.array([[-1.2, 0., 1.2], [-.6, -.2, .8]])[criterion]
    # RSM/PCM adjacent-category log odds at the true severity and ability.
    logits = np.zeros((len(df), 4))
    logits[:, 1:] = (eta[:, None] - steps).cumsum(axis=1)
    cdf = softmax(logits, axis=1).cumsum(axis=1)
    df["Score"] = (u.random((len(df), 1)) > cdf[:, :3]).sum(axis=1)
    return df


def fit(name, data):
    _, sd, mode = DESIGNS[name]
    options = (dict(facets=["Rater", "Criterion"], model="PCM", step_facet="Criterion")
               if name == "pcm" else dict(facets=["Rater"]))
    return mfrmpy.fit(data, person="Person", score="Score", rating_min=0,
                      rating_max=1 if name in BINARY else 3, method="MML", noncenter_facet="Person",
                      mml_engine="Direct", reltol=1e-11, quad_points="adaptive",
                      population_sd=mode, population_prior_sd=sd if mode == "fixed" else 1.,
                      interval_requests=[dict(facet="Rater", difference=("R01", "R00"), level=.95)],
                      **options)


def interval(a):
    """Use the unrounded retained estimate and limits in both API paths."""
    entry, = a["interval_analyses"]
    if entry["status"] == "derived":
        tab = a.tables("intervals")[0][1]
        row, = tab[tab.Target == "R01 − R00"].to_dict("records")
        assert row["IntervalLevel"] == .95
    elif entry["status"] == "computed":
        row, = (r for r in entry["record"]["table"] if r["Kind"] == "difference")
        assert (row["Level"], row["Reference"]) == ("R01", "R00")
    elif entry["status"] == "unavailable":
        assert entry["reason"]
        return [None]*4 + [entry["reason"]]
    else:
        raise RuntimeError(f"Unexpected interval result {entry['status']}: {entry['reason']}")
    if not row["CIEligible"]:
        assert row["Reason"] and all(pd.isna(row[k]) for k in ("Lower", "Upper"))
        return [None]*4 + [row["Reason"]]
    assert not row["CoverageQualified"]
    return [row[k] for k in ("Estimate", "SE", "Lower", "Upper")] + [""]


def replicate(job):
    name, rep = job
    a = fit(name, dataset(name, rep))
    result = a["result"]
    history = result["numerical_review"]["attempts"]
    assert all(r["Rule"] == "adaptive" for r in history)
    assert all(r["Action"] == "refit" for r in history[:-1])
    assert history[-1]["Points"] == a["fit_settings"]["quad_points"]
    assert result["config"]["facet_signs"]["Rater"] == -1
    return [name, rep, *interval(a), result["config"]["population_prior_sd"],
            history[-1]["Points"], len(history), history[0]["Reason"], history[-1]["Passed"]]


def validate(df, *, complete):
    assert list(df) == COLUMNS
    assert not df.duplicated(["design", "rep"]).any()
    keys = set(zip(df.design, df.rep))
    wanted = {(name, i) for name in DESIGNS for i in range(1, REPS+1)}
    assert keys <= wanted and (not complete or keys == wanted)
    assert df.attempts.isin(range(1, 6)).all()
    assert df.points.eq(1 + 14 * 2**(df.attempts-1)).all()
    assert df.review_passed.isin([True, False]).all()
    assert np.isfinite(df.population_sd).all() and (df.population_sd > 0).all()
    for name, (_, sd, mode) in DESIGNS.items():
        if mode == "fixed":
            assert df.loc[df.design == name, "population_sd"].eq(sd).all()
    ok = df.reason.isna()
    assert df.loc[ok, "review_passed"].all()
    values = df[["estimate", "se", "lower", "upper"]]
    assert values.loc[~ok].isna().all().all() and np.isfinite(values.loc[ok]).all().all()
    valid = df[ok]
    assert (valid.se > 0).all()
    for sign, end in [(-1, valid.lower), (1, valid.upper)]:
        np.testing.assert_allclose(end, valid.estimate + sign*norm.ppf(.975)*valid.se, atol=1e-10, rtol=0)
    return keys


def fingerprint():
    digest = hashlib.sha256()
    package = Path(mfrmpy.__file__).parent
    for file in [Path(__file__), HERE/"large_sparse_coverage.py", *sorted(package.rglob("*.py"))]:
        digest.update(file.read_bytes())
    digest.update(str((sys.version, np.__version__, scipy.__version__, pd.__version__)).encode())
    return digest.hexdigest()


def run(path, workers):
    if path.suffix != ".csv":
        raise ValueError("Use a fresh uncompressed .csv file or resume the same run")
    tag = path.with_suffix(".sha256")
    identity = fingerprint()
    done = set()
    if path.exists():
        if tag.read_text().strip() != identity:
            raise ValueError("The validation code, engine or runtime changed")
        done = validate(pd.read_csv(path), complete=False)
    else:
        tag.write_text(identity + "\n")
    pending = [(name, r) for r in range(1, REPS+1) for name in DESIGNS if (name, r) not in done]
    print(mfrmpy.__file__, identity, "pending", len(pending), flush=True)
    if not pending:
        return
    with path.open("a", newline="") as stream, ProcessPoolExecutor(workers) as pool:
        writer = csv.writer(stream)
        if not stream.tell():
            writer.writerow(COLUMNS)
        for i, row in enumerate(pool.map(replicate, pending), len(done)+1):
            writer.writerow(row)
            stream.flush()
            if i % 70 == 0:
                print(i, row[:2], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.path, args.workers)
    validate(pd.read_csv(args.path), complete=True)
