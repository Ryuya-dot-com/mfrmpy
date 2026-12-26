"""Independent checks of the score generator and continuous marginal information."""
import argparse
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

import mfrmpy


HERE = Path(__file__).resolve().parent
study = runpy.run_path(str(HERE / "sparse_coverage.py"))
continuous_se = runpy.run_path(str(HERE / "check_adaptive_coverage.py"))["continuous_se"]


def check_scores(case, rep, data):
    # Independent category recursion from the generating adjacent-category odds.
    rng = np.random.SeedSequence([2026121503, rep]).spawn(2)
    abilities = np.random.default_rng(rng[0]).standard_normal(3020) * 1.5
    uniforms = np.random.default_rng(rng[1]).uniform(size=(3020, 90))
    i = data.Person.str[1:].astype(int).to_numpy()
    r = data.Rater.str[1:].astype(int).to_numpy()
    severity = np.where(r < 2, (r - .5) * case.effect, -.75 + 1.5 * (r - 2)/(case.raters - 3))
    odds = np.exp(abilities[i] - severity)
    weights = np.ones((len(data), 4))
    for k, step in enumerate((-.9, 0., .9), 1):
        weights[:, k] = weights[:, k-1] * odds * np.exp(-step)
    draws = uniforms[i, r] * weights.sum(axis=1)
    observed = (weights.cumsum(axis=1)[:, :3] < draws[:, None]).sum(axis=1).astype(float)
    omitted = {"lose_internal": [4, 5], "lose_both": [0, 1], "lose_one": [0]}.get(case.change, [])
    observed[(data.position == 1).to_numpy() & np.isin(i, omitted)] = np.nan
    np.testing.assert_array_equal(observed, data.Score.to_numpy())
    # Under these additive RSM designs, observation support after removing
    # endpoint works has a separate graph check. Singles cannot connect raters.
    n = len(observed)//2
    np.testing.assert_array_equal(i[:n], i[n:])
    total = observed[:n] + np.nan_to_num(observed[n:])
    count = 1 + np.isfinite(observed[n:]).astype(int)
    endpoint = (total == 0) | (total == 3*count)
    keep = (count == 2) & ~endpoint
    graph = csr_matrix((np.ones(keep.sum()), (r[:n][keep], r[n:][keep])),
                       shape=(case.raters, case.raters))
    _, labels = connected_components(graph, directed=False)
    present = np.isfinite(observed)
    freq = np.bincount(4*r[present] + observed[present].astype(int), minlength=4*case.raters)
    return dict(observed=int(present.sum()), extreme_works=int(endpoint.sum()),
                after_endpoints=bool(labels[0] == labels[1]),
                incomplete_raters=int((freq.reshape(-1, 4) == 0).any(axis=1).sum()))


def verify_scores(reference):
    study["check_keys"](reference)
    source = reference.set_index(["name", "rep"])
    for name, case in study["CASES"].items():
        for rep in range(1, study["REPS"]+1):
            data = study["STUDY"]["ratings"](case, rep)
            row = check_scores(case, rep, data)
            saved = source.loc[(name, rep), :]
            for key, value in row.items():
                if saved[key] != value:
                    raise ValueError(f"Mismatch for {name}, replicate {rep}, {key}")
        print("Verified scores and graph", name, study["REPS"], flush=True)


def check_one(name, reference):
    case = study["CASES"][name]
    data = study["STUDY"]["ratings"](case, 1)
    check_scores(case, 1, data)
    a = mfrmpy.fit(data, person="Person", facets=["Rater"], score="Score", rating_min=0,
                   rating_max=3, method="MML", noncenter_facet="Person", population_sd="estimate", mml_engine="Direct",
                   quad_points="adaptive", reltol=1e-11,
                   interval_requests=[dict(facet="Rater", difference=("R01", "R00"), level=.95)])
    estimate, se, lo, hi, reason = study["STUDY"]["interval"](a)
    row = reference.loc[name]
    record = dict(name=name, rep=1, result=row.result, reason=reason, points=row.points,
                  verified_ratings=int(data.Score.notna().sum()))
    if reason:
        assert row.result == "withheld" and row.reason == reason
        return record
    assert row.result == "returned" and name != "cut_lose_both"
    np.testing.assert_allclose([estimate, se, lo, hi], [row.estimate, row.se, row.lower, row.upper],
                               rtol=0, atol=1e-8)
    se_quad, nll = continuous_se(a, allow_missing_second=True)
    if not np.isfinite([se_quad, nll]).all() or se_quad <= 0:
        raise ValueError(f"Invalid continuous reference for {name}")
    np.testing.assert_allclose(se, se_quad, rtol=1e-4, atol=0, err_msg=name)
    return dict(record, adaptive_se=se, continuous_se=se_quad,
                relative_error=abs(se/se_quad - 1), nll_difference=a["result"]["opt"].fun - nll)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--all-scores", action="store_true", help="Also regenerate and check all 6,500 rating sets")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use Python with assertion checking enabled")
    df = pd.read_csv(args.path)
    runpy.run_path(str(HERE / "summarize_sparse_coverage.py"))["validate"](df)
    if args.all_scores:
        verify_scores(df)
    reference = df[df.rep == 1].set_index("name")
    assert reference.index.is_unique and set(reference.index) == set(study["DESIGNS"])
    rows = []
    for name in study["DESIGNS"]:
        row = check_one(name, reference)
        print(name, row["result"], row.get("relative_error"), flush=True)
        rows.append(row)
    pd.DataFrame(rows).to_csv(args.out, index=False, mode="x")
