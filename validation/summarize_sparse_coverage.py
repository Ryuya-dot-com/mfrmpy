"""Validate and summarize a complete matched experiment, without fitting any models."""
import argparse
import hashlib
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm


HERE = Path(__file__).resolve().parent
STUDY = runpy.run_path(str(HERE / "sparse_coverage.py"))
DESIGNS = STUDY["DESIGNS"]
CONTROL = "cut_lose_both"
HOLD = "stat.mml.population_assumption_linked"
FROZEN = {
    "sparse_coverage.csv.gz": "3bf8c5d379e7d649266cb18fb52502f72cd6cacb28949d61d5d83248cf2ad14b",
    "sparse_coverage.json": "5608225da0d66949328872eb9d243ec55c42f899a7d3d330772d18d795e3ed75",
}
REFERENCE = "panel_60_30"
PAIRS = [
    ("panel_60_20", REFERENCE),
    ("panel_90_20", "panel_90_30"),
    ("panel_60_20", "panel_90_20"),
    (REFERENCE, "panel_90_30"),
    ("panel_90_20", REFERENCE),
    ("overlap_0", REFERENCE),
    (REFERENCE, "overlap_15"),
    ("overlap_0", "overlap_15"),
    ("cut_2", "cut_10"),
    ("cut_2", "cut_lose_one"),
    ("cut_2", "cut_lose_internal"),
    ("cut_lose_internal", CONTROL),
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(df):
    STUDY["check_keys"](df)
    require(df.rep.between(1, STUDY["REPS"]).all(), "Replicate zero is reserved")
    # Design checks independent of the actual rating realizations.
    for name, case in STUDY["CASES"].items():
        rows = df[df.name == name]
        expected = case.raters * case.load
        lost = {"lose_one": 1, "lose_internal": 2, "lose_both": 2}.get(case.change, 0)
        cut = dict(cut_lose_one=1, cut_lose_both=0).get(name, case.links if case.family == "cut" else case.load)
        shared = 0 if case.family == "cut" else case.adjacent
        support = "common_location_only" if name == CONTROL else "observed"
        for field, value in dict(persons=expected//2, observed=expected-lost,
                                 R01_load=case.load, R00_load=case.load,
                                 shared=shared, cut=cut, support=support).items():
            require(rows[field].eq(value).all(), f"{name} has unexpected {field}")
        require(rows.extreme_works.between(0, expected//2).all()
                and rows.incomplete_raters.between(0, case.raters).all(), "Invalid rating counts")
    require(df.after_endpoints.isin([True, False]).all(), "Missing endpoint audit")
    control = df.name.eq(CONTROL)
    require(not df.loc[control, "after_endpoints"].any(), "Disconnected control supported")
    expected = (df.result.eq("withheld") & df.reason.eq(HOLD).fillna(False))
    require(np.array_equal(expected, control) and df.loc[control, "review_passed"].eq(True).fillna(False).all(),
            "Negative control requires the specified structural hold and successful numerical review")
    validate_outcomes(df)


def validate_outcomes(df):
    returned = df.result.eq("returned")
    failed = df.result.eq("failed")
    require(df.result.isin(["returned", "withheld", "failed"]).all(), "Invalid outcome")
    require(np.array_equal(df.reason.isna(), returned)
            and df.loc[~returned, "reason"].astype(str).str.strip().ne("").all(), "Status and reason disagree")
    require(df.loc[failed, ["attempts", "review_passed", "points", "fitted_sd"]].isna().all().all(),
            "Failed fits cannot retain successful review fields")
    fit = df[~failed]
    require(fit.review_passed.isin([True, False]).all()
            and df.loc[returned, "review_passed"].eq(True).all(),
            "Inconsistent quadrature qualification")
    require(fit.attempts.notna().all() and fit.points.notna().all()
            and fit.attempts.isin(range(1, 6)).all()
            and fit.points.eq(1 + 14 * 2**(fit.attempts-1)).all(), "Invalid adaptive rule")
    require(fit.fitted_sd.notna().all() and np.isfinite(fit.fitted_sd).all()
            and fit.fitted_sd.gt(0).all(), "Invalid population SD")
    values = df[["estimate", "se", "lower", "upper"]]
    require(values[~returned].isna().all().all(), "Unavailable intervals must be empty")
    valid = values[returned]
    require(valid.notna().all().all() and np.isfinite(valid).all().all() and valid.se.gt(0).all()
            and valid.lower.lt(valid.estimate).all() and valid.upper.gt(valid.estimate).all(),
            "Invalid returned interval")
    for sign, end in [(-1, valid.lower), (1, valid.upper)]:
        require(np.allclose(end, valid.estimate + sign * norm.ppf(.975) * valid.se,
                            rtol=0, atol=1e-10), "Incorrect 95% interval endpoint")


def rate(k, n):
    if not n:
        return np.nan, np.nan, np.nan
    low, high = binomtest(int(k), n).proportion_ci(method="wilson")
    return k/n, low, high


def covers(rows):
    return rows.lower.le(rows.truth) & rows.upper.ge(rows.truth)


def excludes_zero(rows):
    return rows.lower.gt(0) | rows.upper.lt(0)


def performance(rows):
    name = rows.name.iloc[0]
    valid = rows[rows.result.eq("returned")]
    n, m = len(rows), len(valid)
    c, rejects = int(covers(valid).sum()), int(excludes_zero(valid).sum())
    av, al, ah = rate(m, n)
    cv, cl, ch = rate(c, m)
    rej, rl, rh = rate(rejects, m)
    errors = valid.estimate - valid.truth
    width = valid.upper - valid.lower
    return dict(name=name, truth=rows.truth.iloc[0], raters=STUDY["CASES"][name].raters,
                load=rows.R01_load.iloc[0], shared=rows.shared.iloc[0], cut=rows.cut.iloc[0],
                ratings=rows.observed.iloc[0], persons=rows.persons.iloc[0],
                n=n, returned=m, withheld=rows.result.eq("withheld").sum(), failed=rows.result.eq("failed").sum(),
                availability=av, availability_low=al, availability_high=ah,
                covered=c, coverage=cv, coverage_low=cl, coverage_high=ch,
                coverage_mcse=np.sqrt(cv*(1-cv)/m) if m else np.nan,
                missed_below=valid.upper.lt(valid.truth).sum(), missed_above=valid.lower.gt(valid.truth).sum(),
                bias=errors.mean(), bias_mcse=errors.sem(), rmse=np.sqrt((errors**2).mean()),
                empirical_sd=valid.estimate.std(), mean_se=valid.se.mean(),
                median_width=width.median(), mean_width=width.mean(),
                rejections=rejects, rejection_rate=rej, rejection_low=rl, rejection_high=rh,
                positive_rejections=valid.lower.gt(0).sum(), negative_rejections=valid.upper.lt(0).sum(),
                rejected_per_attempt=rejects/n, mean_population_sd=rows.fitted_sd.mean(),
                refined=rows.attempts.gt(1).sum(), max_points=rows.points.max(),
                review_failed=rows.review_passed.eq(False).sum(),
                no_link_after_endpoints=rows.after_endpoints.eq(False).sum())


def paired(df, first, second):
    a, b = (df[df.name == x].set_index("rep").sort_index() for x in (first, second))
    require(a.index.equals(b.index) and a.index.is_unique and a.truth.equals(b.truth), "Unmatched conditions")
    ra, rb = a.result.eq("returned"), b.result.eq("returned")
    a, b = a[ra & rb], b[ra & rb]
    ca, cb = covers(a), covers(b)
    shift = b.estimate - a.estimate
    delta = (b.upper - b.lower) - (a.upper - a.lower)
    gain = cb.astype(int) - ca.astype(int)
    reject = excludes_zero(b).astype(int) - excludes_zero(a).astype(int)
    return dict(first=first, second=second, both_returned=len(a),
                only_first_returned=(ra & ~rb).sum(), only_second_returned=(~ra & rb).sum(),
                neither_returned=(~ra & ~rb).sum(), both_covered=(ca & cb).sum(),
                only_first_covered=(ca & ~cb).sum(), only_second_covered=(~ca & cb).sum(),
                neither_covered=(~ca & ~cb).sum(),
                estimate_change=shift.mean(), estimate_mcse=shift.sem(),
                median_width_change=delta.median(), mean_width_change=delta.mean(), width_mcse=delta.sem(),
                coverage_change=gain.mean(), coverage_mcse=gain.sem(),
                rejection_change=reject.mean(), rejection_mcse=reject.sem())


def summarize(df):
    validate(df)
    df = df.sort_values(["name", "rep"])
    results = pd.DataFrame([performance(df[df.name == name]) for name in DESIGNS])
    pairs = pd.DataFrame([paired(df, *p) for p in PAIRS])
    reasons = (df[df.result != "returned"].groupby(["name", "result", "reason"])
               .size().reset_index(name="count"))
    # These strata are selected on realized scores. They are descriptive.
    strata = pd.DataFrame([
        dict(performance(part), supported_after_endpoints=flag)
        for name in DESIGNS if name.startswith("cut_") and name != CONTROL
        for flag, part in df[df.name == name].groupby("after_endpoints")
    ])
    return dict(summary=results, paired=pairs, reasons=reasons, endpoint_support=strata)


def verify_original(directory):
    for name, expected in FROZEN.items():
        require(hashlib.sha256((directory / name).read_bytes()).hexdigest() == expected,
                f"Original study input differs from the recorded SHA-256 ({name})")


def historical_screen(table):
    # Reconstruct only the archived file. New outputs report rates and uncertainty.
    inside = (table.availability_low.ge(.80) & table.coverage_low.ge(.92)
              & table.coverage_high.le(.98))
    return np.where(table.name.eq(CONTROL), "control", np.where(inside, "meets", "outside"))


def reproduce(path, out=None, check=None):
    if check is not None and (check / "sparse_coverage.json").is_file():
        verify_original(check)
        if path.resolve() != (check / "sparse_coverage.csv.gz").resolve():
            require(hashlib.sha256(path.read_bytes()).hexdigest() == FROZEN["sparse_coverage.csv.gz"],
                    "Use the frozen attempt records for historical replay")
    tables = summarize(pd.read_csv(path))
    if out is not None:
        out.mkdir(exist_ok=True, parents=True)
    for key, table in tables.items():
        filename = f"sparse_{key}.csv"
        if check is not None:
            reference = pd.read_csv(check/filename)
            if key == "summary" and "decision" in reference:
                require(np.array_equal(reference.pop("decision"), historical_screen(table)),
                        "Archived screen mismatch")
            pd.testing.assert_frame_equal(reference, table, check_dtype=False, rtol=1e-10, atol=1e-12)
        if out is not None:
            table.to_csv(out/filename, index=False, mode="x", lineterminator="\n")
    summary = tables["summary"]
    print(summary[["name", "n", "returned", "withheld", "failed", "covered", "coverage",
                   "coverage_low", "coverage_high", "coverage_mcse", "bias", "rmse",
                   "median_width", "rejection_rate"]].to_string(index=False, float_format="%.4f"))
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, help="Create fresh CSV summaries")
    parser.add_argument("--check", type=Path, help="Compare with existing summaries")
    args = parser.parse_args()
    reproduce(args.path, args.out, args.check)
