"""Validate paired comparisons independently of the frozen study's historical screen."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
report = runpy.run_path(str(HERE / "summarize_sparse_coverage.py"))
require = report["require"]
KEY = ["name", "rep"]
VALUES = ["estimate", "se", "lower", "upper"]
THRESHOLD = .001
PANELS = report["DESIGNS"][:4]


def refits(original, r):
    report["validate"](original)
    data = original.merge(r, on=KEY, suffixes=("", "_r"), validate="one_to_one", how="outer", indicator=True)
    require(data._merge.eq("both").all() and data.observed.eq(data.observed_r).all(), "R input mismatch")
    require(data.converged.isin([True, False]).all() and data.status.notna().all(), "Unknown R status")
    ok = data.converged & data.error.isna()
    returned = ok & data.status.eq("provided")
    held = ok & data.status.eq("cross_subset_link_unverified")
    rd = data[[x+"_r" for x in VALUES]].rename(columns=lambda x: x[:-2])
    require(np.isfinite(rd[returned]).all().all() and rd[returned].se.gt(0).all(), "Invalid R interval")
    require(rd[held].isna().all().all(), "R hold leaked estimates")
    require((data.fitted_sd_r[ok] > 0).all() and np.isfinite(data.fitted_sd_r[ok]).all(), "Invalid R SD")
    for end, sign in [("lower", -1), ("upper", 1)]:
        np.testing.assert_allclose(rd.loc[returned, end],
                                   (rd.estimate + sign * norm.ppf(.975) * rd.se)[returned],
                                   rtol=0, atol=1e-10)
    both = returned & data.result.eq("returned")
    agree = both | (held & data.reason.eq(report["HOLD"]).fillna(False))
    rd["truth"] = data.truth
    coverage = (report["covers"](data) != report["covers"](rd)) & both
    rejection = (report["excludes_zero"](data) != report["excludes_zero"](rd)) & both
    delta = (rd[VALUES] - data[VALUES]).abs().where(both, axis=0)
    delta["fitted_sd"] = (data.fitted_sd_r - data.fitted_sd).abs().where(ok)
    out = []
    for name in report["DESIGNS"]:
        use = data.name.eq(name)
        out.append(dict(name=name, n=use.sum(), both_returned=both[use].sum(), r_held=held[use].sum(),
                        r_failed=(~ok[use]).sum(), r_warnings=data.warning[use].notna().sum(),
                        status_differences=(~agree[use]).sum(), coverage_changes=coverage[use].sum(),
                        rejection_changes=rejection[use].sum(),
                        above_threshold=delta[use].gt(THRESHOLD).any(axis=1).sum(),
                        **delta[use].max().add_prefix("max_abs_").to_dict()))
    return pd.DataFrame(out)


def matched(data):
    expected = pd.MultiIndex.from_product([PANELS, range(1, 501)], names=KEY)
    require(len(data) == len(expected) and data.set_index(KEY).index.sort_values().equals(expected),
            "Missing, extra or duplicate matched cell")
    require(data.truth.eq(1.2).all() and data.focal_hash.str.fullmatch("[a-f0-9]{64}", na=False).all(),
            "Invalid target or focal fingerprint")
    report["validate_outcomes"](data)
    data = data.sort_values(KEY).copy()
    rows = []
    for name in PANELS:
        d = data[data.name.eq(name)]
        case = report["STUDY"]["CASES"][name]
        require(d.ratings.eq(case.load * case.raters).all(), "Wrong rating count")
        returned = d[d.result.eq("returned")]
        error = returned.estimate - returned.truth
        k = int(report["covers"](returned).sum())
        n = len(returned)
        a, al, ah = report["rate"](n, len(d))
        cv, lo, hi = report["rate"](k, n)
        rejected = int(report["excludes_zero"](returned).sum())
        power, pl, ph = report["rate"](rejected, n)
        rows.append(dict(name=name, n=len(d), returned=n, failed=d.result.eq("failed").sum(),
                         withheld=d.result.eq("withheld").sum(), availability=a,
                         availability_low=al, availability_high=ah, covered=k, coverage=cv,
                         coverage_low=lo, coverage_high=hi, bias=error.mean(), bias_mcse=error.sem(),
                         rmse=np.sqrt((error**2).mean()), mean_width=(returned.upper-returned.lower).mean(),
                         median_width=(returned.upper-returned.lower).median(),
                         rejections=rejected, power=power, power_low=pl, power_high=ph))
    for first, second in report["PAIRS"][2:4]:
        require(data[data.name.eq(first)].focal_hash.tolist() == data[data.name.eq(second)].focal_hash.tolist(),
                "Common ratings differ between panels")
    pairs = [report["paired"](data, *pair) for pair in report["PAIRS"][:5]]
    return pd.DataFrame(rows), pd.DataFrame(pairs)


def verify_extension(evidence):
    manifest = json.loads((evidence/"sparse_audit.json").read_text())
    for name in ("sparse_mfrmr.csv.gz", "sparse_matched.csv.gz", "sparse_matched.json"):
        require(sha256((evidence/name).read_bytes()).hexdigest() == manifest["sha256"][name],
                f"Archived verification data changed ({name})")
    meta = json.loads((evidence/"sparse_matched.json").read_text())
    require(meta["original_manifest"] == report["FROZEN"]["sparse_coverage.json"]
            and meta["study_sha256"] == sha256((HERE/"matched_panels.py").read_bytes()).hexdigest()
            and meta["seed"] == 2026121504 and meta["reps"] == 500 and meta["designs"] == list(PANELS),
            "Unexpected matched study provenance")


def audit(evidence, out=None):
    report["verify_original"](evidence)
    verify_extension(evidence)
    baseline = pd.read_csv(evidence/"sparse_coverage.csv.gz")
    checks = refits(baseline, pd.read_csv(evidence/"sparse_mfrmr.csv.gz"))
    summary, pairs = matched(pd.read_csv(evidence/"sparse_matched.csv.gz"))
    for table, filename in [(checks, "sparse_refits.csv"), (summary, "sparse_matched_summary.csv"),
                            (pairs, "sparse_matched_paired.csv")]:
        if out is None:
            pd.testing.assert_frame_equal(table, pd.read_csv(evidence/filename), check_dtype=False,
                                          atol=1e-12, rtol=1e-10)
        else:
            table.to_csv(out/filename, index=False, mode="x")
    print("R refits", int(checks.n.sum()), "matched extension", int(summary.n.sum()))
    print(checks.filter(like="max_abs_").max().to_string())
    print(pairs[["first", "second", "both_returned", "mean_width_change", "width_mcse"]].to_string(index=False))
    require(not checks[["status_differences", "coverage_changes", "rejection_changes",
                        "r_failed", "above_threshold"]].any().any(), "Inspect discrepancies before reporting")
    return checks, summary, pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    audit(args.evidence, args.out)
