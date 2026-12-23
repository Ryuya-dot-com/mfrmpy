"""Summarize unrounded school calibration results. This module never fits a model."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chisquare, norm

from validation.school_sbc import N, completed, digest
from validation.school_sbc_predict import losses, product_marginals

RANKS = ("gap_rank", "logp_rank", "prior_rank", "prior_logp_rank", "reversed_rank")
HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence" / "school_sbc"


def collect(fits, scores, ids):
    data, cells = [], []
    code = digest(HERE/"school_sbc_predict.py")
    for i in ids:
        if not completed(fits, i):
            raise ValueError(f"Missing fit {i}")
        row = json.loads((scores/f"{i:03}.json").read_text())
        path = scores/f"{i:03}.npz"
        if (row["rep"] != i or row.pop("code") != code or row.pop("record") != digest(fits/f"{i:03}.json")
                or row.pop("file") != digest(path)):
            raise ValueError(f"Mismatched prediction files for replicate {i}")
        data.append(row)
        if row["status"] == "failed":
            continue
        with np.load(path) as z:
            for method, matrix in (("shared", z["joint"]), ("frequency", z["empirical"]),
                                   ("separate", product_marginals(z["joint"]))):
                for k, v in losses(matrix, z["outcomes"]).items():
                    np.testing.assert_allclose(row[f"{method}_{k}"], v, atol=1e-12, rtol=0)
            for j, y in enumerate(z["outcomes"]):
                counts = np.bincount(y[:, 0]*5 + y[:, 1], minlength=25)
                cells.append(pd.DataFrame(dict(rep=i, school="AB"[j//4], item=f"I{j%4+1}",
                                              R1=np.repeat(np.arange(1, 6), 5), R3=np.tile(np.arange(1, 6), 5),
                                              count=counts, shared=z["joint"][j].ravel(),
                                              frequency=z["empirical"][j].ravel())))
    return pd.DataFrame(data), pd.concat(cells, ignore_index=True) if cells else pd.DataFrame()


def rate(metric, k, n):
    if not n:
        return dict(metric=metric, k=k, n=0, rate=np.nan, lower=np.nan, upper=np.nan)
    p, z = k/n, norm.ppf(.975)
    center = (k + z*z/2)/(n + z*z)
    half = z*np.sqrt(n*p*(1-p) + z*z/4)/(n + z*z)
    return dict(metric=metric, k=k, n=n, rate=p, lower=max(0., center-half), upper=min(1., center+half))


def disagreements(data, cells):
    """Exploratory check of the two-point discrepancy in the school example."""
    fits = data.loc[data.status == "returned", "rep"].sort_values()
    cells = cells[cells.rep.isin(fits)]
    index = pd.MultiIndex.from_product(
        [fits, ["A", "B"], ["I1", "I2", "I3", "I4"], range(1, 6), range(1, 6)],
        names=["rep", "school", "item", "R1", "R3"],
    )
    cells = cells.set_index(index.names).sort_index()
    if fits.empty or not cells.index.equals(index):
        raise ValueError("Expected all 25 ordered pairs per school and item for each reported fit")
    counts, shared, frequency = (cells[k].to_numpy().reshape(-1, 8, 5, 5)
                                 for k in ("count", "shared", "frequency"))
    if np.any(counts < 0) or np.any(counts % 1) or np.any(counts.sum(axis=(2, 3)) != 5):
        raise ValueError("Expected five observations per school and item")
    separate = shared.sum(axis=3, keepdims=True) * shared.sum(axis=2, keepdims=True)
    event = np.abs(np.subtract.outer(np.arange(5), np.arange(5))) >= 2
    observed = counts[:, :, event].sum(axis=-1) / 5
    result = {"observed": observed.mean(axis=1)}
    for name, prob in (("shared", shared), ("separate", separate), ("frequency", frequency)):
        if not np.all(prob > 0):
            raise ValueError("Expected positive probabilities")
        np.testing.assert_allclose(prob.sum(axis=(2, 3)), 1, atol=1e-10, rtol=0)
        p = prob[:, :, event].sum(axis=-1)
        result[name] = p.mean(axis=1)
        result[name + "_brier"] = (observed*(1-p)**2 + (1-observed)*p**2).mean(axis=1)
    return pd.DataFrame(result, index=fits)


def summary(data, n=N):
    if len(data) != n or set(data.rep) != set(range(1, n+1)):
        raise ValueError("Each study ID must occur once; exclude pilot 0")
    if not data.status.isin(["failed", "held", "returned"]).all():
        raise ValueError("Unrecognized fit status")
    valid = data.loc[data.status.ne("failed")]
    shown = data.loc[data.status.eq("returned")]
    rates = [rate("returned", len(shown), n), rate("held", len(valid)-len(shown), n),
             rate("failed", n-len(valid), n)]
    if valid.empty:
        rates.extend([rate("covered_complete", 0, 0), rate("covered_returned", 0, 0),
                      rate("returned_and_covered", 0, n)])
        return pd.DataFrame(rates), pd.DataFrame(), pd.DataFrame()
    covered = valid.low.le(valid.truth) & valid.high.ge(valid.truth)
    if not (valid.covered.eq(covered).all() and valid.low.le(valid.high).all()
            and valid.status.eq("held").eq(valid.hold.fillna("").ne("")).all()):
        raise ValueError("Inconsistent interval or diagnostic status")
    if not np.isfinite(valid[["truth","mean","low","high","width","error","prior_error",
                             "probability_change","loss_change"]]).all().all():
        raise ValueError("Missing or nonfinite estimate")
    np.testing.assert_allclose(valid.error, valid["mean"]-valid.truth, atol=1e-12, rtol=0)
    np.testing.assert_allclose(valid.prior_error, -valid.truth, atol=1e-12, rtol=0)
    np.testing.assert_allclose(valid.width, valid.high-valid.low, atol=1e-12, rtol=0)
    if not (valid.probability_change.lt(5e-6) & valid.loss_change.lt(1e-4)).all():
        raise ValueError("Unstable held-out predictions")
    np.testing.assert_allclose(valid.shared_rps, valid.separate_rps, atol=1e-12, rtol=0)
    rates.extend([rate("covered_complete", int(covered.sum()), len(valid)),
                  rate("covered_returned", int(shown.covered.sum()), len(shown)),
                  rate("returned_and_covered", int(shown.covered.sum()), n),
                  rate("reversed_covered", int(valid.reversed_covered.sum()), len(valid))])
    ranks = []
    for key in RANKS:
        if not valid[key].isin(range(5)).all():
            raise ValueError(f"Invalid calibration ranks for {key}")
        counts = np.bincount(valid[key].astype(int), minlength=5)
        stat = chisquare(counts)
        ranks.append(dict(quantity=key, **{f"rank{i}": count for i, count in enumerate(counts)},
                          chi2=stat.statistic, p=stat.pvalue))
    metrics = []

    def record(name, x):
        if not len(x) or not np.isfinite(x).all():
            raise ValueError(f"Incomplete metric {name}")
        metrics.append(dict(metric=name, n=len(x), average=x.mean(),
                            mcse=x.std(ddof=1)/np.sqrt(len(x)) if len(x)>1 else np.nan))

    record("bias", valid.error)
    record("width", valid.width)
    record("mse", valid.error**2)
    record("prior_mse", valid.prior_error**2)
    record("mse_change", valid.error**2 - valid.prior_error**2)
    if not shown.empty:
        for key in ("logloss", "brier", "rps"):
            shared = shown[f"shared_{key}"]
            record(f"shared_{key}", shared)
            for ref in ("separate", "frequency"):
                other = shown[f"{ref}_{key}"]
                record(f"{ref}_{key}", other)
                record(f"shared_minus_{ref}_{key}", shared-other)
    return pd.DataFrame(rates), pd.DataFrame(ranks), pd.DataFrame(metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", nargs=3, metavar=("FITS","SCORES","NEW_DIRECTORY"), type=Path)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    args = parser.parse_args()
    if args.collect:
        fits, scores, folder = args.collect
        data, pairs = collect(fits, scores, range(1,N+1))
        result = summary(data)
        folder.mkdir(parents=True)
        data.to_csv(folder/"trials.csv", index=False)
        pairs.to_csv(folder/"new_work.csv.gz", index=False)
        for name, frame in zip(("rates","ranks","metrics"), result, strict=True):
            frame.to_csv(folder/f"{name}.csv", index=False)
    else:
        folder = args.evidence
        data = pd.read_csv(folder/"trials.csv")
        pairs = pd.read_csv(folder/"new_work.csv.gz")
        result = summary(data)
    for table in result:
        print(table.to_string(index=False))
    if data.status.eq("returned").any():
        rates = disagreements(data, pairs)
        print("Exploratory two-point discrepancies (means across reported fits)")
        print(rates.mean().to_string())
        diff = rates.shared_brier - rates.separate_brier
        print(f"Paired binary Brier difference {diff.mean():.8f}, Monte Carlo SE {diff.sem():.8f}")


if __name__ == "__main__":
    main()

