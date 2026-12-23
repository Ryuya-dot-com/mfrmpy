"""Replay predictive decisions and interval checks. Never initiates a fit."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from validation import school_review_predict as pred
from validation.school_review_fit import CASES, N, base, design, saved, settings
from validation.summarize_school_sbc import rate

EVIDENCE = Path(__file__).parent / "evidence" / "school_review"
TARGETS = ("rater", "item")


def losses(prob, y):
    if prob.shape != (40, 5) or not np.all(prob > 0) or not np.isin(y, range(5)).all():
        raise ValueError("Expected 40 ratings and five positive category probabilities")
    np.testing.assert_allclose(prob.sum(axis=1), 1, rtol=0, atol=1e-10)
    logloss = -np.log(prob[np.arange(40), y]).mean()
    actual = y[:, None] <= np.arange(4)
    rps = ((prob.cumsum(axis=1)[:, :-1] - actual)**2).mean()
    return logloss, rps


def decisions(prob, weights, outcomes):
    """Evaluate only after fixing inclusion probabilities."""
    if outcomes.shape != (40,2) or not np.isin(outcomes, range(5)).all():
        raise ValueError("Invalid held-out ratings")
    np.testing.assert_allclose(weights, pred.allocation(prob), rtol=0, atol=1e-12)
    event = np.abs(outcomes[:, 0] - outcomes[:, 1]) >= 2
    row = dict(total=int(event.sum()), random_hits=event.sum()/5)
    for j, method in enumerate(pred.METHODS):
        row[f"{method}_hits"] = weights[event,j].sum()
        row[f"{method}_brier"] = ((prob[:,j] - event)**2).mean()
        row[f"{method}_expected"] = prob[:,j].sum()
    return row


def collect(fits, scores, folder):
    if json.loads((fits/"settings.json").read_text()) != settings():
        raise ValueError("Changed simulation settings or model")
    rows, works, pairs, unseen = [], [], [], []
    code = base.digest(Path(pred.__file__))
    for case in CASES:
        for i in range(1, N+1):
            row = saved(fits, case, i)
            if row is None:
                raise ValueError(f"Missing {case} {i}")
            rows.append(row)
            if row["status"] == "failed":
                continue
            name = f"{case}-{i:03}"
            data, s, _ = design(case, i)
            with np.load(scores/(name+".npz")) as z:
                if z["source"] != base.digest(fits/(name+".json")) or z["code"] != code:
                    raise ValueError("Changed fit or prediction source")
                y, joint = z["outcomes"], z["joint"]
                np.testing.assert_array_equal(y, pred.generate(case, i, s))
                prob = pred.risks(joint, y[:,0], pred.empirical(data))
                np.testing.assert_allclose(prob, z["prob"], rtol=0, atol=1e-12)
                row.update(decisions(prob, z["weights"], y), order=int(z["order"]), change=float(z["change"]))
                fields = dict(case=case, rep=i, work=np.arange(1,41), school=np.where(pred.SCHOOL, "B","A"),
                              item=pred.ITEM+1, first=y[:,0]+1, second=y[:,1]+1)
                for j, method in enumerate(pred.METHODS):
                    fields[method] = prob[:,j]
                    fields[method+"_weight"] = z["weights"][:,j]
                works.append(pd.DataFrame(fields))
                pairs.append(pd.DataFrame(dict(case=case, rep=i, cell=np.repeat(np.arange(1,9),25),
                                               first=np.tile(np.repeat(np.arange(1,6),5),8),
                                               second=np.tile(np.arange(1,6),40), p=joint.ravel())))
                if case == "reference":
                    np.testing.assert_array_equal(z["unseen"], pred.unseen_outcomes(i, s))
                    row.update(single_order=int(z["single_order"]), single_change=float(z["single_change"]))
                    for k, target in enumerate(TARGETS):
                        outcomes = z["unseen"][k]
                        indices = pred.ITEM if k == 0 else 4 + pred.SCHOOL
                        table = dict(rep=i, target=target, work=np.arange(1,41), rating=outcomes+1)
                        for m, method in enumerate(("integrate", "zero")):
                            p = z["single"][indices,m]
                            logloss, rps = losses(p, outcomes)
                            row[f"{target}_{method}_logloss"] = logloss
                            row[f"{target}_{method}_rps"] = rps
                            table.update({method+str(j+1): p[:,j] for j in range(5)})
                        unseen.append(pd.DataFrame(table))
    data = pd.DataFrame(rows)
    rates, metrics = summarize(data)
    folder.mkdir(parents=True)
    data.to_csv(folder/"fits.csv", index=False)
    rates.to_csv(folder/"rates.csv", index=False)
    metrics.to_csv(folder/"metrics.csv", index=False)
    for name, parts in (("works", works), ("joint", pairs), ("unseen", unseen)):
        pd.concat(parts, ignore_index=True).to_csv(folder/(name+".csv.gz"), index=False)


def export(fits, binary):
    """Export original severity draws and training scores for independent R checks."""
    with binary.open("xb") as stream:
        for case in CASES:
            for i in range(1, N+1):
                if saved(fits, case, i)["status"] == "failed":
                    continue
                with np.load(fits/f"{case}-{i:03}.npz") as z:
                    np.asarray(z["severity"], dtype="<f8").tofile(stream)
                    np.asarray(z["scores"], dtype="uint8").tofile(stream)


def summarize(data):
    ids = pd.MultiIndex.from_product([CASES, range(1,N+1)])
    if (len(data) != len(ids) or not pd.MultiIndex.from_frame(data[["case","rep"]]).isin(ids).all()
            or data.duplicated(["case","rep"]).any()
            or not data.status.isin(["failed","returned","held"]).all()):
        raise ValueError("A record is required for every condition and replicate, excluding pilot 0")
    intervals, metrics, reported = [], [], {}
    for case in CASES:
        block = data[data.case == case].set_index("rep")
        complete = block[block.status != "failed"]
        d = reported[case] = complete[complete.status == "returned"]
        for label, k in (("failed", N-len(complete)), ("held",len(complete)-len(d)), ("returned",len(d))):
            intervals.append(dict(case=case, **rate(label,k,N)))
        if complete.empty:
            continue
        if not (complete.low.le(complete.high).all() and complete.change.lt(5e-6).all()
                and complete.status.eq("held").eq(complete.hold.notna() & complete.hold.ne("")).all()):
            raise ValueError("Inconsistent diagnostics, interval or integration")
        np.testing.assert_allclose(complete.truth, 0 if case=="equal" else 1.2, rtol=0, atol=1e-12)
        for label, f in (("all",complete), ("reported",d)):
            covered = f.truth.between(f.low,f.high)
            intervals.append(dict(case=case, **rate(label,int(covered.sum()),len(f))))
        for label, k in (("positive", d.low.gt(0).sum()), ("negative", d.high.lt(0).sum())):
            intervals.append(dict(case=case, **rate(label,int(k),len(d))))
        intervals.append(dict(case=case, **rate("returned_covered",int(covered.sum()),N)))

        def record(key, values):
            if not len(values) or not np.isfinite(values).all():
                raise ValueError("Missing metric "+key)
            metrics.append(dict(case=case, metric=key, n=len(values), estimate=values.mean(), mcse=values.sem()))

        if d.empty:
            continue
        error = d["mean"]-d.truth
        record("bias",error)
        record("mse",error**2)
        record("width",d.high-d.low)
        record("total",d.total)
        record("random_hits",d.random_hits)
        record("random_missed",d.total-d.random_hits)
        for method in pred.METHODS:
            hits = d[method+"_hits"]
            if not (hits.between(0,8+1e-12) & hits.le(d.total+1e-12)).all():
                raise ValueError("Impossible yield")
            for metric in ("hits","brier","expected"):
                record(method+"_"+metric, d[method+"_"+metric])
            record(method+"_missed",d.total-hits)
            if method != "conditional":
                record("gain_vs_"+method, d.conditional_hits-hits)
                record("brier_vs_"+method, d.conditional_brier-d[method+"_brier"])
        record("gain_vs_random", d.conditional_hits-d.random_hits)
        record("prediction_error", (d.conditional_expected-d.total)/40)
        if case == "reference":
            if not complete.single_change.lt(5e-6).all():
                raise ValueError("Unstable prediction for unknown effect")
            for t in TARGETS:
                for m in ("logloss","rps"):
                    for method in ("integrate","zero"):
                        key = f"{t}_{method}_{m}"
                        record(key, d[key])
                    record(f"{t}_change_{m}", d[f"{t}_integrate_{m}"]-d[f"{t}_zero_{m}"])
        if case in ("tight", "wider"):
            ref = reported["reference"]
            pair = d.index.intersection(ref.index)
            if len(pair):
                a, b = d.loc[pair], ref.loc[pair]
                for k in ("mean", "conditional_hits", "conditional_brier"):
                    record("change_"+k, a[k]-b[k])
                record("change_width", (a.high-a.low)-(b.high-b.low))
                record("change_cover", a.truth.between(a.low,a.high).astype(int)
                       -b.truth.between(b.low,b.high).astype(int))
    return pd.DataFrame(intervals), pd.DataFrame(metrics)


def replay(folder):
    data = pd.read_csv(folder/"fits.csv")
    rates, metrics = summarize(data)
    for name, frame in (("rates", rates), ("metrics", metrics)):
        pd.testing.assert_frame_equal(frame, pd.read_csv(folder/f"{name}.csv"), atol=1e-12, rtol=1e-12)
    print(rates[rates.metric.isin(["returned","all","reported","positive","negative"])].to_string(index=False))
    print(metrics.pivot(index="metric", columns="case", values="estimate").round(5).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--collect", nargs=3, type=Path, metavar=("FITS","SCORES","NEW_FOLDER"))
    choice.add_argument("--export", nargs=2, type=Path, metavar=("FITS","BINARY"))
    choice.add_argument("--replay", type=Path)
    args = parser.parse_args()
    if args.export:
        export(*args.export)
    elif args.collect:
        collect(*args.collect)
        replay(args.collect[2])
    else:
        replay(args.replay or EVIDENCE)
