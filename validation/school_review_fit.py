"""Fit the fixed two-school conditions in school_review.md. No prediction or reporting."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from validation import school_sbc as base

N = 60
SEED = 2026122319
CASES = ("equal", "reference", "tight", "wider")
COEF = np.array([-1.5, -.5, .5, 1.5, -.9, .55, 1.2])


def rng(rep, stream):
    return np.random.default_rng(np.random.SeedSequence([SEED, rep, stream]))


def design(case, rep):
    if case not in CASES or not 0 <= rep <= N:
        raise ValueError("Unknown study condition or replicate")
    rows, works, indices = base.layout()
    random = rng(rep, 0)
    severity = np.array([-.2, 0., .2, -.8, 0., .8])
    if case == "equal":
        severity[3:] = severity[:3]
    theta = random.normal(size=len(works))
    if case == "wider":
        theta *= [2 if school == "B" else 1 for school, _ in works]
    p = base.probabilities(theta, severity, COEF, indices)
    rows["Score"] = 1 + (random.random((len(p), 1)) > p.cumsum(axis=1)[:, :-1]).sum(axis=1)
    return rows, severity, .25 if case == "tight" else 1.


def settings():
    info = base.configuration()
    for p in (Path(__file__), Path(base.__file__)):
        info["sources"][str(p.relative_to(base.ROOT))] = base.digest(p)
    return dict(info, seed=SEED, n=N, conditions=list(CASES))


def fit(case, rep, folder):
    if str(base.EXAMPLE) not in sys.path:
        sys.path.insert(0, str(base.EXAMPLE))
    import pymc as pm
    import workflow as wf

    start = time.monotonic()
    prefix = folder / f"{case}-{rep:03}"
    seed = int(rng(rep, 10 + CASES.index(case)).integers(1, 2**31))
    record = dict(case=case, rep=rep, seed=seed)
    try:
        rows, truth, sd = design(case, rep)
        model, contrast = wf.design(rows)
        np.testing.assert_array_equal(model.y, rows.Score.to_numpy()-1)
        with wf.graph_for(model, contrast, sd):
            trace = pm.sample(random_seed=seed, draws=base.DRAWS, progressbar=False, **wf.SAMPLER)
        diagnostics = wf.diagnostics(trace)
        summary = contrast.report(trace)
        s = trace.posterior["rater_severity"].values[..., [model.raters.index(r) for r in base.RATERS]]
        b = trace.posterior["rating_coefficient"].values[..., [model.free_parameters.index(k) for k in base.PARAMETERS]]
        draws = base.gap(s)
        np.testing.assert_allclose(draws, trace.posterior["gap"].values, rtol=0, atol=1e-12)
        np.testing.assert_allclose([draws.mean(), *np.quantile(draws, [.025, .975])],
                                   [summary[k] for k in ("mean","low95","high95")], rtol=0, atol=1e-12)
        target = prefix.with_suffix(".npz")
        with prefix.with_suffix(".partial").open("wb") as f:
            np.savez(f, severity=s, coeff=b, scores=rows.Score.to_numpy(), case=case, rep=rep, seed=seed)
        prefix.with_suffix(".partial").replace(target)
        record.update(truth=base.gap(truth), mean=summary["mean"], low=summary["low95"],
                      high=summary["high95"], status="held" if diagnostics["hold"] else "returned",
                      sha256=base.digest(target), **diagnostics)
    except Exception:
        record.update(status="failed", error=traceback.format_exc())
    record["seconds"] = time.monotonic() - start
    tmp = prefix.with_suffix(".writing")
    tmp.write_text(json.dumps(record, indent=2, default=float), encoding="utf-8")
    tmp.replace(prefix.with_suffix(".json"))
    return record


def saved(folder, case, rep):
    p = folder/f"{case}-{rep:03}.json"
    if not p.exists():
        return None
    data = json.loads(p.read_text())
    if (data["case"] != case or data["rep"] != rep
            or data["status"] not in ("failed", "returned", "held")
            or (data["status"] != "failed" and base.digest(p.with_suffix(".npz")) != data["sha256"])):
        raise ValueError(f"Damaged fit record {p.name}")
    return data


def run(folder, workers, pilot):
    config = settings()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/"settings.json"
    if not path.exists():
        if any(folder.iterdir()):
            raise ValueError("Choose an empty directory")
        with path.open("x") as f:
            json.dump(config, f, indent=2)
    elif json.loads(path.read_text()) != config:
        raise ValueError("Changed configuration")
    ids = [(c, i) for i in range(1, N+1) for c in CASES] if not pilot else [("reference", 0)]
    jobs = [(c, i) for c, i in ids if saved(folder, c, i) is None]
    if not jobs:
        print("All records accounted for.")
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        tasks = [pool.submit(fit, c, i, folder) for c, i in jobs]
        for num, task in enumerate(as_completed(tasks), 1):
            d = task.result()
            print(f"{num}/{len(jobs)} {d['case']} {d['rep']} {d['status']} {d['seconds']:.2f}s",
                  d.get("error", d.get("hold", "")), flush=True)
            if pilot and d["status"] == "failed":
                raise RuntimeError("Pilot failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.folder, args.workers, args.pilot)
