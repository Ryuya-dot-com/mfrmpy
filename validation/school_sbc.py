"""Fit the two-school calibration study. See school_sbc.md for the fixed design."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from importlib.metadata import version
import json
import multiprocessing
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pandas as pd
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "peer_pymc"
SEED = 2026122307
N = 200
CHAINS = 4
DRAWS = 1000
RATERS = [(s, r) for s in "AB" for r in ("R1", "R2", "R3")]
ITEMS = ["I1", "I2", "I3", "I4"]
PARAMETERS = ["step_2", "step_3", "step_4", "step_5", "I2", "I3", "I4"]


def layout():
    rows = pd.read_csv(EXAMPLE / "school_ratings.csv", usecols=["School", "Person", "Item", "Rater"])
    works = sorted(set(zip(rows.School, rows.Person)))
    person = np.array([works.index(x) for x in zip(rows.School, rows.Person)])
    item = np.array([ITEMS.index(x) for x in rows.Item])
    rater = np.array([RATERS.index(x) for x in zip(rows.School, rows.Rater)])
    return rows, works, (person, item, rater)


def parameters(rng):
    return rng.normal(size=120), rng.normal(size=6), rng.normal(scale=2, size=7)


def gap(severity):
    return (severity[..., 5] - severity[..., 3]) - (severity[..., 2] - severity[..., 0])


def probabilities(theta, severity, coef, indices):
    person, item, rater = indices
    location = theta[person] - severity[rater] - np.r_[0., coef[4:]][item]
    # Independent cumulative category weights for the five original rating levels.
    return softmax(location[:, None] * np.arange(5) - np.r_[0., np.cumsum(coef[:4])], axis=1)


def simulate(rep):
    train, sampler, control, future, ties = np.random.SeedSequence([SEED, rep]).spawn(5)
    rng = np.random.default_rng(train)
    rows, works, indices = layout()
    truth = parameters(rng)
    prob = probabilities(*truth, indices)
    rows["Score"] = 1 + (rng.random((len(rows), 1)) > prob.cumsum(axis=1)[:, :-1]).sum(axis=1)
    return rows, works, indices, truth, int(sampler.generate_state(1)[0]), control, future, ties


def fit_one(rep, path):
    if str(EXAMPLE) not in sys.path:
        sys.path.insert(0, str(EXAMPLE))
    import pymc as pm
    import workflow as wf

    start = time.monotonic()
    rows, works, _, truth, seed, *_ = simulate(rep)
    model, contrast = wf.design(rows)
    if tuple(model.scores) != (1, 2, 3, 4, 5) or not np.array_equal(model.y, rows.Score.to_numpy()-1):
        raise ValueError("The analysis changed the original events or score codes")
    with wf.graph_for(model, contrast, 1.):
        trace = pm.sample(random_seed=seed, draws=DRAWS, progressbar=False, **wf.SAMPLER)
    diag = wf.diagnostics(trace)
    summary = contrast.report(trace)
    posterior = trace.posterior
    severity = posterior["rater_severity"].values[..., [model.raters.index(x) for x in RATERS]]
    coeff = posterior["rating_coefficient"].values[..., [model.free_parameters.index(x) for x in PARAMETERS]]
    work = posterior["unit_effect_0"].values[:, -1, [model.unit_levels["ability"].index(x) for x in works]]
    delta = gap(severity)
    if delta.shape != (CHAINS, DRAWS) or work.shape != (CHAINS, 120):
        raise ValueError("Unexpected posterior dimensions")
    np.testing.assert_allclose(delta, posterior["gap"].values, atol=1e-12, rtol=0)
    np.testing.assert_allclose([summary[k] for k in ("mean","low95","high95")],
                               [delta.mean(), *np.quantile(delta, [.025, .975])], atol=1e-12, rtol=0)
    # Keep the joint posterior for the known raters/items, including chain order.
    # The likelihood rank needs only the final work effects from each chain.
    arrays = path.with_suffix(".npz")
    with arrays.with_suffix(".partial").open("wb") as sink:
        np.savez(sink, severity=severity, coeff=coeff, work=work, truth=gap(truth[1]),
                 scores=rows.Score.to_numpy(), rep=rep, seed=seed)
    arrays.with_suffix(".partial").replace(arrays)
    return dict(rep=rep, seed=seed, truth=gap(truth[1]), mean=summary["mean"], low=summary["low95"],
                high=summary["high95"], seconds=time.monotonic()-start, sha256=digest(arrays), **diag)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def worker(rep, directory):
    path = directory/f"{rep:03}.json"
    try:
        result = fit_one(rep, path)
    except Exception:
        result = dict(rep=rep, error=traceback.format_exc())
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(result, indent=2, default=float)+"\n", encoding="utf-8")
    tmp.replace(path)
    return result


def configuration():
    files = [Path(__file__), EXAMPLE/"workflow.py", EXAMPLE/"schools.py", EXAMPLE/"school_ratings.csv",
             *sorted((ROOT/"mfrmpy").rglob("*.py"))]
    return dict(seed=SEED, n=N, chains=CHAINS, draws=DRAWS, python=sys.version,
                versions={k: version(k) for k in ("pymc","arviz-stats","numpy","scipy","pytensor","pandas","xarray")},
                sources={str(p.relative_to(ROOT)): digest(p) for p in files})


def completed(directory, rep):
    path = directory/f"{rep:03}.json"
    if not path.exists():
        return False
    row = json.loads(path.read_text(encoding="utf-8"))
    if row["rep"] != rep or ("error" not in row and digest(path.with_suffix(".npz")) != row["sha256"]):
        raise ValueError(f"Corrupt replicate {rep}")
    return True


def run(directory, workers, pilot=False):
    directory.mkdir(parents=True, exist_ok=True)
    config = directory/"settings.json"
    options = configuration()
    if not config.exists():
        if any(directory.iterdir()):
            raise ValueError("Use a new directory")
        with config.open("x", encoding="utf-8") as out:
            json.dump(options, out, indent=2)
    elif json.loads(config.read_text(encoding="utf-8")) != options:
        raise ValueError("Inputs, code or environment changed")
    ids = [0] if pilot else range(1, N+1)
    pending = [rep for rep in ids if not completed(directory, rep)]
    if not pending:
        print("All requested records already saved.")
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [pool.submit(worker, rep, directory) for rep in pending]
        for i, job in enumerate(as_completed(jobs), 1):
            row = job.result()
            if "error" in row:
                print(row["error"], flush=True)
                if pilot:
                    raise RuntimeError("Pilot failed")
            print(f"{i}/{len(jobs)} ID {row['rep']} {row.get('seconds', 0):.2f}s "
                  f"{row.get('hold', 'error') or 'returned'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.directory, args.workers, args.pilot)

