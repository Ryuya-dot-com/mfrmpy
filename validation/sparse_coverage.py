"""Matched sparse-rating experiment. Use an installed wheel, one BLAS thread per worker."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import platform
import runpy
import sys
import time

import numpy as np
import pandas as pd
import pyarrow
import scipy

import mfrmpy


HERE = Path(__file__).resolve().parent
STUDY = runpy.run_path(str(HERE / "sparse_scenarios.py"))
REPS = 500
DESIGNS = ("panel_60_20", "panel_60_30", "panel_90_20", "panel_90_30",
           "overlap_0", "overlap_15", "cut_2", "cut_10", "cut_lose_one",
           "cut_lose_internal", "cut_lose_both", "effect_0", "effect_0.5")
CASES = {c.name: c for c in STUDY["scenarios"]() if c.name in DESIGNS}
if set(DESIGNS) != CASES.keys() or len(set(DESIGNS)) != len(DESIGNS):
    raise ValueError("Invalid study specification")
COLUMNS = ("name", "rep", "truth", "persons", "observed", "R01_load", "R00_load",
           "shared", "cut", "support", "after_endpoints", "extreme_works", "incomplete_raters",
           "points", "attempts", "review_passed", "fitted_sd", "result", "reason",
           "estimate", "se", "lower", "upper")


def replicate(job):
    name, rep = job
    case = CASES[name]
    data = STUDY["ratings"](case, rep)
    audit = STUDY["audit"](case, data)
    STUDY["verify"](case, data, audit)
    row = dict(audit, name=name, rep=rep, truth=case.effect)
    try:
        row.update(STUDY["assess"](case, data))
    except ValueError as exc:
        # These two numerical integration failures use ValueError in the study wheel.
        if str(exc) not in {"Adaptive quadrature could not locate all posterior modes",
                            "sd produces nonfinite quadrature nodes"}:
            raise
        row.update(result="failed", reason=f"ValueError: {exc}")
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        # Keep numerical failures in the availability denominator. Programming
        # errors and failed design assertions must stop the experiment.
        row.update(result="failed", reason=f"{type(exc).__name__}: {exc}")
    return {key: row.get(key) for key in COLUMNS}


def provenance():
    pkg = Path(mfrmpy.__file__).parent
    files = [Path(__file__), *(HERE / name for name in
             ("sparse_scenarios.py", "adaptive_coverage.py", "large_sparse_coverage.py"))]
    files += sorted(pkg.rglob("*.py"))
    return dict(seed=STUDY["SEED"], designs=list(DESIGNS), reps=REPS, python=sys.version,
                platform=platform.platform(), machine=platform.machine(),
                packages={m.__name__: m.__version__ for m in (mfrmpy, np, pd, scipy, pyarrow)},
                sha256={f.relative_to(pkg.parent).as_posix() if f.is_relative_to(pkg) else f.name:
                        hashlib.sha256(f.read_bytes()).hexdigest() for f in files})


def check_keys(frame, complete=True):
    if tuple(frame.columns) != COLUMNS:
        raise ValueError("Unexpected data columns")
    keys = set(zip(frame.name, frame.rep))
    valid = {(d, i) for d in DESIGNS for i in range(1, REPS + 1)}
    if len(keys) != len(frame) or not keys <= valid or (complete and keys != valid):
        raise ValueError("Missing, duplicate or invalid design and replicate ID")
    if not frame.result.isin(["returned", "withheld", "failed"]).all():
        raise ValueError("Missing or unexpected fit status")
    if not frame.truth.eq(frame.name.map({n: c.effect for n, c in CASES.items()})).all():
        raise ValueError("Incorrect target")
    return keys


def run(path, workers):
    if not __debug__ or path.suffix != ".csv":
        raise ValueError("Use an uncompressed CSV with Python assertions enabled")
    meta = path.with_suffix(".json")
    settings = provenance()
    done = set()
    if path.exists():
        if json.loads(meta.read_text()) != settings:
            raise ValueError("Validation code, package or environment changed")
        done = check_keys(pd.read_csv(path), complete=False)
    else:
        with meta.open("x") as f:
            json.dump(settings, f, indent=2, sort_keys=True)
    pending = [(n, i) for i in range(1, REPS+1) for n in DESIGNS if (n, i) not in done]
    print(mfrmpy.__file__, "pending", len(pending), "workers", workers, flush=True)
    if not pending:
        return
    started = time.monotonic()
    with path.open("a" if done or path.exists() else "x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        if not stream.tell():
            writer.writeheader()
            stream.flush()
        with ProcessPoolExecutor(workers) as pool:
            for i, row in enumerate(pool.map(replicate, pending), 1):
                writer.writerow(row)
                stream.flush()
                if row["result"] == "failed":
                    print("failed", row["name"], row["rep"], row["reason"], flush=True)
                if i % 65 == 0 or i == len(pending):
                    elapsed = time.monotonic() - started
                    print(i + len(done), "elapsed", round(elapsed, 1), "remaining seconds",
                          round(elapsed * (len(pending) - i) / i), flush=True)
    check_keys(pd.read_csv(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.out, args.workers)
