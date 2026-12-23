"""Controlled extension. Retain the focal raters, their partners and their actual ratings."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import softmax

import mfrmpy


HERE = Path(__file__).resolve().parent
base = runpy.run_path(str(HERE / "sparse_scenarios.py"))
CASES = tuple(c for c in base["scenarios"]() if c.family == "panel")
SEED = 2026121504
REPS = 500
FIELDS = ("name", "rep", "truth", "ratings", "focal_hash", "result", "reason",
          "estimate", "se", "lower", "upper", "fitted_sd", "points", "attempts", "review_passed")


def panels(rep):
    streams = np.random.SeedSequence([SEED, rep]).spawn(3)
    rng, abilities, responses = map(np.random.default_rng, streams)
    severity = np.r_[-.6, .6, rng.permutation(np.linspace(-.75, .75, 58)),
                     rng.permutation(np.linspace(-.75, .75, 30))]
    theta = abilities.normal(0, 1.5, 1350)
    u = responses.random((1350, 90))
    for case in CASES:
        n = case.raters
        circle = np.r_[0:30, 60:n, 30:60]
        layer = np.repeat(np.arange(case.load // 2), n)
        index = np.tile(np.arange(n), case.load // 2)
        first = circle[index]
        second = circle[(index + np.where(layer < 5, 1, 7)) % n]
        work = np.tile(layer*90 + first, 2)
        judge = np.r_[first, second]
        eta = theta[work] - severity[judge]
        logits = eta[:, None]*np.arange(4) + [0., .9, .9, 0.]
        score = (softmax(logits, axis=1).cumsum(axis=1)[:, :3] < u[work, judge, None]).sum(1)
        data = pd.DataFrame(dict(Person=[f"W{i:04d}" for i in work], Rater=[f"R{i:02d}" for i in judge],
                                 Score=score.astype(float), position=np.repeat([0, 1], len(first))))
        if not np.all(np.bincount(judge) == case.load) or np.sum((first == 0) & (second == 1)) != 5:
            raise ValueError("Invalid workload or focal overlap")
        both = np.isin(work, work[judge < 2])
        focal = np.column_stack((work[both], judge[both], severity[judge[both]], score[both]))
        yield case, data, sha256(focal.astype("<f8").tobytes()).hexdigest()


def one(rep):
    fingerprints = {}
    rows = []
    for case, data, digest in panels(rep):
        if fingerprints.setdefault(case.load, digest) != digest:
            raise ValueError("Focal assignments or responses differ across panels")
        row = dict(name=case.name, rep=rep, truth=case.effect, ratings=len(data), focal_hash=digest)
        try:
            row.update(base["assess"](case, data))
        except (ArithmeticError, np.linalg.LinAlgError) as exc:
            row.update(result="failed", reason=f"{type(exc).__name__}: {exc}")
        rows.append(row)
    return rows


def provenance():
    prior = json.loads((HERE / "evidence/sparse_coverage.json").read_text())
    package = Path(mfrmpy.__file__).resolve().parent
    for name, digest in prior["sha256"].items():
        if name == "sparse_coverage.py":
            continue
        source = (package.parent if name.startswith("mfrmpy/") else HERE)/name
        if sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Use the original study build and generator ({name})")
    return dict(seed=SEED, reps=REPS, designs=[c.name for c in CASES], python=sys.version,
                numpy=np.__version__, pandas=pd.__version__,
                study_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                original_manifest=sha256((HERE/"evidence/sparse_coverage.json").read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not __debug__ or args.out.suffix != ".csv" or args.out.exists():
        parser.error("Use assertions and a new CSV output path")
    with args.out.with_suffix(".json").open("x") as file:
        json.dump(provenance(), file, sort_keys=True, indent=2)
    start = time.monotonic()
    with args.out.open("x", newline="") as stream, ProcessPoolExecutor(args.workers) as pool:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for rep, rows in enumerate(pool.map(one, range(1, REPS+1)), 1):
            writer.writerows(rows)
            stream.flush()
            if rep % 10 == 0:
                print(rep, round(time.monotonic()-start, 1), flush=True)
