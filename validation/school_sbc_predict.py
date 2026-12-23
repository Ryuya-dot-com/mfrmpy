"""Evaluate saved fits without running NUTS. All predictions concern new works."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import roots_hermitenorm, softmax

from validation.school_sbc import (CHAINS, DRAWS, N, completed, digest, gap, parameters,
                                   probabilities, simulate)


def rank(truth, draws, rng):
    """Random tie breaking within the equal values, including the truth itself."""
    if not (np.isfinite(truth) and np.isfinite(draws).all()):
        raise ValueError("A nonfinite quantity has no calibration rank")
    return int(np.sum(draws < truth) + rng.integers(1 + np.sum(draws == truth)))


def log_likelihood(params, indices, scores):
    p = probabilities(*params, indices)
    return np.log(p[np.arange(len(scores)), scores-1]).sum()


def calibration(fit, truth, indices, scores, control, ties):
    """The last draw of each independent chain supplies one joint sample."""
    coef, severity = fit["coeff"], fit["severity"]
    if severity.shape != (CHAINS, DRAWS, 6) or coef.shape != (CHAINS, DRAWS, 7):
        raise ValueError("Incomplete posterior draws")
    draws = gap(severity)
    delta = gap(truth[1])
    low, high = np.quantile(draws, [.025, .975])
    last = list(zip(fit["work"], severity[:, -1], coef[:, -1], strict=True))
    rng = np.random.default_rng(control)
    prior = [parameters(rng) for _ in last]
    jitter = np.random.default_rng(ties)
    logp = log_likelihood(truth, indices, scores)
    lp = np.array([log_likelihood(p, indices, scores) for p in last])
    prior_lp = np.array([log_likelihood(p, indices, scores) for p in prior])
    prior_gap = np.array([gap(p[1]) for p in prior])
    return dict(covered=int(low <= delta <= high), reversed_covered=int(-high <= delta <= -low),
                width=high-low, error=draws.mean()-delta, prior_error=-delta,
                gap_rank=rank(delta, draws[:, -1], jitter), reversed_rank=rank(delta, -draws[:, -1], jitter),
                prior_rank=rank(delta, prior_gap, jitter), logp_rank=rank(logp, lp, jitter),
                prior_logp_rank=rank(logp, prior_lp, jitter), logp=logp,
                **{f"last_gap_{i}": d for i, d in enumerate(draws[:, -1])},
                **{f"last_logp_{i}": d for i, d in enumerate(lp)})


def future_pairs(truth, future):
    """Each row is a school/item cell with five new works and two ordered scores."""
    rng = np.random.default_rng(future)
    effects = rng.normal(size=40)
    work = np.repeat(np.arange(40), 2)
    item = np.tile(np.repeat(np.arange(4), 10), 2)
    raters = np.tile([0, 2], 40) + np.repeat([0, 3], 40)
    p = probabilities(effects, truth[1], truth[2], (work, item, raters))
    return (rng.random((80, 1)) > p.cumsum(axis=1)[:, :-1]).sum(axis=1).reshape(8, 5, 2)


def predict_pairs(severity, coeff, order):
    """Integrate one new work per pair and average over joint parameter draws."""
    nodes, weights = roots_hermitenorm(order)
    weights /= weights.sum()
    severity = severity.reshape(-1, 6)
    coeff = coeff.reshape(-1, 7)
    steps = np.c_[np.zeros(len(coeff)), np.cumsum(coeff[:, :4], axis=1)]
    base = nodes[:, None] * np.arange(5)
    pairs = []
    for school in (0, 3):
        for item in range(4):
            difficulty = coeff[:, item+3] if item else 0.
            distributions = []
            for rater in (school, school+2):
                location = severity[:, rater] + difficulty
                offset = location[:, None] * np.arange(5) + steps
                p = softmax(base[None, :, :] - offset[:, None, :], axis=-1)
                distributions.append(p.reshape(-1, 5))
            left, right = distributions
            pairs.append(left.T @ (right * np.tile(weights, len(coeff))[:, None]) / len(coeff))
    return np.array(pairs)


def empirical_pairs(indices, scores):
    _, items, raters = indices
    pairs = []
    for school in (0, 3):
        for item in range(4):
            marginal = []
            for rater in (school, school+2):
                subset = scores[(items == item) & (raters == rater)]
                counts = np.bincount(subset-1, minlength=5) + .5
                marginal.append(counts / counts.sum())
            pairs.append(np.outer(*marginal))
    return np.array(pairs)


def product_marginals(joint):
    return joint.sum(axis=2, keepdims=True) * joint.sum(axis=1, keepdims=True)


def losses(joint, outcomes):
    if joint.shape != (8, 5, 5) or not np.isfinite(joint).all() or np.any(joint <= 0):
        raise ValueError("Expected positive probabilities on all 25 outcomes")
    np.testing.assert_allclose(joint.sum(axis=(1, 2)), 1., atol=1e-10, rtol=0)
    if outcomes.shape != (8, 5, 2) or np.any((outcomes < 0) | (outcomes >= 5)):
        raise ValueError("Expected 40 ordered pairs of zero-based category indices")
    p = joint[np.arange(8)[:, None], outcomes[:, :, 0], outcomes[:, :, 1]]
    brier = 1 - 2*p + (joint**2).sum(axis=(1, 2))[:, None]
    marginal = np.stack([joint.sum(axis=2), joint.sum(axis=1)], axis=1)
    predicted = marginal.cumsum(axis=-1)[..., :-1]
    actual = outcomes[..., None] <= np.arange(4)
    rps = ((actual - predicted[:, None])**2).mean()
    return dict(logloss=-np.log(p).mean(), brier=brier.mean(), rps=rps)


def predict(fit, truth, indices, scores, future):
    observations = future_pairs(truth, future)
    previous = predict_pairs(fit["severity"], fit["coeff"], 31)
    for order in (61, 121, 241):
        joint = predict_pairs(fit["severity"], fit["coeff"], order)
        change = np.max(np.abs(previous-joint))
        log_change = abs(losses(previous, observations)["logloss"] - losses(joint, observations)["logloss"])
        if change < 5e-6 and log_change < 1e-4:
            break
        previous = joint
    else:
        raise ValueError("Quadrature did not stabilize")
    empirical = empirical_pairs(indices, scores)
    methods = dict(shared=joint, separate=product_marginals(joint), frequency=empirical)
    metrics = {f"{method}_{metric}": value for method, matrix in methods.items()
               for metric, value in losses(matrix, observations).items()}
    return dict(order=order, probability_change=change, loss_change=log_change, **metrics), dict(
        outcomes=observations, joint=joint, empirical=empirical)


def evaluate(directory, rep):
    """Verify regenerated inputs and public contrast, then score a single replicate."""
    if not completed(directory, rep):
        raise FileNotFoundError(f"Missing replicate {rep}")
    row = json.loads((directory / f"{rep:03}.json").read_text())
    if "error" in row:
        return dict(rep=rep, error_message=row["error"], status="failed"), {}
    rows, _, indices, truth, seed, control, future, ties = simulate(rep)
    scores = rows.Score.to_numpy()
    with np.load(directory / f"{rep:03}.npz") as fit:
        if (int(fit["rep"]) != rep or int(fit["seed"]) != seed or row["seed"] != seed
                or float(fit["truth"]) != gap(truth[1]) or row["truth"] != gap(truth[1])):
            raise ValueError("Replicate, seed or target changed")
        np.testing.assert_array_equal(scores, fit["scores"])
        draws = gap(fit["severity"])
        np.testing.assert_allclose([draws.mean(), *np.quantile(draws, [.025, .975])],
                                   [row["mean"], row["low"], row["high"]], atol=1e-12, rtol=0)
        ranks = calibration(fit, truth, indices, scores, control, ties)
        predictions, arrays = predict(fit, truth, indices, scores, future)
    return dict(**row, **ranks, **predictions, status="held" if row["hold"] else "returned"), arrays


def score(directory, out, ids):
    """Separate fit records and prediction records so scoring cannot start a fit."""
    out.mkdir(exist_ok=True, parents=True)
    source = digest(Path(__file__))
    for rep in ids:
        path = out / f"{rep:03}.json"
        if path.is_file():
            saved = json.loads(path.read_text())
            if (saved["code"] != source or saved["record"] != digest(directory/f"{rep:03}.json")
                    or not completed(directory, rep) or saved["file"] != digest(path.with_suffix(".npz"))):
                raise ValueError(f"Changed prediction evidence for replicate {rep}")
            continue
        result, arrays = evaluate(directory, rep)
        np.savez(path.with_suffix(".npz"), **arrays)
        meta = dict(code=source, record=digest(directory/f"{rep:03}.json"), file=digest(path.with_suffix(".npz")))
        tmp = path.with_suffix(".partial")
        tmp.write_text(json.dumps(dict(**meta, **result), default=float), encoding="utf-8")
        tmp.replace(path)
        print(rep, result["status"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--last", type=int, default=N)
    args = parser.parse_args()
    if not 0 <= args.first <= args.last <= N:
        parser.error("Use 0 for the pilot or 1 to 200 for study replicates.")
    score(args.directory, args.output, range(args.first, args.last+1))

