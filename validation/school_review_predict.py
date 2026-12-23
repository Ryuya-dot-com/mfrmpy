"""Predict a second rating after the first one, and first scores from new raters or items."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import roots_hermitenorm, softmax

from validation.school_review_fit import CASES, COEF, N, base, design, rng, saved
from validation.school_sbc_predict import predict_pairs

METHODS = ("conditional", "before", "independent", "historical")
FAR = np.abs(np.subtract.outer(np.arange(5), np.arange(5))) >= 2
CELL = np.repeat(np.arange(8), 5)
SCHOOL = CELL // 4
ITEM = CELL % 4


def generate(case, rep, severity):
    """Simulate both potential ratings. No second score enters the selection rule."""
    random = rng(rep, 1)
    quality = random.normal(size=40)
    if case == "wider":
        quality[SCHOOL == 1] *= 2
    indices = (np.repeat(np.arange(40), 2), ITEM.repeat(2), 3*SCHOOL.repeat(2) + np.tile([0, 2], 40))
    p = base.probabilities(quality, severity, COEF, indices)
    return (random.random((80, 1)) > p.cumsum(axis=1)[:, :-1]).sum(axis=1).reshape(40, 2)


def empirical(rows):
    pairs = rows[rows.Rater.isin(["R1", "R3"])].pivot(
        index=["School", "Person", "Item"], columns="Rater", values="Score"
    ).dropna()
    rates = []
    for school in "AB":
        match = pairs.loc[school]
        if len(match) != 40:
            raise ValueError("Expected 40 matched training pairs per school")
        code = match.R1.to_numpy(dtype=int)-1
        n = np.bincount(code, minlength=5)
        k = np.bincount(code, weights=(match.R1 - match.R3).abs() >= 2, minlength=5)
        rates.append((k + .5)/(n + 1))
    return np.array(rates)


def risks(joint, first, historical):
    if joint.shape != (8,5,5) or not np.all(joint > 0):
        raise ValueError("Expected 25 positive probabilities per school and item")
    np.testing.assert_allclose(joint.sum(axis=(1,2)), 1., atol=1e-10, rtol=0)
    if first.shape != (40,) or not np.isin(first, range(5)).all():
        raise ValueError("Expected 40 first ratings indexed 0 to 4")
    event = joint * FAR
    conditional = event.sum(axis=2) / joint.sum(axis=2)
    independent = joint.sum(axis=1) @ FAR.T
    return np.stack((conditional[CELL, first], event.sum(axis=(1,2))[CELL],
                     independent[CELL, first], historical[SCHOOL, first]), axis=1)


def allocation(prob):
    """Inclusion probabilities for exactly four slots per school, averaging over ties."""
    if prob.shape != (40,4) or not np.all((prob >= 0) & (prob <= 1)):
        raise ValueError("Expected four finite risks in [0, 1] for each of 40 works")
    p = prob.reshape(2,20,4)
    cutoff = np.sort(p, axis=1)[:, -4:-3, :]
    above, tied = p > cutoff, p == cutoff
    left = 4 - above.sum(axis=1, keepdims=True)
    weights = above + tied * (left / tied.sum(axis=1, keepdims=True))
    np.testing.assert_allclose(weights.sum(axis=1), 4., atol=1e-12, rtol=0)
    return weights.reshape(40,4)


def unseen_outcomes(rep, severity):
    """A rater is shared within a school, a new item across both schools."""
    random = rng(rep, 2)
    new_rater = random.normal(size=2)
    new_item = random.normal(scale=2.)
    out = []
    for offset in (new_rater[SCHOOL] + np.r_[0, COEF[4:]][ITEM],
                   severity[3*SCHOOL+2] + new_item):
        location = random.normal(size=40) - offset
        prob = softmax(location[:, None]*np.arange(5) - np.r_[0, COEF[:4].cumsum()], axis=-1)
        out.append((random.random((40,1)) > prob.cumsum(axis=1)[:, :-1]).sum(axis=1))
    return np.array(out)


def single_prediction(severity, coeff, order):
    """Integrate the sum of independent normal work and unknown effects in one dimension."""
    nodes, weights = roots_hermitenorm(order)
    weights /= weights.sum()
    steps = np.c_[np.zeros(len(coeff)), coeff[:, :4].cumsum(axis=1)]
    offsets = [np.zeros(len(coeff)), *coeff[:, 4:].T, severity[:, 2], severity[:, 5]]
    result = []
    for j, offset in enumerate(offsets):
        fixed = offset[:, None]*np.arange(5) + steps
        for variance in (2 if j < 4 else 5, 1):
            scale = np.sqrt(variance)*nodes[:, None]*np.arange(5)
            prob = softmax(scale[None, :, :]-fixed[:, None, :], axis=-1)
            result.append(weights @ prob.mean(axis=0))
    return np.array(result).reshape(6, 2, 5)


def integrate(function, severity, coeff):
    """Select order without looking at the held-out scores."""
    previous = function(severity, coeff, 31)
    for order in (61, 121, 241, 481):
        current = function(severity, coeff, order)
        change = np.max(np.abs(previous - current))
        if change < 5e-6 and np.max(np.abs(np.log(previous)-np.log(current))) < 1e-4:
            return current, order, change
        previous = current
    raise ValueError("Normal quadrature did not stabilize")


def predict(folder, record):
    case, rep = record["case"], record["rep"]
    rows, severity, _ = design(case, rep)
    with np.load(folder/f"{case}-{rep:03}.npz") as z:
        if z["case"] != case or z["rep"] != rep or z["seed"] != record["seed"]:
            raise ValueError("Mismatched fit ID or sampler seed")
        np.testing.assert_array_equal(z["scores"], rows.Score)
        s, b = z["severity"], z["coeff"]
        if s.shape != (4,1000,6) or b.shape != (4,1000,7):
            raise ValueError("Incomplete posterior")
        gap = base.gap(s)
        np.testing.assert_allclose([base.gap(severity), gap.mean(), *np.quantile(gap, [.025, .975])],
                                   [record[k] for k in ("truth","mean","low","high")], rtol=0, atol=1e-12)
    s, b = s.reshape(-1,6), b.reshape(-1,7)
    joint, order, change = integrate(predict_pairs, s, b)
    outcomes = generate(case, rep, severity)
    training = empirical(rows)
    prob = risks(joint, outcomes[:, 0], training)
    out = dict(joint=joint, order=order, change=change, outcomes=outcomes, historical=training,
               prob=prob, weights=allocation(prob))
    if case == "reference":
        pred, nodes, diff = integrate(single_prediction, s, b)
        out.update(single=pred, single_order=nodes, single_change=diff,
                   unseen=unseen_outcomes(rep, severity))
    return out


def score(fits, folder, cases, ids):
    folder.mkdir(parents=True, exist_ok=True)
    code = base.digest(Path(__file__))
    for i in ids:
        for case in cases:
            d = saved(fits, case, i)
            if d is None:
                raise ValueError(f"Missing fit {case} {i}")
            if d["status"] == "failed":
                continue
            path = folder/f"{case}-{i:03}.npz"
            source = base.digest(fits/f"{case}-{i:03}.json")
            if path.exists():
                with np.load(path) as z:
                    if z["source"] != source or z["code"] != code:
                        raise ValueError("Changed fit or prediction code")
                continue
            result = predict(fits, d)
            tmp = path.with_suffix(".partial")
            with tmp.open("wb") as f:
                np.savez(f, source=source, code=code, **result)
            tmp.replace(path)
            print(case, i, result["order"], result.get("single_order", ""), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fits", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--last", type=int, default=N)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.first <= args.last <= N:
        parser.error("Study IDs range from 1 to 60")
    if args.pilot:
        score(args.fits, args.output, ["reference"], [0])
    else:
        score(args.fits, args.output, CASES, range(args.first, args.last+1))
