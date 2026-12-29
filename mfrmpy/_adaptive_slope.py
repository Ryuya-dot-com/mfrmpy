"""Predict the next standards from past waves. Test each task on its own pairs."""
import math

import numpy as np
from scipy.special import logsumexp, softmax

from ._slope import _gain, _invert

_GRID = np.r_[0.:21., 25.:101.:5.]
_SMOOTH = softmax(-.5*((_GRID[:, None]-_GRID)/1.5)**2, axis=1)


def _forecast(loglike, counts, external, share=True):
    """Leave one task out of its own empirical prior. Retain a broad component."""
    center = 8. if external is None else external
    broad = .7*softmax(-.5*(_GRID/12.)**2) + .3*softmax(-.5*((_GRID-center)/4.)**2)
    independent = softmax(loglike+np.log(broad), axis=-1)
    n = loglike.shape[-2]
    if share and n > 1:
        other = (independent.sum(axis=-2, keepdims=True)-independent)/(n-1)
        prior = .35*broad + .65*(other @ _SMOOTH)
        pred = softmax(loglike+np.log(prior), axis=-1)
    else:
        pred = independent
    mean = pred @ _GRID
    sd = np.sqrt(np.maximum(0., pred @ (_GRID**2)-mean**2))
    # Protect exploration, favour weaker probes and limit spending on near-flat ones.
    below = (pred*(_GRID < mean.mean(axis=-1, keepdims=True)[..., None])).sum(axis=-1)
    viable = pred[..., 3:].sum(axis=-1)
    priority = (.5+below)*np.where(counts < 12, 1., .45+.55*viable)
    return mean, sd, priority


def _design(loglike, counts, external, size, share=True):
    mean, sd, priority = _forecast(loglike, counts, external, share)
    weight = np.round(priority/(4+counts), 12)
    quota = weight*(size/weight.sum(axis=-1, keepdims=True))
    whole = np.floor(quota).astype(int)
    order = np.argsort(whole-quota, axis=-1, kind="stable")
    rank = np.argsort(order, axis=-1)
    plan = whole+(rank < size-whole.sum(axis=-1, keepdims=True))
    # Rounded predictive increment, fixed throughout the coming wave.
    bet = np.clip(np.rint(.9*mean)/2., 1.5, 7.)
    gaps = np.array([.16, .24, .32, .40, .48, .64])
    distance = gaps[np.argmin(abs(mean[..., None]*gaps-3.2), axis=-1)]
    return plan, bet, distance, mean, sd


def _adaptive(policy, records, delta, digest, risk, archive=None):
    from ._history import _slope_credit
    opts = policy["floor"]
    design = opts["adaptive"]
    forecast = opts.get("forecast")
    names = policy["probes"]
    n = len(names)
    limit = design["pairs"]
    counts = np.zeros(n, int)
    loglike = np.zeros((n, len(_GRID)))
    lower = np.zeros(n)
    history = [[] for _ in names]
    used = 0
    while True:
        enough = lower.mean() >= design.get("goal", math.inf)
        size = 0 if enough else min(4*n, limit-used)
        plan, bet, gaps, mean, sd = _design(loglike, counts, forecast, size)
        futile = ("goal" in design and used >= 8*n and not lower.any()
                  and mean.mean() < design["goal"])
        if futile:
            plan[:] = 0
            size = 0
        if used == len(records):
            break
        wave = records[used:used+size]
        idx = [names.index(r[0]) for r in wave]
        if not size or not np.array_equal(np.bincount(idx, minlength=n), plan):
            raise ValueError("Append complete waves following NextPairs in order and stop at the goal or budget")
        used += size
        counts += plan
        for j, (_, law, score, near, far, error) in zip(idx, wave):
            with np.errstate(divide="ignore"):
                logp = np.log(law)
            eta = _GRID*((near+far)/2)
            loglike[j] += eta*score-logsumexp(logp+eta[:, None]*np.arange(len(law)), axis=1)
            history[j].append((logp, score, near, far, error, min(1.5, bet[j]*far)))
        if "goal" not in design and used < len(records):
            continue
        for j in (range(n) if "goal" not in design else np.flatnonzero(plan)):
            logp, score, near, far, error, step = map(np.asarray, zip(*history[j]))
            credit = _slope_credit(policy,archive,delta/n,names[j])
            def evidence(b):
                local = _gain(logp, score, b*far+error, step).sum()
                return local if credit is None else local+credit(b)
            lower[j] = _invert(evidence, delta/n)
    rows = []
    for j, name in enumerate(names):
        upper, conflict = None, 0.
        if history[j]:
            logp, score, near, far, error, step = map(np.asarray, zip(*history[j]))
            def reverse(b):
                return _gain(logp, score, b*near-error, -step).sum()
            if reverse(100.) > math.log(100*n)+1.e-9:
                upper = float(100.-_invert(lambda v: reverse(100.-v), .01/n))
            if forecast:
                conflict = reverse(forecast)
        status = ("local_only" if forecast is None else "no_positive_target" if not forecast
                  else "contradicted" if conflict > math.log(100*n)
                  else "supported" if lower[j] >= forecast else "unresolved")
        rows.append(dict(Probe=name, Components=int(counts[j]), Lower=float(lower[j]), Upper=upper,
                         TransferCheck=status, LogContradiction=float(conflict),
                         Prediction=float(mean[j]), PredictionSD=float(sd[j]),
                         NextPairs=int(plan[j]), NextDistance=float(gaps[j]) if plan[j] else None,
                         Calibration="futile" if futile else "goal" if enough else "collect" if size else "budget"))
        if archive:
            def local_only(b):
                return _gain(logp, score, b*far+error, step).sum()
            rows[-1]["LocalLower"] = float(_invert(local_only,delta/n)) if history[j] else 0.
            if forecast is None:
                rows[-1]["TransferCheck"] = "no_external_target"
    return dict(lower=float(lower.min()), vector=lower.tolist(), ready=not size and bool(lower.any()),
                alpha=delta, reference_alpha=opts["reference_alpha"], risk_alpha=risk,
                panels=0, pairs=used, digest=digest, target=forecast, details=rows)
