"""Condition on each unordered score set and on auxiliary rater totals."""
from collections import Counter, defaultdict
import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import betaincinv, expit, gammaln, logit

from ._double import _log_multiplicities
from ._linked import components, distribution, log_limits
from ._profile import critical


def _blocks(rows):
    """Factor after removing the two targets. Work totals fix the sum in each block."""
    ids = components(tuple(r for r in labels if r > 1) for labels, _ in rows)
    blocks = defaultdict(list)
    for row in rows:
        blocks[ids[row[0][-1]]].append(row)
    return blocks.values()


def _solve(direct, hits, strata, level):
    # Each stratum gives possible increments in B's score, their log
    # multiplicities and a repetition count. Offsets start at zero.
    maximum = direct + sum(n*x[-1] for x, _, n in strata)
    if not maximum:
        return dict(status="fixed_total")
    if hits <= 0 or hits >= maximum:
        return dict(status="separation")

    def evaluate(d):
        p = expit(d)
        loss = direct*np.logaddexp(0., d) - hits*d
        score, info = direct*p-hits, direct*p*(1-p)
        for x, log_counts, n in strata:
            logits = log_counts + x*d
            center = logits.max()
            weights = np.exp(logits-center)
            total = weights.sum()
            weights /= total
            mean = weights @ x
            score += n*mean
            info += n*(weights @ ((x-mean)**2))
            loss += n*(center+math.log(total))
        return loss, score, info

    bound = 8.
    while evaluate(-bound)[1] >= 0 or evaluate(bound)[1] <= 0:
        bound *= 2
    point = brentq(lambda x: evaluate(x)[1], -bound, bound)
    minimum, _, info = evaluate(point)
    cutoff = .5*critical(level)**2

    def limit(sign):
        def target(step):
            return evaluate(point+sign*step)[0]-minimum-cutoff
        span = 1.
        while target(span) < 0:
            span *= 2
        return point+sign*brentq(target, 0., span)

    return dict(status="estimated", estimate=point, lower=limit(-1), upper=limit(1),
                expected_information_se=1/math.sqrt(info))


def conditioned(rows, level, interval="auto"):
    """Use hypergeometric factors for independent two-edge bridges.

    In a block with m A-C and n B-C pairs, t is C's total. The number
    x of (A=0,C=1) pairs has weight choose(m,x) choose(n,t-x) exp(d*x).
    B's score equals n-t+x. Direct A-B pairs remain Bernoulli.
    """
    direct = hits = 0
    wider = Counter()
    general = []
    for labels, scores in rows:
        if labels == (0, 1):
            gap = sum(scores)
            if gap == 1:
                direct += 1
            else:
                wider[gap] += 1
            hits += scores[1]
        else:
            general.append((labels, scores))
    terms = [(np.array([0., gap]), np.zeros(2), n) for gap, n in wider.items()]
    active = used = 0
    grouped = Counter()
    for block in _blocks(general):
        if all(len(pair) == 2 and pair[0] < 2 and sum(s) == 1 for pair, s in block):
            m = sum(pair[0] == 0 for pair, _ in block)
            n = len(block)-m
            t = sum(s[1] for _, s in block)
            low, high = max(0, t-n), min(m, t)
            if low == high:
                continue
            grouped[m, n, t] += 1
            hits += sum(s[1] for pair, s in block if pair[0] == 0)-low
        else:
            if not {0, 1}.issubset({r for pair, _ in block for r in pair}):
                continue
            try:
                target, multiplicities = distribution(block)
            except ValueError as exc:
                return dict(status="conditioning_limit", reason=str(exc))
            if len(multiplicities) == 1:
                continue
            support = sorted(multiplicities)
            logs = np.array([math.log(multiplicities[j]) for j in support])
            hits += target-support[0]
            terms.append((np.array(support, float)-support[0], logs, 1))
        active += 1
        used += len(block)
    for (m, n, t), multiplicity in grouped.items():
        x = np.arange(max(0, t-n), min(m, t)+1, dtype=float)
        logs = _log_multiplicities(x, m, n, t)
        terms.append((x-x[0], logs-logs.max(), multiplicity))
    result = _solve(direct, hits, terms, level)
    result["interval_method"] = "likelihood_ratio"
    if direct and not terms and interval != "likelihood_ratio":
        tail = (1-level)/2
        lo = float(logit(betaincinv(hits, direct-hits+1, tail))) if hits else -math.inf
        hi = -float(logit(betaincinv(direct-hits, hits+1, tail))) if hits < direct else math.inf
        _exact(result, direct+1, lo, hi)
    elif result["status"] != "fixed_total" and interval != "likelihood_ratio":
        exact = _convolve(direct, terms)
        if exact is None:
            if interval == "exact":
                result = dict(status="conditioning_limit", reason="Exact interval exceeds support budget")
            else:
                result.update(exact_unavailable="support_budget")
        else:
            support, logs = exact
            _, lo, hi = log_limits(hits, support, logs, level)
            _exact(result, len(support), lo, hi)
    pairs = direct+sum(wider.values())
    return dict(result, direct_pairs=pairs, informative_blocks=active,
                contributing_works=pairs+used)


def _convolve(direct, terms):
    # Log coefficients retain both tails even for sparse, asymmetric factors.
    width = direct + sum(int(x[-1])*n for x, _, n in terms)
    if width > 4096:
        return None
    k = np.arange(direct+1)
    mass = -gammaln(k+1)-gammaln(direct-k+1)
    cost = 0
    for scores, weights, n in terms:
        step = scores.astype(int)
        if len(step) == 2 and n > 1:
            k = np.arange(n+1)
            step = k*step[1]
            weights = k*(weights[1]-weights[0])-gammaln(k+1)-gammaln(n-k+1)
            n = 1
        for _ in range(n):
            cost += len(step)*len(mass)
            if cost > 2_000_000:
                return None
            out = np.full(len(mass)+step[-1], -np.inf)
            for j, w in zip(step, weights):
                buf = out[j:j+len(mass)]
                np.logaddexp(buf, mass+w, out=buf)
            mass = out
    support = np.flatnonzero(np.isfinite(mass))
    return support.tolist(), mass[support]


def _exact(result, size, lo, hi):
    result.update(interval_method="exact", support_size=size)
    if result["status"] == "estimated":
        a, b = result["lower"], result["upper"]
        result.update(likelihood_ratio_interval=(a, b),
                      zero_decision_changed=(a <= 0 <= b) != (lo <= 0 <= hi))
    result.update(lower=lo, upper=hi)


def shared_steps(rows, maximum, level, interval):
    from ._score_support import shared_distribution
    direct = [[r] for r in rows if r[0] == (0, 1)]
    blocks = list(_blocks([r for r in rows if r[0] != (0, 1)]))
    try:
        hits, counts = shared_distribution(rows, direct+blocks, maximum)
    except ValueError as exc:
        return dict(status="conditioning_limit", reason=str(exc))
    support = sorted(counts)
    if len(support) == 1:
        return dict(status="fixed_total", support_size=1)
    logs = np.array([math.log(counts[x]) for x in support])
    x = np.asarray(support, dtype=float)-support[0]
    fit = _solve(0, hits-support[0], [(x, logs-logs.max(), 1)], level)
    fit.update(interval_method="likelihood_ratio", support_size=len(support))
    if interval != "likelihood_ratio":
        _, lo, hi = log_limits(hits, support, logs, level)
        _exact(fit, len(support), lo, hi)
    return fit
