"""Condition on each unordered score set and on auxiliary rater totals."""
from collections import Counter, defaultdict
import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from ._double import _log_multiplicities
from ._linked import components, distribution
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


def conditioned(rows, level):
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
    pairs = direct+sum(wider.values())
    return dict(result, direct_pairs=pairs, informative_blocks=active,
                contributing_works=pairs+used)
