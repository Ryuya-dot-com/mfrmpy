"""Local information, precision, practical decisions and integer allocation."""
import math
from collections import Counter
from functools import lru_cache

import numpy as np
from scipy.special import ndtr
from scipy.stats import binomtest

from ._double import _confidence, _integer, _pair
from ._paired import _number
from ._parallel import _decision, symmetry
from ._population import _patterns, _information, _HIGH, fit_groups
from ._profile import critical


def _allocation(v, costs, budget):
    """Minimize a/n + b/m. For each residue, only two neighbors can win."""
    a, b = v
    x, y = costs
    if x < y:
        return _allocation(v[::-1], costs[::-1], budget)[::-1]
    # At fixed n use every affordable m. Within a residue class the spent
    # budget is constant and the continuous objective strictly convex.
    period = y // math.gcd(x, y)
    limit = (budget-y)//x
    share = 1/(1+math.sqrt(b*y/(a*x)))
    best = (math.inf,)
    for first in range(1, min(period, limit)+1):
        spent = budget - (budget-x*first) % y
        last = (limit-first)//period
        idx = max(0, min(last, math.floor((spent*share/x-first)/period)))
        for step in (idx, min(last, idx+1)):
            n = first+step*period
            m = (budget-x*n)//y
            best = min(best, (a/n+b/m, n, m))
    return best[1:]


def _eligibility(p):
    """All three categories and at least one disagreement in n pairs.

    Four events per person, including co-occurrence of the two scores.
    Use log probabilities of avoiding subsets, with small complements
    evaluated directly, then inclusion-exclusion across persons.
    """
    i, j = np.indices((3, 3)).reshape(2, -1)
    events = (1 << i) | (1 << j) | ((i != j).astype(int) << 3)
    terms = []
    for mask in range(1, 16):
        hit = (events & mask) != 0
        q = float(p[hit].sum())
        r = float(p[~hit].sum())
        if r:
            log_p = math.log1p(-q) if q < .5 else math.log(r)
            terms.append(((-1)**mask.bit_count(), log_p))

    @lru_cache(maxsize=256)
    def probability(n):
        if n < 2:
            return 0.
        total = math.fsum([1.] + [s*math.exp(n*a) for s, a in terms])
        return max(0., min(1., total))

    return probability


def _simulate(sizes, probabilities, d, margin, level, replicates, seed):
    """Count failures in the denominator of the practical decision rate."""
    rng = np.random.default_rng(seed)
    statuses = Counter()
    correct = _decision(d, d, margin)
    success = covered = boundary = 0
    for _ in range(replicates):
        tables = [rng.multinomial(n, p).reshape(3, 3) for n, p in zip(sizes, probabilities)]
        if any(np.any(y.sum(0)+y.sum(1) == 0) for y in tables):
            statuses["missing_category"] += 1
            continue
        if any(symmetry(y)["rejected"] for y in tables):
            statuses["asymmetric_ratings"] += 1
            continue
        fit = fit_groups(tables, level)
        statuses[fit["status"]] += 1
        if fit["status"] != "estimated":
            continue
        lo, hi = fit["lower"], fit["upper"]
        covered += int(lo <= d <= hi)
        boundary += int(fit["variance_boundary"])
        success += int(_decision(lo, hi, margin) == correct)
    returned = statuses["estimated"]
    rate = success/replicates if abs(d) != margin else None
    interval = tuple(binomtest(success, replicates).proportion_ci(.95)) if rate is not None else None
    return dict(replicates=replicates, seed=seed, statuses=dict(statuses), returned=returned,
                power_interval_95=interval,
                return_rate=returned/replicates, variance_boundaries=boundary,
                coverage_if_returned=covered/returned if returned else None,
                power=rate, successes=success if rate is not None else None,
                mcse=math.sqrt(rate*(1-rate)/replicates) if rate is not None else None)


def plan_group_contrast(*, locations: tuple[float, float], sds: tuple[float, float],
                        steps: tuple[float, float], margin: float, budget: int,
                        costs: tuple[int, int] = (2, 2), level: float = .95,
                        target_power: float = .8, replicates: int = 0, seed: int = 0) -> dict:
    """Plan two independent groups in parallel_group_contrast subtraction order.

    Costs are positive integer units per person including both ratings.
    Power concerns the correct practical decision under a local normal
    approximation multiplied by the probability of passing the count
    checks. Maximize this probability within budget regardless of target.
    Also return minimum_variance and the least cost reaching target_power.
    Optional simulation fits each unique allocation and includes failures.
    """
    costs = tuple(_integer(x, "cost") for x in _pair(costs))
    budget = _integer(budget, "budget", sum(costs))
    if budget > 2**52:
        raise ValueError("Budget exceeds integer precision for planning")
    margin = _number(margin, "margin")
    level, target_power = _confidence(level), _confidence(target_power)
    if margin < 0 or target_power <= (1-level)/2:
        raise ValueError("Use a nonnegative margin and target power above the one-sided size")
    z = critical(level)
    locations = tuple(_number(x, "location") for x in _pair(locations))
    d = locations[0]-locations[1]
    replicates = _integer(replicates, "replicates", 0)
    seed = _integer(seed, "seed", 0)
    variance, probabilities = [], []
    for mu, sd, t in zip(locations, _pair(sds), _pair(steps), strict=True):
        sd, t = _number(sd, "sd"), _number(t, "step")
        if not (0 < sd < math.sqrt(_HIGH[1]) and abs(mu) < _HIGH[0] and abs(t) < _HIGH[2]):
            raise ValueError("Use interior locations, positive SDs and finite interior steps")
        p, jac = _patterns([mu, sd*sd, t])
        probabilities.append(p/p.sum())
        info = _information(p, jac)
        if np.linalg.cond(info) > 1e12:
            raise ValueError("Insufficient information for local planning")
        variance.append(float(np.linalg.inv(info)[0, 0]))

    passes = [_eligibility(p) for p in probabilities]

    def summary(sizes):
        se = math.sqrt(sum(v/n for v, n in zip(variance, sizes, strict=True)))
        spent = sum(c*n for c, n in zip(costs, sizes, strict=True))
        power = None
        if abs(d) > margin:
            power = float(ndtr((abs(d)-margin)/se-z))
        elif abs(d) < margin:
            power = max(0., float(ndtr((margin-d)/se-z)+ndtr((margin+d)/se-z)-1))
        groups = tuple(f(n) for f, n in zip(passes, sizes))
        eligible = math.prod(groups)
        reject = float(ndtr(d/se-z)+ndtr(-d/se-z))
        return dict(sizes=sizes, spent=spent, se=se, expected_width=2*z*se,
                    group_eligibility=groups, eligibility=eligible, normal_power=power,
                    power=None if power is None else power*eligible,
                    normal_reject_zero=reject, reject_zero=reject*eligible)

    def allocate(amount, goal=None):
        # Minimum variance maximizes the normal factor. If the count checks
        # matter, search the remaining allocations. Over [a,b], both sizes
        # are bounded by b and m(a), even when the marginal costs differ.
        best = precision if amount == budget else summary(_allocation(variance, costs, amount))
        if best["power"] is None or best["power"] == best["normal_power"]:
            return best if goal is None or best["power"] >= goal else None
        if goal is not None and best["power"] >= goal:
            return best
        normal_max = best["normal_power"]
        if goal is not None and normal_max < goal:
            return None
        x, y = costs
        pending = [(2, (amount-2*y)//x)]
        while pending:
            a, b = pending.pop()
            if a > b:
                continue
            m = (amount-a*x)//y
            upper = summary((b, m))
            bound = min(normal_max, upper["normal_power"])*upper["eligibility"]
            if (bound < goal if goal is not None else bound <= best["power"]):
                continue
            n = (a+b)//2
            candidate = summary((n, (amount-n*x)//y))
            if goal is not None and candidate["power"] >= goal:
                return candidate
            if candidate["power"] > best["power"]:
                best = candidate
            pending.extend([(a, n-1), (n+1, b)])
        return best if goal is None else None

    precision = summary(_allocation(variance, costs, budget))
    plan = allocate(budget).copy()
    required = None
    if abs(d) != margin:
        lo, hi = sum(costs)-1, sum(costs)
        while allocate(hi, target_power) is None:
            if hi == 2**52:
                raise ValueError("Required budget exceeds integer precision for planning")
            lo, hi = hi, min(hi*2, 2**52)
        while hi-lo > 1:
            mid = (lo+hi)//2
            if allocate(mid, target_power) is not None:
                hi = mid
            else:
                lo = mid
        required = allocate(hi, target_power)

    if replicates:
        draws = {}
        for item in (plan, precision, required):
            if item is None:
                continue
            sizes = item["sizes"]
            if sizes not in draws:
                draws[sizes] = _simulate(sizes, probabilities, d, margin, level, replicates, seed)
            item["simulation"] = draws[sizes].copy()
    return dict(difference=d, margin=margin, level=level, budget=budget, costs=costs,
                target_power=target_power, variance_per_person=tuple(variance),
                approximation="normal_times_eligibility", required=required, minimum_variance=precision, **plan)
