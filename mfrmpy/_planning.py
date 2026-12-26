"""Local information, precision, practical decisions and integer allocation."""
import math

import numpy as np
from scipy.special import ndtr

from ._double import _confidence, _integer, _pair
from ._paired import _number
from ._population import _patterns, _information, _HIGH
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


def plan_group_contrast(*, locations: tuple[float, float], sds: tuple[float, float],
                        steps: tuple[float, float], margin: float, budget: int,
                        costs: tuple[int, int] = (2, 2), level: float = .95,
                        target_power: float = .8) -> dict:
    """Plan two independent groups in parallel_group_contrast subtraction order.

    Costs are positive integer units per person including both ratings.
    Power concerns the correct practical decision under a local normal
    approximation with both SDs and both steps estimated.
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
    variance = []
    for mu, sd, t in zip(locations, _pair(sds), _pair(steps), strict=True):
        sd, t = _number(sd, "sd"), _number(t, "step")
        if not (0 < sd < math.sqrt(_HIGH[1]) and abs(mu) < _HIGH[0] and abs(t) < _HIGH[2]):
            raise ValueError("Use interior locations, positive SDs and finite interior steps")
        info = _information(*_patterns([mu, sd*sd, t]))
        if np.linalg.cond(info) > 1e12:
            raise ValueError("Insufficient information for local planning")
        variance.append(float(np.linalg.inv(info)[0, 0]))

    def summary(amount):
        sizes = _allocation(variance, costs, amount)
        se = math.sqrt(sum(v/n for v, n in zip(variance, sizes, strict=True)))
        spent = sum(c*n for c, n in zip(costs, sizes, strict=True))
        power = None
        if abs(d) > margin:
            power = float(ndtr((abs(d)-margin)/se-z))
        elif abs(d) < margin:
            power = max(0., float(ndtr((margin-d)/se-z)+ndtr((margin+d)/se-z)-1))
        return dict(sizes=sizes, spent=spent, se=se, expected_width=2*z*se, power=power,
                    reject_zero=float(ndtr(d/se-z)+ndtr(-d/se-z)))

    required = None
    if abs(d) != margin:
        lo, hi = sum(costs)-1, sum(costs)
        while summary(hi)["power"] < target_power:
            lo, hi = hi, hi*2
            if hi > 2**52:
                raise ValueError("Required budget exceeds integer precision for planning")
        while hi-lo > 1:
            mid = (lo+hi)//2
            if summary(mid)["power"] >= target_power:
                hi = mid
            else:
                lo = mid
        required = summary(hi)
    return dict(difference=d, margin=margin, level=level, budget=budget, costs=costs,
                target_power=target_power, variance_per_person=tuple(variance),
                approximation="expected_information_normal", required=required,
                **summary(budget))
