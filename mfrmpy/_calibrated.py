"""Analysis and fixed-budget design on a common, externally calibrated scale."""
import math
from collections.abc import Sequence
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.integrate import quad_vec
from scipy.special import betaincinv

from ._calibrated_score import assumptions, battery, kernel, score_spec
from ._core.presentation_order import schedule_ids
from ._discrete_mml import grids, sensitivity
from ._double import _columns, _confidence, _ids, _integer, _pair
from ._paired import _number, _score
from ._parallel import _decision


def calibrated_group_contrast(
    data: pd.DataFrame, *, work: str, group: str, groups: tuple[str, str],
    tasks: dict[str, tuple[float, float]], assume_calibrated: bool,
    margin: float, ability_bounds: tuple[float, float], contamination: float = 1.,
    normal_sd: float | None = None, location_bounds: tuple[float, float] | None = None,
    level: float = .95, support_grids: Sequence[Sequence[float]] = (), maxiter: int = 1000,
) -> dict:
    """Bound a first-minus-second mean in logits using complete independent rows.

    Each task has fixed (difficulty, step), scores 0/1/2 and unit slope.
    Confirm independent responses given ability and external calibration
    common to both groups. With contamination=1 allow any distribution on
    ability_bounds. Otherwise the core is normal with known normal_sd and
    location in location_bounds. At most the stated fraction in each group
    can follow an arbitrary distribution on ability_bounds.

    The interval includes a deterministic bias allowance and a two-sample
    Hoeffding or Bernstein bound. The score is fixed without using the observed ratings.
    Optional discrete MML fits on prespecified grids are sensitivity analyses.
    Their equal-fit ranges are not confidence intervals.
    """
    params = battery(tasks)
    model, level, margin = assumptions(ability_bounds, normal_sd, location_bounds,
                                       contamination, level, margin)
    nodes = grids(support_grids)
    maxiter = _integer(maxiter, "maxiter")
    if not isinstance(assume_calibrated, bool):
        raise ValueError("Explicitly confirm the task calibration assumptions")
    _columns(data, work, group, *tasks)
    _ids(data, work)
    names = _pair(groups)
    labels = schedule_ids(data[group]).reset_index(drop=True)
    if (not all(isinstance(x, str) and x and x.strip() == x for x in names)
            or len(set(names)) != 2 or set(labels) != set(names)):
        raise ValueError("Provide exactly two groups in subtraction order")
    result = dict(groups=names, margin=margin, level=level, tasks=dict(zip(tasks, params)),
                  ability_bounds=model[0], normal_sd=normal_sd, location_bounds=location_bounds,
                  contamination=model[2], decision="withheld", lower=None, upper=None,
                  discrete_fits=[])
    if not assume_calibrated:
        return dict(result, status="assumptions_unconfirmed")
    totals = np.zeros(len(data), dtype=np.int64)
    for col in tasks:
        for i, v in enumerate(data[col]):
            score = _score(v)
            if score is None:
                return dict(result, status="incomplete_battery")
            if score not in (0, 1, 2):
                raise ValueError("Use task scores 0, 1 or 2")
            totals[i] += score
    hist = [np.bincount(totals[labels == name], minlength=2*len(tasks)+1) for name in names]
    sizes = tuple(int(y.sum()) for y in hist)
    spec = score_spec(params, model, sizes, level)
    center = float((hist[0]/sizes[0]-hist[1]/sizes[1])@spec["score"])
    lo, hi = center-spec["half_width"], center+spec["half_width"]
    result.update(spec, score_difference=center, sizes=sizes,
                  counts={name: y.tolist() for name, y in zip(names, hist)},
                  discrete_fits=sensitivity(hist, names, params, nodes, maxiter))
    return dict(result, status="bounded", lower=lo, upper=hi, decision=_decision(lo, hi, margin))


def _population(parts, model):
    bounds, core, eps = model
    if not isinstance(parts, (list, tuple)) or not parts:
        raise ValueError("Give each population as a sequence of (mass, mean, SD) components")
    values = []
    outside = False
    for row in parts:
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            raise ValueError("Use (mass, mean, SD) components")
        w, x, sd = (_number(t, "population component") for t in row)
        if not 0 < w <= 1 or abs(x) > 20 or not 0 <= sd <= 5:
            raise ValueError("Require positive weights, |mean| <= 20 and SD in [0, 5]")
        if sd:
            if core is None or not core[0] <= x <= core[1] or sd != core[2]:
                outside = True
        elif not bounds[0] <= x <= bounds[1]:
            outside = True
        values.append((w, x, sd))
    if len({x for _, x, sd in values if sd}) > 1:
        outside = True
    mass = math.fsum(w for w, _, _ in values)
    if abs(mass-1) > 1e-10:
        raise ValueError("Population weights must sum to one")
    atoms = math.fsum(w for w, _, sd in values if sd == 0)/mass
    return tuple((w/mass, x, sd) for w, x, sd in values), not outside and atoms <= eps+1e-12


@lru_cache(maxsize=128)
def _law(tasks, pop):
    # Generate independently of the interpolation used in interval design.
    out = np.zeros(2*len(tasks)+1)
    for w, x, sd in pop:
        if not sd:
            out += w*kernel(tasks, [x])[0]
        else:
            def integrand(z):
                return kernel(tasks, [x+sd*z])[0]*math.exp(-z*z/2)/math.sqrt(2*math.pi)
            p, error = quad_vec(integrand, -10., 10., epsabs=1e-12, epsrel=1e-12)
            if not error < 1e-9:
                raise ArithmeticError("Population integration did not converge")
            out += w*p
    return out/out.sum()


def _trial(pair, tasks, n, spec, margin, reps, rng, tail):
    (a, ok_a), (b, ok_b) = pair
    truth = math.fsum(w*x for w, x, _ in a)-math.fsum(w*x for w, x, _ in b)
    half, score = spec["half_width"], spec["score"]
    p, q = _law(tasks, a), _law(tasks, b)
    success = wrong = covered = 0
    for i in range(0, reps, 4096):
        size = min(reps-i, 4096)
        delta = (rng.multinomial(n, p, size)-rng.multinomial(n, q, size))@score/n
        lo, hi = delta-half, delta+half
        first, second = lo > margin, hi < -margin
        equivalent = (lo >= -margin) & (hi <= margin)
        hit = first if truth > margin else second if truth < -margin else equivalent
        success += int(hit.sum())
        wrong += int(((first | second | equivalent) & ~hit).sum())
        covered += int(((lo <= truth) & (truth <= hi)).sum())
    lower = float(betaincinv(success, reps-success+1, tail)) if success else 0.
    return dict(difference=truth, in_model=ok_a and ok_b,
                score_bias=float((p-q)@score)-truth, coverage=covered/reps,
                correct=success, wrong=wrong, withheld=reps-success-wrong,
                power=success/reps, simultaneous_power_lower=lower)


def plan_calibrated_contrast(
    *, designs: dict[str, dict[str, tuple[float, float]]], scenarios: dict,
    budget: int, margin: float, ability_bounds: tuple[float, float],
    replicates: int, seed: int, contamination: float = 1., normal_sd: float | None = None,
    location_bounds: tuple[float, float] | None = None, level: float = .95,
    target_power: float = .8,
) -> dict:
    """Compare prespecified calibrated task batteries under one rating budget.

    Supply each scenario as two populations in subtraction order. Each
    population is a list of (mass, location, SD) normal components, SD=0
    denoting an atom. Allocate equal numbers of complete people per group.
    Select by worst simultaneous 95% lower bound on practical success over
    the supplied in-model scenarios. Out-of-model stress tests are reported
    separately. The result applies to these scenarios only.
    """
    model, level, margin = assumptions(ability_bounds, normal_sd, location_bounds,
                                       contamination, level, margin)
    budget = _integer(budget, "budget")
    reps = _integer(replicates, "replicates")
    seed = _integer(seed, "seed", 0)
    target = _confidence(target_power)
    if budget > 2**52:
        raise ValueError("Budget exceeds integer precision for planning")
    for items in (designs, scenarios):
        if (not isinstance(items, dict) or not items or
                not all(isinstance(k, str) and k and k.strip() == k for k in items)):
            raise ValueError("Use named designs and population scenarios")
    pairs = {name: tuple(_population(pop, model) for pop in _pair(scenarios[name]))
             for name in sorted(scenarios)}
    tail = .05/(len(designs)*len(pairs))
    rows = {}
    for label in sorted(designs):
        tasks = battery(designs[label])
        n = budget//(2*len(tasks))
        if not n:
            raise ValueError("Budget must allow at least one person per group for every design")
        spec = score_spec(tasks, model, (n, n), level)
        # Reuse random streams for identical batteries, irrespective of labels.
        rng = np.random.default_rng(seed)
        tests = {k: _trial(v, tasks, n, spec, margin, reps, rng, tail) for k, v in pairs.items()}
        valid = [r["simultaneous_power_lower"] for r in tests.values() if r["in_model"]]
        floor = min(valid) if valid else None
        rows[label] = dict(spec, tasks=dict(zip(designs[label], tasks)), per_group=n,
                           spent=2*n*len(tasks), scenarios=tests,
                           worst_lower=floor, target_met=floor is not None and floor >= target)
    eligible = [k for k in rows if rows[k]["target_met"]]
    selected = min(eligible, key=lambda k: (-rows[k]["worst_lower"], rows[k]["half_width"], k),
                   default=None)
    return dict(budget=budget, margin=margin, level=level, target_power=target, seed=seed,
                ability_bounds=model[0], contamination=model[2], location_bounds=location_bounds,
                normal_sd=normal_sd,
                replicates=reps, designs=rows, recommended=selected,
                status="target_met" if selected else "no_qualifying_design")
