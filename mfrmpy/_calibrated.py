"""Analysis and fixed-budget design on a common, externally calibrated scale."""
import math
from collections.abc import Sequence
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.integrate import quad_vec
from scipy.special import betaincinv

from . import _single_task
from ._external_calibration import _ExternalVariance, _TaskCalibration, external
from ._calibrated_score import assumptions, battery, kernel
from ._calibrated_interval import interval_design, intervals
from ._calibration_check import SCREEN_ALPHA, check_patterns, incompatible_totals
from ._core.presentation_order import schedule_ids
from ._discrete_mml import grids, sensitivity
from ._double import _columns, _confidence, _ids, _integer, _pair
from ._paired import _number, _score
from ._parallel import _decision


def _design(tasks, model, sizes, level, sensitivity_bound, max_population_variance=None, score_margin=None, evidence=None):
    # A single item has no cross-item calibration check. Retain the normal
    # family even at a bound of one: its tails need not lie in ability_bounds.
    cap = (1. if len(tasks) == 1 else model[2]) if sensitivity_bound is None else _number(
        sensitivity_bound, "sensitivity_bound")
    if not model[2] <= cap <= 1:
        raise ValueError("Require contamination <= sensitivity_bound <= 1")
    evidence = evidence or {}
    if evidence and (len(tasks) != 1 or cap != 1.):
        raise ValueError("External uncertainty requires one task and sensitivity_bound=1")
    sampling = evidence.get("sampling_level", level)
    envelope = (*model[:2], cap)
    if score_margin is not None:
        score_margin = _number(score_margin, "score_margin")
        if len(tasks) != 1 or not 0 <= score_margin <= 2:
            raise ValueError("score_margin requires one task and a margin in [0, 2] points")
    if "variance_calibration" in evidence:
        # Keep the minimum variance required by the specified core as a
        # separate compatibility check. Do not raise a random cap to it.
        floor = (1-model[2])*model[1][2]**2 if model[1] else 0.
        evidence = dict(evidence, variance_conflict=any(v < floor for v in max_population_variance))
    elif max_population_variance is not None:
        v = _number(max_population_variance, "max_population_variance")
        if len(tasks) != 1 or cap != 1. or v < 0:
            raise ValueError("max_population_variance requires one task, a nonnegative bound and sensitivity_bound=1")
        if model[1] and v < (1-model[2])*model[1][2]**2:
            raise ValueError("max_population_variance contradicts the specified normal core")
        max_population_variance = v
    primary = interval_design(tasks, envelope, sizes, sampling)
    if len(tasks) == 1:
        primary.update(score_margin=score_margin, level=level)
        if cap == 1.:
            # Keep the older global bias calculation as a design diagnostic.
            # The interval itself uses all categories and a simultaneous band.
            low, high = primary["mean_range"]
            primary = dict(method="category_bounds", mean_range=(low, high), half_width=high-low,
                           max_population_variance=max_population_variance, level=level,
                           score_margin=score_margin, concentration="simultaneous_category_hoeffding",
                           identification=primary["identification"] if max_population_variance is None else
                           dict(point_identified=None, ambiguity_bound=None, example=None,
                                bound_source="variance_constrained_outer_interval"))
    if evidence:
        primary.update(evidence, concentration="simultaneous_category_binomial")
        if "task_calibration" in evidence:
            primary["identification"] = dict(point_identified=None, ambiguity_bound=None,
                                              example=None, bound_source="uncertain_task")
    assumed = interval_design(tasks, model, sizes, sampling) if cap != model[2] else None
    pad = evidence.get("calibration_pad", 0.)
    if assumed and pad:
        if assumed["method"] == "normal_inverse":
            assumed["score_radii"] = tuple(r+2*pad for r in assumed["score_radii"])
        else:
            # Use range-based sampling error, independent of the nominal kernel.
            assumed["half_width"] = assumed["bias_bound"]+assumed["hoeffding_bound"]+2*pad*max(assumed["score"])
    return envelope, primary, assumed


def _envelope_width(spec, assumed):
    # Both component intervals are inside the feasible population difference
    # range. Their hull can exceed either individual design half-width.
    low, high = spec["mean_range"]
    return high-low if assumed is not None else spec["half_width"]


def _limits(tasks, model, design, first, second, sizes):
    envelope, primary, assumed = design
    def calculate(population, spec):
        if spec["method"] == "category_bounds":
            lo, hi, impossible = _single_task.limits(tasks, population, spec, first, second, sizes)
            lo, hi = np.where(impossible, np.inf, lo), np.where(impossible, -np.inf, hi)
        else:
            lo, hi = intervals(tasks, population, spec, first, second)
        conflicts = [incompatible_totals(tasks, population, p, n, calibration_pad=primary.get("calibration_pad", 0.))
                     for p, n in zip((first, second), sizes)]
        return lo, hi, conflicts
    lo, hi, flags = calculate(envelope, primary)
    conditional = None
    empty = (lo > hi) | primary.get("variance_conflict", False)
    if assumed is not None:
        a, b, check = calculate(model, assumed)
        conditional = (a, b)
        flags = [x | y for x, y in zip(flags, check)]
        empty = empty | (a > b)
        # Only make a decision supported under both specifications.
        lo, hi = np.minimum(lo, a), np.maximum(hi, b)
    return lo, hi, flags, empty, conditional


def calibrated_group_contrast(
    data: pd.DataFrame, *, work: str, group: str, groups: tuple[str, str],
    tasks: dict[str, tuple[float, float]], assume_calibrated: bool,
    margin: float, ability_bounds: tuple[float, float], contamination: float = 1.,
    normal_sd: float | None = None, location_bounds: tuple[float, float] | None = None,
    sensitivity_bound: float | None = None,
    max_population_variance: float | _ExternalVariance | None = None, score_margin: float | None = None,
    task_calibration: _TaskCalibration | None = None,
    level: float = .95, support_grids: Sequence[Sequence[float]] = (), maxiter: int = 1000,
) -> dict:
    """Bound a first-minus-second mean in logits using complete independent rows.

    Each task has fixed (difficulty, step), scores 0/1/2 and unit slope.
    Confirm independent responses given ability and external calibration
    common to both groups. With contamination=1 allow any distribution on
    ability_bounds. Otherwise the core is normal with known normal_sd and
    location in location_bounds. At most the stated fraction in each group
    can follow an arbitrary distribution on ability_bounds.

    With one task, default to the hull of the assumed interval and a
    sensitivity interval allowing up to 100% bounded contamination. Set
    sensitivity_bound only with independent grounds for a narrower limit.
    Both intervals target the whole population including contamination.
    With unrestricted contamination, use all category frequencies. An
    external max_population_variance bounds each whole group's variance
    in squared logits. Alternatively pass a dictionary of independent
    measurements, using method="normal" or "bounded" and explicitly
    confirming transport to both populations. For independently justified
    attenuation, min_slope bounds the regression of the external measure
    on ability from below. A task_calibration dictionary
    gives simultaneous difficulty and step limits. Both options reserve
    error probability before constructing the one-task category bounds.
    A separate score_margin requests a decision about
    the expected 0-2 rating in points. Never infer ability from this decision.

    Invert simultaneous mean-score bounds for known-SD normal populations.
    For mixtures include the calibrated score's worst-case bias. Hold on
    incompatible total or pair patterns, or an empty feasible interval.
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
    ids = _ids(data, work)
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
    scores = np.empty((len(tasks), len(data)), dtype=np.int8)
    for j, col in enumerate(tasks):
        for i, v in enumerate(data[col]):
            score = _score(v)
            if score is None:
                return dict(result, status="incomplete_battery")
            if score not in (0, 1, 2):
                raise ValueError("Use task scores 0, 1 or 2")
            scores[j, i] = score
    totals = scores.sum(axis=0)
    hist = [np.bincount(totals[labels == name], minlength=2*len(tasks)+1) for name in names]
    sizes = tuple(int(y.sum()) for y in hist)
    if nodes and task_calibration is not None:
        raise ValueError("Discrete sensitivity fits require fixed task parameters")
    max_population_variance, evidence = external(
        params, level, max_population_variance, task_calibration, names=names, receiving=(data[work], ids))
    design = _design(params, model, sizes, level, sensitivity_bound, max_population_variance, score_margin, evidence)
    envelope, spec, assumed = design
    audit = check_patterns(scores, result["tasks"], labels.to_numpy(), names)
    first, second = (y/n for y, n in zip(hist, sizes))
    lo, hi, flags, empty, conditional = _limits(params, model, design, first, second, sizes)
    if max_population_variance is not None:
        # A cap can reverse a decision without changing the observed law.
        # Always show what the same records say without this restriction.
        unrestricted = (envelope, dict(spec, max_population_variance=None, variance_conflict=False), assumed)
        l0, h0, f0, e0, _ = _limits(params, model, unrestricted, first, second, sizes)
        ok = not (e0 or any(f0))
        result["without_variance_bound"] = dict(
            lower=float(l0) if ok else None, upper=float(h0) if ok else None,
            decision=_decision(l0,h0,margin) if ok else "withheld")
        result["variance_sensitive"] = None
    if len(params) == 1:
        rating, left, right = _single_task.score_limits(first, second, sizes, level)
        result["task_score"] = dict(estimate=float(rating), lower=float(left), upper=float(right),
                                    unit="rating points", margin=score_margin, level=level,
                                    decision=None if score_margin is None else _decision(left, right, score_margin))
    result["sensitivity_bound"] = envelope[2]
    result["assumed_interval"] = None
    result.update(spec, sizes=sizes, calibration_check=audit,
                  counts={name: y.tolist() for name, y in zip(names, hist)},
                  discrete_fits=sensitivity(hist, names, params, nodes, maxiter, margin))
    result["design_half_width"] = result.pop("half_width")
    if "score" in spec:
        result["score_difference"] = float((first-second)@spec["score"])
    result["empty_intersection"] = bool(empty)
    result["total_conflicts"] = [name for name, flag in zip(names, flags) if flag]
    if audit["status"] == "conflict":
        return dict(result, status="calibration_conflict", half_width=None)
    if spec.get("variance_conflict"):
        return dict(result, status="variance_conflict", half_width=None, hold_reason="review_external_variance_and_core")
    if empty or result["total_conflicts"]:
        return dict(result, status="model_conflict", half_width=None)
    if conditional is not None:
        a, b = conditional
        result["assumed_interval"] = dict(method=assumed["method"], lower=float(a), upper=float(b),
                                          decision=_decision(a, b, margin))
        result["sensitivity_half_width"] = result["design_half_width"]
        result["design_half_width"] = _envelope_width(spec, assumed)
    decision = _decision(lo, hi, margin)
    if max_population_variance is not None:
        result["variance_sensitive"] = result["without_variance_bound"]["decision"] != decision
    reason = None
    if decision == "withheld":
        reason = ("distribution_sensitive" if conditional is not None
                  and result["assumed_interval"]["decision"] != decision else "interval_crosses_margin")
    return dict(result, status="bounded", lower=float(lo), upper=float(hi),
                half_width=float((hi-lo)/2), decision=decision, hold_reason=reason)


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


def _trial(pair, tasks, model, n, design, margin, reps, rng, tail):
    spec = design[1]
    (a, ok_a), (b, ok_b) = pair
    truth = math.fsum(w*x for w, x, _ in a)-math.fsum(w*x for w, x, _ in b)
    p, q = _law(tasks, a), _law(tasks, b)
    success = wrong = covered = returned = reject = conflicts = raw_covered = 0
    width = 0.
    score_result = {}
    if len(tasks) == 1:
        target = float((p-q) @ np.arange(3))
        score_margin = spec["score_margin"]
        score_ok = score_wrong = score_covered = 0
    for i in range(0, reps, 4096):
        size = min(reps-i, 4096)
        u, v = rng.multinomial(n, p, size)/n, rng.multinomial(n, q, size)/n
        if len(tasks) == 1:
            _, l, h = _single_task.score_limits(u, v, (n,n), spec["level"])
            score_covered += int(((l<=target) & (target<=h)).sum())
            if score_margin is not None:
                pos, neg = l > score_margin, h < -score_margin
                same = (l >= -score_margin) & (h <= score_margin)
                correct = pos if target > score_margin else neg if target < -score_margin else same
                score_ok += int(correct.sum())
                score_wrong += int(((pos | neg | same) & ~correct).sum())
        lo, hi, flags, empty, _ = _limits(tasks, model, design, u, v, (n, n))
        conflict = flags[0] | flags[1] | empty
        conflicts += int(conflict.sum())
        valid = (lo <= hi) & ~conflict
        first, second = valid & (lo > margin), valid & (hi < -margin)
        equivalent = valid & (lo >= -margin) & (hi <= margin)
        hit = first if truth > margin else second if truth < -margin else equivalent
        success += int(hit.sum())
        wrong += int(((first | second | equivalent) & ~hit).sum())
        contains = (lo <= truth) & (truth <= hi)
        raw_covered += int(contains.sum())
        covered += int((valid & contains).sum())
        reject += int((valid & ((lo > 0) | (hi < 0))).sum())
        returned += int(valid.sum())
        width += float((hi[valid]-lo[valid]).sum())
    lower = float(betaincinv(success, reps-success+1, tail)) if success else 0.
    # Simulating total scores alone omits conditional pattern checks.
    # A union bound accounts for holds without independence assumptions.
    debit = SCREEN_ALPHA if len(tasks) > 1 else 0.
    bias = float((p-q)@spec["score"])-truth if "score" in spec else None
    if len(tasks) == 1:
        score_result["task_score"] = dict(difference=target, unit="rating points", coverage=score_covered/reps,
                                          margin=score_margin)
        if score_margin is not None:
            score_result["task_score"].update(correct=score_ok, wrong=score_wrong, withheld=reps-score_ok-score_wrong)
    if (cap := spec.get("max_population_variance")) is not None:
        exceeded = []
        for pop, bound in zip((a,b), cap if isinstance(cap, tuple) else (cap,cap)):
            center = math.fsum(w*x for w,x,sd in pop)
            exceeded.append(math.fsum(w*((x-center)**2+sd**2) for w,x,sd in pop) > bound+1e-12)
        score_result["variance_exceeded"] = any(exceeded)
    return dict(difference=truth, in_model=ok_a and ok_b and not score_result.get("variance_exceeded", False), score_bias=bias, **score_result,
                coverage=covered/reps, returned=returned, total_conflicts=conflicts,
                coverage_before_screening=raw_covered/reps,
                coverage_if_returned=covered/returned if returned else None,
                mean_width=width/returned if returned else None, reject_zero=reject/reps,
                correct=success, wrong=wrong, withheld=reps-success-wrong,
                power=success/reps, pattern_hold_allowance=debit,
                simultaneous_power_lower=max(0., lower-debit))


def plan_calibrated_contrast(
    *, designs: dict[str, dict[str, tuple[float, float]]], scenarios: dict,
    budget: int, margin: float, ability_bounds: tuple[float, float],
    replicates: int, seed: int, contamination: float = 1., normal_sd: float | None = None,
    location_bounds: tuple[float, float] | None = None, level: float = .95,
    target_power: float = .8, sensitivity_bound: float | None = None,
    max_population_variance: float | _ExternalVariance | None = None, score_margin: float | None = None,
    task_calibration: _TaskCalibration | None = None,
) -> dict:
    """Compare prespecified calibrated task batteries under one rating budget.

    Supply each scenario as two populations in subtraction order. Each
    population is a list of (mass, location, SD) normal components, SD=0
    denoting an atom. Allocate equal numbers of complete people per group.
    Select by worst simultaneous 95% lower bound on practical success over
    the supplied in-model scenarios. A scenario violating a supplied
    variance ceiling prevents a recommendation. Other out-of-model
    stress tests are reported separately. Raw rates describe the total-score interval before screening.
    Use the same sensitivity_bound and optional max_population_variance
    and task_calibration as for the observed comparison. External samples
    and calibration limits are held fixed. Use the external groups order
    for both populations. Power is at the stated task values only.
    For one task, score_margin is in
    rating points and its separate results never select a latent design.
    Selection subtracts the familywise bound on additional pattern holds.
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
    tail = .05/(len(designs)*len(scenarios))
    rows = {}
    for label in sorted(designs):
        tasks = battery(designs[label])
        n = budget//(2*len(tasks))
        if not n:
            raise ValueError("Budget must allow at least one person per group for every design")
        variance, evidence = external(tasks, level, max_population_variance, task_calibration)
        design = _design(tasks, model, (n, n), level, sensitivity_bound, variance, score_margin, evidence)
        envelope, spec, assumed = design
        pairs = {name: tuple(_population(pop, envelope) for pop in _pair(scenarios[name]))
                 for name in sorted(scenarios)}
        # Reuse random streams for identical batteries, irrespective of labels.
        rng = np.random.default_rng(seed)
        tests = {k: _trial(v, tasks, model, n, design, margin, reps, rng, tail) for k, v in pairs.items()}
        for k, record in tests.items():
            record["in_assumed_model"] = record["in_model"] and all(_population(pop, model)[1] for pop in scenarios[k])
        valid = [r["simultaneous_power_lower"] for r in tests.values() if r["in_model"]]
        floor = min(valid) if valid else None
        rows[label] = dict(spec, design_half_width=_envelope_width(spec, assumed),
                           sensitivity_bound=envelope[2], combined=assumed is not None, tasks=dict(zip(designs[label], tasks)), per_group=n,
                           spent=2*n*len(tasks), scenarios=tests,
                           worst_lower=floor, target_met=floor is not None and floor >= target)
        if evidence:
            rows[label]["power_basis"] = "fixed_external_evidence_at_nominal_task_values"
    # Never reward a design for silently dropping a difficult scenario
    # that another candidate is required to address.
    required = {s for row in rows.values() for s, test in row["scenarios"].items()
                if test["in_model"] or test.get("variance_exceeded")}
    for row in rows.values():
        omitted = sorted(s for s in required if not row["scenarios"][s]["in_model"])
        row["unsupported_scenarios"] = omitted
        if omitted:
            row.update(target_met=False, worst_lower=None)
    eligible = [k for k in rows if rows[k]["target_met"]]
    selected = min(eligible, key=lambda k: (-rows[k]["worst_lower"], rows[k]["design_half_width"], k),
                   default=None)
    return dict(budget=budget, margin=margin, level=level, target_power=target, seed=seed,
                ability_bounds=model[0], contamination=model[2], location_bounds=location_bounds,
                normal_sd=normal_sd,
                replicates=reps, designs=rows, recommended=selected,
                status="target_met" if selected else "no_qualifying_design")
