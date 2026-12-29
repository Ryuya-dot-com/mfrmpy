"""Finite-score decisions with one blind rereading or one new task per person."""
from functools import lru_cache
import hashlib
import json
from typing import Literal, NotRequired, TypedDict

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix
from scipy.special import logsumexp

from ._core._selection import numeric_id_issue
from ._core.presentation_order import schedule_ids
from ._double import _label
from ._paired import _number
from ._rubric import encode
from ._review_checks import _Release, _Transfer, _release, _release_plan, _transfer


_Band = float | tuple[float, float]


class _Review(TypedDict):
    person: str
    task: str
    rater: str
    score: str
    rating_levels: list[float] | tuple[float, ...]
    cut: _Band
    steps: dict[tuple[str, str], list[_Band] | tuple[_Band, ...]]
    source: str
    work_ids: list[str]
    calibration_alpha: float
    work_effects: dict[float, float]
    eligible: dict[str, list[str]]
    capacity: dict[str, int]
    assume_planned: Literal[True]
    assume_blind: Literal[True]
    assume_calibrated: Literal[True]
    work_bound: NotRequired[float]
    alpha: NotRequired[float]
    scope: NotRequired[Literal["person", "cohort"]]
    planning_sd: NotRequired[float]
    new_tasks: NotRequired[pd.DataFrame]
    completed: NotRequired[pd.DataFrame]
    transfer: NotRequired[_Transfer]
    release: NotRequired[_Release]


def _log_probs(theta, steps):
    """Partial credit log probabilities, with the last axis indexing categories."""
    odds = theta[..., None] - np.asarray(steps)
    logits = np.concatenate((np.zeros_like(odds[..., :1]), odds.cumsum(axis=-1)), axis=-1)
    return logits - logsumexp(logits, axis=-1, keepdims=True)


def _sum_law(rows):
    result = np.ones(1)
    for row in rows:
        result = np.convolve(result, row)
    return result


def _tail(p):
    # Coarsen the ordering to give numerically tied paths a common rank.
    # Event masses below always use the original unrounded probabilities.
    return np.round(p[::-1].cumsum()[::-1], 14)


def _safe_mass(blocks, extras, slices, t, s):
    """No rejection at total s when only one extra grade can ever be read.

    Given initial work effects, couple every alternative to one uniform.
    The chance of any hit is then the largest conditional hit probability.
    Integrate this step function by convolution, avoiding a Cartesian
    product of the work effects. Never use this for multiple returns.
    """
    risk = [np.zeros(len(b)) for b in blocks]
    for (i, extra), values in zip(extras, slices):
        risk[i] = np.maximum(risk[i], extra[:, values <= t].sum(axis=1))
    edges = np.unique(np.clip(np.concatenate([*risk, [0., 1.]]), 0., 1.))
    safe = 0.
    for lo, hi in zip(edges, edges[1:]):
        if any((r > lo).all() for r in risk):
            continue
        safe += (hi-lo) * _sum_law((r <= lo) @ b for r, b in zip(risk, blocks))[s]
    return safe


@lru_cache(maxsize=256)
def _evidence(design, effects, boundary, direction):
    """Distribution of the best one-sided rank across both looks and ALL choices.

    An empty initial block collects fresh tasks. Each fresh grade is
    marginal over an independent performance. With only existing works,
    preserve the original product of conditional no-hit probabilities.
    """
    u, weights = np.asarray(effects).T
    blocks, extras = [], []
    fresh = any(not initial for initial, _ in design)
    for i, (initial, options) in enumerate(design):
        def law(steps):
            endpoints = [b[0 if direction == 1 else 1] for b in steps]
            return np.exp(_log_probs(boundary + u, endpoints))[:, ::direction]

        if not initial:
            blocks.append(np.ones((1, 1)))
            extras.extend((i, weights[None, :] @ law(steps)) for steps in options)
            continue
        block = np.stack([_sum_law(rows) for rows in zip(*map(law, initial))])
        blocks.append(weights[:, None] * block)
        extras.extend((i, law(steps)) for steps in options)
    parts = [b.sum(axis=0) for b in blocks]
    base = _sum_law(parts)
    first = _tail(base)
    ranks = []
    for i, extra in extras:
        augmented = sum(np.convolve(a, b) for a, b in zip(blocks[i], extra))
        ranks.append(_tail(_sum_law(parts[:i] + [augmented] + parts[i+1:])))

    # At fixed s there are only 1 + (#readers * #categories) possible
    # ranks. Accumulate mass once, then look up any observed path.
    mass = {}
    for s, prob in enumerate(base):
        previous = 0.
        slices = [r[s:s+len(e[1][0])] for r, e in zip(ranks, extras)]
        for t in sorted({v for values in slices for v in values if v < first[s]}):
            if fresh:
                safe = _safe_mass(blocks, extras, slices, t, s)
            else:
                no_hit = [np.ones(len(u)) for _ in blocks]
                for (i, extra), values in zip(extras, slices):
                    no_hit[i] *= extra[:, values > t].sum(axis=1)
                safe = _sum_law(w @ b for w, b in zip(no_hit, blocks))[s]
            current = max(previous, min(prob, prob - safe))
            mass[t] = mass.get(t, 0.) + current - previous
            previous = current
        mass[first[s]] = mass.get(first[s], 0.) + prob - previous
    keys = sorted(mass)
    cdf = np.cumsum([mass[k] for k in keys])
    def adjusted(t):
        return cdf[np.searchsorted(keys, t)]

    initial_p = adjusted(first)
    final_p = []
    for r, (_, extra) in zip(ranks, extras):
        idx = np.arange(len(first))[:, None] + np.arange(extra.shape[1])
        final_p.append(adjusted(np.minimum(first[:, None], r[idx])))
    if direction == -1:
        return initial_p[::-1], [p[::-1, ::-1] for p in final_p]
    return initial_p, final_p


@lru_cache(maxsize=1024)
def _predict(design, effects, totals, center, sd, *, weights_only=False):
    """Planning only. With no initial marks the effect retains its prior law."""
    nodes, weights = np.polynomial.hermite.hermgauss(41)
    theta = center + np.sqrt(2.) * sd * nodes
    u, w = np.asarray(effects).T
    value = theta[:, None] + u
    log_weight = np.log(weights)
    conditional = []
    for (initial, options), total in zip(design, totals):
        # The ability-dependent likelihood of a fixed pattern needs
        # only the total within this work. Category constants cancel.
        ll = total * value + np.log(w)
        for steps in initial:
            ll += _log_probs(value, np.mean(steps, axis=1))[..., 0]
        normalizer = logsumexp(ll, axis=1)
        log_weight += normalizer
        posterior = np.exp(ll - normalizer[:, None])
        for steps in options:
            probs = np.exp(_log_probs(value, np.mean(steps, axis=1)))
            conditional.append((posterior[..., None] * probs).sum(axis=1))
    marginal = np.exp(log_weight - logsumexp(log_weight))
    if weights_only:
        return marginal
    return [marginal @ probs for probs in conditional]


def _choose(candidates, capacity, budget, seed):
    """Maximum predicted resolutions, with person, reader and overall limits."""
    allowed = [i for i, row in enumerate(candidates) if row["CanResolve"]]
    if not allowed or not budget:
        return set()
    order = np.random.default_rng(seed).permutation(allowed)
    people = sorted({candidates[i]["Person"] for i in order})
    readers = sorted(capacity)
    person = {p: j for j, p in enumerate(people)}
    rater = {r: j+len(people) for j, r in enumerate(readers)}
    limits = [1]*len(people) + [capacity[r] for r in readers] + [budget]
    rows = [j for i in order for j in (person[candidates[i]["Person"]],
                                       rater[candidates[i]["Rater"]], len(limits)-1)]
    costs = [-candidates[i]["PredictedResolution"] * candidates[i].get("Completion", 1.) for i in order]
    m = len(order)
    weights = np.ones(3*m)
    weights[2::3] = [candidates[i].get("Cost", 1) for i in order]
    matrix = csc_matrix((weights, (rows, np.arange(m).repeat(3))),
                        shape=(len(limits), m))
    sol = milp(costs, integrality=1, bounds=Bounds(0, 1),
               constraints=LinearConstraint(matrix, 0, limits),
               options={"mip_rel_gap": 0.})
    if not sol.success or (matrix @ np.rint(sol.x) > limits).any():
        raise RuntimeError("Could not verify a feasible optimal review plan")
    return set(order[sol.x > .5])


def _band(value):
    pair = value if isinstance(value, (tuple, list)) else (value, value)
    ends = tuple(_number(x, "logit endpoint") for x in pair)
    if len(ends) != 2 or not -100 <= ends[0] <= ends[1] <= 100:
        raise ValueError("Use ordered logit endpoints within [-100, 100]")
    return ends


def _prospective(frame, names, data, external, people, owners, steps, capacity):
    """Validate a roster fixed before any scores were seen."""
    from ._double import _columns, _integer
    person, work, task, rater = names
    _columns(frame, *names)
    if (frame.empty or set(names) & {"Cost", "Completion"}
            or set(frame) - set(names) - {"Cost", "Completion"}):
        raise ValueError("Give new_tasks with person, work, task, rater and optional Cost and Completion only")
    ids = [schedule_ids(frame[k]).tolist() for k in names]
    for k, labels in zip(names, ids):
        if numeric_id_issue(data[k], labels) or numeric_id_issue(frame[k], schedule_ids(data[k])):
            raise ValueError("Ambiguous numeric IDs between new_tasks and initial data")
    if (set(ids[1]) & (set(owners) | set(schedule_ids(external.work)))
            or numeric_id_issue(external.work, ids[1])
            or numeric_id_issue(frame[work], schedule_ids(external.work))):
        raise ValueError("Reserve distinct work IDs for new tasks outside the calibration and initial data")
    roster, by_task, by_work, used = {}, {}, {}, set()
    for i, (p, w, t, r) in enumerate(zip(*ids)):
        if p not in people or t in people[p]:
            raise ValueError("A new task requires an existing person and a previously unattempted task")
        if (by_task.setdefault((p, t), w) != w or by_work.setdefault(w, (p, t)) != (p, t)
                or (w, r) in used):
            raise ValueError("Reserve one work per person and task and distinct readers per work")
        used.add((w, r))
        if r not in capacity or (t, r) not in steps:
            raise ValueError("Supply capacity and joint step calibration for every new task and reader")
        cost = _integer(frame["Cost"].iat[i], "Cost") if "Cost" in frame else 1
        chance = _number(frame["Completion"].iat[i], "Completion") if "Completion" in frame else 1.
        if not 0 <= chance <= 1:
            raise ValueError("Completion must be in [0, 1]")
        roster.setdefault(p, []).append((w, t, r, cost, chance))
    return {p: sorted(rows) for p, rows in roster.items()}


def _prepare(data, work, request):
    from ._double import _columns, _ids, _integer
    if (not isinstance(request, dict) or set(request) - _Review.__annotations__.keys()
            or not _Review.__required_keys__ <= request.keys()):
        raise ValueError("Supply the complete review plan with only documented fields")
    if not all(request[name] is True for name in ("assume_planned", "assume_blind", "assume_calibrated")):
        raise ValueError("Confirm a planned initial roster and eligibility, blind independent "
                         "readers given work quality, and transportable simultaneous calibration")
    person, task, rater, score = (request[k] for k in ("person", "task", "rater", "score"))
    _columns(data, work, person, task, rater, score)
    if data.empty or request["rating_levels"] is None:
        raise ValueError("Supply initial scores and all ordered rating_levels")
    coded, scale = encode(data, [score], request["rating_levels"])
    levels = scale["rating_levels"]
    if coded[score].isna().any():
        raise ValueError("Reconcile missing initial scores before review")
    ids = [schedule_ids(data[col]).tolist() for col in (person, work, task, rater)]
    records = sorted(zip(*ids, map(int, coded[score])))
    owners, people, scores = {}, {}, {}
    for p, w, t, r, y in records:
        if owners.setdefault(w, (p, t)) != (p, t) or people.setdefault(p, {}).setdefault(t, w) != w:
            raise ValueError("Use a unique work ID per person and task")
        if r in scores.setdefault(w, {}):
            raise ValueError("Duplicate initial reader on the same work")
        scores[w][r] = y

    refs = request["work_ids"]
    if not _label(request["source"]) or not isinstance(refs, (list, tuple)) or not refs:
        raise ValueError("Identify the independent calibration source and its work_ids")
    external = pd.DataFrame({"work": refs})
    labels = _ids(external, "work")
    if (set(labels) & owners.keys() or numeric_id_issue(external.work, owners)
            or numeric_id_issue(data[work], labels)):
        raise ValueError("Calibration and current work IDs overlap or are ambiguous")
    pool, caps = request["eligible"], request["capacity"]
    if (not isinstance(pool, dict) or pool.keys() != owners.keys()
            or not isinstance(caps, dict) or not all(map(_label, caps))):
        raise ValueError("List eligible reader IDs for every work and supply reader capacity")
    capacity = {k: _integer(v, "capacity", 0) for k, v in caps.items()}
    eligible = {}
    for w, readers in pool.items():
        if (not isinstance(readers, (list, tuple)) or not all(map(_label, readers))
                or len(set(readers)) != len(readers) or set(readers) - caps.keys()
                or set(readers) & scores[w].keys()):
            raise ValueError("Use distinct eligible new readers with capacity for each work")
        eligible[w] = sorted(r for r in readers if capacity[r])

    if not isinstance(request["steps"], dict):
        raise ValueError("Give steps keyed by (task, rater)")
    steps = {}
    for key, values in request["steps"].items():
        if (not isinstance(key, tuple) or len(key) != 2 or not all(map(_label, key))
                or not isinstance(values, (list, tuple)) or len(values) != len(levels)-1):
            raise ValueError("Supply one adjacent step per transition for each (task, rater)")
        steps[key] = tuple(map(_band, values))
    for w, (_, t) in owners.items():
        if any((t, r) not in steps for r in (*scores[w], *eligible[w])):
            raise ValueError("Missing joint step calibration for an initial or eligible reader")

    cut = _band(request["cut"])
    effects = request["work_effects"]
    if not isinstance(effects, dict) or not effects:
        raise ValueError("Give a work_effects distribution, including {0: 1} for fixed quality")
    effects = tuple(sorted((_number(x, "work effect"), _number(p, "probability"))
                           for x, p in effects.items()))
    if (any(abs(x) > 100 or p <= 0 for x, p in effects)
            or abs(sum(p for _, p in effects)-1) > 1.e-12):
        raise ValueError("Use work effects in [-100, 100] and positive probabilities summing to one")
    total = sum(p for _, p in effects)
    effects = tuple((x, p/total) for x, p in effects)
    bound = _number(request.get("work_bound", 0.), "work_bound")
    sd = _number(request.get("planning_sd", 1.5), "planning_sd")
    alpha = _number(request.get("alpha", .05), "alpha")
    error = _number(request["calibration_alpha"], "calibration_alpha")
    scope = request.get("scope", "person")
    if not (0 <= bound <= 100 and 0 < sd <= 100 and 0 <= error < alpha < .5
            and scope in ("person", "cohort")):
        raise ValueError("Check work_bound, planning_sd, scope and 0 <= calibration_alpha < alpha < 0.5")
    config = dict(source=request["source"], work_ids=sorted(labels), cut=cut, work_effects=effects,
                  work_bound=bound, planning_sd=sd, alpha=alpha, calibration_alpha=error, scope=scope,
                  rating_levels=levels, capacity=capacity, eligible=eligible,
                  steps=sorted((t, r, b) for (t, r), b in steps.items()))
    if "new_tasks" in request:
        config["new_tasks"] = _prospective(request["new_tasks"], (person, work, task, rater),
                                            data, external, people, owners, steps, capacity)
    reserved = set(owners) | set(labels)
    reserved.update(a[0] for options in config.get("new_tasks", {}).values() for a in options)
    reports = {}
    if "transfer" in request:
        reports["transfer"] = _transfer(request["transfer"], config, steps, owners, scores, reserved)
        config["local_steps"] = sorted((t, r, b) for (t, r), b in steps.items()
                                       if (t, r) not in config["transfer"]["unavailable"])
    if "release" in request:
        audit = _release_plan(request["release"], config, reserved, people)
        if audit is not None:
            reports["audit"] = audit
    if "release" in request or "transfer" in request:
        other = reserved - set(owners) - set(labels)
        work_columns = [data[work], external.work]
        if "new_tasks" in request:
            work_columns.append(request["new_tasks"][work])
            other -= set(schedule_ids(work_columns[-1]))
        evidence = request.get("release", {}).get("evidence")
        if isinstance(evidence, pd.DataFrame) and evidence.columns.is_unique and "EvidenceID" in evidence:
            other.update(schedule_ids(evidence.EvidenceID))
        if any(numeric_id_issue(col, other) for col in work_columns):
            raise ValueError("Ambiguous numeric IDs in independent checks")
    return records, people, scores, steps, config, reports, reserved


def _decision(high, low, alpha):
    if high <= alpha and low <= alpha:
        raise ArithmeticError("Conflicting directional decisions")
    return "pass" if high <= alpha else "fail" if low <= alpha else "hold"


def _evaluate(people, scores, steps, config, budget):
    mixed = "new_tasks" in config
    unavailable = set(config.get("transfer", {}).get("unavailable", []))
    release = config.get("release", {})
    qualified = release.get("audit", {}).get("qualified", True)
    unavailable_sides = release.get("sequential", {}).get("unreachable", {})
    effects, cut = config["work_effects"], config["cut"]
    alpha, error = config["alpha"], config["calibration_alpha"]
    factor = len(people) if config["scope"] == "cohort" else 1
    decisions, candidates, paths = [], [], []
    for p, tasks in people.items():
        blocked = unavailable_sides.get(p, release.get("unreachable", ()))
        design, options, totals = [], [], []
        for t, w in sorted(tasks.items()):
            readers = config["eligible"][w] if budget else ()
            design.append((tuple(steps[t, r] for r in sorted(scores[w])),
                           tuple(steps[t, r] for r in readers)))
            options.extend((w, t, r, 1, 1.) for r in readers)
            totals.append(sum(scores[w].values()))
        fresh = [a for a in config.get("new_tasks", {}).get(p, ())
                 if config["capacity"][a[2]] and a[3] <= budget and a[4] > 0]
        if fresh:
            design.append(((), tuple(steps[t, r] for _, t, r, _, _ in fresh)))
            totals.append(0)
            options.extend(fresh)
        if (not qualified or len(blocked) == 2
                or any((t, r) in unavailable for t, w in tasks.items() for r in scores[w])):
            decisions.append(dict(Person=p, Works=len(tasks), InitialRatings=sum(len(i) for i, _ in design),
                                  InitialTotal=sum(totals), Options=0, InitialDecision="hold", Decision="hold",
                                  InitialPassP=None, InitialFailP=None, PassP=None, FailP=None,
                                  Action="collect_bridge_pairs", Reason="transfer_unavailable"))
            continue
        design = tuple(design)
        s = sum(totals)
        def evidence(direction):
            edge = (cut[1] if direction == 1 else cut[0]) + direction*config["work_bound"]
            first, extra = _evidence(design, effects, edge, direction)
            def adjusted(x):
                return np.minimum(1., error + factor*(x + 1.e-12))
            return float(adjusted(first[s])), [adjusted(a[s]) for a in extra]

        high, upper = evidence(1)
        low, lower = evidence(-1)
        status = _decision(high, low, alpha)
        row = dict(Person=p, Works=len(tasks), InitialRatings=sum(len(i) for i, _ in design),
                   InitialTotal=s, Options=len(options), InitialDecision=status,
                   InitialPassP=high, InitialFailP=low, Decision=status, PassP=high, FailP=low,
                   Action="none", Reason="initial_decision")
        decisions.append(row)
        if status != "hold":
            continue
        row.update(Action="collect_new_evidence", Reason="no_eligible_reader" if budget else "no_budget")
        if not options:
            continue
        predicted = _predict(design, effects, tuple(totals), sum(cut)/2, config["planning_sd"])
        row["Reason"] = "one_more_cannot_resolve"
        for j, (w, t, r, cost, completion) in enumerate(options):
            key = dict(Person=p, Work=w, Task=t, Rater=r)
            if mixed:
                key.update(Action="blind_review" if w in scores else "new_task",
                           Cost=cost, Completion=completion)
            can_resolve, gain = False, 0.
            for y, score in enumerate(config["rating_levels"]):
                a, b = upper[j][y], lower[j][y]
                verdict = _decision(a, b, alpha)
                prob = float(predicted[j][y])
                if verdict != "hold" and verdict not in blocked:
                    can_resolve = True
                    gain += prob
                paths.append(dict(**key, Score=score, PredictedProbability=prob,
                                  PassP=a, FailP=b, Decision=verdict))
            candidates.append(dict(**key, CanResolve=can_resolve, PredictedResolution=min(gain, 1.)))
            if can_resolve:
                row.update(Action="wait", Reason="capacity_or_budget")
    return decisions, candidates, paths


def _review(data, work, n, seed, request):
    from ._double import _columns, _integer
    n, seed = _integer(n, "n", 0), _integer(seed, "seed", 0)
    records, people, scores, steps, config, reports, reserved = _prepare(data, work, request)
    if "matched" in config.get("release", {}).get("sequential", {}) and n:
        raise ValueError("Use n=0 for a matched confirmation of the complete roster")
    decisions, candidates, paths = _evaluate(people, scores, steps, config, n)
    selected = _choose(candidates, config["capacity"], n, seed)
    keys = ["Person", "Work", "Task", "Rater"]
    mixed = "new_tasks" in config
    details = ["Action", "Cost", "Completion"] if mixed else []
    if mixed:
        keys.append("Action")
    assignments = []
    by_person = {row["Person"]: row for row in decisions}
    for i, candidate in enumerate(candidates):
        candidate["Selected"] = i in selected
        if i in selected:
            assignments.append({k: candidate[k] for k in keys})
            by_person[candidate["Person"]].update(Action=candidate.get("Action", "blind_review"),
                                                  Reason="awaiting_score")

    payload = json.dumps(["review-1", n, seed, records, config, assignments], sort_keys=True, allow_nan=False)
    plan_id = hashlib.sha256(payload.encode()).hexdigest()
    for a in assignments:
        a["PlanID"] = plan_id
    columns = [*keys, "PlanID"]
    completed = request.get("completed")
    received = {}
    if completed is not None:
        _columns(completed, *columns, "Score")
        completed, _ = encode(completed, ["Score"], config["rating_levels"])
        planned = {tuple(a[k] for k in columns) for a in assignments}
        outcomes = {tuple(row[k] for k in keys) + (row["Score"],): row for row in paths}
        for values in completed[columns + ["Score"]].itertuples(index=False, name=None):
            p, score = values[0], values[-1]
            if (not all(map(_label, values[:-1])) or values[:-1] not in planned
                    or p in received or pd.isna(score)):
                raise ValueError("Return each assigned review once with its original PlanID and valid score")
            raw = config["rating_levels"][score]
            received[p] = raw
            result = outcomes[values[:-2] + (raw,)]
            verdict = result["Decision"]
            by_person[p].update(Decision=verdict, PassP=result["PassP"], FailP=result["FailP"],
                                Action="collect_new_evidence" if verdict == "hold" else "none",
                                Reason="still_uncertain" if verdict == "hold" else "review_decision")

    for row in decisions:
        row.update(ReviewScore=received.get(row["Person"]), CutLower=config["cut"][0],
                   CutUpper=config["cut"][1], Alpha=config["alpha"], Scope=config["scope"],
                   CalibrationAlpha=config["calibration_alpha"], PlanID=plan_id)
    attributes = keys[:4] + details
    spent = sum(candidates[i].get("Cost", 1) for i in selected)
    result = dict(plan_id=plan_id, budget=n, unused=n-spent, completed=len(received),
                  settings=config, seed=seed, **reports)
    assignment_frame = pd.DataFrame(assignments, columns=columns)
    extra = []
    if "release" in request:
        _release(result, request["release"], decisions, paths, received, reserved)
        if "sequential" in config["release"]:
            from ._sequential import _run
            _run(result, request["release"], decisions, received, reserved, people, scores, steps, assignment_frame)
        extra = ["Provisional"]
    result.update(decisions=pd.DataFrame(decisions), assignments=assignment_frame,
                  candidates=pd.DataFrame(candidates, columns=attributes+["CanResolve", "PredictedResolution", "Selected"]),
                  outcomes=pd.DataFrame(paths, columns=attributes+["Score", "PredictedProbability", "PassP",
                                                                  "FailP", "Decision"]+extra))
    return result
