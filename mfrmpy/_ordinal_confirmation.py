"""Stagewise independent rubric tasks. Calibrate the entire response-dependent rule."""
from functools import lru_cache
import math
from typing import Literal, NotRequired, NamedTuple, TypedDict

import numpy as np
import pandas as pd
from scipy.special import expit, logit, logsumexp
from scipy.stats import beta

from ._paired import _number


class _Rubric(TypedDict):
    source: str
    independent: Literal[True]
    distance: float
    completion: float
    selection: NotRequired[Literal["information", "fixed", "decision"]]


class _Task(NamedTuple):
    probe: str
    family: str
    cost: int
    slope: float
    floor: float
    steps: tuple
    drift: float


def _cut_steps(counts, tail):
    """Simultaneous adjacent log odds at the benchmark, conditional on pair totals."""
    from ._double import _integer
    counts = [_integer(v, "positive category count") for v in counts]
    steps = []
    for a, b in zip(counts, counts[1:]):
        lo, hi = beta.ppf(tail, b, a+1), beta.isf(tail, b+1, a)
        if not 0 < lo < hi < 1:
            raise ValueError("Cannot bound adjacent odds from these benchmark counts")
        steps.append((-float(logit(hi)), -float(logit(lo))))
    return tuple(steps)


def _register_rubric(spec, plan, config, people, reserved):
    from ._double import _ids, _integer
    from ._review import _band, _label
    from ._review_checks import _digest, _strings
    bank, opt = spec["bank"], spec["rubric"]
    if (not isinstance(opt, dict) or not _Rubric.__required_keys__ <= opt.keys()
            or opt.keys() - _Rubric.__annotations__.keys() or opt["independent"] is not True
            or not _label(opt["source"]) or opt["source"] in (config["source"], plan["source"])
            or spec.get("split", "roster") != "roster" or "envelope" in spec):
        raise ValueError("Use a separate rubric calibration, roster split and no binary envelope")
    method = opt.get("selection", "information")
    screen = spec.get("screen", "grade")
    distance = _number(opt["distance"], "distance")
    completion = _number(opt["completion"], "completion")
    error = _number(spec.get("calibration_alpha", 0.), "calibration_alpha")
    weight = _number(spec.get("cost_weight", .005 if method=="decision" else 0.), "cost_weight")
    allowance = (plan["alpha"]-error)/len(people)
    if (method not in ("fixed", "information", "decision") or screen not in ("grade", "direction")
            or not 0 < distance <= 100 or not 0 < completion <= 1 or error < 0
            or not 0 <= weight <= 1 or allowance <= 1.e-12):
        raise ValueError("Check rubric selection, screen, distance, completion, cost and calibration allowance")
    _strings(bank, "Probe", *(["Family"] if "Family" in bank else []))
    field = "Counts" if "Counts" in bank else "Steps"
    required = {"Probe", "Stage", "Slope", "Floor", "Drift", field}
    if (bank.empty or not required <= set(bank) or set(bank)-required-{"Cost", "Family"}
            or (field == "Counts" and not error)):
        raise ValueError("Supply Stage, Slope, Floor, Drift and either Steps or Counts with calibration_alpha")
    used = reserved | {t for t, _, _ in config["steps"]}
    if set(_ids(bank, "Probe")) & used:
        raise ValueError("Use fresh rubric probe IDs")
    if any(not isinstance(x, (list, tuple)) or len(x) < 1+(field=="Counts") for x in bank[field]):
        raise ValueError("Supply ordered category counts or adjacent steps for each probe")
    tail = error/(2*sum(len(x)-1 for x in bank[field])) if field=="Counts" else None
    if field=="Counts" and tail==0:
        raise ValueError("Calibration allowance too small for the benchmark counts")
    groups, families = {}, {}
    for i, probe in enumerate(bank.Probe):
        stage = _integer(bank.Stage.iat[i], "Stage")
        cost = _integer(bank.Cost.iat[i], "Cost") if "Cost" in bank else 1
        family = bank.Family.iat[i] if "Family" in bank else probe
        if family in used or families.setdefault(family, stage) != stage:
            raise ValueError("Keep each independent rubric family in one stage, separate from prior work")
        slope = _number(bank.Slope.iat[i], "Slope")
        floor = _number(bank.Floor.iat[i], "Floor")
        drift = _number(bank.Drift.iat[i], "Drift")
        if not 0 < slope <= 100 or not 0 <= floor <= slope or not 0 <= drift <= 100:
            raise ValueError("Use 0 <= Floor <= Slope, positive Slope and nonnegative Drift, up to 100")
        values = bank[field].iat[i]
        steps = _cut_steps(values, tail) if tail else tuple(map(_band, values))
        group = groups.setdefault(stage, [])
        if group and len(steps) != len(group[0].steps):
            raise ValueError("Use a common category count within each stage")
        group.append(_Task(probe, family, cost, slope, floor, steps, drift))
    if sorted(groups) != list(range(1, len(groups)+1)):
        raise ValueError("Number the stages consecutively from one")
    reserved.update(bank.Probe)
    reserved.update(families)
    limit = _integer(spec.get("max_trials", len(groups)), "max_trials")
    if limit > len(groups):
        raise ValueError("Give at least one independent stage per planned trial")
    stages = tuple(tuple(sorted(groups[i+1])) for i in range(limit))
    cap = sum(max(q.cost for q in stage) for stage in stages)
    budget = _integer(spec.get("budget", len(people)*cap), "budget", 0)
    settings = dict(rubric=stages, source=opt["source"], distance=distance, selection=method,
                    completion=completion, screen=screen, split="roster", max_trials=limit,
                    size=len(people), budget=budget, cost_weight=weight, calibration_alpha=error)
    if method=="decision":
        from ._decision_policy import _design
        routes = {}
        for side, sign in (("pass",1), ("fail",-1)):
            rule, origin, _ = _design(stages,sign,distance,allowance,weight,completion)
            routes[side] = (origin, rule.threshold if rule is not None else None)
        settings["routes"] = routes
    settings["id"] = _digest([("ordinal-1", plan["source"], plan["alpha"], settings,
                               config["source"], config["alpha"], config["scope"], config["steps"],
                               config["planning_sd"], config["rating_levels"], config["cut"],
                               config["work_effects"], config["work_bound"], config["calibration_alpha"])])
    plan.update(sequential=settings, max_clearance=allowance)
    blocked = [side for side in ("pass", "fail") if _rule(settings, side, allowance) is None]
    settings["unreachable"] = {p: blocked for p in people} if blocked else {}


def _law(task, sign, distance, bound=0):
    """Category probabilities in order of support for the proposed side."""
    from ._review import _log_probs
    if math.isinf(distance):
        p = np.zeros(len(task.steps)+1)
        p[-1 if distance > 0 else 0] = 1.
        return p
    if bound:
        side = sign*bound
        steps = [ends[int(side < 0)] - side*task.drift for ends in task.steps]
        slope = task.floor
    else:
        steps = np.mean(task.steps, axis=1)
        slope = task.slope
    return np.exp(_log_probs(np.asarray(sign * slope * distance), steps))[::sign]


class _Level(NamedTuple):
    tasks: tuple
    state: np.ndarray
    choice: np.ndarray
    info: np.ndarray
    index: np.ndarray
    score: np.ndarray


def _layers(stages, sign, h, method):
    """Route by predicted information per cost. Only prior confirmation scores enter."""
    from ._review import _log_probs
    state = np.array([0])
    low = high = 0.
    for group in stages:
        k = np.arange(len(group[0].steps)+1)
        # Position on the planning scale between expected log ratios at 0 and h.
        x = h*np.clip((state-low)/(high-low), 0., 1.) if high > low and method=="information" else np.zeros(len(state))
        info, increments, endpoints, at_cut = [], [], [], []
        for q in group:
            steps = np.mean(q.steps, axis=1)
            p = np.exp(_log_probs(sign*q.slope*x, steps))[:, ::sign]
            info.append(q.slope**2 * np.sum(p*(k-(p@k)[:, None])**2, axis=1))
            logs = _log_probs(sign*q.slope*np.array([0., h]), steps)[:, ::sign]
            # Finite score grid for routing only. Calibrate the rounded rule itself.
            delta = np.rint(32*np.clip(logs[1]-logs[0], -32., 32.)).astype(int)
            increments.append(delta)
            endpoints.append(np.exp(logs)@delta)
            p0 = np.exp(logs[0])
            at_cut.append(q.slope**2 * (p0 @ (k - p0@k)**2) / q.cost)
        info = np.array(info)
        choice = np.argmax(info / np.array([q.cost for q in group])[:, None], axis=0)
        low, high = np.array([low, high]) + endpoints[np.argmax(at_cut)]
        score = state[:, None] + np.array(increments)[choice]
        next_state, index = np.unique(score, return_inverse=True)
        yield _Level(group, state, choice, info[choice, np.arange(len(state))], index.reshape(score.shape), score)
        state = next_state


def _backward(values, probs, bound):
    # A higher response can trigger a different next task. Bound the full
    # continuation value by its monotone majorant or minorant before averaging.
    if bound > 0:
        values = np.maximum.accumulate(values, axis=1)
    elif bound < 0:
        values = np.minimum.accumulate(values[:, ::-1], axis=1)[:, ::-1]
    return (values*probs).sum(axis=1)


def _prob(level, sign, d, bound):
    return np.array([_law(q, sign, d, bound) for q in level.tasks])[level.choice]


def _rule(policy, side, allowance):
    if policy["selection"]=="decision":
        from ._decision_policy import _design
        return _design(policy["rubric"], 1 if side=="pass" else -1, policy["distance"],
                       allowance, policy["cost_weight"], policy["completion"])[0]
    return _compile(policy["rubric"], 1 if side=="pass" else -1, policy["distance"],
                    policy["selection"], allowance)


class _Rule(NamedTuple):
    sign: int
    layers: tuple
    actions: tuple
    crossing: float
    reserve: int
    threshold: int | str


@lru_cache(maxsize=32)
def _compile(stages, sign, distance, method, allowance):
    layers = tuple(_layers(stages, sign, distance, method))
    null = [_prob(level, sign, 0., 1) for level in layers]
    # Earlier hits need another 12/32 log units per unused stage.
    scores = [level.score-12*(len(layers)-i-1) for i, level in enumerate(layers)]
    edges = np.unique(np.concatenate([v.ravel() for v in scores]))

    def calibrate(edge):
        future = None
        actions = []
        for level, p, score in reversed(list(zip(layers, null, scores))):
            child = np.zeros_like(score, dtype=float) if future is None else future[level.index]
            won = score >= edge
            # Stop for futility only if no possible continuation can cross.
            possible = False if not actions else (actions[-1] >= 0).any(axis=1)[level.index]
            actions.append(np.where(won, 1, np.where(possible, 0, -1)))
            future = _backward(np.where(won, 1., child), p, 1)
        return float(future[0])+1.e-12, tuple(reversed(actions))

    lo, hi = 0, len(edges)
    best = None
    while lo < hi:
        mid = (lo+hi)//2
        risk, actions = calibrate(edges[mid])
        if risk > allowance:
            lo = mid+1
        else:
            hi = mid
            best = risk, actions, int(edges[mid])
    if best is None:
        return None
    risk, actions, edge = best
    return _Rule(sign, layers, actions, risk, _reserve(layers,actions), edge)


def _reserve(layers, actions):
    # Reserve exactly the largest bill on an executable path, including early stops.
    bill = None
    for level, action in reversed(list(zip(layers, actions))):
        costs = np.array([q.cost for q in level.tasks], dtype=object)[level.choice]
        future = 0 if bill is None else np.where(action==0, bill[level.index], 0).max(axis=1)
        bill = costs + future
    return int(bill[0])


def _performance(rule, distance, bound=0, completion=1.):
    """Conditional passage and mean cost at a signed distance in proposal coordinates."""
    power = cost = None
    for level, action in reversed(list(zip(rule.layers, rule.actions))):
        p = _prob(level, rule.sign, distance, bound)
        follow = 0. if power is None else power[level.index]
        future = 0. if cost is None else cost[level.index]
        values = np.where(action==1, 1., np.where(action==0, follow, 0.))
        power = completion*_backward(values, p, bound)
        cost = np.array([q.cost for q in level.tasks])[level.choice] + completion*(
            p*np.where(action==0, future, 0.)).sum(axis=1)
    return float(power[0]), float(cost[0])


@lru_cache(maxsize=64)
def _forecast(stages, sign, h, method, allowance, sd, completion, price):
    if method=="decision":
        from ._decision_policy import _design
        rule = _design(stages,sign,h,allowance,price,completion)[0]
    else:
        rule = _compile(stages, sign, h, method, allowance)
    nodes = np.polynomial.hermite.hermgauss(41)[0]*np.sqrt(2.)*sd
    return np.array([_performance(rule, x, completion=completion) for x in nodes]).T


def _option(policy, person, sign, allowance, sd, weights):
    rule = _rule(policy, "pass" if sign==1 else "fail", allowance)
    if rule is None:
        return []
    power, costs = _forecast(policy["rubric"], sign, policy["distance"], policy["selection"],
                             allowance, sd, policy["completion"], policy["cost_weight"])
    weights = weights[::sign]
    gain = float(weights[21:]@power[21:] + .5*weights[20]*power[20])
    cost = float(weights@costs)
    first = rule.layers[0]
    extra = {}
    if policy["selection"]=="decision":
        from ._decision_policy import _design
        _,origin,values = _design(policy["rubric"],sign,policy["distance"],allowance,
                                  policy["cost_weight"],policy["completion"])
        hit, bill = values[0]
        extra.update(Strategy=origin,DesignCorrect=float(hit[1,0])/2,
                     DesignCost=float(bill[:,0].mean()),outlook=values)
    return [dict(Person=person, Trials=len(rule.layers), First=first.tasks[first.choice[0]].probe,
                 Rule=policy["selection"], Reserved=rule.reserve, ExpectedCost=cost,
                 PredictedCorrect=gain, CrossingBound=rule.crossing, Allowance=allowance,
                 Utility=gain-policy["cost_weight"]*cost, rule=rule, **extra)]


def _advance(result, spec, chosen, decisions, batch, reserved, approved):
    """Replay actual prefixes and dispatch one fresh task per open person."""
    from ._double import _columns, _ids
    from ._review_checks import _digest, _strings
    history = {}
    log = spec.get("evidence")
    if log is not None:
        cols = ["Person", "BatchID", "Trial", "Probe", "RouteID", "EvidenceID", "Response"]
        _columns(log, *cols)
        _strings(log, "Person", "BatchID", "Probe", "RouteID", "EvidenceID")
        if set(_ids(log, "EvidenceID")) & reserved or set(log)-set(cols)-{"Cost"}:
            raise ValueError("Supply independent rubric returns with distinct evidence IDs")
        if "Cost" in log:
            cols.append("Cost")
        for person, key, trial, *entry in log[cols].itertuples(index=False, name=None):
            t = _number(trial, "Trial")
            rows = history.setdefault(person, {})
            if (key != batch or person not in chosen or not t.is_integer()
                    or not 1 <= t <= chosen[person]["Trials"] or t in rows):
                raise ValueError("Return one row per assigned rubric trial with the current BatchID")
            rows[int(t)] = entry
    dispatch, stops, remaining = [], [], []
    decision = result["settings"]["release"]["sequential"]["selection"]=="decision"
    for person, row in decisions.items():
        row.pop("Supporting")
        row.update(ConfirmationDecision="hold")
        if person not in chosen:
            if decision and row["Reason"]=="confirmation_unreachable":
                routes = result["settings"]["release"]["sequential"]["routes"]
                if all(status=="cost" for status, _ in routes.values()):
                    row.update(Action="review_confirmation_cost",Reason="no_positive_design_value")
            continue
        item = chosen[person]
        row.update(TrialLimit=item["Trials"], Action="confirm_independently", Reason="awaiting_confirmation")
        rule = item["rule"]
        state = 0
        route = _digest([(batch, person)])
        rows = history.get(person, {})
        for i, (level, action) in enumerate(zip(rule.layers, rule.actions), 1):
            q = level.tasks[level.choice[state]]
            if decision:
                hit, bill = item["outlook"][i-1]
                prob = expit(level.state[state]/32.)
                remaining.append((person,i,float(prob*hit[1,state]),
                                  float((1.-prob)*bill[0,state]+prob*bill[1,state])))
            for y, result_code in enumerate(action[state, ::rule.sign]):
                stops.append((person, i, q.probe, y, {-1:"hold", 0:"continue", 1:"confirm"}[int(result_code)],
                              float(level.info[state]), q.cost, route))
            if i not in rows:
                dispatch.append((person, batch, i, q.probe, q.cost, route))
                break
            probe, trace, key, raw, *cost = rows.pop(i)
            if (probe != q.probe or route != trace or (cost and _number(cost[0], "Cost") != q.cost)):
                raise ValueError("Return the assigned rubric probe, RouteID and cost for this prefix")
            row["TrialsUsed"] = i
            row["ConfirmationCost"] += q.cost
            if pd.isna(raw):
                row.update(Action="hold", Reason="missing_confirmation")
                break
            y = _number(raw, "Response")
            if not y.is_integer() or not 0 <= y <= len(q.steps):
                raise ValueError("Return the raw integer rubric category starting at zero")
            route = _digest([(route, probe, key, int(y))])
            j = int(y) if rule.sign==1 else len(q.steps)-int(y)
            stop = action[state, j]
            if stop > 0:
                row["ConfirmationDecision"] = row["Provisional"]
                if approved:
                    row.update(Decision=row["Provisional"], Action="none", Reason="confirmed")
                else:
                    row.update(Action="validate_locally", Reason="uncertified_selective_risk")
                break
            if stop < 0:
                row.update(Action="hold", Reason="confirmation_stopped" if decision else "confirmation_futile")
                break
            state = level.index[state, j]
        if rows:
            raise ValueError("Return a consecutive prefix ending at the first stop")
    if decision:
        result["remaining"] = pd.DataFrame(remaining,columns=["Person","Trial","DesignCorrect","DesignCost"])
    result.update(confirmation=pd.DataFrame(dispatch, columns=["Person","BatchID","Trial","Probe","Cost","RouteID"]),
                  stopping=pd.DataFrame(stops, columns=["Person","Trial","Probe","Response","Action","Information","Cost","RouteID"]),
                  confirmation_reserved=sum(x["Reserved"] for x in chosen.values()),
                  confirmation_spent=sum(d["ConfirmationCost"] for d in decisions.values()))


@lru_cache(maxsize=1024)
def _bets(task, distance, direction):
    """Conditional score bets against an upper (+1) or lower (-1) response law."""
    p = _law(task, 1, distance, direction)
    scores = direction*np.outer(np.arange(len(p)), [.25, .5, 1.])
    return scores-logsumexp(scores, b=p[:, None], axis=0)


@lru_cache(maxsize=256)
def _match(task):
    # Upper probability for any given category, conditional on the first grade.
    low, high = (_law(task, 1, 0., s) for s in (-1,1))
    return np.minimum(1., high[::-1].cumsum()[::-1]-np.r_[low[::-1].cumsum()[::-1][1:], 0.]+1.e-12)


def _controls(frame, plan, reserved):
    """Independent paired controls may veto transport, never establish it."""
    from ._double import _columns, _ids
    from ._review_checks import _digest, _strings
    policy = plan["sequential"]
    cols = ["Panel", "Protocol", "PolicyID", "FirstProbe", "SecondProbe", "Distance",
            "FirstResponse", "SecondResponse"]
    _columns(frame, *cols)
    _strings(frame, *cols[:5])
    tasks = {q.probe:(i,q) for i,group in enumerate(policy["rubric"]) for q in group}
    if (set(frame)!=set(cols) or set(_ids(frame, "Panel")) & reserved
            or not frame.Protocol.eq(plan["source"]).all() or not frame.PolicyID.eq(policy["id"]).all()):
        raise ValueError("Use independent control pairs from the same rubric policy")
    reserved.update(frame.Panel)
    records, sides = [], set()
    bets = {key:np.zeros(3) for key in ("below", "above", "cut_low", "cut_high")}
    match = 0.
    missing = False
    for panel, _, _, one, two, d, y, z in frame[cols].itertuples(index=False, name=None):
        if one not in tasks or two not in tasks or tasks[one][0] >= tasks[two][0]:
            raise ValueError("Give two fresh rubric tasks in increasing stage order")
        a, b = tasks[one][1], tasks[two][1]
        d = _number(d, "Distance")
        if abs(d)>100:
            raise ValueError("Use known control distances within [-100,100]")
        marks = []
        for task, raw in ((a,y),(b,z)):
            value = None if pd.isna(raw) else _number(raw, "Response")
            if value is not None and (not value.is_integer() or not 0 <= value <= len(task.steps)):
                raise ValueError("Return an integer category for each rubric control")
            marks.append(None if value is None else int(value))
        records.append((panel, one, two, d, *marks))
        if None in marks:
            missing = True
            continue
        sides.add(np.sign(d))
        for q, value in zip((a,b),marks):
            if d <= 0:
                bets["below" if d else "cut_high"] += _bets(q,d,1)[value]
            if d >= 0:
                bets["above" if d else "cut_low"] += _bets(q,d,-1)[value]
        if d==0:
            if len(a.steps)!=len(b.steps):
                raise ValueError("Use the same category range for benchmark agreement checks")
            match += math.log(.1+.9*(marks[0]==marks[1])/_match(b)[marks[0]])
    logs = {k:float(logsumexp(v)-math.log(3)) for k,v in bets.items()}
    logs["agreement"] = match
    status = ("contradicted" if max(logs.values()) >= math.log(100.) else
              "insufficient" if missing or len(sides)<3 else "not_rejected")
    return dict(status=status, cases=_digest(records), panels=len(records), log_evidence=logs)
