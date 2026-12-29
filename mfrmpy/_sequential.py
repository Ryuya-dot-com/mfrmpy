"""Finite, one-direction confirmation plans on a frozen rating roster."""
from functools import lru_cache
import math
from typing import Literal, NotRequired, TypedDict

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from ._paired import _number
from ._ordinal_confirmation import _Rubric


class _Envelope(TypedDict):
    source: str
    min_slope: NotRequired[float]
    anchors: NotRequired[pd.DataFrame]
    completion: float
    alpha: float
    independent: Literal[True]


class _ExternalSlope(TypedDict):
    source: str
    estimate: float
    se: float
    loss: float


class _AdaptiveSlope(TypedDict):
    pairs: int
    goal: NotRequired[float]


class _LocalSlope(TypedDict, total=False):
    adaptive: _AdaptiveSlope
    spread: float
    panels: bool
    external: _ExternalSlope
    reference_alpha: float


class _History(TypedDict):
    link_spread: NotRequired[float | None]
    uses: NotRequired[int]
    school: str
    year: int
    sources: pd.DataFrame
    independent: Literal[True]
    alpha: float
    standards: NotRequired[pd.DataFrame]
    cases: NotRequired[pd.DataFrame]


class _Screened(TypedDict):
    min_separation: NotRequired[float]
    panel_cap: int
    width: float
    seal: str
    ids: list[str]
    digest: str


class _FieldDesign(TypedDict):
    min_separation: NotRequired[float]
    pilot: NotRequired[pd.DataFrame]
    required_units: NotRequired[list[str]]
    tolerance: NotRequired[float]
    grade_limit: NotRequired[int]
    layouts: pd.DataFrame
    sources: NotRequired[pd.DataFrame]
    link_spread: NotRequired[float | None]
    cut_share: NotRequired[float]
    max_grades: float
    max_trials: float
    width: NotRequired[float]
    ratio: NotRequired[float]
    cap: NotRequired[int]
    min_transfer: NotRequired[float]
    max_link_grades: NotRequired[int]
    max_roster_trials: NotRequired[float]


class _Field(TypedDict):
    screened: NotRequired[_Screened]
    design: NotRequired[_FieldDesign]
    distances: NotRequired[list[float]]
    history: NotRequired[_History]
    epoch: str
    ratio_spread: NotRequired[float]
    pairs: NotRequired[int]


class _Matched(TypedDict):
    field: NotRequired[_Field]
    source: str
    independent: Literal[True]
    anchors: int
    levels: int
    floor: float | _LocalSlope
    residual: float
    by_design: NotRequired[Literal[True]]
    interim: NotRequired[int]
    bridge_pairs: NotRequired[int]


class _Sequential(TypedDict):
    bank: pd.DataFrame
    max_trials: NotRequired[int]
    budget: NotRequired[int]
    cost_weight: NotRequired[float]
    calibration_alpha: NotRequired[float]
    split: NotRequired[Literal["proposals", "roster"]]
    screen: NotRequired[Literal["grade", "direction"]]
    envelope: NotRequired[_Envelope]
    rubric: NotRequired[_Rubric]
    matched: NotRequired[_Matched]


def _register(spec, plan, config, people, reserved):
    from ._double import _columns, _integer
    from ._review_checks import _strings
    if (not isinstance(spec, dict) or "bank" not in spec
            or set(spec) - _Sequential.__annotations__.keys()):
        raise ValueError("Supply a sequential bank and only documented options")
    if "matched" in spec:
        from ._matched import _register_matched
        return _register_matched(spec, plan, config, people, reserved)
    if "rubric" in spec:
        from ._ordinal_confirmation import _register_rubric
        return _register_rubric(spec, plan, config, people, reserved)
    bank = spec["bank"]
    _columns(bank, "Probe", "Lower", "Upper")
    by_person = "Person" in bank
    if bank.empty or set(bank) - {"Person", "Probe", "Lower", "Upper", "Cost", "Family"}:
        raise ValueError("Give independent probes without scores or extra columns")
    _strings(bank, *(k for k in ("Probe", "Person", "Family") if k in bank))
    used = reserved | {t for t, _, _ in config["steps"]}
    pool, definitions = {}, {}
    for i, probe in enumerate(bank.Probe):
        who = bank.Person.iat[i] if by_person else "*"
        family = bank.Family.iat[i] if "Family" in bank else probe
        if (by_person and who not in people) or probe in used or family in used:
            raise ValueError("Use known people and fresh probe and family IDs outside previous works and tasks")
        lo = _number(bank.Lower.iat[i], "Lower")
        hi = _number(bank.Upper.iat[i], "Upper")
        cost = _integer(bank.Cost.iat[i], "Cost") if "Cost" in bank else 1
        if not 0 < lo <= hi < 1 or 1. - lo == 1.:
            raise ValueError("Supply simultaneous cut probabilities strictly inside (0, 1)")
        item = (probe, family, lo, hi, cost)
        group = pool.setdefault(who, {})
        if probe in group or definitions.setdefault(probe, item) != item:
            raise ValueError("Use each probe once per person with one consistent calibration")
        group[probe] = item
    reserved.update(definitions)
    reserved.update(item[1] for item in definitions.values())
    limit = _integer(spec.get("max_trials", len(definitions)), "max_trials")
    budget = _integer(spec.get("budget", len(people)*sum(a[-1] for a in definitions.values())), "budget", 0)
    weight = _number(spec.get("cost_weight", 0.), "cost_weight")
    error = _number(spec.get("calibration_alpha", 0.), "calibration_alpha")
    split = spec.get("split", "proposals")
    if (not 0 <= error < plan["alpha"] or (plan["alpha"]-error)/len(people) <= 1.e-12
            or not 0 <= weight <= 1
            or split not in ("proposals", "roster")):
        raise ValueError("Check split, cost_weight and the independent calibration allowance")
    settings = dict(pool={p: sorted(group.values()) for p, group in pool.items()},
                    by_person=by_person, max_trials=limit, budget=budget, cost_weight=weight,
                    split=split, size=len(people), calibration_alpha=error)
    if "screen" in spec:
        if spec["screen"] not in ("grade", "direction"):
            raise ValueError("Choose a grade or direction screen")
        settings["screen"] = spec["screen"]
    if "envelope" in spec:
        from ._review import _label
        from ._review_checks import _digest
        e = spec["envelope"]
        if (not isinstance(e, dict) or not _Envelope.__required_keys__ <= e.keys()
                or set(e) - _Envelope.__annotations__.keys()
                or ("min_slope" in e) == ("anchors" in e)
                or not _label(e["source"]) or e["source"] in (config["source"], plan["source"])
                or e["independent"] is not True or by_person or error or split != "roster"):
            raise ValueError("Use an independent response envelope, common hard bank and roster split")
        slope = _number(e.get("min_slope", 0.), "min_slope")
        completion = _number(e["completion"], "completion")
        delta = _number(e["alpha"], "envelope alpha")
        if slope < 0 or not 0 < completion <= 1 or not 0 <= delta < .5:
            raise ValueError("Check the response slope, conditional completion bound and envelope alpha")
        settings["envelope"] = dict(source=e["source"], min_slope=slope, completion=completion,
                                    alpha=delta, independent=True)
        if "anchors" in e:
            from ._local_risk import _anchors
            settings["envelope"].pop("min_slope")
            settings["envelope"]["anchors"] = _anchors(e["anchors"], delta, settings["pool"]["*"])
        # Fixed settings shared across validation panels. Local work IDs and grades vary.
        settings["id"] = _digest([("confirmation-1", plan["source"], plan["alpha"], settings,
                                   config["source"], config["alpha"], config["scope"],
                                   config["planning_sd"], config["rating_levels"], config["cut"],
                                   config["work_effects"], config["work_bound"], config["calibration_alpha"])])
    plan["sequential"] = settings
    # A bound for every possible roster, including one with only one proposal.
    plan["max_clearance"] = (plan["alpha"]-error)/(len(people) if split=="roster" else 1)
    excluded = {}
    for p in people:
        sides = []
        for sign in (1,-1):
            seq = _order(settings, p, sign)
            if not seq or math.prod(row[1] for row in seq) > plan["max_clearance"]:
                sides.append("pass" if sign==1 else "fail")
        if sides:
            excluded[p] = sides
    settings["unreachable"] = excluded


def _order(settings, person, sign):
    """Rank by planning KL per cost at a one-logit separation. Use a family once."""
    key = person if settings["by_person"] else "*"
    ranked = []
    for probe, family, low, high, cost in settings["pool"].get(key, ()):
        null = high if sign==1 else 1-low
        mid = (low+high)/2 if sign==1 else 1-(low+high)/2
        q = expit(logit(mid)+1)
        info = q*math.log(q/null)+(1-q)*math.log((1-q)/(1-null)) if null < q < 1 else 0.
        ranked.append((-info/cost, cost, probe, family, null, mid))
    seen, order = set(), []
    left = settings["budget"]
    for _, cost, probe, family, null, mid in sorted(ranked):
        if family not in seen and cost <= left:
            order.append((probe, null, mid, cost))
            seen.add(family)
            left -= cost
            if len(order)==settings["max_trials"]:
                break
    return tuple(order)


def _crossings(null, allowance, early):
    """One terminal test per prefix, optionally preceded by common early looks."""
    mass = np.ones(1)
    spent = 0.
    bounds = []
    for i, p in enumerate(null, 1):
        mass = np.convolve(mass, (1-p,p))
        tails = mass[::-1].cumsum()
        # Include all previous first hits. Round in the conservative direction.
        def threshold(limit):
            return i+1-int(np.searchsorted(tails, limit-spent-1.e-12, side="right"))
        last = threshold(allowance)
        if last <= i:
            yield tuple(bounds+[last])
        cut = threshold(allowance*i/(2*len(null))) if early else i+1
        spent += float(mass[cut:].sum())
        mass[cut:] = 0.
        bounds.append(cut)


def _curtail(cuts):
    """First point with either an inevitable crossing or no reachable crossing."""
    n = len(cuts)
    win, need = n+1, n+1
    path = []
    for i in reversed(range(n)):
        win = min(win, cuts[i])
        need = min(need-1, cuts[i])
        path.append((int(win), max(-1, int(need-1))))
    return tuple(reversed(path))


def _operating(path, probabilities, costs):
    """Exact path probabilities and effort for independent binary trials."""
    mass = np.ones((len(probabilities), 1))
    power = np.zeros(len(mass))
    effort = np.zeros(len(mass))
    for i, (win, stop) in enumerate(path):
        effort += mass.sum(axis=1)*costs[i]
        p = probabilities[:,i,None]
        after = np.zeros((len(mass), i+2))
        after[:,:-1] = mass*(1-p)
        after[:,1:] += mass*p
        power += after[:,win:].sum(axis=1)
        after[:,win:] = 0.
        if stop >= 0:
            after[:,:stop+1] = 0.
        mass = after
    return power, effort


@lru_cache(maxsize=128)
def _catalog(profile, allowance, sd):
    """Candidate horizons and boundaries. No live probe outcomes enter planning."""
    if not profile:
        return ()
    null, mid, costs = map(np.asarray, zip(*profile))
    offsets = np.polynomial.hermite.hermgauss(41)[0]*np.sqrt(2.)*sd
    probs = np.vstack([null, expit(logit(mid)+offsets[:,None])])
    menus = {}
    for early in (False, True):
        for cuts in _crossings(null, allowance, early):
            path = _curtail(cuts)
            if path in menus:
                continue
            power, effort = _operating(path, probs, costs)
            if not 0 <= power[0] <= allowance:
                raise ArithmeticError("Cannot certify sequential crossing probability")
            menus[path] = (path, float(power[0]), power[1:], effort[1:],
                           "early" if early else "terminal")
    return tuple(menus.values())


def _options(settings, person, sign, allowance, sd, posterior):
    if "rubric" in settings:
        from ._ordinal_confirmation import _option
        return _option(settings, person, sign, allowance, sd, posterior)
    seq = _order(settings, person, sign)
    profile = tuple(row[1:] for row in seq)
    menu = _catalog(profile, allowance, sd)
    weights = posterior[::sign]
    correct = weights.copy()
    correct[:20] = 0.
    correct[20] *= .5
    options = []
    for path, error, power, cost, method in menu:
        prefix = seq[:len(path)]
        gain = float(correct @ power)
        expected = float(weights @ cost)
        options.append(dict(Person=person, Trials=len(path), First=prefix[0][0], Rule=method,
                            Reserved=sum(row[3] for row in prefix), ExpectedCost=expected,
                            PredictedCorrect=gain, CrossingBound=error, Allowance=allowance,
                            Utility=gain-settings["cost_weight"]*expected, path=path, sequence=prefix))
    return options


def _pick(groups, budget):
    """Multiple-choice knapsack. Drop dominated costs after each person."""
    states = {0: (0.,0.,())}
    for options in groups:
        update = states.copy()
        for item in options:
            if item["Utility"] <= 0:
                continue
            for spent, (value, saving, choices) in states.items():
                total = spent + item["Reserved"]
                if total > budget:
                    continue
                score = value+item["Utility"], saving-item["ExpectedCost"]
                if total not in update or score > update[total][:2]:
                    update[total] = (*score, choices+(item,))
        states = {}
        best = None
        for cost, state in sorted(update.items()):
            if best is None or state[:2] > best:
                states[cost] = state
                best = state[:2]
    return max(states.values(), key=lambda entry: entry[:2])[2]


def _history(evidence, batch, selected, reserved, levels=2):
    from ._double import _columns, _ids
    from ._review_checks import _strings
    if evidence is None:
        return {}
    _strings(evidence, "Person", "BatchID", "Probe", "EvidenceID")
    cols = ["Person","BatchID","Trial","Probe","EvidenceID","Response"]
    _columns(evidence, *cols)
    if set(_ids(evidence, "EvidenceID")) & reserved or set(evidence)-set(cols)-{"Cost"}:
        raise ValueError("Use distinct independent evidence IDs and only sequential log fields")
    rows = {}
    if "Cost" in evidence:
        cols.append("Cost")
    for person, key, trial, probe, _, y, *cost in evidence[cols].itertuples(index=False, name=None):
        i = _number(trial, "Trial")
        if (key!=batch or person not in selected or not i.is_integer()
                or not 1 <= i <= selected[person]["Trials"]
                or selected[person]["sequence"][int(i)-1][0]!=probe):
            raise ValueError("Return only the assigned sequential probe with its current BatchID and Trial")
        if cost and _number(cost[0], "Cost") != selected[person]["sequence"][int(i)-1][-1]:
            raise ValueError("Return the assigned probe Cost unchanged")
        history = rows.setdefault(person, {})
        if i in history:
            raise ValueError("Duplicate confirmation trial")
        if pd.isna(y):
            y = None
        elif _number(y, "Response") not in range(levels):
            if levels == 2:
                raise ValueError("A probe response is 0, 1 or explicitly missing")
            raise ValueError("Return an integer rubric category starting at zero")
        history[int(i)] = y
    return rows


def _run(result, spec, decisions, received, reserved, people, scores, steps, assignments):
    """Freeze the complete rating stage before opening any independent tasks."""
    from ._review import _predict
    config = result["settings"]
    plan = config["release"]
    policy = plan["sequential"]
    if "matched" in policy:
        from ._matched import _run_matched
        return _run_matched(result, spec, decisions, reserved)
    qualified = plan.get("audit",{}).get("qualified",True)
    closed = len(received)==len(assignments) or spec.get("closed",False)
    if policy.get("screen") == "direction" and closed and qualified:
        for d in decisions:
            if (d["Provisional"] == "hold" and d["PassP"] is not None
                    and abs(d["PassP"] - d["FailP"]) > 1.e-12):
                d["Provisional"] = "pass" if d["PassP"] < d["FailP"] else "fail"
    candidates = [d for d in decisions if d["Provisional"]!="hold"]
    divisor = policy["size"] if policy["split"]=="roster" else max(1,len(candidates))
    allowance = (plan["alpha"]-policy["calibration_alpha"])/divisor
    batch = decisions[0]["BatchID"]
    groups, dispatch, stops = [], [], []
    by_person = {d["Person"]:d for d in decisions}
    if qualified and closed:
        works = {p: dict(tasks) for p,tasks in people.items()}
        marks = {w: v.copy() for w,v in scores.items()}
        for a in assignments.itertuples():
            if a.Person in received:
                works[a.Person][a.Task] = a.Work
                marks.setdefault(a.Work,{})[a.Rater] = config["rating_levels"].index(received[a.Person])
        for row in candidates:
            p = row["Person"]
            design, totals = [], []
            for t,w in sorted(works[p].items()):
                design.append((tuple(steps[t,r] for r in sorted(marks[w])), ()))
                totals.append(sum(marks[w].values()))
            sd = config["planning_sd"]
            weights = _predict(tuple(design), config["work_effects"], tuple(totals),
                               sum(config["cut"])/2, sd, weights_only=True)
            sign = 1 if row["Provisional"]=="pass" else -1
            opts = _options(policy,p,sign,allowance,sd,weights)
            groups.append(opts)
            row.update(Action="hold",Reason="confirmation_budget_or_cost" if opts else "confirmation_unreachable")
    # Preserve equal-value priorities on replay without using names to rank ties.
    order = np.random.default_rng(result["seed"]).permutation(len(groups))
    chosen = {o["Person"]:o for o in _pick([groups[i] for i in order],policy["budget"])}
    from ._review_checks import _digest
    ordinal = "rubric" in policy
    if ordinal:
        batch = _digest([(batch,)] + [(p, o["Rule"], o["rule"].sign, o["rule"].threshold)
                                      for p, o in chosen.items()])
    else:
        batch = _digest([(batch,)] + [(p, o["sequence"], o["path"]) for p, o in chosen.items()])
        readings = _history(spec.get("evidence"),batch,chosen,reserved)
    total = 0
    for row in decisions:
        p = row["Person"]
        row.update(BatchID=batch, TrialsUsed=0, Supporting=0, TrialLimit=0, ConfirmationCost=0)
        if qualified and not closed and row["Provisional"]!="hold":
            row.update(Action="close_rating_log",Reason="ratings_pending")
        if qualified and len(policy["unreachable"].get(p,()))==2:
            row.update(Action="review_confirmation_design",Reason="confirmation_unreachable")
    summary = ["Person","Trials","First","Rule","Reserved","ExpectedCost","PredictedCorrect",
               "CrossingBound","Allowance","Utility","Selected"]
    if policy.get("selection")=="decision":
        summary[-1:-1] = ["Strategy","DesignCorrect","DesignCost"]
    choices = [{**{k:item[k] for k in summary[:-1]}, "Selected":chosen.get(item["Person"]) is item}
               for group in groups for item in group]
    schedules = pd.DataFrame(choices,columns=summary)
    if "id" in policy:
        schedules["PolicyID"] = policy["id"]
    if ordinal:
        from ._ordinal_confirmation import _advance
        result["schedules"] = schedules
        return _advance(result, spec, chosen, by_person, batch, reserved,
                        plan.get("audit", {}).get("qualified", False))
    for p,item in chosen.items():
        row = by_person[p]
        row.update(TrialLimit=item["Trials"],Action="confirm_independently",Reason="awaiting_confirmation")
        history = readings.get(p,{})
        support = 0
        for i, ((probe,_,_,cost),(win,stop)) in enumerate(zip(item["sequence"],item["path"]),1):
            stops.append(dict(Person=p,Trial=i,Probe=probe,Cost=cost,ConfirmAtLeast=win,HoldAtMost=stop))
            if i not in history:
                continue
            if row["Reason"]!="awaiting_confirmation" or i!=row["TrialsUsed"]+1:
                raise ValueError("Return a consecutive prefix only and stop at the first stopping boundary")
            row["TrialsUsed"] += 1
            row["ConfirmationCost"] += cost
            total += cost
            y = history[i]
            if y is None:
                row.update(Action="hold",Reason="missing_confirmation")
                continue
            support += int(y==int(row["Provisional"]=="pass"))
            row["Supporting"] = support
            if support>=win:
                row.update(Decision=row["Provisional"],Action="none",Reason="confirmed")
            elif support<=stop:
                row.update(Action="hold",Reason="confirmation_futile")
        if row["Reason"]=="awaiting_confirmation":
            j = row["TrialsUsed"]
            probe,_,_,cost = item["sequence"][j]
            dispatch.append((p,batch,j+1,probe,cost))
    result.update(confirmation=pd.DataFrame(dispatch,columns=["Person","BatchID","Trial","Probe","Cost"]),
                  schedules=schedules,
                  stopping=pd.DataFrame(stops,columns=["Person","Trial","Probe","Cost","ConfirmAtLeast","HoldAtMost"]),
                  confirmation_reserved=sum(o["Reserved"] for o in chosen.values()), confirmation_spent=total)
