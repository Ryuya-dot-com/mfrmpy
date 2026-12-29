"""Randomized within-person form comparison with a separate, locked near-cut audit."""
from typing import NotRequired, TypedDict

import numpy as np
import pandas as pd
from scipy.stats import beta, binom

from ._paired import _number
from ._review_checks import _digest, _strings


class _Support(TypedDict):
    wrong_proposals: pd.DataFrame
    shift: float
    transferable: bool


class _Revision(TypedDict):
    levels: int
    forms: list[tuple[str, str]]
    raters: list[str]
    fail_max: int
    pass_min: int
    width: float
    independent: bool
    representative: bool
    support: NotRequired[_Support]
    scores: NotRequired[pd.DataFrame]


class _RevisionReview(TypedDict):
    revision: _Revision


_VERSIONS = ("old", "revised")
_SIDES = ("below", "at_or_above")
_FIELDS = ["PlanID", "Slot", "Person", "Round", "Version", "Scenario", "Rater"]
_CODES = {"fail": -1, "hold": 0, "pass": 1}


def _reserve(data, ids, reserved):
    _strings(data, *ids)
    values = set().union(*(set(data[k]) for k in ids))
    if len(values) != len(ids)*len(data) or values & reserved:
        raise ValueError("Use distinct people and independent references, checks and performance origins")
    reserved.update(values)


def _support(opt, reserved):
    """Upper bounds on clearing a wrong proposal, conditional on version and true side."""
    if "support" not in opt:
        return np.ones((2, 2)), None
    spec = opt["support"]
    if (not isinstance(spec, dict) or set(spec) != set(_Support.__annotations__)
            or spec["transferable"] is not True):
        raise ValueError("Document transfer of the independent check among wrong proposals")
    shift = _number(spec["shift"], "shift")
    data = spec["wrong_proposals"]
    ids = ["Person", "ReferenceID", "CheckID"]
    cols = ids + ["Version", "Side", "Confirmed"]
    _strings(data, *cols[:-1])
    _reserve(data, ids, reserved)
    if (set(data) != set(cols) or not 0 <= shift <= 1 or data.empty
            or not set(data.Version) <= set(_VERSIONS) or not set(data.Side) <= set(_SIDES)
            or any(_number(v, "Confirmed") not in (0, 1) for v in data.Confirmed)):
        raise ValueError("Supply independent wrong proposals, binary confirmations and shift in [0,1]")
    bounds = np.ones((2, 2))
    for j, version in enumerate(_VERSIONS):
        for h, side in enumerate(_SIDES):
            d = data[(data.Version == version) & (data.Side == side)]
            errors = int(d.Confirmed.sum())
            if errors < len(d):
                bounds[j, h] = min(1., beta.isf(.01/4, errors+1, len(d)-errors)+shift)
    return bounds, (shift, _digest(data[cols].itertuples(index=False, name=None)))


def _plan(data, person, n, seed, request):
    from ._double import _integer
    from ._review import _label
    opt = request["revision"]
    if (set(request) != {"revision"} or not isinstance(opt, dict)
            or not _Revision.__required_keys__ <= opt.keys()
            or opt.keys() - _Revision.__annotations__.keys()
            or opt["independent"] is not True or opt["representative"] is not True
            or _integer(n, "n", 0)):
        raise ValueError("Use revision alone with n=0, independent performances and representative participants")
    seed = _integer(seed, "seed", 0)
    width = _number(opt["width"], "width")
    levels = _integer(opt["levels"], "levels", 2)
    low = _integer(opt["fail_max"], "fail_max", 0)
    high = _integer(opt["pass_min"], "pass_min")
    forms, raters = opt["forms"], opt["raters"]
    if (not isinstance(forms, list) or not forms
            or any(not isinstance(v, (tuple, list)) or len(v) != 2 or not all(map(_label, v)) for v in forms)
            or len({k for v in forms for k in v}) != len(forms)*2
            or not isinstance(raters, list) or not all(map(_label, raters))
            or len(raters) < 2 or len(set(raters)) != len(raters)
            or not low < high <= len(forms)*(levels-1) or width <= 0):
        raise ValueError("Give distinct parallel scenarios, at least two readers and ordered total-score limits")
    checked = "support" in opt or (isinstance(data, pd.DataFrame) and "Check" in data)
    keys = [person, "ReferenceID", "Phase"] + (["CheckID", "Check"] if checked else [])
    _strings(data, *keys)
    if (set(data) != {*keys, "Margin"} or person == "Margin"
            or not set(data.Phase) <= {"study", "audit"}
            or (checked and not set(data.Check) <= _CODES.keys())
            or any(abs(_number(v, "Margin")) > width for v in data.Margin)):
        raise ValueError("Use study or audit, independent signed near-cut margins and valid check directions")
    reserved = set()
    _reserve(data, [person, "ReferenceID"] + (["CheckID"] if checked else []), reserved)
    bounds, token = _support(opt, reserved)
    frame = data[keys+["Margin"]].sort_values(person).reset_index(drop=True)
    frame = frame.rename(columns={person: "Person"})
    frame["Margin"] = frame.Margin.astype(float)
    frame["Side"] = np.where(frame.Margin < 0, 0, 1)
    study = frame.Phase == "study"
    if any((study & (frame.Side == h)).sum() < 2 for h in range(2)):
        raise ValueError("Include at least two independent study participants on each side of the cut")
    # Randomize independently by participant. Shared blocking would couple audit outcomes.
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(frame))
    rows = []
    for i in order:
        first = int(rng.integers(2))
        readers = rng.permutation(raters)
        for k, pair in enumerate(forms):
            scenario = int(rng.integers(2))
            for pos in range(2):
                arm = first ^ pos ^ (k % 2)
                rows.append((int(i), arm, k, pair[scenario ^ pos], str(readers[arm]), len(rows)+1))
    plan = _digest([("revision-1", seed, levels, low, high, width, token, forms, raters,
                     frame.values.tolist(), rows)])
    return opt, frame, rows, plan, bounds, reserved


def _proposal(total, left, levels, low, high):
    """Code 2 means a later performance can still change this decision."""
    upper = total + left*(levels-1)
    return np.where(upper <= low, -1, np.where(total >= high, 1,
                    np.where((total > low) & (upper < high), 0, 2)))


def _test(errors, correct, bound):
    # Under risk > .05, wrong proposals must comprise at least this
    # fraction of (wrong proposals + correctly confirmed proposals).
    return binom.cdf(errors, errors+correct, 1./(1.+19.*bound))


def _audit(counts, remaining, bounds, alpha):
    """Optimistic completion can rule out an arm, never qualify it early."""
    correct, wrong, errors = np.moveaxis(counts, -1, 0)
    p = _test(errors, correct, bounds)
    best = _test(errors, correct+remaining, bounds)
    impossible = ((best >= alpha) | (19*wrong > correct+remaining)).any(-1)
    passed = (~impossible) & (remaining == 0).all(-1) & (p < alpha).all(-1)
    return impossible, passed, p


def _schedule(frame, rows, plan, opt, bounds, reserved):
    from ._double import _integer
    cols = [*_FIELDS, "Origin", "Grade"]
    scores = opt.get("scores", pd.DataFrame(columns=cols))
    _strings(scores, "PlanID", "Person", "Version", "Scenario", "Rater", "Origin")
    if (set(scores) != set(cols) or scores.Slot.duplicated().any()
            or not scores.PlanID.eq(plan).all()):
        raise ValueError("Return each requested slot once with its original PlanID, Origin and Grade")
    _reserve(scores, ["Origin"], reserved)
    levels, low, high = int(opt["levels"]), int(opt["fail_max"]), int(opt["pass_min"])
    grades = {}
    for row in scores[cols].itertuples(index=False):
        slot = _integer(row.Slot, "Slot")
        if slot > len(rows):
            raise ValueError("Return only assigned slots")
        i, j, k, task, reader, _ = rows[slot-1]
        if (row.Person != frame.Person.iat[i] or row.Version != _VERSIONS[j]
                or row.Scenario != task or row.Rater != reader or _integer(row.Round, "Round") != k+1):
            raise ValueError("Keep the assigned participant, scenario, reader, version and round")
        grade = row.Grade
        if pd.api.types.is_scalar(grade) and pd.isna(grade):
            grades[slot] = None
        elif _number(grade, "Grade") in range(levels):
            grades[slot] = int(grade)
        else:
            raise ValueError("Use keyed grades from zero or an explicit missing grade")
    t = len(opt["forms"])
    study = (frame.Phase == "study").to_numpy()
    side = frame.Side.to_numpy()
    check = frame.Check.map(_CODES).to_numpy() if "Check" in frame else None
    assisted = "support" in opt
    alpha = .02 if assisted else .025
    totals = np.zeros((len(frame), 2), dtype=float)
    observed = np.full((*totals.shape, t), np.nan)
    raw = np.full(totals.shape, 2, dtype=int)
    decisions = np.zeros_like(raw)
    first = np.zeros(len(frame), dtype=int)
    used = np.zeros_like(raw)
    pending = []
    remaining = np.tile(np.bincount(side[~study], minlength=2), (2, 1))
    counts = np.zeros((2, 2, 3), dtype=int)
    impossible, passed, p = _audit(counts, remaining, bounds, alpha)
    # Complete both study forms for discrimination. Replay the locked rule
    # on a fresh audit roster, skipping outcomes already determined.
    for phase in ("study", "audit"):
        for i, j, k, task, reader, slot in rows:
            if frame.Phase.iat[i] != phase:
                continue
            if phase == "audit" and (impossible[j] or raw[i, j] != 2):
                continue
            if k == 0 and slot % 2:
                first[i] = j
            if slot not in grades:
                pending.append((plan, slot, frame.Person.iat[i], k+1, _VERSIONS[j], task, reader))
                if phase == "audit":
                    break
                continue
            grade = grades.pop(slot)
            used[i, j] += 1
            observed[i, j, k] = np.nan if grade is None else grade
            totals[i, j] += observed[i, j, k]
            if raw[i, j] != 2:
                continue
            call = (0 if np.isnan(totals[i, j]) else
                    int(_proposal(totals[i, j], t-k-1, levels, low, high)))
            raw[i, j] = call
            if call == 2:
                continue
            decisions[i, j] = call if check is None or call == check[i] else 0
            if not study[i]:
                h = side[i]
                truth = 2*h-1
                verdict = decisions[i, j]
                counts[j, h] += (verdict == truth, verdict == -truth,
                                 (call if assisted else verdict) == -truth)
                remaining[j, h] -= 1
                impossible, passed, p = _audit(counts, remaining, bounds, alpha)
        if pending:
            break
    if grades:
        raise ValueError("Return only the requested study and successive audit slots before stopping")
    result = dict(plan_id=plan, assignments=pd.DataFrame(pending, columns=_FIELDS), grades=int(used.sum()))
    report = []
    for j, version in enumerate(_VERSIONS):
        for h, label in enumerate(_SIDES):
            c, w, e = counts[j, h]
            needed = int(np.floor(np.log(alpha)/np.log(19*bounds[j,h]/(1+19*bounds[j,h]))))+1
            report.append(dict(Version=version, Side=label, Correct=c, Wrong=w, TestedErrors=e,
                Unused=remaining[j,h], ClearanceBound=bounds[j,h], MinimumCorrect=needed,
                TestP=p[j,h] if remaining[j,h]==0 else np.nan, Alpha=alpha,
                Status="stop" if impossible[j] else "approved" if passed[j] else "collect"))
    result["audit"] = pd.DataFrame(report)
    if not pending:
        result.update(_contrast(frame[study], totals[study], decisions[study], first[study],
                                passed, t*(levels-1)))
        units = [_separation(frame[study], observed[study, :, k], levels-1)
                 for k in range(t)]
        result["units"] = pd.DataFrame(units).assign(Round=range(1, t+1))
        result["workload"] = pd.DataFrame(dict(Version=_VERSIONS, Study=used[study].sum(0),
            Audit=used[~study].sum(0), Maximum=len(frame)*t))
        result["paired"] = pd.DataFrame(dict(Person=frame.Person[study].tolist(),
            First=np.array(_VERSIONS)[first[study]], OldTotal=totals[study,0],
            RevisedTotal=totals[study,1], OldProposal=raw[study,0], RevisedProposal=raw[study,1],
            OldCall=decisions[study,0], RevisedCall=decisions[study,1]))
    return result


def _separation(frame, totals, maximum):
    """One paired observation per person. Equal weight to each true side."""
    side = frame.Side.to_numpy()
    x = frame.Margin.to_numpy(float)
    mask = np.isfinite(totals).all(1)
    grades = totals[mask]/maximum
    high = side[mask] == 1
    lo, hi = (~high).sum(), high.sum()
    auc = slope = np.full(2, np.nan)
    lower, upper = -1., 1.
    if lo and hi:
        a = np.sort(grades[~high], axis=0)
        auc = np.array([sum(np.searchsorted(a[:, j], grades[high, j], side=k).mean()
                            for k in ("left", "right"))/(2*lo) for j in range(2)])
        scale = np.abs(x[mask]).max()
        dx = x[mask]/scale
        dx -= dx.mean()
        with np.errstate(over="ignore"):
            estimate = ((dx @ grades)/(dx @ dx))/scale
        if np.isfinite(estimate).all():
            slope = estimate
        # Hoeffding for a two-sample U statistic of paired differences
        # in [-1,1], via the average over disjoint high/low matchings.
        radius = np.sqrt(2*np.log(40.)/min(lo, hi))
        lower, upper = max(-1., auc[1]-auc[0]-radius), min(1., auc[1]-auc[0]+radius)
    return dict(Complete=int(mask.sum()), Missing=int((~mask).sum()),
        OldAUC=auc[0], RevisedAUC=auc[1], AUCChange=auc[1]-auc[0],
        Lower=lower, Upper=upper, OldGradient=slope[0], RevisedGradient=slope[1],
        GradientChange=slope[1]-slope[0])


def _contrast(frame, totals, calls, first, passed, maximum):
    side = frame.Side.to_numpy()
    discrimination = pd.DataFrame([_separation(frame, totals, maximum)])
    rows, transitions, effects = [], [], []
    for qualified in (False, True):
        stage = "with_audit" if qualified else "as_scored"
        outcome = calls*(2*side[:, None]-1)
        if qualified:
            outcome = outcome*passed
        for h, label in enumerate(_SIDES):
            z = outcome[side == h]
            for j, version in enumerate(_VERSIONS):
                c = int((z[:,j] == 1).sum())
                w = int((z[:,j] == -1).sum())
                rows.append(dict(Stage=stage, Side=label, Version=version, People=len(z), Correct=c,
                                 Wrong=w, Held=len(z)-c-w, CorrectRate=c/len(z),
                                 Risk=w/(c+w) if c+w else np.nan))
            for old, old_label in enumerate(("wrong", "hold", "correct"), -1):
                for new, new_label in enumerate(("wrong", "hold", "correct"), -1):
                    transitions.append(dict(Stage=stage, Side=label, Old=old_label, Revised=new_label,
                        People=int(((z[:,0]==old) & (z[:,1]==new)).sum())))
        gain = (outcome[:,1]==1).astype(int)-(outcome[:,0]==1)
        for k, name in enumerate(("old", "revised", "both")):
            use = first==k if k<2 else np.ones(len(first), bool)
            by_side = [gain[use & (side==h)] for h in range(2)]
            diff = np.mean([v.mean() for v in by_side]) if all(map(len, by_side)) else np.nan
            # Each subject contributes at most twice their side-balanced weight.
            radius = (np.sqrt(.5*np.log(40.)*sum(1/len(v) for v in by_side))
                      if np.isfinite(diff) else np.nan)
            effects.append(dict(Stage=stage, First=name, Below=len(by_side[0]), AtOrAbove=len(by_side[1]),
                                CorrectChange=diff, Lower=np.maximum(-1., diff-radius),
                                Upper=np.minimum(1., diff+radius)))
    return dict(discrimination=discrimination, comparison=pd.DataFrame(rows),
                transitions=pd.DataFrame(transitions), effects=pd.DataFrame(effects))


def _study(data, person, n, seed, request):
    opt, frame, rows, plan, bounds, reserved = _plan(data, person, n, seed, request)
    return _schedule(frame, rows, plan, opt, bounds, reserved)
