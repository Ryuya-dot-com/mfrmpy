"""Research-only sequential corroboration without treating the reference as truth."""
from functools import lru_cache
from typing import NotRequired, TypedDict

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import binom
from scipy.signal import fftconvolve

from ._paired import _number
from ._review_checks import _strings, _digest
from ._revision import _reserve, _CODES


class _Panel(TypedDict):
    sources: list[str]
    spread: NotRequired[float]
    ceiling: NotRequired[float]
    deviation: float
    supported: bool
    cost: float
    readings: NotRequired[pd.DataFrame]
    references: NotRequired[pd.DataFrame]
    reference_error: NotRequired[float]
    task_floor: NotRequired[float]
    proposals: NotRequired[pd.DataFrame]


class _PanelReview(TypedDict):
    panel: _Panel


def _minority(size, error, deviation):
    """Least disagreement. At ties either next vote yields the same absolute lead."""
    mass = np.array([1.])
    for _ in range(size):
        nxt = np.zeros(len(mass)+1)
        nxt[1] = mass[0]
        nxt[2:] += (1-error)*mass[1:]
        nxt[:-2] += error*mass[1:]
        mass = nxt
    cdf = np.minimum(1., mass[::-2].cumsum()+deviation)
    cdf[-1] = 1.
    return np.diff(np.r_[0., cdf])


def _sum_tail(n, law, observed):
    """Lower tail of the sum of independent counts, by polynomial powering."""
    out = np.array([1.])
    while n:
        if n & 1:
            out = fftconvolve(out, law)[:observed+1]
        n //= 2
        if n:
            law = fftconvolve(law, law)[:observed+1]
    return out.sum()


@lru_cache(maxsize=8192)
def _limit(n, size, observed, spread, deviation):
    # Invert one least-favourable test. Return the higher bracket, including
    # an outward numerical allowance. The same limit covers all stopping rules.
    lo, hi = 0., .5
    for _ in range(25):
        mid = (lo+hi)/2
        if _sum_tail(n, _minority(size, mid, deviation), observed) < .05-1e-9:
            hi = mid
        else:
            lo = mid
    return min(.5, hi+spread)


def _alarm(n, size, observed, ceiling, deviation):
    """The minority count cannot exceed the unobserved actual error count."""
    mid = size//2
    # Upper stochastic envelope of the minority count. Put any extra mass
    # permitted by total variation at the high end, including shared shocks.
    cdf = np.maximum(0., binom.cdf(np.arange(mid), size, ceiling)-deviation)
    reversed_law = np.diff(np.r_[0., cdf, 1.])[::-1]
    return float(np.clip(_sum_tail(n, reversed_law, n*mid-observed), 0., 1.))


def _crossings(error, size):
    """Accumulate first passage probabilities for all candidate margins."""
    for h in range(1, size+1):
        p = np.zeros(2*h+1)
        p[h] = 1.
        right = wrong = 0.
        for t in range(1, size+1):
            q = np.zeros_like(p)
            q[1:] += (1-error)*p[:-1]
            q[:-1] += error*p[1:]
            right += q[-1]
            wrong += q[0]
            q[0] = q[-1] = 0.
            p = q
            if t >= h and (t-h)%2 == 0:
                yield h, t, right, wrong


def _options(error, size, deviation, cost, floor=None):
    for h, t, right, wrong in _crossings(error, size):
        if floor is not None:
            right *= floor
            wrong *= 1-floor
        c = max(0., right-deviation)
        w = min(1., wrong+deviation)
        risk = w/(c+w) if c+w else 1.
        yield dict(Lead=h, Limit=t, CorrectLower=c, WrongUpper=w, RiskUpper=risk,
                   NetLower=c-cost*t, Eligible=c > 19*w+1e-12)


def _choice(options):
    return max((o for o in options if o["Eligible"] and o["NetLower"] > 0),
               key=lambda o: (o["NetLower"], -o["Limit"], -o["RiskUpper"]), default=None)


def _path(votes, h, t):
    """Stop at first passage or when passage is out of reach."""
    lead = 0
    for i in range(t):
        if not np.isfinite(votes[i]):
            return i, lead, None
        lead += int(votes[i])
        if abs(lead) == h:
            return i+1, lead, int(np.sign(lead))
        if abs(lead)+t-i-1 < h:
            return i+1, lead, 0
    return t, lead, 0


def _band(loss, flip, fraction, low, high):
    # Exact sensitivity for the evaluated roster, allowing adversarial label flips.
    d = np.sort(flip-loss)
    n = len(d)
    k = int(np.floor(fraction*n+1e-12))
    return (max(low, loss.mean()+np.minimum(d[:k], 0).sum()/n),
            min(high, loss.mean()+np.maximum(d[n-k:], 0).sum()/n))


def _evaluate(results, refs, fraction):
    """Sensitivity to reference errors with arbitrary dependence on the panel."""
    table = results.merge(refs, on="Person", validate="one_to_one")
    p = table.Probability.to_numpy()
    y = (table.Reference == "pass").to_numpy(int)
    b = (p-y)**2
    ll = -np.log(np.where(y, p, 1-p))
    lo, hi = _band(b, (p-1+y)**2, fraction, 0., 1.)
    loglo, loghi = _band(ll, -np.log(np.where(y, 1-p, p)), fraction, 0., np.inf)
    bins = pd.DataFrame(dict(Bin=np.minimum(9, (10*p).astype(int)), Predicted=p, Observed=y))
    bins = bins.groupby("Bin").agg(Count=("Observed", "size"), Predicted=("Predicted", "mean"),
                                    Observed=("Observed", "mean")).reset_index()
    ece = np.average(abs(bins.Predicted-bins.Observed), weights=bins.Count)
    scores = dict(People=len(y), Brier=b.mean(), BrierLower=lo, BrierUpper=hi,
                  BrierSkill=1-4*b.mean(), LogLoss=ll.mean(), LogLower=loglo, LogUpper=loghi,
                  MeanBias=p.mean()-y.mean(), ECE=ece)
    metrics = []
    gains = []
    for key in ("OldCall", "RevisedCall") if "OldCall" in table else ("Call",):
        a = table[key].to_numpy()
        correct, wrong = (a == 2*y-1).astype(int), (a == 1-2*y).astype(int)
        gains.append((correct, wrong))
        count = (a != 0).sum()
        k = int(np.floor(len(y)*fraction+1e-12))
        metrics.append(dict(Rule=key, Issued=count, Held=len(y)-count,
                            CorrectRate=correct.mean(), **dict(zip(("CorrectLower", "CorrectUpper"),
                            _band(correct, wrong, fraction, 0., 1.))),
                            Risk=wrong.sum()/count if count else np.nan,
                            RiskLower=max(0, wrong.sum()-k)/count if count else np.nan,
                            RiskUpper=min(count, wrong.sum()+k)/count if count else np.nan))
    if len(gains) == 2:
        delta, flipped = (a-b for a,b in zip(gains[1],gains[0]))
        scores["CorrectChange"] = delta.mean()
        scores["ChangeLower"], scores["ChangeUpper"] = _band(delta, flipped, fraction, -1., 1.)
    return dict(scores=pd.DataFrame([scores]), calibration=bins, comparison=pd.DataFrame(metrics))


def _probability(x, name):
    v = _number(x, name)
    if not 0 <= v <= 1:
        raise ValueError(f"{name} must be between zero and one")
    return v


def _inputs(roster, work, n, seed, review):
    from ._double import _integer
    from ._review import _label
    spec = review["panel"]
    if (set(review) != {"panel"} or not isinstance(spec, dict)
            or not _Panel.__required_keys__ <= spec.keys() or spec.keys()-_Panel.__annotations__.keys()
            or type(spec["supported"]) is not bool):
        raise ValueError("Use one panel protocol and declare whether its assumptions are supported")
    _strings(roster, work, "Phase")
    n, seed = _integer(n, "n"), _integer(seed, "seed", 0)
    if (set(roster) != {work, "Phase"} or not set(roster.Phase) <= {"audit", "study"}
            or n != (roster.Phase == "audit").sum()):
        raise ValueError("Register n independent audit people and any separate study people")
    reserved = set()
    _reserve(roster, [work], reserved)
    sources = spec["sources"]
    if (not isinstance(sources, list) or len(sources) < 2 or not all(map(_label, sources))
            or len(set(sources)) != len(sources)):
        raise ValueError("Supply at least two distinct ordered, blinded sources")
    if ("ceiling" in spec) == ("spread" in spec):
        raise ValueError("Give an independent ceiling or a research-only spread, never both")
    mode = "ceiling" if "ceiling" in spec else "spread"
    for key in (mode, "deviation", "cost"):
        _probability(spec[key], key)
    if spec[mode] > .5 or (mode == "ceiling" and spec[mode] <= 0):
        raise ValueError("Use a positive ceiling or a nonnegative spread at most .5")
    floor = _probability(spec["task_floor"], "task_floor") if "task_floor" in spec else None
    if floor is not None and not 0 < floor <= .5:
        raise ValueError("Specify a conservative conditional task floor above zero and at most .5")
    people = roster.sort_values(work).rename(columns={work:"Person"})
    audit = people[people.Phase == "audit"].Person.tolist()
    np.random.default_rng(seed).shuffle(audit)
    study = people[people.Phase == "study"].Person.tolist()
    for key, ids, cols in (("references", ["ReferenceID"], ["Reference"]),
                           ("proposals", ["OldID", "RevisedID"], ["Old", "Revised"])):
        if key not in spec:
            continue
        tab = spec[key]
        _strings(tab, "Person", *cols)
        _reserve(tab, ids, reserved)
        if (set(tab) != {"Person", *cols, *ids} or tab.Person.duplicated().any()
                or not set(tab.Person) <= set(study) or (key == "references" and sorted(tab.Person) != study)
                or any(not set(tab[c]) <= {"pass", "fail"} for c in cols)
                or (key == "proposals" and floor is None)):
            raise ValueError("Provide separate binary proposals for eligible people or references for all study people")
    if ("references" in spec) != ("reference_error" in spec):
        raise ValueError("For reference scoring, specify a roster error fraction, or one if unknown")
    if "reference_error" in spec:
        _probability(spec["reference_error"], "reference_error")
    plan = _digest([("panel-2", audit, study, sources, mode, float(spec[mode]), float(spec["deviation"]),
                     float(spec["cost"]), spec["supported"], floor, seed)])
    cols = ["PlanID", "Person", "Source", "Origin", "Vote"]
    x = spec.get("readings", pd.DataFrame(columns=cols))
    _strings(x, *cols)
    _reserve(x, ["Origin"], reserved)
    if (set(x) != set(cols) or not x.PlanID.eq(plan).all() or not set(x.Person) <= set(people.Person)
            or not set(x.Source) <= set(sources) or x.duplicated(["Person","Source"]).any()
            or not set(x.Vote) <= {"pass","fail"}):
        raise ValueError("Use the original PlanID and one binary vote per registered person and source")
    mat = x.assign(Vote=x.Vote.map(_CODES)).pivot(index="Person", columns="Source", values="Vote").reindex(
        index=audit+study, columns=sources).to_numpy(dtype=float, na_value=np.nan)
    return spec, audit, study, plan, mat, floor


def _review_panel(roster, work, n, seed, review):
    spec, audit, study, plan, votes, floor = _inputs(roster, work, n, seed, review)
    sources = spec["sources"]
    m = len(sources)
    full = np.isfinite(votes[:n]).all(1)
    total = int(((m-np.abs(votes[:n][full].sum(1)))/2).sum())
    dev = float(spec["deviation"])
    guarded = "ceiling" in spec
    if guarded:
        bound = float(spec["ceiling"])
        check = _alarm(int(n), m, total, bound, dev)
    else:
        bound = _limit(int(n), m, total, float(spec["spread"]), dev)
        check = np.nan
    options = list(_options(bound, m, dev, float(spec["cost"]), floor))
    pick = _choice(options)
    status = ("unsupported" if not spec["supported"] else
              "stop" if pick is None else "conflict" if check < .05-1e-9 else
              "collect" if not full.all() else "approved" if guarded else "research_only")
    reason = {"unsupported": "Model and transport bounds need independent support",
              "stop": ("No safe rule has positive net yield at this cost" if any(o["Eligible"] for o in options)
                       else "Even the best possible remaining records cannot certify a rule"),
              "approved": "Conditional on the independent error ceiling and joint deviation bound",
              "research_only": "Local agreement cannot certify risk among issued decisions",
              "conflict": "Excess disagreement contradicts the proposed error bounds",
              "collect": "Complete the fixed audit before scoring study participants"}[status]
    result = dict(plan_id=plan, status=status, reason=reason,
                  audit=pd.DataFrame([dict(Planned=n, Complete=full.sum(), Minority=total,
                       ErrorUpper=bound if full.all() else np.nan, BestPossibleUpper=bound,
                       ConflictP=check if full.all() else np.nan)]))
    pending, rows = [], []
    if status == "collect":
        i = int(np.flatnonzero(~full)[0])
        pending.extend((audit[i], s) for s,v in zip(sources,votes[i]) if not np.isfinite(v))
    if status in ("approved", "research_only"):
        result.update(plan=pd.DataFrame([pick]), alternatives=pd.DataFrame(options))
        log_odds = np.log((1-bound)/bound)
        for person, seq in zip(study, votes[n:]):
            used, lead, call = _path(seq, pick["Lead"], pick["Limit"])
            if call is None:
                pending.append((person, sources[used]))
            else:
                rows.append(dict(Person=person, Used=used, Lead=lead, Call=call,
                                 Probability=np.clip(expit(lead*log_odds), .01, .99)))
        if rows and not pending:
            table = pd.DataFrame(rows)
            if floor is not None:
                required = table.loc[table.Call != 0, ["Person"]]
                supplied = spec.get("proposals", pd.DataFrame(columns=["Person","Old","Revised"]))
                missing = required[~required.Person.isin(supplied.Person)]
                if not missing.empty:
                    result["needs_proposals"] = missing
                else:
                    proposals = supplied.set_index("Person").reindex(table.Person)
                    for v in ("Old", "Revised"):
                        agrees = table.Call == proposals[v].map(_CODES).to_numpy()
                        table[v+"Call"] = table.Call.where(agrees, 0)
                table = table.rename(columns={"Call":"PanelDirection"})
            result["research"] = table
            if "references" in spec and "needs_proposals" not in result:
                result.update(_evaluate(table, spec["references"], float(spec["reference_error"])))
    result["assignments"] = pd.DataFrame(pending, columns=["Person","Source"])
    result["assignments"].insert(0, "PlanID", plan)
    if not study or "references" not in spec or not np.isfinite(votes[n:]).all():
        return result
    # A separate diagnostic can be computed even when certification fails.
    fixed = pd.DataFrame(dict(Person=study, Probability=np.clip((votes[n:].mean(1)+1)/2, .01, .99),
                              Call=np.sign(votes[n:].sum(1))))
    result["benchmark"] = _evaluate(fixed, spec["references"], float(spec["reference_error"]))
    return result
