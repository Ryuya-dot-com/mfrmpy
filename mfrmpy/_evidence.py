"""Near-cut field diagnostics and exact completion of a registered portfolio."""
from collections import Counter
from functools import lru_cache
from typing import TypedDict, NotRequired

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.stats import beta

from ._panel import _path
from ._review_checks import _strings, _digest
from ._revision import _reserve, _CODES


class _Portfolio(TypedDict):
    required: int
    errors: int
    adjudicate: bool


class _Evidence(TypedDict):
    sources: list[str]
    readings: NotRequired[pd.DataFrame]
    portfolio: NotRequired[_Portfolio]
    final: NotRequired[pd.DataFrame]
    iid: NotRequired[bool]
    reference_errors: NotRequired[int]
    rule: NotRequired[tuple[int, int]]


class _EvidenceReview(TypedDict):
    evidence: _Evidence


@lru_cache(maxsize=8192)
def _lower(x, other, alpha):
    return float(beta.ppf(alpha, x, other+1)) if x else 0.


def _overlap(mass, b=.30):
    """Largest overlap with any law whose conditional error is at most b.

    Subflows are sufficient: unused probability at any prefix can be sent
    to its correct child. Unobserved leaves need no variables.
    """
    if not mass:
        return 0.
    nodes = sorted({path[:i] for path in mass for i in range(len(path)+1)})
    index = {key:j for j,key in enumerate(nodes)}
    objective = np.zeros(len(nodes))
    bounds = [(0.,1.) for _ in nodes]
    for key,p in mass.items():
        objective[index[key]] = -1.
        bounds[index[key]] = (0.,float(p))
    rows, cols, values = [], [], []
    line = 0
    for key in nodes:
        if key in mass:
            continue
        for child,weight in [(key,-1.),(key+"0",1.),(key+"1",1.)]:
            if child in index:
                rows.append(line)
                cols.append(index[child])
                values.append(weight)
        line += 1
        if key+"1" in index:
            rows.extend([line,line])
            cols.extend([index[key],index[key+"1"]])
            values.extend([-b,1.])
            line += 1
    a = coo_matrix((values,(rows,cols)),shape=(line,len(nodes))).tocsr()
    result = linprog(objective,A_ub=a,b_ub=np.zeros(line),bounds=bounds,method="highs",
                     options={"primal_feasibility_tolerance":1e-9,"dual_feasibility_tolerance":1e-9})
    if not result.success:
        raise RuntimeError("Could not bound the distance to the conditional model")
    return float(np.clip(-result.fun,0.,sum(mass.values())))


def _certificate(lower, upper, target):
    if lower > target+1e-8:
        return "contradicted"
    return "supported" if upper < target-1e-8 else "inconclusive"


def _side(votes, truth, side, k, iid, sources):
    m = len(sources)
    n = int((truth==side).sum())
    unknown = int((truth==0).sum())
    label = "below" if side==-1 else "at_or_above"
    # One family over two sides, conditional nodes, leaves and a fixed decision.
    alpha = .05/(2*(3*(2**m)-1))
    cnt, leaves = Counter(), Counter()
    for seq in votes[truth==side]:
        key = ""
        for vote in seq:
            if np.isnan(vote):
                break
            key += "1" if vote!=side else "0"
            cnt[key] += 1
        if len(key)==m:
            leaves[key] += 1
    completed = sum(leaves.values())
    history = []
    prefixes = sorted({""}|{key for key in cnt if len(key)<m},key=lambda s:(len(s),s))
    level_max = np.zeros(m)
    seen = Counter()
    for key in prefixes:
        j = len(key)
        x, y = cnt[key+"1"], cnt[key+"0"]
        # Incomplete rows may occupy any prefix after their first gap.
        gap = int(np.isnan(votes[truth==side,:j+1]).any(axis=1).sum())
        lo_x, lo_y = max(0,x-k),max(0,y-k)
        hi_x, hi_y = x+k+unknown+gap,y+k+unknown+gap
        if iid:
            lo,hi = _lower(lo_x,hi_y,alpha),1-_lower(lo_y,hi_x,alpha)
        else:
            lo = lo_x/(lo_x+hi_y) if lo_x else 0.
            hi = hi_x/(hi_x+lo_y) if lo_y else 1.
        if x+y<=k:
            lo,hi = 0.,1.
        level_max[j] = max(level_max[j],hi)
        seen[j] += 1
        history.append(dict(Side=label,Source=sources[j],PriorErrors=key,Known=x+y,
            Wrong=x,Rate=x/(x+y) if x+y else np.nan,Lower=lo,Upper=hi,
            MayBeEmpty=x+y<=k,Incomplete=gap))
    for j in range(m):
        if seen[j]<2**j and (iid or k or unknown or n!=completed or not n):
            level_max[j] = 1.
    empirical = {key:v/completed for key,v in leaves.items()}
    tv = 1-_overlap(empirical) if completed else np.nan
    guaranteed = {}
    for key,count in leaves.items():
        x = max(0,count-k)
        if x:
            other = n-count+k+unknown
            guaranteed[key] = _lower(x,other,alpha) if iid else x/(x+other)
    overlap = _overlap(guaranteed) if guaranteed!=empirical else 1-tv
    if not guaranteed:
        overlap = 0.
    # TV(P, M) = 1 - maximal overlap. Missing mass can add at most its own size.
    tv_lo = max(0.,sum(guaranteed.values())-overlap)
    tv_hi = min(1.,1-overlap,1-np.prod(1-np.maximum(0.,level_max-.30)))
    lower = max(row["Lower"] for row in history)
    upper = float(max(level_max))
    rates = [row["Rate"] for row in history if row["Known"]]
    result = dict(Side=label,Known=n,Complete=completed,Unknown=unknown,
        UnseenHistories=2**m-1-sum(row["Known"]>0 for row in history),
        PeakObserved=max(rates,default=np.nan),PeakLower=lower,PeakUpper=upper,
        MinimumTV=tv,TVLower=tv_lo,TVUpper=tv_hi,
        CeilingStatus=_certificate(lower,upper,.30),JointStatus=_certificate(tv_lo,tv_hi,.005))
    return result,history,alpha


def _direct(calls, truth, side, k, iid, alpha):
    # Place all unknown references on the adverse side, then spend flips first
    # on turning a correct opposite call into a wrong call (19W - C criterion).
    w = int(((calls==-side)&(truth!= -side)).sum())
    c = int(((calls==side)&(truth==side)).sum())
    move = min(k,int(((calls==-side)&(truth==-side)).sum()))
    adverse = w+move
    remaining = max(0,c-k+move)
    if not iid and w > c-k:
        # When the ratio already exceeds one half, removing correct
        # releases before adding wrong ones is more adverse.
        remaining = max(0,c-k)
        adverse = w+min(move,max(0,k-c))
    if iid:
        # Simultaneous worst counts, even when the two extremes need different flips.
        remaining = max(0,c-k)
    upper = (1-_lower(remaining,adverse,alpha) if iid else
             adverse/(adverse+remaining) if adverse+remaining else np.nan)
    return dict(Side="below" if side==-1 else "at_or_above",CorrectKnown=c,
                WrongOrUnknown=w,AdverseWrong=adverse,AdverseCorrect=remaining,
                RiskUpper=upper,WithinLimit=bool(np.isfinite(upper) and upper<=.05 and remaining>0))


def _audit(calls, truth, people, k):
    """Fewest additional checks if every new label agrees with its call."""
    neg, pos = [np.flatnonzero((calls==s)&(truth==0)) for s in (-1,1)]
    cn, cp = [int(((calls==s)&(truth==s)).sum()) for s in (-1,1)]
    wn, wp = [int(((calls==-s)&(truth!=-s)).sum()) for s in (-1,1)]
    # With x negative and y positive matches, both sides need a correct
    # call and cn+x >= 19(wn-y+k), cp+y >= 19(wp-x+k).
    best = None
    for x in range(max(0,1-cn),len(neg)+1):
        y = max(0,1-cp,wn+k-(cn+x)//19,19*(wp-x+k)-cp)
        if y<=len(pos) and (best is None or x+y<best[0]):
            best = (x+y,x,y)
    if best is None:
        return dict(audit_status="unattainable",checks_min=None,next_reference=None)
    total,x,y = best
    first = min([*neg[:min(x,1)],*pos[:min(y,1)]],default=None)
    return dict(audit_status="check" if total else "complete",checks_min=total,
                next_reference=people[first] if total else None)


def _diagnose(votes, truth, spec):
    from ._double import _integer
    k = _integer(spec["reference_errors"],"reference_errors",0)
    iid = spec["iid"]
    limit = len(truth) if not iid and "rule" in spec else np.count_nonzero(truth)
    if type(iid) is not bool or k>limit:
        raise ValueError("Declare iid sampling and bound label errors among known references")
    if "rule" in spec:
        rule = spec["rule"]
        if not isinstance(rule,(tuple,list)) or len(rule)!=2:
            raise ValueError("Specify a prescheduled (lead, limit) rule")
        h,t = [_integer(x,"rule") for x in rule]
        if not h<=t<=votes.shape[1]:
            raise ValueError("Require lead <= limit <= source count")
        calls = np.array([_path(row,h,t)[2] or 0 for row in votes])
    summaries, histories, direct = [],[],[]
    for side in (-1,1):
        summary,history,alpha = _side(votes,truth,side,k,iid,spec["sources"])
        summaries.append(summary)
        histories.extend(history)
        if "rule" in spec:
            direct.append(_direct(calls,truth,side,k,iid,alpha))
    result = dict(scope="iid_95" if iid else "observed_roster",status="diagnostic",
                  estimates=pd.DataFrame(summaries),history=pd.DataFrame(histories))
    if direct:
        result["direct"] = pd.DataFrame(direct)
        result["issued"] = int(np.count_nonzero(calls))
        result["correct_lower"] = max(0,int(((truth==calls)&(calls!=0)).sum())-k)/len(calls)
        if not iid and all(row["WithinLimit"] for row in direct):
            result["status"] = "roster_only"
        result["effective_lower"] = result["correct_lower"] if result["status"]=="roster_only" else 0.
    return result


def _bounds(raw, final, errors):
    confirmed = np.isfinite(final)
    corrected = confirmed & (raw!=final)
    left = errors-int(corrected.sum())
    if left < 0:
        raise ValueError("Observed corrections exceed the registered per-person error budget")
    pos = int(((raw==1)&~confirmed).sum())
    neg = int(((raw==-1)&~confirmed).sum())
    lo = int((final==1).sum())+max(0,pos-left)
    hi = len(raw)-int((final==-1).sum())-max(0,neg-left)
    return lo,hi,left


def _portfolio(people, votes, spec, reserved, seed):
    from ._double import _integer
    mode = spec["portfolio"]
    sources = spec["sources"]
    if (not isinstance(mode,dict) or set(mode)!=set(_Portfolio.__annotations__)
            or type(mode["adjudicate"]) is not bool):
        raise ValueError("Give the registered threshold, error count and adjudication setting")
    r = _integer(mode["required"],"required")
    k = _integer(mode["errors"],"errors",0)
    m = len(sources)
    if max(k,r)>m:
        raise ValueError("The threshold and error count cannot exceed the portfolio size")
    final = np.full_like(votes,np.nan)
    if "final" in spec:
        if not mode["adjudicate"]:
            raise ValueError("Register adjudication before supplying final readings")
        final = _matrix(spec["final"],people,sources,reserved)
        if (np.isfinite(final)&np.isnan(votes)).any():
            raise ValueError("Adjudicate only a performance that has a first reading")
    rows, pending = [],[]
    for person,row,verified in zip(people,votes,final):
        lo,hi,left = _bounds(row,verified,k)
        call = "pass" if lo>=r else "fail" if hi<r else "hold"
        if call=="hold":
            blank = np.flatnonzero(np.isnan(row))
            available = np.flatnonzero(np.isfinite(row)&np.isnan(verified))
            # If every possible new grade still leaves ambiguity, review an
            # existing work first. A final reading defines the registered grade.
            can_finish = (_bounds(np.nan_to_num(row,nan=1.),verified,k)[0]>=r or
                          _bounds(np.nan_to_num(row,nan=-1.),verified,k)[1]<r)
            if mode["adjudicate"] and left and len(available) and not can_finish:
                prefer = 1 if r-lo<=hi-r+1 else -1
                slot = next((i for i in available if row[i]==prefer),available[0])
                pending.append((person,sources[slot],"adjudicate"))
            elif len(blank) and (can_finish or mode["adjudicate"]):
                pending.append((person,sources[blank[0]],"read"))
            elif mode["adjudicate"] and len(available):
                pending.append((person,sources[available[0]],"adjudicate"))
        rows.append(dict(Person=person,PassMinimum=lo,PassMaximum=hi,Call=call,
                         Read=int(np.isfinite(row).sum()),Final=int(np.isfinite(verified).sum())))
    plan = _digest([("portfolio-1",people,sources,r,k,mode["adjudicate"],seed)])
    return dict(scope="registered_portfolio",plan_id=plan,status="collect" if pending else "finished",
                decisions=pd.DataFrame(rows),assignments=pd.DataFrame(pending,columns=["Person","Source","Action"]))


def _matrix(data, people, sources, reserved):
    cols = ["Person","Source","Origin","Vote"]
    _strings(data,*cols)
    _reserve(data,["Origin"],reserved)
    if (set(data)!=set(cols) or data.duplicated(["Person","Source"]).any()
            or not set(data.Person)<=set(people) or not set(data.Source)<=set(sources)
            or not set(data.Vote)<={"pass","fail"}):
        raise ValueError("Use one keyed binary reading per registered person and source")
    table = data.assign(Vote=data.Vote.map(_CODES)).pivot(index="Person",columns="Source",values="Vote")
    return table.reindex(index=people,columns=sources).to_numpy(dtype=float,na_value=np.nan)


def _evidence(data, work, n, seed, review):
    from ._double import _integer
    from ._review import _label
    spec = review["evidence"]
    if (set(review)!={"evidence"} or not isinstance(spec,dict) or "sources" not in spec):
        raise ValueError("Use a single field study protocol")
    portfolio = "portfolio" in spec
    allowed = {"sources","readings"} | ({"portfolio","final"} if portfolio else
                                       {"reference_errors","iid","rule"})
    if set(spec)-allowed or (not portfolio and not {"reference_errors","iid"}<=spec.keys()):
        raise ValueError("Separate reference diagnostics from the registered portfolio")
    sources = spec["sources"]
    if (not isinstance(sources,list) or not sources or not all(map(_label,sources))
            or len(set(sources))!=len(sources)):
        raise ValueError("Register distinct ordered sources")
    seed = _integer(seed,"seed",0)
    keys = [work] if portfolio else [work,"ReferenceID","Reference"]
    _strings(data,*keys)
    if set(data)!=set(keys) or _integer(n,"n")!=len(data):
        raise ValueError("Keep the registered roster with n people")
    reserved = set()
    _reserve(data,[work] if portfolio else [work,"ReferenceID"],reserved)
    roster = data.sort_values(work)
    people = roster[work].tolist()
    votes = (_matrix(spec["readings"],people,sources,reserved) if "readings" in spec
             else np.full((len(people),len(sources)),np.nan))
    if portfolio:
        return _portfolio(people,votes,spec,reserved,seed)
    if not set(roster.Reference)<={"pass","fail","unknown"}:
        raise ValueError("Use pass, fail or unknown for the separate reference")
    truth = roster.Reference.map({"pass":1,"fail":-1,"unknown":0}).to_numpy(int)
    result = _diagnose(votes,truth,spec)
    if "rule" in spec:
        calls = [_path(row,*spec["rule"])[2] or 0 for row in votes]
        if not spec["iid"]:
            result.update(_audit(np.asarray(calls),truth,people,int(spec["reference_errors"])))
        result["roster"] = pd.DataFrame(dict(Person=people,Proposal=calls,
            VerifiedCall=calls if result["status"]=="roster_only" else 0))
    return result
