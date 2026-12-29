"""Condition out a scoring channel contrast, then spend one tail allowance over two looks."""
import numpy as np
from scipy.special import logsumexp, softmax

from ._matched import _null


def _convolve(a, b):
    if b.shape[1] > a.shape[1]:
        a, b = b, a
    out = np.zeros((len(a), a.shape[1]+b.shape[1]-1))
    for i in range(b.shape[1]):
        out[:, i:i+a.shape[1]] += a*b[:, i, None]
    return out


def _condition(grades, steps, levels, routes, pairs=None, shifts=None):
    """Conditional cut law of the candidate total, one independent block per row."""
    if not routes:
        return _null(grades, steps, levels, shifts)
    if pairs is not None:
        # Given each unordered pair, moving its higher grade to channel A
        # adds its gap to the channel total. Ties carry no information.
        law = _null(grades, steps, levels, shifts)
        gaps = abs(pairs[:, :, 0]-pairs[:, :, 1])
        positive = np.maximum(pairs[:, :, 0]-pairs[:, :, 1], 0).sum(axis=1)
        bridge = np.ones((len(law), 1))
        for gap in gaps.T:
            grid = np.arange(bridge.shape[1]+gap.max())
            idx = grid[None, :] - gap[:, None]
            shifted = np.take_along_axis(bridge, idx.clip(0, bridge.shape[1]-1), axis=1)
            mass = shifted*((idx >= 0) & (idx < bridge.shape[1]))
            mass[:, :bridge.shape[1]] += bridge
            bridge = mass*.5
        total = grades[:, :, 0].sum(axis=1) + positive
        offset = total[:, None] - np.arange(law.shape[1])
        weights = np.take_along_axis(bridge, offset.clip(0, bridge.shape[1]-1), axis=1)
        out = law*weights*((offset >= 0) & (offset < bridge.shape[1]))
    else:
        # Fixed task totals and fixed A total leave X-Y fixed, where X
        # and Y are candidate sums on opposite assignments. Same-channel
        # tasks contribute freely, since their channel total is fixed.
        groups = []
        scores = []
        for code in (1, -1, 0):
            idx = [i for i, value in enumerate(routes) if value == code]
            group = grades[:, idx]
            groups.append(_null(group, [steps[i] for i in idx], levels,
                                None if shifts is None else shifts[:, idx]))
            scores.append(group[:, :, 0].sum(axis=1))
        x, y, neutral = groups
        diff = (scores[0]-scores[1])[:, None]
        twice = np.arange(x.shape[1]+y.shape[1]-1)+diff
        u = twice//2
        v = u-diff
        valid = (twice%2 == 0) & (u >= 0) & (u < x.shape[1]) & (v >= 0) & (v < y.shape[1])
        out = np.take_along_axis(x, u.clip(0, x.shape[1]-1), axis=1)
        out *= np.take_along_axis(y, v.clip(0, y.shape[1]-1), axis=1)*valid
        out = _convolve(out, neutral)
    norm = out.sum(axis=1, keepdims=True)
    if not np.all(norm > 0.):
        raise ValueError("Unstable conditional channel total")
    return out/norm


def _tail(p):
    return p[:, ::-1].cumsum(axis=1)[:, ::-1]


def _tilt(p, value):
    with np.errstate(divide="ignore"):
        return softmax(np.log(p)+np.asarray(value).reshape(-1,1)*np.arange(p.shape[1]), axis=1)


def _block(policy, grades, pairs, second=False, shifts=None):
    mid = policy["interim"]
    section = slice(mid,None) if second else slice(None,mid)
    bridge = None if pairs is None else pairs[:,int(second)]
    return _condition(grades[:,section], policy["steps"][section], policy["levels"],
                      policy["route_codes"][section], bridge,
                      None if shifts is None else shifts[:, section])


def _first(p, limit, residual, interim):
    p = _tilt(p, residual) if residual else p
    tails = _tail(p)
    early = tails <= limit*(.2 if interim else 1.)-1.e-12
    continuing = (tails <= .10-1.e-12) & ~early if interim else np.zeros_like(early)
    return early, continuing, (early*p).sum(axis=1), p*continuing


def _late(spent, continuing, q, limit, residual):
    q = _tilt(q, residual) if residual else q
    return spent[:,None]+_tail(_convolve(continuing,q)) <= limit-1.e-12


def _power(p, q, distance, limit, residual):
    """Release probability in the upper direction, allowing early and late passage."""
    return _hit(p, q, _tilt(p, distance), None if q is None else _tilt(q, distance), limit, residual)


def _hit(p, q, first, second, limit, residual, balanced=False):
    early, more, spent, continuing = _first(p, limit, residual, q is not None)
    if balanced:
        eligible = 2*np.arange(p.shape[1]) > p.shape[1]-1
        early &= eligible
        more &= eligible
    hit = (first*early).sum(axis=1)
    if q is not None:
        ok = _late(spent, continuing, q, limit, residual)
        hit += (ok*_convolve(first*more, second)).sum(axis=1)
    return hit


def _bounds(p, q, total, distance, limit, target, residual):
    """Turn probabilities for the complete stopping rule into independent panel evidence."""
    adverse = distance-residual
    opposite = q[:,::-1] if q is not None else None
    wrong = np.minimum(limit, _power(p[:,::-1], opposite, -adverse, limit, residual)+1.e-12)
    correct = np.maximum(0., _power(p,q,adverse,limit,residual)-1.e-12)
    evidence = np.log1p(.8*(target/(1.-target)*correct-wrong)/limit)
    clash = -.6*total
    for law in (p, q):
        if law is None:
            continue
        with np.errstate(divide="ignore"):
            logs = np.log(law) + adverse[:,None]*np.arange(law.shape[1])
        clash = clash + logsumexp(logs,axis=1)-logsumexp(logs-.6*np.arange(law.shape[1]),axis=1)
    return evidence,clash,wrong,correct


def _evaluate(policy, grades, pairs, limit, used):
    """0 hold, +/-1 final, +/-2 continue in that direction at the interim."""
    mid = policy["interim"]
    p = _block(policy, grades, pairs)
    q = _block(policy, grades, pairs, True) if mid and used > mid else None
    total = grades[:, :, 0].sum(axis=1)
    first = grades[:, :mid, 0].sum(axis=1)
    rows = np.arange(len(p))
    residual = policy["residual"]
    result = np.zeros(len(p), int)
    for sign in (1,-1):
        early, more, spent, continuing = _first(p[:,::sign], limit, residual, mid)
        idx = first if sign==1 else p.shape[1]-1-first
        hit = early[rows,idx]
        follow = more[rows,idx]
        if q is None:
            result += sign*(hit.astype(int)+2*follow)
        else:
            ok = _late(spent, continuing, q[:,::sign], limit, residual)
            j = total if sign==1 else ok.shape[1]-1-total
            result += sign*(hit | (follow & ok[rows,j]))
    if "field" in policy:
        result = np.where(result*(2*first-(p.shape[1]-1))>0,result,0)
    return result


def _stop(policy, grades, pairs, limit, used):
    """Only curtail a block if its outcome cannot change with any completion."""
    low = grades.copy()
    low[:,used:,0] = 0
    result = _evaluate(policy, low, pairs, limit, used)
    if used not in (policy["interim"], grades.shape[1]):
        low[:,used:,0] = policy["levels"]-1
        upper = _evaluate(policy, low, pairs, limit, used)
        result = np.where(result==upper,result,2)
    return np.where(abs(result)==2,2,result)


def _short(p, total, distance, limit, target, residual):
    """A conservative contribution before collecting the second block in validation."""
    lower = distance-residual
    early = _first(p, limit, residual, True)[0]
    correct = np.maximum(0., (_tilt(p,lower)*early).sum(axis=1)-1.e-12)
    # For any unobserved second-block margins, W <= limit and C >= early C.
    evidence = np.log1p(.8*(target/(1.-target)*correct/limit-1.))
    with np.errstate(divide="ignore"):
        logs = np.log(p)+lower[:,None]*np.arange(p.shape[1])
    clash = -.6*total+logsumexp(logs,axis=1)-logsumexp(logs-.6*np.arange(p.shape[1]),axis=1)
    return evidence, clash, np.full_like(correct,limit), correct


def _route_plan(bank, opt, loss):
    from ._double import _integer
    from ._review_checks import _strings
    if "Steps" not in bank:
        raise ValueError("Conditional blocks require ordered step spacings")
    mid = _integer(opt["interim"], "interim") if "interim" in opt else None
    if mid and mid >= len(bank):
        raise ValueError("Put the interim strictly before the last task")
    count = _integer(opt["bridge_pairs"], "bridge_pairs") if "bridge_pairs" in opt else 0
    if loss+count*np.log(2.)*(2 if mid else 1) > 680:
        raise ValueError("Too many pair and task combinations for stable conditioning")
    settings = dict(interim=mid, bridge_pairs=count, route_codes=[])
    if not {"CandidateRoute","AnchorRoute"} & set(bank):
        if count:
            raise ValueError("Give both scoring routes for the pairs")
        return settings
    if "by_design" in opt:
        raise ValueError("Do not assert by_design when conditioning on observed scoring routes")
    _strings(bank,"CandidateRoute","AnchorRoute")
    candidate = bank.CandidateRoute.tolist()
    anchor = bank.AnchorRoute.tolist()
    if len(set(candidate+anchor)) != 2:
        raise ValueError("Supply exactly two distinct scoring routes")
    codes = [0 if x==y else 1 if x==candidate[0] else -1 for x,y in zip(candidate,anchor)]
    for block in ([codes[:mid],codes[mid:]] if mid else [codes]):
        if count and set(block)!={1}:
            raise ValueError("Use fixed opposite routes for conditional bridge pairs")
        if not count and not {1,-1} <= set(block):
            raise ValueError("Cross both routes within every block or supply bridge pairs")
    settings.update(route_codes=codes, candidate_routes=candidate, anchor_routes=anchor)
    return settings


def _bridges(data, policy, reserved, panels=None):
    from ._double import _columns, _ids, _integer
    from ._review_checks import _strings, _digest
    count = policy.get("bridge_pairs")
    if not count:
        raise ValueError("Reserve a positive number of bridge pairs in advance")
    ids = ["CandidateID","AnchorID"]
    labels = ["PolicyID",*ids,"CandidateRoute","AnchorRoute"]
    if panels is not None:
        labels.append("Panel")
    cols = labels+["Block","Candidate","Anchor"]
    _columns(data, *cols)
    _strings(data, *labels)
    keys = set(_ids(data, ids[0])) | set(_ids(data, ids[1]))
    if (data.empty or set(data)!=set(cols) or len(keys)!=2*len(data) or keys & reserved
            or not data.PolicyID.eq(policy["id"]).all()
            or not data.CandidateRoute.eq(policy["candidate_routes"][0]).all()
            or not data.AnchorRoute.eq(policy["anchor_routes"][0]).all()):
        raise ValueError("Return fresh paired controls under the registered routes and policy")
    if panels is not None and set(data.Panel) != set(panels):
        raise ValueError("Each validation panel needs its own matched pairs")
    for col in ("Candidate","Anchor"):
        if not data[col].isin(range(policy["levels"])).all() or any(isinstance(x,bool) for x in data[col]):
            raise ValueError("Give complete integer pair grades starting at zero")
    blocks = 2 if policy["interim"] else 1
    if any(_integer(i,"Block")>blocks for i in data.Block):
        raise ValueError("Use one-based block numbers")
    results = {}
    for key, group in (data.groupby("Panel",observed=True) if panels is not None else [(None,data)]):
        if len(group)!=count*blocks or not group.groupby("Block").size().eq(count).all():
            raise ValueError("Supply the declared number of controls in every block")
        results[key] = group.sort_values("Block")[["Candidate","Anchor"]].to_numpy(int).reshape(blocks,count,2)
    reserved.update(keys)
    return results, _digest(data[cols].itertuples(index=False,name=None))


def _audit_path(grades, policy, pairs, sign, distance, limit, target):
    a = grades[None]
    x = grades[:,0].sum() if sign==1 else (policy["levels"]-1)*len(grades)-grades[:,0].sum()
    p = _block(policy,a,pairs)[:,::sign]
    args = (x, np.array([distance]), limit, target, policy["residual"])
    if len(grades) == policy["interim"]:
        return _short(p,*args)
    q = _block(policy,a,pairs,True)[:,::sign] if policy["interim"] else None
    return _bounds(p,q,*args)


def _vector_bounds(policy, grades, pairs, sign, distance, limit, target, null=None):
    """One true direction per batch. Shift tasks BEFORE conditioning on route totals."""
    mid = policy["interim"]
    short = grades.shape[1] == mid
    residual = policy["residual"]
    total = grades[:, :, 0].sum(axis=1)
    if sign < 0:
        total = grades.shape[1]*(policy["levels"]-1)-total
    laws = []
    clash = -.6*total
    for second in ([False, True] if mid and not short else [False]):
        section = slice(mid,None) if second else slice(None,mid)
        common = distance[:, section].min(axis=1)
        # Truncating positive increments weakens the bound. The common part
        # factors through the block total even for opposite scoring routes.
        shifts = sign*np.clip(distance-common[:, None], 0., policy["tilt_cap"])
        p = _block(policy, grades, pairs, second) if null is None else null[int(second)]
        a = _block(policy, grades, pairs, second, shifts)[:, ::sign]
        law = _tilt(a, common-residual)
        laws.append((p[:, ::sign], law))
        with np.errstate(divide="ignore"):
            clash -= logsumexp(np.log(law)-.6*np.arange(law.shape[1]), axis=1)
    p, first = laws[0]
    if short:
        early = _first(p, limit, residual, True)[0]
        correct = (first*early).sum(axis=1)
        wrong = np.full(len(p), limit)
    else:
        q, second = laws[1] if mid else (None,None)
        balanced = "field" in policy
        correct = _hit(p,q,first,second,limit,residual,balanced)
        wrong = _hit(p[:,::-1], None if q is None else q[:,::-1],
                     first[:,::-1], None if second is None else second[:,::-1], limit, residual,balanced)
        if balanced:
            # In the independent component, discarding credit only weakens C.
            # A raw constant component never passes the first direction gate.
            from ._field import _flat
            flat = _flat(grades,policy)
            correct = np.where(flat,0.,correct)
            clash = np.where(flat,0.,clash)
    correct = np.maximum(0.,correct-1.e-12)
    wrong = np.minimum(limit,wrong+1.e-12)
    return np.log1p(.8*(target/(1.-target)*correct-wrong)/limit), clash, wrong, correct


def _diagnostics(policy, grades, pairs, distance):
    """Validation discrepancies at the frozen prediction. Never add approval evidence."""
    score = grades[:, :, 0]
    delta = score.sum(axis=1).astype(float)
    variance = np.zeros(len(score))
    for second in ([False, True] if policy["interim"] and grades.shape[1]>policy["interim"] else [False]):
        shift = np.clip(distance,-policy["tilt_cap"],policy["tilt_cap"])
        p = _block(policy, grades, pairs, second, shift)
        x = np.arange(p.shape[1])
        mean = p @ x
        delta -= mean
        variance += (p*(x-mean[:,None])**2).sum(axis=1)
    # For an interior score y, the two adjacent masses alone imply this
    # upper bound for its probability under any common location or slope.
    y = score[:, 0]
    interior = (y>0) & (y<policy["levels"]-1)
    gap = np.diff(np.array(policy["steps"][1:score.shape[1]]), axis=1) if score.shape[1]>1 else None
    copy = np.zeros(len(y))
    if gap is not None and interior.any():
        odds = np.log1p(2*np.exp(-gap/2)).sum(axis=0)
        same = (score[interior]==y[interior,None]).all(axis=1)
        copy[interior] = np.logaddexp(0.,np.where(same,odds[y[interior]-1],-np.inf))-np.log(2.)
    return delta, variance, copy


def _screen(below, above):
    """Pool residuals in the same direction and toward the cut. A veto only."""
    total = below+above
    scale = np.sqrt(np.maximum(total[...,1],1.e-12))
    shift = total[...,0]/scale
    shortfall = (below[...,0]-above[...,0])/scale
    veto = (abs(shift)>2.5) | (shortfall>2.5) | (total[...,2]>=np.log(100.))
    return shift, shortfall, total[...,2], veto
