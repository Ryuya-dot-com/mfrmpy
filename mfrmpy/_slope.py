"""Lower confidence bounds on the weakest matched task, with independent standard grades."""
import math

import numpy as np
from scipy.special import logsumexp

from ._matched import _conditional
from ._matched_path import _block
from ._paired import _number
from ._review_checks import _digest, _interval, _strings


def _local_options(options, sources):
    from ._review import _label
    if set(options)-{"adaptive", "spread", "panels", "external", "reference_alpha"}:
        raise ValueError("Use adaptive, spread, panels, external or reference_alpha for a local slope bound")
    cfg = dict(reference_alpha=_number(options.get("reference_alpha", 0.), "reference_alpha"))
    if not 0 <= cfg["reference_alpha"] < .5:
        raise ValueError("Reserve a valid joint reference error probability")
    if "adaptive" in options:
        from ._double import _integer
        plan = options["adaptive"]
        if (not isinstance(plan, dict) or "pairs" not in plan or set(plan)-{"pairs","goal"}
                or {"spread","panels"} & set(options)):
            raise ValueError("Give adaptive pairs and an optional goal without spread or panels")
        cfg["adaptive"] = dict(pairs=_integer(plan["pairs"], "pairs"))
        if "goal" in plan:
            goal = _number(plan["goal"], "goal")
            if not 0 < goal <= 100:
                raise ValueError("Use a planning goal above zero and at most 100")
            cfg["adaptive"]["goal"] = goal
    if "spread" in options:
        cfg["spread"] = _number(options["spread"], "spread")
        if not 0 <= cfg["spread"] <= 100:
            raise ValueError("Supply an independently supported slope range from 0 to 100")
    if "panels" in options:
        if "spread" not in options or not isinstance(options["panels"],bool):
            raise ValueError("Use a Boolean panels option only with an explicit slope spread")
        cfg["panels"] = options["panels"]
    if "external" in options:
        ext = options["external"]
        if (not isinstance(ext, dict) or set(ext) != {"source","estimate","se","loss"}
                or not _label(ext["source"]) or ext["source"] in sources):
            raise ValueError("Name a distinct external source and supply estimate, se and loss")
        values = {k:_number(ext[k], k) for k in ("estimate","se","loss")}
        if not 0 < values["estimate"] <= 100 or not 0 <= values["se"] <= 100 or not 0 <= values["loss"] <= 100:
            raise ValueError("Check external slope, standard error and downward transfer allowance")
        cfg["external"] = dict(source=ext["source"], **values)
        # Planning benchmark only. Even a wildly optimistic forecast contributes no evidence.
        cfg["forecast"] = max(0., values["estimate"] - 1.645*values["se"] - values["loss"])
    return cfg


def _bet(forecast):
    return min(6., max(2., .45*forecast)) if forecast is not None else 4.


def _gain(logp, score, tilt, step):
    """Log likelihood ratio for a fixed signed increment in adjacent logits."""
    x = np.arange(logp.shape[-1])
    base = logp + np.asarray(tilt)[...,None]*x
    return (step*score + logsumexp(base, axis=-1)
            - logsumexp(base + np.asarray(step)[...,None]*x, axis=-1))


def _invert(evidence, alpha, shape=()):
    """Invert a decreasing e-value on a quarter-unit grid, rounding down."""
    lo = np.zeros(shape, dtype=int)
    hi = lo+401
    for _ in range(9):
        mid = (lo+hi)//2
        ok = evidence(mid/4.) > -math.log(alpha)+1.e-9
        lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid)
    return lo/4.


def _pair_data(frame, policy, reserved):
    from ._double import _ids
    ids = ["HighID","LowID"]
    cols = ["PolicyID","Probe",*ids,"High","Low","DistanceLower","DistanceUpper"]
    _strings(frame, *cols[:4])
    keys = set(_ids(frame, ids[0])) | set(_ids(frame, ids[1]))
    if (frame.empty or set(frame)!=set(cols) or not frame.PolicyID.eq(policy["id"]).all()
            or len(keys)!=2*len(frame) or keys & reserved or not set(frame.Probe)<=set(policy["probes"])):
        raise ValueError("Supply separate, fresh same-route standards for the locked policy")
    reserved.update(keys)
    records = []
    for _, name, _, _, high, low, a, b in frame[cols].itertuples(index=False, name=None):
        a,b = _interval(a,b)
        if not 0 < a <= b <= 100:
            raise ValueError("Give the positive true distance between standards, in cut-scale units")
        if any(_number(x,"standard grade") not in range(policy["levels"]) for x in (high,low)):
            raise ValueError("Use complete integer standard grades from zero")
        law = _conditional(policy["steps"][policy["probes"].index(name)],1)[int(high)+int(low)]
        records.append((name, law, int(high), a, b, 2*policy["residual"]))
    return records, _digest(enumerate(frame[cols].itertuples(index=False,name=None)))


def _calibrate(policy, data, controls, standards, reserved, alpha, archive=None):
    opts = policy["floor"]
    shared = "spread" in opts
    budget = alpha-opts["reference_alpha"]
    if budget < 1.e-10:
        raise ValueError("Leave room within audit alpha for the slope and stratum checks")
    delta = .2*budget
    records, digest = [], None
    if standards is not None:
        if "field" in policy:
            from ._field import _align
            standards = _align(standards,policy,reserved,pairs=True)
        records, digest = _pair_data(standards, policy, reserved)
    if "screened" in policy.get("field",{}):
        from ._pilot import _verify
        return _verify(policy, records, delta, digest, budget-delta, standards)
    if "ratio_spread" in policy.get("field",{}):
        from ._field import _ratios
        return _ratios(policy,records,delta,digest,budget-delta,archive)
    if "adaptive" in opts:
        from ._adaptive_slope import _adaptive
        return _adaptive(policy, records, delta, digest, budget-delta, archive)
    pair_count = len(records)
    used = 0
    if shared and opts.get("panels",True):
        for panel, (a,b,grades) in data.items():
            if a <= 0 <= b:
                continue
            sign = 1 if a>0 else -1
            near, far = sorted((abs(a),abs(b)))
            pairs = controls[panel][None] if controls else None
            mid = policy["interim"]
            for second in ([False,True] if mid and len(grades)>mid else [False]):
                law = _block(policy,grades[None],pairs,second)[0,::sign]
                score = grades[slice(mid,None) if second else slice(None,mid),0].sum()
                records.append((None,law,int(score if sign>0 else len(law)-1-score),
                                near,far,policy["residual"]))
            used += 1
    forecast = opts.get("forecast")
    spread = opts.get("spread",0.)
    rows = []
    # A weakest-task bound needs every task to pass when pooling has no support.
    for name in ([None] if shared else policy["probes"]):
        sample = [r for r in records if shared or r[0]==name]
        lower = conflict = 0.
        upper = None
        if sample:
            logp = np.full((len(sample),max(len(r[1]) for r in sample)), -np.inf)
            with np.errstate(divide="ignore"):
                for i, r in enumerate(sample):
                    logp[i,:len(r[1])] = np.log(r[1])
            score, near, far, error = np.array([r[2:] for r in sample]).T
            step = np.minimum(1.5,_bet(forecast)*far)
            def evidence(b):
                return _gain(logp,score,(b+spread)*far+error,step).sum()
            lower = float(_invert(evidence,delta))
            # A separate upper diagnostic can stop an unpromising study, never certify it.
            def reverse(b):
                return _gain(logp,score,b*near-error,-step).sum()
            tail = .01/(1 if shared else len(policy["probes"]))
            if reverse(100.) > -math.log(tail)+1.e-9:
                upper = float(100.-_invert(lambda v: reverse(100.-v),tail))
            if forecast:
                conflict = float(reverse(forecast))
        status = "local_only"
        if forecast is not None:
            status = ("no_positive_target" if not forecast else
                      "contradicted" if conflict > math.log(100.*(1 if shared else len(policy["probes"])))
                      else "supported" if lower >= forecast else "unresolved")
        rows.append(dict(Probe=name, Components=len(sample), Lower=lower, Upper=upper,
                         TransferCheck=status, LogContradiction=conflict))
    floor = min(r["Lower"] for r in rows)
    return dict(lower=floor, alpha=delta, reference_alpha=opts["reference_alpha"],
                risk_alpha=budget-delta, panels=used, pairs=pair_count, digest=digest,
                target=forecast, details=rows)
