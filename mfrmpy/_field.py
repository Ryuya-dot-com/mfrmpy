"""Same-channel field confirmation. Operate on one prespecified record per independent unit."""
import math
import numpy as np
import pandas as pd
from scipy.special import softmax

from ._paired import _number
from ._review_checks import _strings


def _plan(bank, opt, floor, reserved):
    from ._review import _label
    from ._double import _integer
    spec = opt["field"]
    screened = None
    discovery = False
    if isinstance(spec,dict) and "screened" in spec:
        screened = spec["screened"]
        if (set(spec)!={"epoch","screened","pairs","distances"} or not isinstance(screened,dict)
                or set(screened)-{"min_separation"}!={"ids","digest","width","seal","panel_cap"} or not _label(screened["digest"])
                or not _label(screened["seal"]) or not 0<_number(screened["width"],"width")<=1
                or not isinstance(screened["ids"],list) or not screened["ids"]
                or not all(map(_label,screened["ids"])) or "Unit" not in bank or bank.Unit.duplicated().any()
                or opt["residual"] or opt["floor"] or "interim" not in opt):
            raise ValueError("Preserve the screened plan with separate fixed pairs and a local floor")
        _integer(screened["panel_cap"],"panel_cap",6)
        if "min_separation" in screened:
            from ._rubric_review import _separation
            _separation(screened["min_separation"])
        ids = set(screened["ids"])
        if ids & reserved or len(ids)!=len(screened["ids"]) or len(ids)%2:
            raise ValueError("Reserve all independent pilot IDs")
        spec = dict(epoch=spec["epoch"],pairs=spec["pairs"],distances=spec["distances"])
    if isinstance(spec,dict) and "design" in spec:
        discovery = isinstance(spec["design"],dict) and "pilot" in spec["design"]
        if discovery:
            if set(spec)!={"epoch","design"} or opt["floor"]:
                raise ValueError("Keep pilot screening separate from pooling and validation")
            spec = dict(epoch=spec["epoch"])
        else:
            if set(spec)!={"epoch","ratio_spread","design"}:
                raise ValueError("Keep prospective design separate from actual evidence")
            spec = dict(epoch=spec["epoch"],ratio_spread=spec["ratio_spread"],pairs=len(bank))
    if (not isinstance(spec,dict) or (not screened and set(spec)-{"history","distances"} not in ({"epoch"},{"epoch","ratio_spread","pairs"}))
            or not _label(spec.get("epoch")) or not isinstance(floor,dict)
            or set(bank)!={"Stage","Probe","Steps","Unit","Route","Reference"}
            or {"by_design","bridge_pairs"} & set(opt) or "spread" in floor):
        raise ValueError("Use field epoch, a local floor and a locked same-route bank with Unit and Reference")
    _strings(bank,"Unit","Route")
    units = bank.drop_duplicates("Unit")
    n = len(units)
    mid = _integer(opt["interim"],"interim") if "interim" in opt else (2 if discovery else n)
    if mid < 2 or mid > n or mid%2:
        raise ValueError("Use an even first look with at least two independent units")
    reference = [_number(x,"Reference") for x in bank.Reference]
    if not all(0 < b <= 100 for b in reference):
        raise ValueError("Supply a positive registered slope up to 100 for each probe")
    field = dict(epoch=spec["epoch"], bank=list(zip(bank.Probe,bank.Unit,bank.Route,reference,range(1,len(bank)+1))),
                 units=units.Unit.tolist(), routes=units.Route.tolist(),
                 reference=[_number(x,"Reference") for x in units.Reference],
                 keys=["up" if i%2==0 else "down" for i in range(n)])
    if "ratio_spread" in spec:
        spread = _number(spec["ratio_spread"],"ratio_spread")
        pairs = _integer(spec["pairs"],"pairs",n)
        if spread < 0 or spread>100 or set(floor)-{"reference_alpha"}:
            raise ValueError("Use either an independently justified nonnegative ratio spread or adaptive calibration")
        field.update(ratio_spread=spread,pairs=pairs)
    elif screened:
        pairs = _integer(spec["pairs"],"pairs",n)
        if pairs%n or ("min_separation" in screened and pairs<=2*n):
            raise ValueError("Use complete fixed rounds for every selected task")
        field.update(screened=screened,pairs=pairs)
    elif not discovery and "adaptive" not in floor:
        raise ValueError("Without a ratio spread, specify adaptive pairs for task-specific calibration")
    if "distances" in spec:
        ds = spec["distances"]
        if (("ratio_spread" not in spec and not screened) or not isinstance(ds,(tuple,list)) or len(ds)!=n
                or not all(0<_number(x,"distance")<=100 for x in ds)):
            raise ValueError("Supply one registered positive distance per retained unit")
        field["distances"] = list(map(float,ds))
    return field,units


def _metadata(policy):
    spec = policy["field"]
    return pd.DataFrame(dict(Probe=policy["probes"],Unit=spec["units"],Route=spec["routes"],
                             Key=spec["keys"],Epoch=spec["epoch"]))


def _align(frame,policy,reserved,pairs=False):
    """Decode the actual recorded key only after checking the whole field assignment."""
    from ._double import _ids
    fields = ["Epoch","Unit","Route","Key"]
    _strings(frame,"Probe",*fields)
    meta = _metadata(policy).set_index("Probe")
    if any(not frame.Probe.map(meta[k]).eq(frame[k]).all() for k in fields):
        raise ValueError("Use the registered field epoch, independent unit, scoring route and raw key")
    if not pairs:
        _strings(frame,"Origin")
        keys = set(_ids(frame,"Origin"))
        if keys & reserved:
            raise ValueError("Use a fresh original performance for every field response")
        reserved.update(keys)
        fields.append("Origin")
    out = frame.drop(columns=fields).copy()
    for k in (["High","Low"] if pairs else ["Response"]):
        if k not in out:
            raise ValueError("Supply raw field grades")
        decoded = []
        for val,key in zip(out[k],frame.Key):
            if not pairs and pd.api.types.is_scalar(val) and pd.isna(val):
                decoded.append(None)
                continue
            y = _number(val,"field grade")
            if y not in range(policy["levels"]):
                raise ValueError("Use integer raw field grades starting at zero")
            decoded.append(int(y if key=="up" else policy["levels"]-1-y))
        out[k] = decoded
    return out


def _ratio_data(law,score,near,far,reference,residual,spread,alpha,credit=None):
    """Invert a local lower test of the minimum field/reference slope ratio."""
    from ._slope import _gain,_invert
    with np.errstate(divide="ignore"):
        logp = np.log(law)
    step = np.minimum(1.5,.45*reference*far)
    def gain(r):
        local = _gain(logp,score,(r[...,None]+spread)*reference*far+2*residual,step).sum(-1)
        return local if credit is None else local+credit(r)
    # Map the existing 400-interval grid onto [0,4].
    lower = _invert(lambda b: gain(b/25.),alpha,score.shape[:-1])/25.
    drop = _gain(logp,score,reference*near-2*residual,-step)
    rise = _gain(logp,score,reference*far+2*residual,step)
    # Working conditional MLE for the veto only.
    x = np.arange(law.shape[-1])
    z = reference*(near+far)/2
    lo = np.zeros_like(lower)
    hi = lo+4.
    for _ in range(12):
        mid = (lo+hi)/2
        p = softmax(logp+(mid[...,None]*z)[...,None]*x,axis=-1)
        up = ((score-p@x)*z).sum(-1)>0
        lo,hi = np.where(up,mid,lo),np.where(up,hi,mid)
    return lower,(lo+hi)/2,drop,rise


def _ratios(policy,records,delta,digest,risk,archive=None):
    from ._history import _slope_credit
    f = policy["field"]
    names = policy["probes"]
    n,m = len(names),len(records)
    ref = np.array(f["reference"])
    if m>f["pairs"] or any(r[0]!=names[i%n] for i,r in enumerate(records)):
        raise ValueError("Append field pairs in registered unit order, cycling only up to the budget")
    if "distances" in f and any(not r[3]<=f["distances"][i%n]<=r[4] for i,r in enumerate(records)):
        raise ValueError("Calibration does not match the selected common standard distances")
    counts = np.bincount(np.arange(m)%n,minlength=n)
    todo = np.bincount(np.arange(m,min((m//n+1)*n,f["pairs"]))%n,minlength=n)
    lower = local = 0.
    prediction = 1.
    down = up = np.zeros(n)
    if records:
        law = np.stack([r[1] for r in records])
        score,near,far = np.array([r[2:5] for r in records]).T
        args = (law,score,near,far,ref[np.arange(m)%n],policy["residual"],f["ratio_spread"],delta)
        credit = _slope_credit(policy,archive,delta)
        lower,prediction,drop,rise = _ratio_data(*args,credit)
        local = lower if credit is None else _ratio_data(*args)[0]
        down,up = [np.bincount(np.arange(m)%n,weights=v,minlength=n) for v in (drop,rise)]
    drift = ("lower" if down.sum()>math.log(200) else
             "higher" if up.sum()>math.log(200) else "unresolved")
    rows = []
    for i,name in enumerate(names):
        rows.append(dict(Probe=name,Components=int(counts[i]),NextPairs=int(todo[i]),
                         Lower=float(lower*ref[i]),Prediction=float(prediction*ref[i]),
                         RatioLower=float(lower),Reference=float(ref[i]),TransferCheck=drift,
                         LogDecrease=float(down[i]),LogIncrease=float(up[i]),
                         Calibration="collect" if m<f["pairs"] else "budget"))
        if "distances" in f:
            rows[-1]["NextDistance"] = f["distances"][i] if todo[i] else None
        if archive:
            rows[-1]["LocalLower"] = float(local*ref[i])
    return dict(lower=min(x["Lower"] for x in rows),vector=[x["Lower"] for x in rows],
                ready=m==f["pairs"] and bool(lower),alpha=delta,
                reference_alpha=policy["floor"]["reference_alpha"],risk_alpha=risk,
                panels=0,pairs=m,digest=digest,target=None,details=rows)


def _flat(grades,policy):
    mid = policy["interim"] or grades.shape[1]
    y = grades[:,:mid,0]
    raw = np.where(np.arange(mid)%2,policy["levels"]-1-y,y)
    return (raw==raw[:,:1]).all(axis=1)


def _residuals(policy,grades,distance):
    """Same-route conditional residuals on independent units for field vetoes."""
    from ._matched import _conditional
    x = np.arange(policy["levels"])
    law = np.stack([_conditional(a,policy["anchors"])[grades[:,j].sum(-1)]
                    for j,a in enumerate(policy["steps"])],axis=1)
    with np.errstate(divide="ignore"):
        p = softmax(np.log(law)+distance[:,:,None]*x,axis=2)
    mean = p@x
    v = (p*(x-mean[:,:,None])**2).sum(2)
    r = grades[:,:,0]-mean
    dup = _flat(grades,policy)
    # Products for distinct pairs have zero covariance under conditional independence.
    def across(y):
        return .5*(y.sum(1)**2-(y*y).sum(1))
    constant = (grades[:,:,0]==grades[:,:1,0]).all(1)
    return np.column_stack([r.sum(1),v.sum(1),(r[:,:-1]*r[:,1:]).sum(1),
                            (v[:,:-1]*v[:,1:]).sum(1),across(r),across(v),constant])*(~dup)[:,None]


def _flags(below,above):
    combined = below+above
    scale = np.sqrt(np.maximum(combined[...,1],1.e-12))
    z = combined[...,0]/scale
    deficit = (below[...,0]-above[...,0])/scale
    lag = combined[...,2]/np.sqrt(np.maximum(combined[...,3],1.e-12))
    common = combined[...,4]/np.sqrt(np.maximum(combined[...,5],1.e-12))
    repeated = combined[...,6]
    veto = (abs(z)>2.5)|(deficit>2.5)|(abs(lag)>2.25)|(common>1.9)|(repeated>0)
    return z,deficit,lag,common,repeated,veto


def _monitor(policy,log,slope,report):
    pred = np.array([r["Prediction"] for r in slope["details"]])
    summary = []
    report["ScreenCases"] = 0
    report["ScreenNeeded"] = 0
    for key in ("near_below","near_at_or_above"):
        used = report.loc[report.Stratum==key,"CasesUsed"].iat[0]
        cases = [r for r in log[key] if r is not None][:max(6,used)]
        report.loc[report.Stratum==key,"ScreenCases"] = len(cases)
        report.loc[report.Stratum==key,"ScreenNeeded"] = max(0,6-len(cases))
        moments = np.zeros(7)
        for size in sorted({r[3].shape[1] for r in cases}):
            subset = [r for r in cases if r[3].shape[1]==size]
            grades = np.stack([r[3] for r in subset])
            t = np.array([(a+b)/2 for _,a,b,_ in subset])
            moments += _residuals(dict(policy,anchors=size-1),grades,t[:,None]*pred).sum(0)
        summary.append(moments)
    z,deficit,lag,common,repeated,veto = _flags(*summary)
    report["CommonZ"],report["RepeatedPanels"] = common,int(repeated)
    report.loc[report.ScreenNeeded>0,"Qualified"] = False
    report["LocationZ"],report["ShortfallZ"],report["LagZ"] = z,deficit,lag
    report["ModelCheck"] = ("pending" if not report.Qualified.all() else
                            "contradicted" if veto else "no_veto")
    if veto and report.Qualified.all():
        report["Qualified"] = False


def _schedule(policy,benchmarks):
    table = _metadata(policy)
    f = policy["field"]
    mapping = dict(zip(f["units"],policy["probes"]))
    rows = [(q,unit,mapping[unit],q==mapping[unit]) for q,unit,_,_,_ in f["bank"]]
    if benchmarks is not None:
        means,stat = [],[]
        for step,y in zip(policy["steps"],benchmarks):
            p = softmax(np.r_[0.,-np.cumsum(step)])
            x = np.arange(len(p))
            means.append(np.mean(y)-p@x)
            stat.append((p@((x-p@x)**2))/len(y))
        table["CutScoreShift"] = means
        table["CutShiftZ"] = np.sum(means)/math.sqrt(sum(stat))
    return table,pd.DataFrame(rows,columns=["Probe","Unit","Representative","Selected"])


def _signals(law,score,near,far,prediction,residual):
    """One fresh pair per retained unit per round. Detect broad losses at handoff."""
    from ._slope import _gain
    with np.errstate(divide="ignore"):
        logp = np.log(law)
    step = np.minimum(1.5,.6*prediction*far)
    good = _gain(logp,score,.35*prediction*far+2*residual,step)
    bad = _gain(logp,score,prediction*near-2*residual,-step)
    return good.sum(-1).cumsum(-1),bad.sum(-1).cumsum(-1)


def _handoff(plan,table,frame,reserved,close_id):
    from ._slope import _pair_data
    policy = plan["sequential"]
    names = policy["probes"]
    n = len(names)
    eligible = plan["audit"]["qualified"]
    status = "not_qualified" if not eligible else "pending" if close_id else "awaiting_roster"
    table["CloseID"] = close_id
    gain = loss = 0.
    count = 0
    if frame is not None:
        _strings(frame,"CloseID")
        if not eligible or not close_id or not frame.CloseID.eq(close_id).all():
            raise ValueError("Unmask the live controls only for the completed roster with its CloseID")
        data = _align(frame.drop(columns="CloseID"),policy,reserved,pairs=True)
        records,token = _pair_data(data,policy,reserved)
        count = len(records)
        distances = policy["field"].get("distances")
        if distances and any(not r[3]<=distances[i%n]<=r[4] for i,r in enumerate(records)):
            raise ValueError("Live controls must follow the registered standard distances")
        if count%n or count>3*n or [r[0] for r in records]!=names*(count//n):
            raise ValueError("Supply up to three complete live control rounds in unit order")
        pred = np.array([row["Prediction"] for row in plan["audit"]["slope"]["details"]])
        law = np.stack([r[1] for r in records]).reshape(-1,n,policy["levels"])
        score,near,far = np.array([r[2:5] for r in records]).T.reshape(3,-1,n)
        a,b = _signals(law,score,near,far,pred,policy["residual"])
        for i,(gain,loss) in enumerate(zip(a,b),1):
            if loss>=math.log(20.) or gain>math.log(20.)+1.e-9:
                if i*n!=count:
                    raise ValueError("Stop at the first live control decision")
                status = "decline" if loss>=math.log(20.) else "checked"
                break
        else:
            status = "unresolved" if count==3*n else "pending"
        table["ControlID"] = token
    table["FieldStatus"] = status
    table["LivePairs"] = count
    table["LiveLogEvidence"] = gain
    table["LiveLogDecline"] = loss
    table["NextLivePairs"] = n if status=="pending" else 0
    table["Ready"] = status=="checked"


def _close(result,spec,decisions,reserved,finished):
    """Tie controls to the immutable complete roster without changing its dispatch ID."""
    from ._review_checks import _digest
    if "audit" not in result:
        return
    table = result["audit"]
    close_id = None
    data = spec.get("evidence")
    if data is not None:
        if data.Response.isna().any():
            raise ValueError("Resolve missing field responses before releasing the roster")
        reserved.update(data.EvidenceID)
        if finished:
            close_id = _digest((batch,who,probe,origin,key,None if pd.isna(y) else int(y))
                               for batch,who,probe,origin,key,y in data[
                                   ["BatchID","Person","Probe","Origin","EvidenceID","Response"]
                               ].itertuples(index=False,name=None))
    _handoff(result["settings"]["release"],table,spec.get("sentinels"),reserved,close_id)
    status = table.FieldStatus.iat[0]
    if status in ("checked","not_qualified"):
        return
    for row in decisions:
        row["SelectiveRisk"] = "unverified"
        row["Decision"] = "hold"
        if status=="pending":
            row.update(Action="collect_sentinels",Reason="live_conditions_pending")
        elif status in ("unresolved","decline"):
            row.update(Action="recalibrate_field",Reason="live_conditions_unverified")
        elif row["ConfirmationDecision"]!="hold":
            row.update(Action="hold",Reason="roster_incomplete")
