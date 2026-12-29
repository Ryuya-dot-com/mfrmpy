"""Prospective choice among approved forms before validation or live scoring."""
import math

import numpy as np
import pandas as pd
from scipy.special import softmax

from ._field import _flags, _ratio_data, _residuals, _signals
from ._history import _credit, _deletions
from ._links import _test
from ._matched import _conditional
from ._matched_path import _block, _hit, _stop, _vector_bounds
from ._paired import _number
from ._slope import _gain


def _draw(g, steps, eta):
    steps = np.asarray(steps)
    levels = np.arange(steps.shape[1]+1)
    base = -np.c_[np.zeros(len(steps)),steps.cumsum(axis=1)]
    cdf = softmax(base+eta[...,None]*levels,axis=-1).cumsum(-1)
    return (g.random(eta.shape)[...,None]>cdf[...,:-1]).sum(-1)


def _pairs(g, steps, count, rounds, tilt):
    shape = (count,rounds,len(steps))
    return np.stack([_draw(g,steps,np.broadcast_to(sign*tilt/2,shape)) for sign in (1,-1)],-1)


def _panels(g, cfg, x, slopes, k):
    eta = np.asarray(x)[:,None]*slopes
    return np.stack([_draw(g,cfg["steps"],eta)]+[
        _draw(g,cfg["steps"],np.zeros_like(eta)) for _ in range(k)],axis=2)


def _calibration(cfg, current, shared, past, gap, loss, masks, spread, mode="linked"):
    """Batch equivalent of fixed-round linked calibration for planning."""
    ref = cfg["reference"]
    t = len(ref)
    current = current.reshape(len(current),-1,2)
    laws = np.stack([_conditional(tuple(a),1) for a in cfg["steps"]])
    i = np.arange(current.shape[1])%t
    law = laws[i,current.sum(-1)]
    res = cfg["residual"]
    width = cfg["ratio_spread"]
    delta = .2*(.05-(0. if mode=="local" else .005))
    link = np.stack([_test(old.reshape(current.shape),current,laws,ref,gap[i],tol,spread,res)
                     for old,tol in zip(shared,loss)])
    use = link.max(0)<.005-1.e-12
    with np.errstate(divide="ignore"):
        lp = np.log(laws[np.arange(t),past.sum(-1)])
    def credit(u):
        shift = (u[:,None,None]+width+loss[:,None])*ref*.32+2*res
        value = _gain(lp,past[...,0],shift,np.minimum(1.5,.45*ref*.32)).sum(-1)
        log = _credit(value,masks,delta)
        return np.where(use,log,0.) if mode=="linked" else log
    lower,pred,_,_ = _ratio_data(law,current[...,0],gap[i],gap[i],ref[i],res,width,delta,
                                  None if mode=="local" else credit)
    return lower[:,None]*ref,pred[:,None]*ref,use,link


def _validation(cfg, lower, pred, x, panels, extra, controls, gap, full=False):
    """Fixed recruitment order, first crossing, diagnostic top-ups and masked controls."""
    m,t = lower.shape
    k = cfg["anchors"]
    cap = (x.shape[1]-4)//2
    r = np.arange(m)
    active = lower.max(1)>0
    cost = np.zeros(m,int)
    top = np.zeros(m,int)
    summaries = []
    for j,sl in enumerate([slice(0,2),slice(2,4),slice(4,None,2),slice(5,None,2)]):
        y = panels[:,sl]
        a = y.reshape(-1,t,k+1)
        dist = (x[:,sl,None]*lower[:,None,:]).reshape(-1,t)
        gain,clash,_,_ = _vector_bounds(cfg,a,None,1 if j in (1,2) else -1,
                                        abs(dist),cfg["limit"],.05)
        veto = clash.reshape(m,-1).cumsum(1)>=math.log(100)
        stop = (gain.reshape(m,-1).cumsum(1)>-math.log(cfg["risk_alpha"]))|veto
        at = stop.argmax(1)
        count = np.where(stop.any(1),at+1,stop.shape[1])
        cost += active*count
        active &= stop.any(1)&~veto[r,at]
        if j>=2:
            dist = (x[:,sl,None]*pred[:,None,:]).reshape(-1,t)
            z = _residuals(cfg,a,dist).reshape(m,cap,7)
            if not full:
                b = extra[:,j-2::2].reshape(-1,t,2)
                cheap = _residuals(dict(cfg,anchors=1),b,dist.reshape(m,cap,t)[:,:6].reshape(-1,t))
                z[:,:6] = np.where(np.arange(6)[None,:,None]>=count[:,None,None],
                                   cheap.reshape(m,6,7),z[:,:6])
            summaries.append(z.cumsum(1)[r,np.maximum(6,count)-1])
            top += np.maximum(6-count,0)
    top *= active
    audit = active&~_flags(summaries[1],summaries[0])[-1]
    law = np.stack([_conditional(tuple(a),1) for a in cfg["steps"]])
    up,down = _signals(law[np.arange(t),controls.sum(-1)],controls[...,0],
                       gap,gap,pred[:,None,:],cfg["residual"])
    end = (up>math.log(20)+1.e-9)|(down>=math.log(20))
    first = np.where(end.any(1),end.argmax(1),2)
    ready = audit&end.any(1)&(down[r,first]<math.log(20))
    checks = (1+first)*t*audit
    grades = 2*(cfg["pairs"]+checks)+t*((k+1)*cost+(k+1 if full else 2)*top)
    return dict(verified=active,audit=audit,ready=ready,grades=grades,panels=cost,top=top,checks=checks)


def _outcomes(cfg,a,x,slopes):
    """Integrate both tails given the totals, measure actual curtailed effort."""
    tilt = x[:,None]*slopes
    p,q = [_block(cfg,a,None,j) for j in (False,True)]
    first,last = [_block(cfg,a,None,j,tilt) for j in (False,True)]
    plus,minus = [_hit(p[:,::s],q[:,::s],first[:,::s],last[:,::s],
                       cfg["limit"],cfg["residual"],True) for s in (1,-1)]
    effort = np.full(len(x),a.shape[1])
    for j in range(1,a.shape[1]):
        idx = np.flatnonzero(effort==a.shape[1])
        if not len(idx):
            break
        effort[idx[_stop(cfg,a[idx],None,cfg["limit"],j)!=2]] = j
    return np.where(x>=0,plus,minus),np.where(x>=0,minus,plus),effort


def _profile(bank, levels):
    """Cut information for ranking only. The final objective uses both decision tails."""
    if not all(isinstance(v,(list,tuple)) and all(_number(x,"Steps")==x for x in v)
               for v in bank.Steps):
        raise ValueError("Give numeric step lists for candidate tasks")
    steps = np.asarray(bank.Steps.tolist(),float)
    if (steps.shape!=(len(bank),levels-1) or not np.isfinite(steps).all()
            or (np.abs(steps)>100).any() or (np.diff(steps)<0).any()):
        raise ValueError("Use valid ordered steps on every proposed task")
    prob = softmax(-np.c_[np.zeros(len(bank)),steps.cumsum(1)],axis=1)
    scores = np.arange(levels)
    return ((prob@np.square(scores))-(prob@scores)**2)*bank.Reference.to_numpy(float)**2


def _forecast(cfg, rounds, gap, loss, masks, spread, ratio, cap, width, cut_share=None, m=1024):
    # Common seeds keep identical layouts tied. Validation data stay unseen.
    g = np.random.default_rng(730185)
    steps,ref = cfg["steps"],cfg["reference"]
    fixed = cfg.get("fixed")
    slopes = (fixed if fixed is not None else ref)*ratio
    tilt = slopes*gap if fixed is None else slopes[:,None,:]*gap
    current = _pairs(g,steps,m,rounds,tilt)
    transfer = None
    if fixed is not None:
        from ._pilot import _fixed
        laws = np.stack([_conditional(a,1) for a in steps])
        lo,pred,_ = _fixed(laws[np.arange(len(ref)),current.sum(-1)],current[...,0],gap,ref,.01)
    elif len(loss):
        shared = [_pairs(g,steps,m,rounds,ref*gap) for _ in loss]
        past = _pairs(g,steps,m,len(loss),ref*.32)
        lo,pred,use,_ = _calibration(cfg,current,shared,past,gap,loss,masks,spread)
        transfer = use.mean()
    else:
        laws = np.stack([_conditional(a,1) for a in steps])
        z = current.reshape(m,-1,2)
        j = np.arange(z.shape[1])%len(ref)
        low,mean,_,_ = _ratio_data(laws[j,z.sum(-1)],z[...,0],gap[j],gap[j],ref[j],
                                   cfg["residual"],cfg["ratio_spread"],.01)
        lo,pred = low[:,None]*ref,mean[:,None]*ref
    x = np.empty((m,4+2*cap))
    x[:,:4] = np.array([-1,-1,1,1])*15*width
    if cut_share is None:
        x[:,4::2] = g.choice([0.,.5,1.],(m,cap))*width
    else:
        x[:,4::2] = (g.random((m,cap))>=cut_share)*width
    x[:,5::2] = g.choice([-.5,-1.],(m,cap))*width
    def repeat(n):
        return slopes if fixed is None else slopes.repeat(n,axis=0)
    a = _panels(g,cfg,x.ravel(),repeat(x.shape[1]),cfg["anchors"]).reshape(m,x.shape[1],len(ref),-1)
    extra = _panels(g,cfg,x[:,4:16].ravel(),repeat(12),1).reshape(m,12,len(ref),2)
    ctl = _pairs(g,steps,m,3,tilt)
    result = _validation(cfg,lo,pred,x,a,extra,ctl,gap)
    if "min_separation" in cfg:
        from ._pilot import _futile
        stop = _futile(current, cfg["levels"], cfg["min_separation"])
        result["ready"][stop] = result["audit"][stop] = False
        result["grades"][stop] = 4*len(ref)
    x = np.tile(np.array([-1,-.5,-1,-.5,-1,-.5,0,0,.5,.5,1,1])*width,m)
    near = repeat(12)
    a = _panels(g,cfg,x,near,cfg["anchors"])
    correct,wrong,effort = _outcomes(cfg,a,x,near)
    if cut_share is not None:
        # Integrate the rare nonzero mass explicitly, without rounding it
        # to the number of draws that happened to land in that cell.
        weights = np.where(x<0,1.,np.where(x==0,3*cut_share,np.where(x==width,3*(1-cut_share),0.)))
        correct,wrong,effort = correct*weights,wrong*weights,effort*weights
    far = np.tile(np.array([-15.,15.])*width,2*m)
    records = _panels(g,cfg,far,repeat(4),cfg["anchors"])
    far_effort = _outcomes(cfg,records,far,repeat(4))[2]
    roster = .5*(effort.mean()+far_effort.mean())
    ready = result["ready"].mean()
    if fixed is not None:
        # Pair each simulated gate with its own held-out live responses.
        correct *= result["ready"].repeat(12)
        wrong *= result["ready"].repeat(12)
        active = result["audit"]
        if active.any():
            roster = .5*(effort.reshape(m,12)[active].mean()+far_effort.reshape(m,4)[active].mean())
            effort = effort.reshape(m,12)[active]
    risks = []
    for side in (x<0,x>=0):
        released = (wrong[side]+correct[side]).sum()
        risks.append(wrong[side].sum()/released if released else (np.nan if fixed is not None else 1.))
    return dict(**({"Revise": stop.mean()} if "min_separation" in cfg else {}),
                Sites=m,GradeSE=result["grades"].std(ddof=1)/math.sqrt(m),
                ApprovalSE=math.sqrt(ready*(1-ready)/(m-1)),Transfer=transfer,Ready=ready,NearCorrect=correct.mean()*(ready if fixed is None else 1.),
                LinkGrades=2*cfg["pairs"]*len(loss),LocalGrades=result["grades"].mean(),
                Trials=effort.mean(),RosterTrials=roster,MaxNearRisk=float(np.max(risks)))


def _compare(spec,policy,limit,reserved):
    from ._double import _integer
    from ._review_checks import _strings
    from ._pilot import _reference
    site = policy["field"]
    design = spec["matched"]["field"]["design"]
    required = {"layouts","max_grades","max_trials"}
    optional = {"min_separation","grade_limit","tolerance","pilot","required_units","sources","link_spread","width","ratio","cap","min_transfer",
                "max_link_grades","max_roster_trials","cut_share"}
    if (not isinstance(design,dict) or not required<=design.keys()
            or set(design)-required-optional or ("sources" in design)!=("link_spread" in design)
            or policy["floor"]["reference_alpha"] or policy["residual"]):
        raise ValueError("Specify layouts and workload limits, exact references, zero residual and optionally sources with link spread")
    grades = _number(design["max_grades"],"max_grades")
    trials = _number(design["max_trials"],"max_trials")
    cross = _number(design["max_link_grades"],"max_link_grades") if "max_link_grades" in design else math.inf
    roster = (_number(design["max_roster_trials"],"max_roster_trials")
              if "max_roster_trials" in design else math.inf)
    ratio = _number(design.get("ratio",1.),"ratio")
    width = _number(design.get("width",.1),"width")
    tolerance = _number(design.get("tolerance",0.),"tolerance")
    if not 0<=tolerance<=1:
        raise ValueError("Use a yield tolerance in [0,1]")
    minimum = _number(design.get("min_transfer",0.),"min_transfer")
    cap = _integer(design.get("cap",16),"cap",6)
    share = _number(design["cut_share"],"cut_share") if "cut_share" in design else None
    if share is not None and not 0<=share<=1:
        raise ValueError("Use a cut share in [0,1]")
    spread = design.get("link_spread")
    if spread is not None:
        spread = _number(spread,"link_spread")
    if (not 0<width<=1 or not 0<ratio<=4 or min(grades,trials,cross,roster)<=0 or not 0<=minimum<=1
            or (spread is not None and not 0<=spread<=100)):
        raise ValueError("Check design distances, slope ratio, spread and spending limits")
    masks,loss = None,()
    if "sources" in design:
        sources = design["sources"]
        _strings(sources,"School")
        if (sources.empty or not {"Year","RatioLoss"}<=set(sources)
                or sources.duplicated(["School","Year"]).any()):
            raise ValueError("List each intended school year and its excess ratio limit once")
        masks = _deletions(sources.School,[_integer(y,"Year") for y in sources.Year])
        loss = np.array([_number(v,"RatioLoss") for v in sources.RatioLoss])
        if not ((loss>=0)&(loss<=100)).all():
            raise ValueError("Supply valid historical ratio limits")
    elif minimum:
        raise ValueError("A transfer requirement needs linked sources")
    layouts = design["layouts"]
    _strings(layouts,"Layout")
    keys = ["Layout","Probes","Interim","Anchors","Rounds","Gap"]
    if layouts.empty or set(layouts)!=set(keys) or layouts.Layout.duplicated().any():
        raise ValueError("Supply unique layouts with probes, interim, anchors, rounds and gap")
    levels = policy["levels"]
    bank = _reference(spec["bank"].sort_values("Stage"),design)
    info = _profile(bank,levels)
    score = info
    pilot = "pilot" in design
    if "min_separation" in design:
        from ._rubric_review import _separation
        if not pilot:
            raise ValueError("Use min_separation only after pilot selection")
        threshold = _separation(design["min_separation"])
    hard = _integer(design["grade_limit"],"grade_limit") if "grade_limit" in design else None
    if hard and not pilot:
        raise ValueError("Use grade_limit with a pilot design")
    must = design.get("required_units",[])
    if (not isinstance(must,list) or not all(isinstance(u,str) for u in must)
            or not set(must)<=set(bank.Unit) or len(must)!=len(set(must))):
        raise ValueError("Name each required content unit once")
    pilot_cost = 0
    if pilot:
        from ._pilot import _screen, _draw_slopes
        if len(loss):
            raise ValueError("Use fresh local pairs without historical pooling after screening")
        screening,weights,record = _screen(bank,design["pilot"],levels,reserved)
        pilot_cost = len(record["ids"])
        info *= (screening.PlanningQuartile.to_numpy()/bank.Reference.to_numpy(float))**2
        screening["PlanningInformation"] = info
        score = screening.MeanGap.to_numpy() if screening.Ranking.iat[0]=="mean_gap" else info
        score = np.where(screening.Eligible,score,-1.)
    ranked = bank.assign(RankScore=score,Required=bank.Unit.isin(must)).sort_values(
        "RankScore",ascending=False,kind="stable").drop_duplicates("Unit")
    rows, plans = [], []
    for label,probes,mid,k,rounds,gap in layouts[keys].itertuples(index=False,name=None):
        if isinstance(probes,(list,tuple)):
            if not probes or not set(probes)<=set(bank.Probe):
                raise ValueError("Choose named probes from the design bank")
            chosen = bank.set_index("Probe",drop=False).loc[list(probes)].reset_index(drop=True)
        else:
            n = _integer(probes,"Probes",3)
            if n>len(ranked):
                raise ValueError("Request only available independent units")
            chosen = ranked.sort_values("Required",ascending=False,kind="stable").head(n)
            chosen = ranked[ranked.Probe.isin(chosen.Probe)][bank.columns].copy()
        t = len(chosen)
        k = _integer(k,"Anchors")
        mid = _integer(mid,"Interim",2)
        rounds = _integer(rounds,"Rounds")
        gap = _number(gap,"Gap")
        if not set(must)<=set(chosen.Unit):
            raise ValueError("Cover all required units in each layout")
        if mid>=t or mid%2 or chosen.Unit.duplicated().any() or not 0<=gap<=100:
            raise ValueError("Use independent units, an even interim before the end and a nonnegative gap")
        ref = chosen.Reference.to_numpy(float)
        distances = np.full(t,gap) if gap else np.clip(2./ref,.10,.64)
        loss_digits = 0.
        for a in chosen.Steps:
            law = _conditional(tuple(a),k)
            loss_digits -= math.log(law[law>0].min())
        if loss_digits>680.:
            raise ValueError("Reduce the proposed form or step range")
        cfg = dict(policy,reference=ref,steps=[tuple(a) for a in chosen.Steps],
                   ratio_spread=site.get("ratio_spread"),interim=mid,limit=limit,anchors=k,
                   pairs=rounds*t,risk_alpha=.036 if len(loss) else .04,tilt_cap=(680.-loss_digits)/(t*(levels-1)))
        if "min_separation" in design:
            if rounds <= 2:
                raise ValueError("Reserve more than two rounds for the separation check")
            cfg["min_separation"] = threshold
        panel_cap = cap
        if pilot:
            # Two far panels per side and three full rounds of live controls.
            fixed_cost = pilot_cost+2*t*(rounds+3)+4*t*(k+1)
            if hard:
                panel_cap = min(cap,(hard-fixed_cost)//(2*t*(k+1)))
            if panel_cap<6 or not set(chosen.Probe)<=set(screening.loc[screening.Eligible,"Probe"]):
                reason = "grade_limit" if panel_cap<6 else "revise_tasks"
                rows.append(dict(Layout=label,Tasks=t,Interim=mid,Anchors=k,Rounds=rounds,
                                 PilotGrades=pilot_cost,Feasible=False,Reason=reason))
                continue
            cfg["fixed"] = _draw_slopes(np.random.default_rng(826041),chosen,weights,1024)
        metrics = _forecast(cfg,rounds,distances,loss,masks,spread,ratio,panel_cap,width,share)
        if pilot:
            metrics["PanelCap"] = panel_cap
            metrics["GradeCeiling"] = fixed_cost+2*t*(k+1)*panel_cap
            metrics["PilotGrades"] = pilot_cost
            metrics["LocalGrades"] += pilot_cost
        ok = (metrics["LocalGrades"]<=grades and metrics["Trials"]<=trials and metrics["LinkGrades"]<=cross
              and metrics["RosterTrials"]<=roster and metrics["MaxNearRisk"]<=.05 and (not minimum or metrics["Transfer"]>=minimum)
              and metrics["NearCorrect"]>0)
        rows.append(dict(Layout=label,Tasks=t,Interim=mid,Anchors=k,Rounds=rounds,**metrics,Feasible=ok))
        plans.append(chosen.assign(Stage=range(1,t+1),Layout=label,Distance=distances,
                                   Information=chosen.Probe.map(dict(zip(bank.Probe,info))),
                                   CutAnchors=k,CommonPairs=rounds))
    report = pd.DataFrame(rows)
    report["Selected"] = False
    proposal = None
    candidates = report[report.Feasible]
    if len(candidates):
        candidates = candidates[candidates.NearCorrect >= candidates.NearCorrect.max()-tolerance]
        candidates = candidates.sort_values(
            ["LocalGrades","Trials","LinkGrades","NearCorrect"],ascending=[True,True,True,False])
        j = candidates.index[0]
        report.loc[j,"Selected"] = True
        selected = next(p for p in plans if p.Layout.iat[0]==rows[j]["Layout"])
        field = dict(epoch=site["epoch"],ratio_spread=site.get("ratio_spread"),
                     pairs=int(selected.CommonPairs.sum()),distances=selected.Distance.tolist())
        if pilot:
            del field["ratio_spread"]
            field["screened"] = dict(record,width=width,panel_cap=rows[j]["PanelCap"])
            if "min_separation" in design:
                field["screened"]["min_separation"] = threshold
        proposal = dict(bank=selected[bank.columns].reset_index(drop=True),
                        matched=dict(spec["matched"],field=field,anchors=rows[j]["Anchors"],
                                     interim=rows[j]["Interim"]))
        if pilot:
            from ._pilot import _seal
            field["screened"]["seal"] = _seal(proposal["bank"],proposal["matched"],limit)
    placement = pd.concat(plans,ignore_index=True) if plans else pd.DataFrame()
    out = dict(layouts=report,placement=placement,proposed=proposal)
    if pilot:
        screening["Selected"] = screening.Probe.isin([] if proposal is None else proposal["bank"].Probe)
        out["screening"] = screening
    return out
