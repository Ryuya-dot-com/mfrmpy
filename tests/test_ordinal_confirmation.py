"""Adaptive ordinal confirmation. Drive live returns through the public entry point."""
from itertools import product

import numpy as np
import pandas as pd
import pytest
from scipy.special import softmax

import mfrmpy as mf
from mfrmpy._ordinal_confirmation import _backward, _performance, _rule


def setup(n=4):
    data = pd.DataFrame([(p, p+"-X", "X", "A", y)
                         for p,y in zip("ABCDEF", [4,0,3,1,2,4])],
                        columns=["Person","Work","Task","Rater","Score"])
    bank = pd.DataFrame([
        dict(Stage=t, Probe=f"{key}-{t}", Steps=[a+b for a in (-1.2,-.4,.4,1.2)],
             Slope=8., Floor=8., Drift=0.)
        for t in range(1,n+1) for key,b in zip("LMH",(-.8,0.,.8))])
    seq = dict(bank=bank, screen="direction", rubric=dict(
        source="bank", independent=True, distance=.1, completion=1.))
    req = dict(person="Person", task="Task", rater="Rater", score="Score",
               rating_levels=list(range(5)), cut=0., steps={("X","A"):[-1.2,-.4,.4,1.2]},
               work_effects={0.:1.}, source="pilot", work_ids=["cal"], calibration_alpha=.005,
               eligible={w:[] for w in data.Work}, capacity={}, assume_blind=True, assume_planned=True,
               assume_calibrated=True, release=dict(source="field", independent=True, alpha=.005, sequential=seq))
    return data, req


def fit(data, req, **kw):
    return mf.allocate_double_ratings(data, work="Work", seed=43, n=0,
                                      review=dict(req, release=dict(req["release"], **kw)))


def audit(z, n=10):
    s = z["schedules"].iloc[0]
    rows = [(f"panel-{i}", "field", s.PolicyID, "fail" if x<0 else "pass", s.Trials, s.Rule, x, x)
            for i,x in enumerate([-1.,-.1,.1,1.]*n)]
    cases = pd.DataFrame(rows, columns=["Panel","Protocol","PolicyID","Provisional","Trials",
                                         "Rule","TruthLower","TruthUpper"])
    return dict(cases=cases, width=.1, alpha=.05, target=.05, representative=True, method="integrated")


def answer(z):
    d = z["confirmation"]
    prop = z["decisions"].set_index("Person").Provisional
    return d.assign(EvidenceID=d.Person+d.Probe, Response=d.Person.map(prop).map({"pass":4,"fail":0}))


def test_routing_replay_and_live_gate():
    df, req = setup()
    z = fit(df,req)
    assert z["confirmation"].Probe.eq("M-1").all()
    assert len(z["confirmation"])==5 and z["decisions"].Decision.eq("hold").all()
    e = answer(z)
    high = fit(df,req,evidence=e)
    mid = fit(df,req,evidence=e.assign(Response=2))
    assert high["confirmation"].set_index("Person").loc["A","Probe"]=="H-2"
    assert high["confirmation"].set_index("Person").loc["B","Probe"]=="L-2"
    assert mid["confirmation"].Probe.eq("M-2").all()
    assert high["stopping"].Information.gt(0).all()
    assert high["decisions"].set_index("Person").loc["E","TrialLimit"]==0
    spec = audit(z)
    for options in ({}, {"audit":spec}):
        result = fit(df,req,**options)
        log = []
        for t in range(4):
            if result["confirmation"].empty:
                break
            log.append(answer(result))
            result = fit(df[::-1],req, evidence=pd.concat(log)[::-1],**options)
        d = result["decisions"].set_index("Person")
        assert result["confirmation"].empty and result["confirmation_spent"]<=result["confirmation_reserved"]
        assert d.loc["A","ConfirmationDecision"]=="pass" and d.loc["B","ConfirmationDecision"]=="fail"
        if options:
            assert result["audit"].Qualified.all()
            assert d.loc["A","Decision"]=="pass" and d.loc["B","Decision"]=="fail"
        else:
            assert d.Decision.eq("hold").all() and d.SelectiveRisk.eq("not_assessed").all()
    with pytest.raises(ValueError):
        fit(df,req,evidence=e,audit=spec)
    spec["cases"].loc[0,"PolicyID"]="old"
    with pytest.raises(ValueError):
        fit(df,req,audit=spec)


def test_budget_unreachable_and_fixed_order():
    df, req = setup()
    seq = req["release"]["sequential"]
    seq["budget"] = 9
    seq["rubric"]["selection"]="fixed"
    a = fit(df,req)
    assert len(a["confirmation"])==2 and a["confirmation_reserved"]==8
    assert fit(df,req,evidence=answer(a))["confirmation"].Probe.eq("M-2").all()
    seq["bank"] = seq["bank"][::-1]
    assert fit(df,req)["plan_id"]==a["plan_id"]
    seq["max_trials"] = 2
    z = fit(df,req)
    assert z["confirmation"].empty and z["schedules"].empty
    assert z["decisions"].Reason.eq("confirmation_unreachable").all()


def test_reject_spliced_or_post_stop_returns():
    df, req = setup()
    a = fit(df,req)
    e = answer(a)
    b = answer(fit(df,req,evidence=e))
    first = e.assign(Response=2)
    for log in (b, pd.concat([e,e]), pd.concat([first,b]), e.assign(Response=1.5),
                e.assign(Cost=0), e.assign(Probe="other"), e.assign(EvidenceID="cal"),
                e.assign(RouteID="wrong"), e.assign(Response=5),e.assign(Response=-1),
                pd.concat([e.assign(Response=np.nan),b]), pd.concat([e.assign(EvidenceID=e.Person),b])):
        with pytest.raises(ValueError):
            fit(df,req,evidence=log)
    d = fit(df,req,evidence=e.assign(Response=np.nan))["decisions"]
    assert (d.Reason=="missing_confirmation").sum()==5 and d.Decision.eq("hold").all()


@pytest.mark.parametrize("change",["gap","repeat","family","cost","slope","floor","drift","categories",
                                    "empty","leak","count","mode","split","independent","source","horizon"])
def test_bank_validation(change):
    df,req = setup()
    seq=req["release"]["sequential"]
    bank=seq["bank"]
    if change=="gap": bank.loc[0,"Stage"]=6
    if change=="repeat": bank.loc[0,"Probe"]="M-1"
    if change=="family": bank["Family"]="topic"
    if change=="cost": bank["Cost"]=0
    if change=="slope": bank["Slope"]=np.inf
    if change=="floor": bank["Floor"]=9.
    if change=="drift": bank["Drift"]=-.1
    if change=="categories": bank.at[0,"Steps"]=[0.]
    if change=="empty": bank.at[0,"Steps"]=[]
    if change=="leak": bank["Response"]=1
    if change=="count": seq["bank"]=bank.rename(columns={"Steps":"Counts"})
    if change=="mode": seq["rubric"]["selection"]="best"
    if change=="split": seq["split"]="proposals"
    if change=="independent": seq["rubric"]["independent"]=False
    if change=="source": seq["rubric"]["source"]="pilot"
    if change=="horizon": seq["max_trials"]=5
    with pytest.raises(ValueError):
        fit(df,req)


def test_counts_calibration_and_audit_error_shares():
    df, req = setup(6)
    seq=req["release"]["sequential"]
    seq["calibration_alpha"]=.001
    seq["bank"]=seq["bank"].drop(columns="Steps").assign(Counts=[[10000]*5]*18)
    z=fit(df,req)
    assert np.allclose(z["schedules"].Allowance,.004/6)
    q=z["settings"]["release"]["sequential"]["rubric"][0][0]
    assert all(a<0<b for a,b in q.steps)
    spec=audit(z)
    out=fit(df,req,audit=spec)
    assert np.allclose(out["audit"].RequiredLog,-np.log(.049))
    with pytest.raises(ValueError):
        fit(df,req,audit=dict(spec,alpha=.001))
    seq["bank"].at[0,"Counts"]=[0,1,1,1,1]
    with pytest.raises(ValueError):
        fit(df,req)


def test_direct_audit_locked_to_policy():
    df,req=setup()
    spec=audit(fit(df,req),59)
    cases=spec["cases"].drop(columns=["Rule","Trials"])
    spec.update(cases=cases.assign(Decision=cases.Provisional),method="direct",criterion="joint")
    assert fit(df,req,audit=spec)["audit"].Qualified.all()
    req["release"]["sequential"]["rubric"]["selection"]="fixed"
    with pytest.raises(ValueError):
        fit(df,req,audit=spec)


def test_veto_separate_control_pairs():
    df,req=setup()
    spec=audit(fit(df,req))
    code=spec["cases"].PolicyID.iloc[0]
    frames=pd.DataFrame([(f"C{i}","field",code,"M-1","M-2",x,4,4)
                         for i,x in enumerate([-.1,0.,.1]*32)],
        columns="Panel Protocol PolicyID FirstProbe SecondProbe Distance FirstResponse SecondResponse".split())
    for controls,status in [(frames,"contradicted"),(frames[:1],"insufficient")]:
        a=fit(df,req,audit=dict(spec,checks=controls))
        assert a["audit"].LocalCheck.eq(status).all() and a["confirmation"].empty
    for bad in (frames.assign(SecondProbe="M-1"),frames.assign(Protocol="other"),
                frames.assign(FirstResponse=5),frames.assign(Panel="cal")):
        with pytest.raises(ValueError):
            fit(df,req,audit=dict(spec,checks=bad))


def test_adaptive_full_paths_and_monotone_envelopes():
    df,req=setup(2)
    plan=fit(df,req)["settings"]["release"]
    for side in ("pass","fail"):
        r=_rule(plan["sequential"],side,plan["max_clearance"])
        for x in [-.1,0.,.1]:
            hit=0.
            for scores in product(range(5),repeat=2):
                prob=1.
                i=0
                for layer,y in zip(r.layers,scores):
                    q=layer.tasks[layer.choice[i]]
                    b=np.array([v[0] for v in q.steps])
                    probs=softmax(np.r_[0.,np.cumsum(r.sign*8*x-b)])[::r.sign]
                    prob*=probs[y]
                    last=i
                    i=layer.index[i,y]
                if r.actions[0][0,scores[0]]>0 or (r.actions[0][0,scores[0]]==0 and r.actions[1][last,scores[1]]>0):
                    hit+=prob
            assert _performance(r,x)[0]==pytest.approx(hit)
            assert _performance(r,x,-1)[0]<=hit+1.e-12
            assert _performance(r,x,1)[0]>=hit-1.e-12
            if x<=0:
                assert hit<=r.crossing<=plan["max_clearance"]
    p=np.array([[.25,.5,.25]])
    v=np.array([[.1,.8,.2]])
    assert _backward(v,p,-1)[0]==pytest.approx(.175)
    assert _backward(v,p,1)[0]==pytest.approx(.625)


def test_exclude_unreachable_expensive_candidates_from_reservation():
    df,req=setup()
    seq=req["release"]["sequential"]
    b=seq["bank"]
    seq["bank"]=b.assign(Cost=np.where(b.Probe.str.startswith("M"), 1, 100))
    seq["budget"]=4
    z=fit(df,req)
    assert z["confirmation_reserved"]==4 and len(z["confirmation"])==1
    assert z["confirmation"].Probe.iloc[0]=="M-1"


def decision_setup(n=6):
    data,req=setup(n)
    req["release"]["sequential"]["rubric"]["selection"]="decision"
    return data,req


def test_decision_policy_and_remaining_cost():
    data,req=decision_setup()
    pilot=fit(data,req)
    seq=req["release"]["sequential"]
    assert pilot["schedules"].Strategy.eq("joint").all()
    assert pilot["confirmation"].set_index("Person").loc["A","Probe"]=="H-1"
    assert pilot["confirmation"].set_index("Person").loc["B","Probe"]=="L-1"
    assert pilot["schedules"].CrossingBound.le(.005/6).all()
    assert pilot["decisions"].Decision.eq("hold").all()
    seq["cost_weight"]=.005
    assert fit(data,req)["plan_id"]==pilot["plan_id"]
    spec=audit(pilot)
    z=fit(data,req,audit=spec)
    assert z["audit"].Qualified.all()
    before=z["remaining"].set_index("Person").sort_index()
    plans=z["schedules"].set_index("Person").sort_index()
    for k in ["DesignCorrect","DesignCost"]:
        np.testing.assert_allclose(before[k],plans[k])
    chunks=[]
    while len(z["confirmation"]):
        chunks.append(answer(z))
        z=fit(data,req,audit=spec,evidence=pd.concat(chunks)[::-1])
        assert len(chunks)<=6
    assert z["remaining"].DesignCorrect.between(0.,1.).all()
    assert z["remaining"].DesignCost.ge(1.-1.e-12).all()
    assert z["remaining"].Trial.max() < 6
    assert z["decisions"].set_index("Person").loc["B","Decision"]=="fail"
    assert z["decisions"].set_index("Person").loc["A","Decision"]=="pass"
    assert z["decisions"].TrialsUsed.sum()==z["confirmation_spent"]<=z["confirmation_reserved"]
    first=chunks[0].assign(Response=2)
    with pytest.raises(ValueError):
        fit(data,req,audit=spec,evidence=pd.concat([first,chunks[1]]))
    mid=fit(data,req,audit=spec,evidence=first)
    assert not mid["remaining"].equals(z["remaining"])
    seq["cost_weight"]=.01
    with pytest.raises(ValueError,match="PolicyID"):
        fit(data,req,audit=spec)


def test_utility_cost_can_change_plan_or_stop_before_collection():
    data,req=decision_setup()
    seq=req["release"]["sequential"]
    seq["cost_weight"]=0.
    cheap=fit(data,req)
    seq["cost_weight"]=.02
    dear=fit(data,req)
    assert cheap["schedules"].DesignCost.min()>dear["schedules"].DesignCost.max()
    assert cheap["schedules"].DesignCorrect.min()>dear["schedules"].DesignCorrect.max()
    seq["cost_weight"]=.05
    stop=fit(data,req)
    assert stop["confirmation"].empty and stop["remaining"].empty
    assert stop["decisions"].Reason.eq("no_positive_design_value").all()
    assert stop["decisions"].Decision.eq("hold").all()
    seq["cost_weight"]=.005
    seq["budget"]=6
    seq["bank"]=seq["bank"].assign(Cost=np.where(seq["bank"].Probe.str.startswith("M"),1,3))
    z=fit(data,req)
    assert z["confirmation_reserved"]<=6 and z["confirmation"].empty
    seq["budget"]=100
    good=fit(data,req)
    assert good["confirmation_reserved"]<=100
    assert good["schedules"].Reserved.gt(6).all()


def test_economic_plan_uses_independent_four_stratum_validation():
    data,req=decision_setup()
    spec=audit(fit(data,req))
    spec["cases"]=spec["cases"].query("TruthLower < 0")
    z=fit(data,req,audit=spec)
    assert z["confirmation"].empty and z["remaining"].empty
    assert z["decisions"].Decision.eq("hold").all()
    assert z["decisions"].SelectiveRisk.eq("unverified").all()
    with pytest.raises(ValueError):
        fit(data,req,evidence=answer(fit(data,req)),audit=spec)


@pytest.mark.parametrize("n,alpha,expected",[(2,.005,"information"),(2,.05,"stopping"),(6,.005,"joint")])
def test_recheck_dynamic_rules_by_complete_response_traversal(n,alpha,expected):
    data,req=decision_setup(n)
    z=fit(data,req,alpha=alpha)
    assert z["schedules"].Strategy.eq(expected).all()
    plan=z["settings"]["release"]
    for side in ("pass","fail"):
        r=_rule(plan["sequential"],side,plan["max_clearance"])
        def traverse(i,state,x):
            level=r.layers[i]
            q=level.tasks[level.choice[state]]
            steps=np.mean(q.steps,axis=1)
            weights=softmax(np.r_[0.,np.cumsum(r.sign*q.slope*x-steps)])[::r.sign]
            hits=cost=0.
            cap=0
            for y,weight in enumerate(weights):
                a=r.actions[i][state,y]
                win,bill,limit=traverse(i+1,level.index[state,y],x) if a==0 else (float(a==1),0.,0)
                hits+=weight*win
                cost+=weight*bill
                cap=max(cap,limit)
            return hits,q.cost+cost,q.cost+cap
        power,exp1,cap=traverse(0,0,.1)
        risk,exp0,_=traverse(0,0,0.)
        assert risk<=r.crossing<=alpha/6 and r.reserve==cap
        row=z["schedules"].set_index("Person").loc["A" if side=="pass" else "B"]
        assert row.DesignCorrect==pytest.approx(power/2)
        assert row.DesignCost==pytest.approx((exp0+exp1)/2)
        assert _performance(r,-.05,1)[0]<=r.crossing


def test_dynamic_transition_with_different_category_counts_and_uncertain_steps():
    data,req=decision_setup(4)
    seq=req["release"]["sequential"]
    seq["calibration_alpha"]=.001
    seq["rubric"]["completion"]=.95
    b=seq["bank"]
    b["Floor"]=7.
    b["Drift"]=.05
    b["Steps"]=[[(s-.02,s+.02) for s in (t if i!=2 else [-1.,1.])] for i,t in zip(b.Stage,b.Steps)]
    z=fit(data,req,alpha=.05)
    assert len(z["confirmation"])>0
    plan=z["settings"]["release"]
    for side in ("pass","fail"):
        r=_rule(plan["sequential"],side,plan["max_clearance"])
        assert r.crossing<=.049/6
        assert _performance(r,0.,1)[0] <= r.crossing
        assert _performance(r,.05,-1)[0] <= _performance(r,.05)[0]+1.e-12
    after=fit(data,req,alpha=.05,evidence=answer(z))
    assert len(after["confirmation"]) and after["stopping"].query("Trial==2").Response.max()==2
    with pytest.raises(ValueError,match="category"):
        fit(data,req,alpha=.05,evidence=pd.concat([answer(z),answer(after).assign(Response=4)]))


def test_bellman_task_value_matches_two_stage_exhaustive_choices():
    from scipy.special import expit
    from mfrmpy._decision_policy import _grid, _solve
    data,req=decision_setup(2)
    policy=fit(data,req)["settings"]["release"]["sequential"]
    grid=tuple(_grid(policy["rubric"],1,.1,False))
    for price,penalty in ((.005,4.),(.03,2.),(.1,20.)):
        _,levels,stops=_solve(grid,grid[-1].after,1,penalty,price,.92)
        def value(i,state):
            stage=grid[i]
            options=[]
            for q,task in enumerate(stage.tasks):
                future=[]
                for j in stage.position[state,q]:
                    ell=stage.after[j]/32
                    terms=[0.,expit(ell)-penalty*expit(-ell)]
                    if i==0:
                        terms.append(max(value(i+1,j)))
                    future.append(max(terms))
                options.append(.92*(stage.probability[state,q]@future)-price*task.cost)
            return options
        options=value(0,0)
        assert options[levels[0].choice[0]]==pytest.approx(max(options))
        for state,action in zip(levels[0].index[0],stops[0][0]):
            ell=grid[0].after[state]/32
            terms={-1:0.,1:expit(ell)-penalty*expit(-ell),0:max(value(1,state))}
            assert terms[action]==pytest.approx(max(terms.values()))
