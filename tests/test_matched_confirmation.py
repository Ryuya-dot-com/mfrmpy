"""Verify matched ordinal confirmation independently and at the public boundary."""
from itertools import product
import math

import numpy as np
import pandas as pd
import pytest
from scipy.special import softmax

import mfrmpy as mf
from mfrmpy._matched import _conditional, _evidence, _null, _prefix, _tails, _verdict


def settings(permutation=False):
    bank = pd.DataFrame(dict(Stage=range(1,11),Probe=[f"q{i}" for i in range(10)]))
    if not permutation:
        bank["Steps"] = [[-1.2,-.4,.4,1.2]]*10
    return dict(source="field", independent=True, alpha=.005,
                sequential=dict(bank=bank, matched=dict(
                    source="reference", independent=True, levels=5, floor=8., anchors=2, residual=0., by_design=True)))


def run(release,n=0):
    data = pd.DataFrame(dict(Person=list("AB"), Work=list("ab"), Task="X", Rater="R", Score=[0,4]))
    request = dict(person="Person", task="Task", rater="Rater", score="Score",
                   rating_levels=list(range(5)), cut=0., steps={("X","R"):[-1.2,-.4,.4,1.2]},
                   work_effects={0.:1.}, source="pilot", work_ids=["cal"], calibration_alpha=.005,
                   eligible={"a":[],"b":[]}, capacity={}, assume_blind=True, assume_planned=True,
                   assume_calibrated=True, release=release)
    return mf.allocate_double_ratings(data,work="Work",seed=1,n=n,review=request)


def inputs(perm=False):
    request = settings(perm)
    plan = run(request)
    assert plan["confirmation"].empty
    code = plan["schedules"].PolicyID.iat[0]
    probes = request["sequential"]["bank"].Probe
    request["benchmarks"] = pd.DataFrame([
        (q,code,f"ref{i}{q}",2) for q in probes for i in range(2)
    ],columns=["Probe","PolicyID","EvidenceID","Response"])
    rows = []
    for i,x in enumerate([-1.,-.1,.1,1.]*10):
        for q in probes:
            for j,y in enumerate([4 if x>0 else 0,2,2]):
                rows.append((f"P{i}",q,code,x,x,"anchor" if j else "candidate",f"v{i}-{q}-{j}",y))
    request["audit"] = dict(method="matched", width=.1,target=.05,alpha=.05,representative=True,
        cases=pd.DataFrame(rows,columns=["Panel","Probe","PolicyID","TruthLower","TruthUpper",
                                         "Role","EvidenceID","Response"]))
    return request


@pytest.mark.parametrize("perm",[False,True])
@pytest.mark.parametrize("certify",[False,True])
def test_only_release_on_independent_approval(perm,certify):
    spec = inputs(perm)
    if not certify:
        spec.pop("audit")
    z=run(spec)
    if certify:
        assert z["audit"].Qualified.all()
    assert z["benchmark_grades"]==20
    history=[]
    while len(z["confirmation"]):
        d=z["confirmation"]
        history.append(d.assign(EvidenceID=d.Person+d.Probe,Response=d.Person.map({"A":4,"B":0})))
        spec["evidence"]=pd.concat(history,ignore_index=True)
        z=run(spec)
    assert z["decisions"].ConfirmationDecision.tolist()==["pass","fail"]
    assert z["decisions"].Decision.tolist()==(["pass","fail"] if certify else ["hold"]*2)
    assert z["confirmation_spent"]<=20
    spec["benchmarks"].loc[0,"Response"]=1
    with pytest.raises(ValueError,match="BatchID"):
        run(spec)


def test_cut_only_missing_and_contradiction():
    req=inputs()
    cases=req["audit"]["cases"]
    cases.loc[cases.TruthUpper==.1,["TruthLower","TruthUpper"]]=0.
    z=run(req)
    assert not z["audit"].Qualified.all() and z["confirmation"].empty
    assert z["decisions"].Decision.eq("hold").all()
    cases.loc[cases.Role.eq("candidate"),"Response"]=0
    assert "contradicted" in set(run(req)["audit"].LocalCheck)
    req.pop("audit")
    d=run(req)["confirmation"]
    req["evidence"]=d.assign(EvidenceID=d.Person+d.Probe,Response=np.nan)
    z=run(req)
    assert z["confirmation"].empty and z["decisions"].Reason.eq("missing_confirmation").all()
    req["evidence"]["Trial"]=2
    req["evidence"]["Probe"]="q1"
    with pytest.raises(ValueError,match="consecutive"):
        run(req)


@pytest.mark.parametrize("bad",["id","policy","stage","truth","incomplete","roles","duplicate",
                                 "bounds","active","other","missing","unordered","method","raw"])
def test_mixed_protocols_fail_closed(bad):
    req=inputs()
    seq=req["sequential"]
    cases=req["audit"]["cases"]
    if bad=="id":cases.loc[0,"EvidenceID"]="ref0q0"
    if bad=="policy":seq["matched"]["floor"]=6
    if bad=="stage":seq["bank"].loc[1,"Stage"]=1
    if bad=="truth":cases.loc[1,"TruthLower"]=-2.
    if bad=="incomplete":req["audit"]["cases"]=cases.drop(0)
    if bad=="roles":cases.loc[2,"Role"]="candidate"
    if bad=="duplicate":cases.loc[1,"EvidenceID"]=cases.loc[0,"EvidenceID"]
    if bad=="bounds":seq["matched"]["residual"]=-.1
    if bad=="other":seq["rubric"]={}
    if bad=="missing":seq["matched"].pop("residual")
    if bad=="unordered":seq["bank"].at[0,"Steps"]=[1.,0.,2.,3.]
    if bad=="method":req["audit"]["method"]="integrated"
    if bad=="raw":req["benchmarks"].loc[0,"Response"]=6
    with pytest.raises(ValueError):
        run(req,n=int(bad=="active"))


@pytest.mark.parametrize("shift",[-2.,0.,.6,1.])
def test_remove_arbitrary_shift(shift):
    steps=(-1.,.3)
    p=softmax(np.r_[0,np.cumsum(shift-np.array(steps))])
    table=np.zeros((7,3))
    for scores in product(range(3),repeat=3):
        table[sum(scores),scores[0]]+=math.prod(p[s] for s in scores)
    np.testing.assert_allclose(_conditional(steps,2),table/table.sum(1,keepdims=True))


@pytest.mark.parametrize("residual",[0.,.2])
@pytest.mark.parametrize("perm",[True,False])
def test_exact_conditional_error_and_futility(residual,perm):
    steps=() if perm else ((-.5,.5),)*3
    data=np.array(list(product(range(3),repeat=6))).reshape(-1,3,2)
    limit=.18
    p=_null(data,steps,3)
    lo,hi=_tails(p,limit,residual)
    if perm:
        for a,row in zip(data,p):
            samples=[sum(v) for v in product(*a)]
            np.testing.assert_allclose(row,np.bincount(samples,minlength=7)/8.)
    for sign in [-1,1]:
        q=softmax(np.log(np.maximum(p,1.e-290))+sign*residual*np.arange(7),axis=1)
        assert (q*(hi if sign==1 else lo)).sum(1).max()<=limit
    ev,_,w,c=_evidence(p,data[:,:,0].sum(1),np.full(len(p),.8),limit,.05,residual)
    assert np.all(np.isfinite(ev))
    q=softmax(np.log(np.maximum(p,1.e-290))+(.8-residual)*np.arange(7),axis=1)
    assert np.all((q*hi).sum(1)>=c-1.e-12) and np.all((q*lo).sum(1)<=w+1.e-12)
    full=_verdict(data,steps,3,limit,residual)
    for used in range(1,4):
        stop=_prefix(data,used,steps,3,limit,residual)
        np.testing.assert_array_equal(stop[stop!=2],full[stop!=2])


def test_unattainable_permutation_returns_no_tasks():
    request = settings(True)
    request["sequential"]["bank"] = request["sequential"]["bank"].iloc[:4]
    result = run(request)
    assert result["confirmation"].empty
    assert result["decisions"].Reason.eq("confirmation_unreachable").all()


def test_permutation_without_spacings_delays_stop_with_a_residual():
    request = settings(True)
    request["sequential"]["matched"]["residual"] = .1
    code = run(request)["schedules"].PolicyID.iat[0]
    request["benchmarks"] = inputs(True)["benchmarks"].assign(PolicyID=code)
    z = run(request)
    assert len(z["confirmation"]) == 2
    request["evidence"] = z["confirmation"].assign(EvidenceID=["e1","e2"],Response=4)
    assert run(request)["confirmation"].Trial.eq(2).all()


def test_unknown_differential_requires_positive_evidence():
    spec=inputs()
    opt=spec["sequential"]["matched"]
    del opt["by_design"]
    with pytest.raises(ValueError,match="by design"):
        run(spec)
    opt["residual"]=.1
    audit=spec.pop("audit")
    anchors=spec.pop("benchmarks")
    code=run(spec)["schedules"].PolicyID.iat[0]
    spec["benchmarks"]=anchors.assign(PolicyID=code)
    audit["cases"]["PolicyID"]=code
    pairs=pd.DataFrame(dict(PolicyID=code,CandidateID=[f"u{i}" for i in range(400)],
                       AnchorID=[f"s{i}" for i in range(400)],Candidate=[4,0]*200,Anchor=[0,4]*200))
    spec["audit"]=dict(audit,checks=pairs.iloc[:10],cases=pd.DataFrame())
    z=run(spec)
    assert z["confirmation"].empty and z["decisions"].Reason.eq("matched_shift_unverified").all()
    spec["audit"]=dict(audit,checks=pairs)
    z=run(spec)
    assert z["audit"].Qualified.all() and z["audit"].Matching.eq("verified").all()
    assert z["audit"].PairsUsed.eq(268).all()
    spec["audit"]["checks"]=pairs.assign(Candidate=4)
    assert not run(spec)["audit"].Qualified.any()
    spec["audit"]["checks"]=pairs.assign(AnchorID=pairs.CandidateID)
    with pytest.raises(ValueError,match="distinct IDs"):
        run(spec)


def test_equivalence_likelihood_at_boundary():
    from mfrmpy._matched import _pair_logs
    gaps=np.arange(1,6)
    for bound in [.1,.6]:
        for actual in [bound,bound+.1]:
            yes=1/(1+np.exp(-actual*gaps))
            high,low=_pair_logs(gaps,bound)
            e=yes*np.exp(high)+(1-yes)*np.exp(low)
            assert e.max()<=1+1.e-12
            if actual==bound:
                np.testing.assert_allclose(e,1)


def routed(bridge=False):
    req=inputs()
    audit=req.pop("audit")
    anchors=req.pop("benchmarks")
    bank=req["sequential"]["bank"]
    opt=req["sequential"]["matched"]
    del opt["by_design"]
    opt.update(interim=5)
    if bridge:
        opt["bridge_pairs"]=12
    bank["CandidateRoute"]=list("A"*10 if bridge else "ABABA"*2)
    bank["AnchorRoute"]=list("B"*10 if bridge else "BABAA"*2)
    plan=run(req)
    code=plan["schedules"].PolicyID.iat[0]
    assert plan["routing"].equals(bank[["Probe","CandidateRoute","AnchorRoute"]])
    by_probe=bank.set_index("Probe")
    cases=audit["cases"]
    cases["PolicyID"]=code
    cases["Route"]=np.where(cases.Role.eq("candidate"),cases.Probe.map(by_probe.CandidateRoute),
                            cases.Probe.map(by_probe.AnchorRoute))
    req["benchmarks"]=anchors.assign(PolicyID=code,Route=anchors.Probe.map(by_probe.AnchorRoute))
    req["audit"]=audit
    if bridge:
        def pairs(label):
            return pd.DataFrame(dict(PolicyID=code, CandidateRoute="A",AnchorRoute="B",
                 Block=[1]*12+[2]*12,Candidate=[3,1]*12,Anchor=[1,3]*12,
                 CandidateID=[f"{label}u{i}" for i in range(24)],AnchorID=[f"{label}v{i}" for i in range(24)]))
        audit["checks"]=pd.concat([pairs(p).assign(Panel=p) for p in cases.Panel.unique()],ignore_index=True)
        req["bridges"]=pairs("live")
    return req


@pytest.mark.parametrize("bridge",[False,True])
def test_routing_and_first_stop(bridge):
    req=routed(bridge)
    if bridge:
        pairs=req.pop("bridges")
        z=run(req)
        assert z["confirmation"].empty and z["decisions"].Reason.eq("matched_pairs_pending").all()
        req["bridges"]=pairs
    z=run(req)
    assert z["audit"].Qualified.all()
    assert z["bridge_pairs"]==(24 if bridge else 0)
    assert z["audit"].Matching.eq("conditioned_pairs" if bridge else "crossed").all()
    waves=[]
    while len(z["confirmation"]):
        live=z["confirmation"]
        waves.append(live.assign(EvidenceID=live.Person+live.Probe,Response=live.Person.map({"A":4,"B":2})))
        req["evidence"]=pd.concat(waves,ignore_index=True)
        z=run(req)
    assert z["decisions"].TrialsUsed.iloc[1]<=5
    assert z["decisions"].Decision.tolist()==["pass","hold"]
    req["evidence"].loc[0,"Route"]="B"
    with pytest.raises(ValueError,match="route"):
        run(req)


def test_first_block_validation_is_conservative():
    req=routed()
    cases=req["audit"]["cases"]
    full=run(req)["audit"]
    req["audit"]["cases"]=cases[cases.Probe.isin([f"q{i}" for i in range(5)])]
    short=run(req)["audit"]
    assert (short.CasesUsed>=full.CasesUsed).all()
    req["audit"]["cases"]=cases.drop(cases.index[cases.Probe=="q7"])
    with pytest.raises(ValueError):
        run(req)


@pytest.mark.parametrize("bad",["role","same","late","both","check","probe","missing","old","zeros",
                                "reused","size","grade","blocks","control","panel"])
def test_invalid_routes(bad):
    req=routed(bad in {"reused","size","grade","blocks","control","panel"})
    bank=req["sequential"]["bank"]
    opt=req["sequential"]["matched"]
    if bad=="role":req["audit"]["cases"].loc[0,"Route"]="B"
    if bad=="same":bank.loc[5:,"AnchorRoute"]=bank.CandidateRoute
    if bad=="late":opt["interim"]=10
    if bad=="both":opt["by_design"]=True
    if bad=="check":req["audit"]["checks"]=pd.DataFrame()
    if bad=="probe":req["benchmarks"].loc[0,"Route"]="A"
    if bad=="missing":bank.pop("Steps")
    if bad=="old":opt["interim"]=4
    if bad=="zeros":opt["bridge_pairs"]=0
    if bad=="reused":req["bridges"].loc[0,"AnchorID"]=req["audit"]["checks"].CandidateID.iat[1]
    if bad=="size":req["bridges"]=req["bridges"].iloc[1:]
    if bad=="grade":req["bridges"].loc[0,"Anchor"]=5
    if bad=="blocks":req["bridges"].loc[0,"Block"]=2
    if bad=="control":req["audit"]["checks"].loc[0,"CandidateRoute"]="B"
    if bad=="panel":req["audit"].pop("checks")
    with pytest.raises(ValueError):
        run(req)


@pytest.mark.parametrize("bridge",[False,True])
def test_conditional_channel_law_by_enumeration(bridge):
    from mfrmpy._matched_path import _condition
    steps=[(-1.,.4),(-.6,.3),(-.1,.7)]
    a=np.array([[[2,1],[1,2],[0,2]]])
    pairs=np.array([[[2,0],[0,1]]]) if bridge else None
    codes=[1,1,1] if bridge else [1,-1,0]
    actual=_condition(a,steps,3,codes,pairs)[0]
    for beta in [-1.3,.8]:
        counts=np.zeros(7)
        for row in product(range(3),repeat=6):
            z=np.array(row).reshape(3,2)
            if not np.array_equal(z.sum(1),a[0].sum(1)):
                continue
            for hi in (product([0,2],[0,1]) if bridge else [()]):
                if bridge:
                    if z[:,0].sum()+sum(hi)!=5:continue
                elif z[0,0]+z[1,1]!=4:continue
                log=beta*sum(hi)
                for i,(u,v) in enumerate(z):
                    log+=(u+v)*(.7-i)-sum(steps[i][:u])-sum(steps[i][:v])
                    log+=beta*(u if codes[i]==1 else v if codes[i]==-1 else u+v)
                counts[z[:,0].sum()]+=np.exp(log)
        np.testing.assert_allclose(counts/counts.sum(),actual)


@pytest.mark.parametrize("bridge",[False,True])
def test_stopping_paths_and_one_tail_budget(bridge):
    from mfrmpy._matched_path import _stop,_block,_power,_short,_bounds
    grades=np.array(list(product(range(3),repeat=8))).reshape(-1,4,2)
    routes=[1,1,1,1] if bridge else [1,-1,1,-1]
    policy=dict(interim=2,levels=3,route_codes=routes,steps=[(-.2,.3)]*4,residual=.1)
    pairs=np.tile([[[[2,1],[0,2]],[[0,2],[2,0]]]],(len(grades),1,1,1)) if bridge else None
    limit=.09
    full=_stop(policy,grades,pairs,limit,4)
    for j in range(1,4):
        z=_stop(policy,grades,pairs,limit,j)
        np.testing.assert_array_equal(z[z!=2],full[z!=2])
    p=_block(policy,grades,pairs)
    q=_block(policy,grades,pairs,True)
    for s in [1,-1]:
        assert _power(p[:,::s],q[:,::s],.1,limit,.1).max()<=limit
    distance=np.full(len(p),.7)
    short=_short(p,grades[:,:2,0].sum(1),distance,limit,.05,.1)
    complete=_bounds(p,q,grades[:,:,0].sum(1),distance,limit,.05,.1)
    assert np.all(short[0]<=complete[0]+1.e-12)


def local_slope(opt, crossed=True, bridge=False, pairs=0):
    spec=routed(bridge) if crossed else inputs()
    cases=spec.pop("audit")
    anchors=spec.pop("benchmarks")
    controls=spec.pop("bridges",None)
    spec["sequential"]["matched"]["floor"]=opt
    code=run(spec)["schedules"].PolicyID.iat[0]
    cases["cases"]["PolicyID"]=code
    if controls is not None:
        spec["bridges"]=controls.assign(PolicyID=code)
        cases["checks"]["PolicyID"]=code
    if pairs:
        cases["standards"]=pd.DataFrame([
            (code,f"q{i%10}",f"h{i}",f"l{i}",4,0,.3,.3) for i in range(pairs)
        ],columns="PolicyID Probe HighID LowID High Low DistanceLower DistanceUpper".split())
    return dict(spec, audit=cases, benchmarks=anchors.assign(PolicyID=code))


@pytest.mark.parametrize("crossed,bridge",[(True,False),(False,False),(True,True)])
def test_shared_local_slope_and_audit(crossed,bridge):
    req=local_slope(dict(spread=0.,reference_alpha=.005),crossed,bridge)
    z=run(req)
    t=z["audit"]
    assert t.SlopeLower.min()>0 and t.Qualified.all()
    np.testing.assert_allclose(t.SlopeAlpha+t.RiskAlpha+t.ReferenceAlpha,.05)
    assert t.SlopePanels.eq(40).all()
    assert t.JointP.min()>=.014
    assert len(z["confirmation"])==2
    if not bridge:
        cases=req["audit"]["cases"]
        req["audit"]["cases"]=cases[cases.Probe.isin([f"q{i}" for i in range(5)])]
        if crossed:
            assert run(req)["slope"].Components.iat[0]==40
        else:
            with pytest.raises(ValueError):
                run(req)


def test_external_is_a_forecast_only():
    opt=dict(spread=0.,external=dict(source="elsewhere",estimate=12.,se=1.,loss=1.))
    req=local_slope(opt,pairs=60)
    audit=req["audit"]
    audit["cases"]=pd.DataFrame()
    z=run(req)
    assert z["slope"].ExternalTarget.iat[0]==pytest.approx(9.355)
    assert z["slope"].Lower.iat[0]>0
    assert z["confirmation"].empty and not z["audit"].Qualified.any()
    audit["standards"]=audit["standards"].assign(High=0,Low=4)
    z=run(req)
    assert z["slope"].TransferCheck.iat[0]=="contradicted"
    assert z["slope"].Upper.iat[0]==0.
    del audit["standards"]
    z=run(req)
    assert z["audit"].SlopeLower.eq(0.).all()
    assert z["decisions"].Reason.eq("slope_unverified").all()
    assert z["slope"].TransferCheck.iat[0]=="unresolved"


def test_weakest_probe_missing_and_bounded_spread():
    req=local_slope({},pairs=300)
    z=run(req)
    assert len(z["slope"])==10 and z["audit"].SlopeLower.min()==z["slope"].Lower.min()>0
    pairs=req["audit"]["standards"]
    req["audit"]["standards"]=pairs[pairs.Probe!="q2"]
    z=run(req)
    assert z["slope"].query('Probe=="q2"').Lower.iat[0]==0.
    assert z["confirmation"].empty
    def lower(spread):
        return run(local_slope(dict(spread=spread,panels=False),pairs=60))["slope"].Lower.iat[0]
    assert lower(0.)==lower(2.)+2.


@pytest.mark.parametrize("bad",["fake","negative","same","uncertain","alpha","permutation","key",
                                 "stale","probe","id","overlap","distance","grade","fixed","panels"])
def test_bad_local_calibration(bad):
    spec=local_slope(dict(spread=0.),pairs=8)
    opt=spec["sequential"]["matched"]
    table=spec["audit"]["standards"]
    if bad=="fake":opt["floor"]["external"]=12
    if bad=="negative":opt["floor"]["spread"]=-1
    if bad=="same":opt["floor"]["external"]=dict(source="reference",estimate=8.,se=.1,loss=2.)
    if bad=="uncertain":opt["floor"]["external"]=dict(source="lab",estimate=8.,se=np.nan,loss=2.)
    if bad=="alpha":opt["floor"]["reference_alpha"]=.05
    if bad=="permutation":spec["sequential"]["bank"].pop("Steps")
    if bad=="key":opt["floor"]["se"]=0.
    if bad=="stale":table.loc[0,"PolicyID"]="old"
    if bad=="probe":table.loc[0,"Probe"]="other"
    if bad=="id":table.loc[1,"HighID"]=table.LowID.iat[0]
    if bad=="overlap":table.loc[1,"HighID"]=spec["audit"]["cases"].EvidenceID.iat[0]
    if bad=="distance":table.loc[1,"DistanceUpper"]=.15
    if bad=="grade":table.loc[1,"Low"]=5
    if bad=="fixed":
        spec=inputs()
        spec["audit"]["standards"]=table
    if bad=="panels":opt["floor"]=dict(panels=True)
    with pytest.raises(ValueError):
        run(spec)


def test_local_slope_likelihood_bound_and_grid():
    from mfrmpy._slope import _gain,_invert
    law=_conditional((-.7,.3),1)[2]
    x=np.arange(3)
    for shift in [-1.,0.,2.]:
        factors=np.exp(_gain(np.log(law),x,shift,.8))
        assert np.isclose(softmax(np.log(law)+shift*x)@factors,1.)
        assert softmax(np.log(law)+(shift-.1)*x)@factors<1.
    assert _invert(lambda b: 5.8-b,np.exp(-1.))==4.75
    assert _invert(lambda b: -1.,.01)==0.
    assert _invert(lambda b: 10.,.01)==100.


def test_crossed_unequal_slopes_are_bounded_after_conditioning():
    from mfrmpy._slope import _gain
    from mfrmpy._matched_path import _condition
    # Hold four task sums at 2. Enumerate the remaining candidate grades.
    scores=np.array(list(product(range(3),repeat=4)))
    steps=[(-.6,.6),(-1.,.8),(-.5,1.),(-.3,.4)]
    route=np.array([1,-1,1,0])
    data=np.stack([scores,2-scores],axis=2)
    null=_condition(data,steps,3,route.tolist())
    base=np.ones(len(data))
    for j,step in enumerate(steps):
        mass=np.exp(np.r_[0.,-np.cumsum(step)])
        base*=mass[scores[:,j]]*mass[2-scores[:,j]]
    total=scores.sum(1)
    diff=scores@route
    for effects in product([.5,.9],repeat=4):
        law=base*np.exp(scores@effects+.6*diff)
        for d in np.unique(diff):
            idx=diff==d
            with np.errstate(divide="ignore"):
                log=np.log(null[idx][0])
            for edge,step in [(.5,-.6),(.9,.6)]:
                factor=np.exp(_gain(log,total[idx],edge,step))
                assert law[idx]@factor/law[idx].sum()<=1.+1.e-12


def test_adaptive_wave_and_protected_lower():
    req=local_slope(dict(adaptive=dict(pairs=83)),pairs=40)
    audit=req["audit"]
    cases=audit["cases"]
    audit["cases"]=pd.DataFrame()
    table=audit.pop("standards")
    start=run(req)
    assert start["slope"].NextPairs.eq(4).all()
    assert start["slope"].Lower.eq(0.).all()
    table.loc[table.Probe.eq("q0"),["High","Low"]]=[2,2]
    audit["standards"]=table
    result=run(req)
    slope=result["slope"]
    assert slope.NextPairs.iat[0]>4 and slope.NextPairs.sum()==40
    assert slope.NextDistance.iat[0]>slope.NextDistance.iat[1]
    assert slope.Calibration.eq("collect").all() and result["confirmation"].empty
    assert slope.Lower.iat[0]==0
    weak=slope.Prediction.iat[0]
    audit["standards"]=table.assign(High=2,Low=2)
    assert run(req)["slope"].Prediction.iat[0]<weak
    audit["standards"]=table.iloc[:-1]
    with pytest.raises(ValueError,match="complete waves"):
        run(req)
    audit.update(standards=table,cases=cases)
    with pytest.raises(ValueError,match="Complete adaptive"):
        run(req)
    audit["cases"]=pd.DataFrame()
    for size in (40,3):
        assert slope.NextPairs.sum()==size
        new=table.set_index("Probe",drop=False).groupby(level=0).head(1)
        new=new.loc[np.repeat(slope.Probe,slope.NextPairs)].reset_index(drop=True)
        ids=range(len(table),len(table)+size)
        new["HighID"]=[f"h{i}" for i in ids]
        new["LowID"]=[f"l{i}" for i in ids]
        table=pd.concat([table,new],ignore_index=True)
        audit["standards"]=table
        slope=run(req)["slope"]
    assert slope.Calibration.eq("budget").all() and slope.NextPairs.sum()==0
    assert slope.Components.sum()==83
    assert slope.Lower.iat[0]==0 and slope.Lower.iat[1]>0
    audit["cases"]=cases
    z=run(req)
    assert z["audit"].SlopeLower.eq(0.).all()
    assert z["audit"].MeanSlopeLower.gt(0.).all()
    assert z["slope"].equals(slope)


@pytest.mark.parametrize("crossed,bridge",[(True,False),(False,False),(True,True)])
def test_adaptive_goal_and_local_release(crossed,bridge):
    req=local_slope(dict(adaptive=dict(pairs=400,goal=1.)),crossed,bridge,pairs=120)
    audit=req["audit"]
    table=audit.pop("standards")
    for i in [40,80,120]:
        audit["standards"]=table.iloc[:i]
        try:
            z=run(req)
            break
        except ValueError as err:
            assert "Complete adaptive" in str(err)
    assert z["slope"].Calibration.eq("goal").all()
    assert z["audit"].SlopePanels.eq(0).all()
    # The calibration goal alone must not override missing risk evidence.
    assert z["audit"].Qualified.tolist()==[True,not bridge,not bridge,True]
    assert len(z["confirmation"])==(0 if bridge else 2)
    audit["standards"]=pd.concat([table.iloc[:i],table.iloc[-1:].assign(HighID="extra",LowID="extra2")])
    with pytest.raises(ValueError,match="complete waves"):
        run(req)


@pytest.mark.parametrize("opt",[{},{"pairs":9},{"pairs":True},{"pairs":80,"goal":0},
                                {"pairs":100,"goal":np.inf},{"pairs":100,"share":False},10])
def test_adaptive_requires_budget_and_known_options(opt):
    with pytest.raises(ValueError):
        local_slope(dict(adaptive=opt))
    with pytest.raises(ValueError):
        local_slope(dict(adaptive=dict(pairs=100),spread=0.))


def test_adaptive_futility():
    req=local_slope(dict(adaptive=dict(pairs=120,goal=4.)),pairs=80)
    req["audit"].update(cases=pd.DataFrame(),standards=req["audit"]["standards"].assign(High=0,Low=4))
    z=run(req)
    assert z["slope"].Calibration.eq("futile").all()
    assert z["decisions"].Action.eq("review_confirmation_design").all()
    assert z["slope"].Lower.eq(0.).all()
    assert z["confirmation"].empty


@pytest.mark.parametrize("sign",[-1,1])
@pytest.mark.parametrize("length",[4,8])
def test_vector_constant_reproduces_scalar(sign,length):
    from mfrmpy._matched_path import _vector_bounds,_audit_path
    cfg=dict(interim=4,levels=3,steps=[(-.7,.7)]*8,route_codes=[1,-1,0,0]*2,
             residual=.1,tilt_cap=4.)
    g=np.random.default_rng(2363)
    a=g.integers(0,3,(10,length,3))
    v=_vector_bounds(cfg,a,None,sign,np.full((len(a),8),.8),.01,.05)
    scalar=np.array([_audit_path(y,cfg,None,sign,.8,.01,.05) for y in a])
    np.testing.assert_allclose(v,scalar[:,:,0].T,atol=2.e-14)
    change=np.tile([0,.5,0,.3,1,0,1,0],(len(a),1))
    r=_vector_bounds(cfg,a,None,sign,.8+change,.01,.05)
    assert (r[2]<=v[2]+1.e-13).all() and (r[3]>=v[3]-1.e-13).all()


def test_heterogeneous_crossed_totals_by_enumeration():
    from mfrmpy._matched_path import _condition
    scores=np.array(list(product(range(3),repeat=4)))
    steps=[(-.6,.6),(-1.,.8),(-.5,1.),(-.3,.4)]
    route=np.array([1,-1,1,0])
    data=np.stack([scores,2-scores],axis=2)
    base=np.ones(len(data))
    for j,step in enumerate(steps):
        mass=np.exp(np.r_[0.,-np.cumsum(step)])
        base*=mass[scores[:,j]]*mass[2-scores[:,j]]
    total=scores.sum(1)
    diff=scores@route
    for effects in product([-.8,.1,.9],repeat=4):
        model=_condition(data,steps,3,route.tolist(),shifts=np.tile(effects,(len(data),1)))
        weights=base*np.exp(scores@effects+.6*diff)
        for d in np.unique(diff):
            idx=diff==d
            law=np.bincount(total[idx],weights=weights[idx],minlength=9)
            np.testing.assert_allclose(model[idx][0],law/law.sum(),atol=1.e-14)


def test_adaptive_requires_calibration_even_with_live_anchors():
    req=local_slope(dict(adaptive=dict(pairs=40)))
    del req["audit"]
    z=run(req)
    assert z["decisions"].Decision.eq("hold").all()
    assert z["decisions"].Action.eq("calibrate_locally").all()
    assert z["confirmation"].empty


def test_model_veto_on_repeated_interior_scores():
    req=local_slope(dict(adaptive=dict(pairs=80)),pairs=80)
    cases=req["audit"]["cases"]
    for t,y in ((-.1,1),(.1,3)):
        idx=cases.Role.eq("candidate") & cases.TruthLower.eq(t)
        cases.loc[idx,"Response"]=y
    z=run(req)
    a=z["audit"]
    assert a.RepeatLogEvidence.min()>=math.log(100)
    assert a.ModelCheck.eq("contradicted").all()
    assert not a.Qualified.any() and z["confirmation"].empty
    assert z["decisions"].Reason.eq("validation_model_conflict").all()


def test_prediction_residual_screen_can_only_veto():
    from mfrmpy._matched_path import _screen
    v=np.array([0.,2.,0.])
    assert not _screen(v,v)[-1]
    assert _screen(v+[3,0,0],v+[3,0,0])[-1]
    assert _screen(v+[3,0,0],v-[3,0,0])[-1]
    assert not _screen(v-[3,0,0],v+[3,0,0])[-1]


def field_plan():
    spec = settings()
    opt = spec["sequential"]["matched"]
    del opt["by_design"]
    opt.update(interim=4, floor={}, field=dict(epoch="site",pairs=30,ratio_spread=.05))
    bank = spec["sequential"]["bank"]
    bank["Reference"] = 8.
    bank["Unit"] = "unit-"+bank.Probe
    bank["Route"] = ["A","B"]*5
    bank.loc[10] = dict(bank.iloc[0],Stage=11,Probe="repeat")
    return spec


def test_field_registration_and_separate_calibration():
    spec = field_plan()
    opt = spec["sequential"]["matched"]
    result = run(spec)
    assert result["units"].Representative.iat[-1]=="q0"
    assert result["units"].Selected.sum()==10
    assert result["routing"].Key.tolist()==["up","down"]*5
    assert result["confirmation"].empty
    opt["interim"] = 5
    with pytest.raises(ValueError,match="even"):
        run(spec)
    opt.update(interim=4,field=dict(epoch="site"))
    with pytest.raises(ValueError,match="adaptive"):
        run(spec)
    opt["floor"] = dict(adaptive=dict(pairs=80))
    spec["audit"] = dict(method="matched",representative=True,width=.1,alpha=.05,target=.05,cases=pd.DataFrame())
    z = run(spec)
    assert z["slope"].NextPairs.sum()==40
    assert z["audit"].ScreenNeeded.sum()==12
    assert not z["audit"].Ready.any()


def field_records():
    spec = field_plan()
    z = run(spec)
    route = z["routing"].assign(PolicyID=z["schedules"].PolicyID.iat[0])
    raw = np.where(route.Key=="up",4,0)
    pairs = pd.concat([route.assign(High=raw,Low=4-raw,DistanceLower=.3,DistanceUpper=.3)]*3,
                      ignore_index=True)
    pairs["HighID"] = "high"+pairs.index.astype(str)
    pairs["LowID"] = "low"+pairs.index.astype(str)
    data = inputs()
    def join(frame):
        f = frame.drop(columns="PolicyID").merge(route,on="Probe",how="left")
        return f.assign(Origin="source-"+f.EvidenceID)
    spec["benchmarks"] = join(data["benchmarks"])
    audit = spec["audit"] = data["audit"]
    f = audit["cases"] = join(audit["cases"])
    idx = f.Probe.eq("q0") & f.Role.eq("candidate") & f.TruthLower.abs().lt(1.)
    f.loc[idx,"Response"] = np.where(f.loc[idx,"Response"]==0,1,3)
    f["Response"] = np.where(f.Key=="up",f.Response,4-f.Response)
    audit["standards"] = pairs
    return spec


@pytest.mark.parametrize("column",["Unit","Route","Epoch","Key","Origin","EvidenceID"])
def test_field_rejects_wrong_assignment_and_reuse(column):
    spec = field_records()
    spec["benchmarks"].loc[0,column] = "high0"
    with pytest.raises(ValueError):
        run(spec)


def test_field_requires_exact_order_and_complete_checks():
    spec = field_records()
    audit = spec["audit"]
    pairs = audit["standards"]
    audit["standards"] = pairs.iloc[::-1]
    with pytest.raises(ValueError,match="cycling"):
        run(spec)
    audit["standards"] = pairs
    audit["cases"] = audit["cases"].iloc[:-3]
    with pytest.raises(ValueError,match="every independent unit"):
        run(spec)


def test_field_unmasks_controls_only_at_close():
    spec = field_records()
    z = run(spec)
    assert z["audit"].Qualified.all()
    assert z["audit"].ScreenCases.sum()==12
    assert z["audit"].FieldStatus.eq("awaiting_roster").all()
    events = []
    while not z["confirmation"].empty:
        d = z["confirmation"]
        assert z["decisions"].Decision.eq("hold").all()
        events.append(d.assign(Origin="work-"+d.Person+d.Probe,EvidenceID=d.Person+d.Probe,
                               Response=np.where(d.Key=="up",4,0)))
        spec["evidence"] = pd.concat(events,ignore_index=True)
        z = run(spec)
    assert z["decisions"].Decision.eq("hold").all()
    assert z["audit"].NextLivePairs.eq(10).all()
    pairs = spec["audit"]["standards"]
    pair = pairs.assign(DistanceLower=.10,DistanceUpper=.10,HighID="s"+pairs.HighID,LowID="s"+pairs.LowID,CloseID=z["audit"].CloseID.iat[0])
    spec["sentinels"] = pair.iloc[:10]
    good = run(spec)
    assert good["audit"].Ready.all() and good["decisions"].Decision.eq("pass").all()
    spec["sentinels"] = pair.iloc[:10].assign(High=pair.Low,Low=pair.High)
    bad = run(spec)
    assert bad["audit"].FieldStatus.eq("decline").all() and bad["decisions"].Decision.eq("hold").all()
    spec["sentinels"] = pair.assign(High=0,Low=0)
    assert run(spec)["audit"].FieldStatus.eq("unresolved").all()
    spec["sentinels"] = pair
    with pytest.raises(ValueError,match="first live"):
        run(spec)
    spec["sentinels"] = pair.iloc[:10]
    first = spec["evidence"].iloc[:1].assign(Response=np.nan)
    with pytest.raises(ValueError,match="missing field"):
        run(dict(spec,evidence=first))
    spec["evidence"].loc[0,"Origin"] = "other"
    with pytest.raises(ValueError,match="CloseID"):
        run(spec)


def test_field_direction_and_bounds_by_enumeration():
    from mfrmpy._field import _flat
    from mfrmpy._matched_path import _stop,_vector_bounds
    policy = dict(interim=2,steps=[(-.4,.4)]*4,levels=3,residual=0.,route_codes=[],field={},tilt_cap=100.)
    y = np.array(list(product(range(3),repeat=4)))
    a = np.stack([y,2-y],axis=2)
    full = _stop(policy,a,None,.09,4)
    flat = _flat(a,policy)
    assert not full[flat].any()
    for j in (1,2,3):
        early = _stop(policy,a,None,.09,j)
        np.testing.assert_equal(early[early!=2],full[early!=2])
    d = np.array([.4,.7,.1,1.])
    base = np.array([0.,.8,0.])[y].sum(1)
    for sign in (-1,1):
        mass = softmax(base+sign*y@d)
        _,_,w,c = _vector_bounds(policy,a,None,sign,np.tile(d,(len(y),1)),.09,.05)
        np.testing.assert_allclose(w,mass[full==-sign].sum(),atol=2.e-12)
        np.testing.assert_allclose(c[~flat],mass[full==sign].sum(),atol=2.e-12)
        assert not c[flat].any()


def archived_records(adaptive=False):
    spec = field_records()
    audit = spec["audit"]
    opt = spec["sequential"]["matched"]
    if adaptive:
        opt.update(field={"epoch":"site"},floor={"adaptive":{"pairs":30}})
    sources, pairs, panels = [], [], []
    for school,year in product(("X","Y"),(2023,2024)):
        label = f"{school}-{year}"
        code = f"old-{label}"
        sources.append(dict(School=school,Year=year,Epoch=label,PolicyID=code,RatioLoss=.05,MarginRatio=1.5))
        pair = audit["standards"].iloc[:10]
        pairs.append(pair.assign(Epoch=label,PolicyID=code,HighID=label+pair.HighID,LowID=label+pair.LowID))
        v = audit["cases"].iloc[:120]
        panels.append(v.assign(Epoch=label,PolicyID=code,Panel=label+v.Panel,
                               EvidenceID=label+v.EvidenceID,Origin=label+v.Origin))
    opt["field"]["history"] = dict(school="X",year=2025,independent=True,alpha=.003,
        sources=pd.DataFrame(sources),standards=pd.concat(pairs,ignore_index=True),
        cases=pd.concat(panels,ignore_index=True))
    reg = run(dict(source=spec["source"],alpha=spec["alpha"],independent=True,sequential=spec["sequential"]))
    code = reg["schedules"].PolicyID.iat[0]
    for data in (audit["standards"],audit["cases"],spec["benchmarks"]):
        data["PolicyID"] = code
    return spec


@pytest.mark.parametrize("adaptive",[True,False])
def test_archives_never_replace_local_evidence(adaptive):
    spec = archived_records(adaptive)
    z = run(spec)
    table = z["audit"]
    assert z["history"].Panels.sum()==16 and z["history"].Pairs.sum()==40
    assert z["slope"].Components.sum()==30
    assert (z["slope"].Lower>=z["slope"].LocalLower).all()
    np.testing.assert_allclose(table.HistoryAlpha+table.SlopeAlpha+table.RiskAlpha,.05)
    np.testing.assert_allclose(table.LocalLog+table.HistoryLog,table.LogEvidence)
    assert (table.HistoryLog<=table.RequiredLog-math.log(2)+1.e-12).all()
    assert not table.Ready.any()
    spec["audit"]["cases"] = pd.DataFrame()
    z = run(spec)
    assert not z["audit"].RiskPassed.any() and z["confirmation"].empty
    del spec["audit"]["standards"]
    z = run(spec)
    assert z["slope"].Lower.eq(0).all() and z["confirmation"].empty


def test_screen_supplement_is_separate_from_risk():
    spec = archived_records()
    a = spec["audit"]
    all_cases = a["cases"]
    a["cases"] = all_cases[all_cases.Panel.isin([f"P{i}" for i in range(4)])]
    z = run(spec)
    assert z["audit"].RiskPassed.all() and not z["audit"].Qualified.all()
    assert z["decisions"].Action.eq("collect_screens").all()
    extra = all_cases[all_cases.Panel.isin([f"P{i}" for i in range(4,24)]) & all_cases.TruthLower.abs().eq(.1)]
    a["screens"] = extra.groupby(["Panel","Probe","Role"]).head(1)
    checked = run(spec)
    assert checked["audit"].ScreenNeeded.sum()==0
    assert checked["audit"].ScreenCases.sum()==12
    np.testing.assert_equal(checked["audit"].LogEvidence.to_numpy(),z["audit"].LogEvidence.to_numpy())
    a["screens"] = extra
    with pytest.raises(ValueError,match="anchors"):
        run(spec)


@pytest.mark.parametrize("bad",["future","same","loss","margin","reuse","route","id","alpha","uses","unlocked"])
def test_history_checks_against_archive_and_current_records(bad):
    spec = archived_records()
    h = spec["sequential"]["matched"]["field"]["history"]
    if bad=="future": h["sources"].loc[0,"Year"]=2025
    if bad=="same": h["sources"].loc[0,"Epoch"]="site"
    if bad=="loss": h["sources"].loc[0,"RatioLoss"]=-.1
    if bad=="margin": h["sources"].loc[0,"MarginRatio"]=.9
    if bad=="reuse": h["cases"].loc[0,"Origin"]=spec["audit"]["standards"].HighID.iat[0]
    if bad=="route": h["cases"].loc[0,"Route"]="wrong"
    if bad=="id": h["standards"].loc[0,"PolicyID"]="other"
    if bad=="alpha": h["alpha"]=.05
    if bad=="uses": h["uses"]=0
    if bad=="unlocked": h["independent"]=False
    with pytest.raises(ValueError):
        run(spec)


def test_history_is_locked_and_repeated_uses_spend_alpha():
    spec = archived_records()
    h = spec["sequential"]["matched"]["field"]["history"]
    h["uses"] = 3
    with pytest.raises(ValueError,match="PolicyID"):
        run(spec)
    reg = run({k:spec[k] for k in ("source","alpha","independent","sequential")})
    for frame in (spec["benchmarks"],spec["audit"]["standards"],spec["audit"]["cases"]):
        frame["PolicyID"] = reg["schedules"].PolicyID.iat[0]
    a = run(spec)["audit"]
    np.testing.assert_allclose((a.HistoryAlpha+a.SlopeAlpha+a.RiskAlpha)*a.PlannedUses,.05)
    h["cases"].loc[0,"Response"]=2
    with pytest.raises(ValueError,match="PolicyID"):
        run(spec)


def test_leave_out_school_or_year_and_transfer_direction():
    from mfrmpy._history import _credit,_deletions,_transport
    masks = _deletions(["A","A","B","B"],[1,2,1,2])
    logs = np.array([[100.,100.,0.,0.],[100.,0.,100.,0.],[1.,2.,3.,4.]])
    np.testing.assert_allclose(_credit(logs,masks,.01),[0.,0.,math.log((1+math.exp(3))/2)])
    # Enumerate a two-point distribution at the target risk boundary.
    # The source overrepresents cases with high correct mass by a factor of four.
    w = np.array([.001,0.])
    c = np.array([0.,.019])
    p = np.array([.2,.8])
    assert p@np.exp(_transport(w,c,4.,.002,.05))==pytest.approx(1.)
    assert p@np.exp(_transport(w,c,1.,.002,.05))>1.


def linked_records(strong=True,spread=.05):
    spec = archived_records()
    opt = spec["sequential"]["matched"]
    archive = opt["field"]["history"]
    del archive["cases"]
    archive["link_spread"] = spread
    archive["sources"]["RatioLoss"] = .55
    reg = run({k:v for k,v in spec.items() if k in ("source","independent","alpha","sequential")})
    code = reg["schedules"].PolicyID.iat[0]
    audit = spec["audit"]
    for data in (audit["standards"],audit["cases"],spec["benchmarks"]):
        data["PolicyID"] = code
    old = []
    for r in archive["sources"].itertuples():
        f = audit["standards"].assign(Epoch=r.Epoch,PolicyID=r.PolicyID,TargetID=code)
        f["High"] = f["Low"] = 2
        if not strong and not old:
            f[["High","Low"]] = audit["standards"][["High","Low"]]
        old.append(f)
    audit["links"] = pd.concat(old,ignore_index=True)
    return spec


def test_linked_standards_only_admit_a_joint_claim():
    spec = linked_records()
    z = run(spec)
    assert len(z["link_plan"])==120 and z["history"].LinkPairs.eq(30).all()
    assert z["audit"].LinkStatus.eq("verified").all()
    assert z["audit"].HistoryLog.eq(0).all() and z["slope"].Components.sum()==30
    z = run(linked_records(False))
    assert z["audit"].LinkStatus.eq("local_only").all()
    assert (z["history"].LinkP>.003).sum()==1
    np.testing.assert_equal(z["slope"].LocalLower.to_numpy(),z["slope"].Lower.to_numpy())
    assert run(linked_records(spread=None))["audit"].LinkStatus.eq("verified").all()


def test_linked_standards_require_full_plan_before_cases():
    spec = linked_records()
    del spec["audit"]["links"]
    with pytest.raises(ValueError,match="common standard"):
        run(spec)
    spec["audit"]["cases"] = pd.DataFrame()
    del spec["benchmarks"]
    p = run(spec)
    assert p["audit"].LinkStatus.eq("pending").all()
    assert p["decisions"].Action.eq("compare_common_standards").all()
    assert not p["audit"].Ready.any()


@pytest.mark.parametrize("column",["Probe","HighID","LowID","Epoch","TargetID","PolicyID","Key","Route",
                                   "DistanceUpper","High","rows","alpha","panels","spread"])
def test_linked_standards_reject_bad_input(column):
    spec = linked_records()
    a = spec["audit"]
    h = spec["sequential"]["matched"]["field"]["history"]
    if column=="rows":
        a["links"] = a["links"].iloc[1:]
    elif column=="alpha":
        h["alpha"] = 0.
    elif column=="panels":
        h["cases"] = archived_records()["sequential"]["matched"]["field"]["history"]["cases"]
    elif column=="spread":
        h["link_spread"] = -1.
    elif column in ("High","DistanceUpper"):
        a["links"].loc[0,column] = 10
    else:
        a["links"].loc[0,column] = "other"
    with pytest.raises(ValueError):
        run(spec)


def test_conditional_link_tail_against_direct_enumeration():
    from mfrmpy._links import _test
    steps=(-.7,.3)
    law = _conditional(steps,1)[None]
    ref = np.array([2.])
    old = np.array([[2,0],[0,2]])
    new = np.array([[1,1],[2,0]])
    near = np.array([.3,.5])
    # Enumerate the eight raw ratings. Common locations and the target
    # slope drop out after fixing the two pair sums and each high total.
    w = []
    for i,j in product(range(3),repeat=2):
        if 3-i>2:
            continue
        y=np.array([[i,2-i,3-i,i-1],[j,2-j,2-j,j]])
        base=np.r_[0.,-np.cumsum(steps)][y]
        eta=near[:,None]*np.array([1.4,-1.4,.9,-.9])+np.array([.6,.6,-.2,-.2])
        w.append((i+j,np.exp((base+eta*y).sum())))
    expected=sum(v for k,v in w if k<=2)/sum(v for _,v in w)
    p=_test(old,new,law,ref,near,.55,.05,0.)
    assert p==pytest.approx(expected,abs=1.e-13)
    assert _test(old,new,law,ref,near,.55,.6,0.)==1.


def layout_example():
    spec=field_plan()
    opt=spec["sequential"]["matched"]
    group=pd.DataFrame(dict(School=["A","B"],Year=[2024,2025],RatioLoss=[.6,.6]))
    layouts=pd.DataFrame(dict(Layout=["short"],Probes=[6],Interim=[2],Anchors=[2],Rounds=[3],Gap=[0.]))
    opt["field"]=dict(epoch="test",ratio_spread=.05,design=dict(
        layouts=layouts,sources=group,link_spread=.05,max_grades=1000,max_trials=6,width=.3))
    spec["sequential"]["bank"]["Reference"]=12.
    return spec


def test_prospective_choice_is_not_evidence():
    spec=layout_example()
    z=run(spec)
    assert z["decisions"].Reason.eq("planning_only").all()
    assert z["layouts"].Selected.sum()==1 and len(z["placement"])==6
    assert z["placement"].Unit.is_unique
    setup=run(dict(spec,sequential=z["proposed"]))
    assert setup["confirmation"].empty
    np.testing.assert_allclose(setup["settings"]["release"]["sequential"]["field"]["distances"],2./12)
    spec["sequential"]["matched"]["field"]["design"]["max_link_grades"]=10
    assert run(spec)["proposed"] is None
    with pytest.raises(ValueError,match="prospective"):
        run(dict(spec,audit={}))


@pytest.mark.parametrize("bad",["same_unit","trials","anchors","margin","year","cap"])
def test_invalid_design_is_not_ranked(bad):
    spec=layout_example()
    d=spec["sequential"]["matched"]["field"]["design"]
    if bad=="same_unit":
        d["layouts"]["Probes"]=[["q0","q1","q2","repeat"]]
    elif bad=="trials":
        d["layouts"]["Probes"]=11
    elif bad=="anchors":
        d["layouts"]["Anchors"]=0
    elif bad=="margin":
        d["sources"]["RatioLoss"]=-1.
    elif bad=="year":
        d["sources"]["Year"]=0
    else:
        d["cap"]=3
    with pytest.raises(ValueError):
        run(spec)


def test_local_fixed_distances_can_use_veto_only_screens():
    spec=field_records()
    opt=spec["sequential"]["matched"]
    opt["field"]["distances"]=[.3]*10
    first=run({k:v for k,v in spec.items() if k not in ("audit","benchmarks")})
    audit=spec["audit"]
    for table in (audit["standards"],audit["cases"],spec["benchmarks"]):
        table["PolicyID"]=first["schedules"].PolicyID.iat[0]
    cases=audit["cases"]
    audit["cases"]=cases[cases.Panel.isin([f"P{i}" for i in range(8)])]
    start=run(spec)
    assert start["decisions"].Action.eq("collect_screens").all()
    extra=cases[cases.Panel.isin([f"P{i}" for i in range(8,24)]) & cases.TruthLower.abs().eq(.1)]
    audit["screens"]=extra.groupby(["Panel","Probe","Role"]).head(1)
    z=run(spec)
    assert z["audit"].Qualified.all() and "history" not in z
    np.testing.assert_allclose(z["audit"].RiskAlpha,.04)
    np.testing.assert_allclose(z["audit"].LogEvidence,start["audit"].LogEvidence)


def test_local_planning_requires_no_cross_scores_and_handles_cut_mass():
    spec=layout_example()
    d=spec["sequential"]["matched"]["field"]["design"]
    del d["sources"],d["link_spread"]
    z=run(spec)
    assert z["layouts"].LinkGrades.item()==0 and z["layouts"].Selected.item()
    d["cut_share"]=1.
    z=run(spec)
    assert z["layouts"].MaxNearRisk.item()>.4 and z["proposed"] is None
    d["cut_share"]=1.1
    with pytest.raises(ValueError,match="cut share"):
        run(spec)


def pilot_forms():
    spec=layout_example()
    seq=spec["sequential"]
    bank=seq["bank"]
    rows=[]
    for j,r in enumerate(bank.itertuples()):
        for i in range(3):
            high,low=(4,0) if j==10 else (3,2) if j==0 else (4,1)
            rows.append((r.Probe,r.Route,f"h{j}-{i}",f"l{j}-{i}",high,low,.18,.18))
    pilot=pd.DataFrame(rows,columns=["Probe","Route","HighID","LowID","High","Low","DistanceLower","DistanceUpper"])
    design=seq["matched"]["field"]["design"]
    del design["sources"],design["link_spread"]
    design.update(width=.1,pilot=pilot,required_units=["unit-q0","unit-q9"])
    design["layouts"]["Rounds"]=14
    seq["matched"]["field"]=dict(epoch="new",design=design)
    return spec,design


def test_pilot_preserves_required_domains_and_locks_fresh_pairs():
    spec,d=pilot_forms()
    z=run(spec)
    assert z["decisions"].Reason.eq("planning_only").all()
    assert z["screening"].Ranking.eq("mean_gap").all()
    b=z["proposed"]["bank"]
    assert b.Unit.is_unique and {"repeat","q9"}<=set(b.Probe) and "q0" not in set(b.Probe)
    assert z["layouts"].PilotGrades.item()==2*len(d["pilot"])
    assert z["layouts"].LocalGrades.item()>=2*len(d["pilot"])+2*14*6
    locked=dict(spec,sequential=z["proposed"],audit=dict(method="matched",alpha=.05,width=.1,target=.05,
                                                        representative=True,cases=pd.DataFrame()))
    first=run(locked)
    assert first["slope"].Lower.eq(0).all() and first["slope"].SignP.isna().all()
    table=first["routing"].assign(PolicyID=first["schedules"].PolicyID.iat[0])
    pairs=pd.concat([table]*14,ignore_index=True)
    pairs["HighID"]="freshH"+pairs.index.astype(str)
    pairs["LowID"]="freshL"+pairs.index.astype(str)
    pairs["High"]=np.where(pairs.Key=="up",4,0)
    pairs["Low"]=4-pairs.High
    pairs["DistanceLower"]=.16
    pairs["DistanceUpper"]=.17
    audit=locked["audit"]
    audit["standards"]=pairs.iloc[:-1]
    partial=run(locked)
    assert partial["slope"].Lower.eq(0).all() and partial["slope"].NextPairs.sum()==1
    audit["standards"]=pairs.copy()
    final=run(locked)
    assert (final["slope"].Lower>0).all() and final["decisions"].Decision.eq("hold").all()
    audit["standards"]["DistanceUpper"]=.34
    assert (run(locked)["slope"].Lower<final["slope"].Lower).all()
    for col,bad in (("LowID","h0-1"),("HighID","l10-0"),("DistanceUpper",.161),("Probe","q0")):
        audit["standards"]=pairs.copy()
        audit["standards"].loc[0,col]=bad
        with pytest.raises(ValueError):
            run(locked)
    audit["standards"]=pairs.iloc[::-1]
    with pytest.raises(ValueError):
        run(locked)
    audit["standards"]=pairs.copy()
    audit["standards"].loc[pairs.Probe=="q9","High"]=pairs.Low
    assert run(locked)["slope"].Lower.eq(0.).all()


def test_pilot_unequal_gaps_and_missing_reference():
    spec,d=pilot_forms()
    del spec["sequential"]["bank"]["Reference"]
    d["pilot"].loc[0,"DistanceUpper"]=.22
    d["max_grades"]=1.
    z=run(spec)
    assert z["screening"].Ranking.eq("conditional_quartile").all()
    assert z["proposed"] is None
    assert z["placement"].Reference.eq(1./d["width"]).all()


@pytest.mark.parametrize("fault",["origin","duplicate","route","missing","grade","noninteger","interval","empty",
                                    "history","unknown","repeat","tolerance","spread","unit","stale","mixed"])
def test_pilot_invalid_input(fault):
    spec,d=pilot_forms()
    p=d["pilot"]
    if fault=="origin":p.loc[0,"HighID"]="a"
    if fault=="duplicate":p.loc[0,"HighID"]=p.LowID.iat[1]
    if fault=="route":p.loc[0,"Route"]="other"
    if fault=="missing":d["pilot"]=p[p.Probe!="q1"]
    if fault=="grade":p.loc[0,"Low"]=5
    if fault=="noninteger":p["High"]=.5
    if fault=="interval":p.loc[0,"DistanceLower"]=.19
    if fault=="empty":d["pilot"]=None
    if fault=="history":d.update(sources=pd.DataFrame(dict(School=["A"],Year=[2020],RatioLoss=[.1])),link_spread=None)
    if fault=="unknown":d["required_units"]=["other"]
    if fault=="repeat":d["required_units"]=["unit-q0"]*2
    if fault=="tolerance":d["tolerance"]=-1.
    if fault=="spread":spec["sequential"]["matched"]["field"]["ratio_spread"]=.01
    if fault=="unit":d["layouts"]["Probes"]=[["q1","q2","q3"]]
    if fault=="stale":p.loc[0,"LowID"]="A"
    if fault=="mixed":spec["audit"]={}
    with pytest.raises(ValueError):
        run(spec)


def test_pilot_reports_revisions_when_no_valid_form_remains():
    spec,d=pilot_forms()
    p=d["pilot"]
    p.loc[p.Probe=="q0",["High","Low"]]=0
    p.loc[p.Probe=="repeat",["High","Low"]]=4
    p.loc[p.Probe=="q1",["High","Low"]]=[0,4]
    z=run(spec)
    a=z["screening"].set_index("Probe")
    assert a.at["q0","Advice"]=="ease_prompt" and a.at["repeat","Advice"]=="increase_demand"
    assert a.at["q1","Advice"]=="check_key_and_descriptors"
    assert z["proposed"] is None and not a.Selected.any() and z["placement"].empty
    assert z["layouts"].Reason.eq("revise_tasks").all()


def test_exact_pilot_inversion_matches_direct_enumeration():
    from mfrmpy._pilot import _bounds
    # Two different totals, with nuisance location changing between pairs.
    steps=(-.8,.4)
    totals=[2,3]
    q=_conditional(steps,1)[totals]
    x=np.array([(a,b) for a,b in product(range(3),repeat=2) if b>=1])
    base=np.r_[0.,-np.cumsum(steps)]
    gap=.25
    for first,second in x:
        h=np.array([[first,second]])
        alpha=.22
        low,p0=_bounds(q[None],h,np.array([gap]),alpha,signs=True)
        def tail(b):
            scores=x.sum(1)
            weights=np.exp((base[x]+base[totals-x]+np.array([-.2,.9])*totals).sum(1)+b*gap*scores)
            return weights[scores>=h.sum()].sum()/weights.sum()
        assert p0[0]==pytest.approx(tail(0.))
        assert not low[0] or tail(low[0])<alpha
        assert tail(low[0]+.25)>=alpha


def test_freeze_screened_form_before_opening_validation():
    from copy import deepcopy
    spec,d=pilot_forms()
    d["tolerance"]=.01
    proposal=run(spec)["proposed"]
    for change in ["rounds","step","reference","ids","limit","width","target","audit"]:
        frozen=deepcopy(proposal)
        opt=frozen["matched"]["field"]
        audit=dict(method="matched",alpha=.05,width=.1,target=.05,representative=True,cases=pd.DataFrame())
        if change=="rounds":opt["pairs"]+=6
        if change=="step":frozen["bank"].at[0,"Steps"]=[-1.2,-.5,.4,1.2]
        if change=="reference":frozen["bank"].at[0,"Reference"]=1.
        if change=="ids":opt["screened"]["ids"]=opt["screened"]["ids"][2:]
        if change=="width":audit["width"]=.09
        if change=="target":audit["target"]=.051
        if change=="audit":audit["alpha"]=.051
        with pytest.raises(ValueError,match="frozen|screened"):
            run(dict(spec,sequential=frozen,alpha=.01 if change=="limit" else .005,audit=audit))


def test_fixed_verification_budget_counts_pilot_panels_and_controls():
    spec,d=pilot_forms()
    # 66 + 2*6*(14+3) + 18*(4+2*8)
    d["grade_limit"]=630
    z=run(spec)
    assert z["layouts"].GradeCeiling.item()==630 and z["layouts"].PanelCap.item()==8
    first=run(dict(spec,sequential=z["proposed"],audit=dict(method="matched",alpha=.05,width=.1,
                                                          target=.05,representative=True,cases=pd.DataFrame())))
    assert first["audit"].RemainingPanelGrades.eq(360).all()
    d["grade_limit"]=557
    blocked=run(spec)
    assert blocked["proposed"] is None and blocked["layouts"].Reason.item()=="grade_limit"


def test_registered_separation_is_a_veto_only():
    spec,d=pilot_forms()
    d["min_separation"]=.25
    z=run(spec)
    assert 0<=z["layouts"].Revise.item()<=1
    locked=dict(spec,sequential=z["proposed"],audit=dict(method="matched",alpha=.05,width=.1,target=.05,
                                                        representative=True,cases=pd.DataFrame()))
    first=run(locked)
    table=first["routing"].assign(PolicyID=first["schedules"].PolicyID.iat[0])
    pairs=pd.concat([table]*14,ignore_index=True)
    pairs["HighID"]="freshH"+pairs.index.astype(str)
    pairs["LowID"]="freshL"+pairs.index.astype(str)
    pairs["High"]=pairs["Low"]=2
    pairs["DistanceLower"]=.16
    pairs["DistanceUpper"]=.17
    audit=locked["audit"]
    audit["standards"]=pairs.iloc[:11]
    assert run(locked)["slope"].NextPairs.sum()==1
    audit["standards"]=pairs.iloc[:12]
    stopped=run(locked)
    assert stopped["slope"].Calibration.eq("revise").all()
    assert not stopped["slope"].NextPairs.any() and not stopped["slope"].Lower.any()
    assert not stopped["audit"].RemainingPanelGrades.any()
    assert stopped["decisions"].Action.eq("review_confirmation_design").all()
    audit["standards"]=pairs
    with pytest.raises(ValueError,match="two rounds"):
        run(locked)
    pairs["High"]=np.where(pairs.Key=="up",3,1)
    audit["standards"]=pairs.iloc[:12]
    partial=run(locked)
    assert partial["slope"].Calibration.eq("collect").all() and not partial["slope"].Lower.any()
    pairs["High"]=np.where(pairs.Key=="up",4,0)
    pairs["Low"]=4-pairs.High
    audit["standards"]=pairs
    assert run(locked)["slope"].Lower.gt(0).all()
    locked["sequential"]["matched"]["field"]["screened"]["min_separation"]=.5
    with pytest.raises(ValueError,match="frozen"):
        run(locked)


@pytest.mark.parametrize("threshold",[-1.,True,1.1,None])
def test_bad_separation(threshold):
    spec,d=pilot_forms()
    d["min_separation"]=threshold
    with pytest.raises(ValueError):
        run(spec)
