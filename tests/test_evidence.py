from itertools import combinations, product

import numpy as np
import pandas as pd
import pytest

import mfrmpy as mf
from mfrmpy._evidence import _overlap, _direct, _bounds, _side


def run(data,spec):
    return mf.allocate_double_ratings(data,work="Person",n=len(data),seed=1,review={"evidence":spec})


def inputs():
    people = pd.DataFrame(dict(Person=["a","b","c","d"],ReferenceID=list("1234"),
                               Reference=["pass","fail","pass","fail"]))
    records = pd.DataFrame([(p,s,p+s,v) for p,v in zip(people.Person,people.Reference)
                             for s in ("x","y")],columns=["Person","Source","Origin","Vote"])
    return people,dict(sources=["x","y"],readings=records,rule=(2,2),reference_errors=0,iid=False)


def test_distance_is_projection_not_an_independent_product_fit():
    assert _overlap({"0":.7,"1":.3})==pytest.approx(1.)
    assert _overlap({"00":.5,"11":.5})==pytest.approx(.59)
    assert _overlap({"000":.7,"100":.3})==pytest.approx(1.)
    assert _overlap({"1111":1.})==pytest.approx(.30**4)
    assert _overlap({"1":.20})==pytest.approx(.20)
    # A rare history can violate the conditional ceiling with little TV loss.
    votes=np.ones((1000,2))
    votes[0]=[-1,-1]
    s,h,_=_side(votes,np.ones(1000),1,0,False,["a","b"])
    assert s["PeakObserved"]==1 and s["CeilingStatus"]=="contradicted"
    assert 0<s["MinimumTV"]<.005 and s["JointStatus"]=="supported"


def test_finite_roster_vs_population():
    people,spec=inputs()
    z=run(people,spec)
    assert z["status"]=="roster_only" and z["effective_lower"]==1
    assert z["estimates"].TVUpper.eq(0).all()
    spec["iid"]=True
    z=run(people,spec)
    assert z["status"]=="diagnostic" and z["roster"].VerifiedCall.eq(0).all()
    assert z["estimates"].PeakUpper.eq(1).all() and z["estimates"].TVUpper.gt(.005).all()
    spec.update(iid=False,reference_errors=1)
    assert run(people,spec)["effective_lower"]==0


def test_sparse_unknown_and_absent_side():
    data,spec=inputs()
    data.loc[data.Reference=="fail","Reference"]="unknown"
    spec["readings"]=spec["readings"].iloc[1:]
    z=run(data,spec)
    assert z["estimates"].Complete.tolist()==[0,1]
    assert np.isnan(z["estimates"].MinimumTV.iat[0])
    assert z["history"].Incomplete.max()==1
    assert not z["direct"].WithinLimit.all()
    assert z["issued"]==3


def test_bounds_cover_all_flips_and_missing_completions():
    votes=np.array([[1,1],[1,-1],[np.nan,-1],[-1,-1],[-1,1]])
    refs=np.array([1,1,0,-1,-1])
    limited, _, _=_side(votes,refs,1,1,False,["x","y"])
    for flip,tag,grade in product([None,0,1,3,4],(-1,1),(-1,1)):
        d=votes.copy()
        d[2,0]=grade
        r=refs.copy()
        r[2]=tag
        if flip is not None: r[flip]*=-1
        exact,_,_=_side(d,r,1,0,False,["x","y"])
        assert limited["PeakLower"]<=exact["PeakObserved"]<=limited["PeakUpper"]
        assert limited["TVLower"]-1.e-9<=exact["MinimumTV"]<=limited["TVUpper"]+1.e-9


def test_roster_risk_is_sharp_over_all_true_labels():
    calls=np.array([1,1,1,-1,-1,0])
    for refs in product((-1,1),repeat=6):
        r=np.array(refs)
        for k in range(4):
            z=_direct(calls,r,1,k,False,0)
            risks=[]
            for j in range(k+1):
                for flipped in combinations(range(6),j):
                    actual=r.copy()
                    actual[list(flipped)]*=-1
                    use=(calls!=0)&(actual==1)
                    if use.any():
                        risks.append(np.mean(calls[use]<0))
            if risks: assert z["RiskUpper"]==pytest.approx(max(risks))
            else: assert np.isnan(z["RiskUpper"])


def test_portfolio_range_equals_full_enumeration():
    for raw in product((-1,1,np.nan),repeat=3):
        raw=np.array(raw)
        for k in range(3):
            for idx in [-1,0,1,2]:
                final=np.full(3,np.nan)
                if idx>=0:
                    if np.isnan(raw[idx]): continue
                    final[idx]=1
                feasible=[]
                for y in product((-1,1),repeat=3):
                    correct=np.array(y)
                    if ((raw!=correct)&np.isfinite(raw)).sum()>k: continue
                    if ((final!=correct)&np.isfinite(final)).any(): continue
                    feasible.append(sum(correct==1))
                if feasible:
                    assert _bounds(raw,final,k)[:2]==(min(feasible),max(feasible))
                else:
                    with pytest.raises(ValueError): _bounds(raw,final,k)


def test_sequential_portfolio_and_conflicting_final():
    people,spec=inputs()
    people=people[["Person"]].iloc[:1]
    opt=dict(sources=list("xyz"),portfolio=dict(required=2,errors=1,adjudicate=True))
    assert run(people,opt)["assignments"].Source.item()=="x"
    opt["readings"]=spec["readings"].iloc[:2].copy()
    opt["readings"].loc[1,"Vote"]="fail"
    z=run(people,opt)
    assert z["assignments"].Action.item()=="adjudicate"
    assert z["decisions"].Call.item()=="hold"
    opt["final"]=opt["readings"].iloc[:1].assign(Vote="fail",Origin="ax-final")
    assert run(people,opt)["decisions"].Call.item()=="fail"
    opt["final"]=opt["readings"].assign(Vote=["fail","pass"],Origin=["r","s"])
    with pytest.raises(ValueError,match="corrections"):
        run(people,opt)


@pytest.mark.parametrize("bad",["person","origin","role","source","double","grade","k","ref","ids",
                                "iid","rule","mode","key","n"])
def test_reject_unregistered_changes(bad):
    data,spec=inputs()
    g=spec["readings"]
    if bad=="person": data.loc[1,"Person"]="a"
    if bad=="origin": g.loc[1,"Origin"]="1"
    if bad=="role": g.loc[1,"Person"]="unregistered"
    if bad=="source": g.loc[1,"Source"]="z"
    if bad=="double": g.loc[1,"Source"]="x"
    if bad=="grade": g.loc[1,"Vote"]="hold"
    if bad=="k": spec["reference_errors"]=5
    if bad=="ref": data.loc[1,"Reference"]="undecided"
    if bad=="ids": data.loc[1,"ReferenceID"]="a"
    if bad=="iid": spec["iid"]=1
    if bad=="rule": spec["rule"]=(3,2)
    if bad=="mode": spec["portfolio"]={}
    if bad=="key": spec["sources"]=["x","x"]
    if bad=="n": spec["reference_errors"]=True
    with pytest.raises(ValueError):run(data,spec)


def test_request_only_needed_references():
    data,spec=inputs()
    data["Reference"]="unknown"
    spec["reference_errors"]=1
    z=run(data,spec)
    assert z["audit_status"]=="unattainable" and z["next_reference"] is None
    spec["reference_errors"]=0
    for i in range(4):
        z=run(data,spec)
        assert z["checks_min"]==4-i and z["audit_status"]=="check"
        name=z["next_reference"]
        data.loc[data.Person==name,"Reference"]="pass" if name in ["a","c"] else "fail"
    z=run(data,spec)
    assert z["audit_status"]=="complete" and z["status"]=="roster_only"
    assert z["checks_min"]==0 and z["next_reference"] is None


def test_minimum_checks_match_enumeration_with_pending_and_errors():
    from mfrmpy._evidence import _audit
    for size,k in product([2,18,19,20,39,40],range(3)):
        calls=np.repeat([-1,1],size)
        for wrong in [0,1]:
            truth=calls.copy()
            truth[[0,1,-2,-1]]=0
            if wrong and size>2: truth[2]*=-1
            pending=np.flatnonzero(truth==0)
            a=_audit(calls,truth,range(len(truth)),k)
            options=[]
            for j in range(5):
                for checked in combinations(pending,j):
                    t=truth.copy()
                    t[list(checked)]=calls[list(checked)]
                    if all(_direct(calls,t,s,k,False,0)["WithinLimit"] for s in [-1,1]):
                        options.append(checked)
            assert a["checks_min"]==(len(options[0]) if options else None)
            if a["checks_min"]:
                assert any(a["next_reference"] in o and len(o)==a["checks_min"] for o in options)
