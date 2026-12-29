"""Rehearse the paired comparison through the public assignment loop."""
from itertools import product

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom

import mfrmpy as mf
from mfrmpy._revision import _proposal, _audit


def setup(per_side=0):
    n = 4+2*per_side
    data = pd.DataFrame(dict(Person=[f"p{i}" for i in range(n)], ReferenceID=[f"r{i}" for i in range(n)],
                             Margin=[-.1, -.05, 0., .1]+[-.1, .1]*per_side,
                             Phase=["study"]*4+["audit"]*2*per_side))
    spec = dict(levels=4, forms=[("A", "B"), ("C", "D")], raters=["U", "V"],
                fail_max=2, pass_min=4, width=.1, independent=True, representative=True)
    return data, spec


def run(data, spec, seed=12):
    return mf.allocate_double_ratings(data, work="Person", n=0, seed=seed, review=dict(revision=spec))


def complete(z, data, spec):
    a = z["assignments"].copy()
    a["Origin"] = "o"+a.Slot.astype(str)
    high = a.Person.map(data.set_index("Person").Margin) >= 0
    a["Grade"] = 3*(high == (a.Version == "revised")).astype(int)
    return pd.concat([spec["scores"], a], ignore_index=True) if "scores" in spec else a


def support(data, spec):
    data["CheckID"] = "check-"+data.Person
    data["Check"] = np.where(data.Margin >= 0, "pass", "fail")
    d = pd.DataFrame(product(["old", "revised"], ["below", "at_or_above"], range(120)),
                     columns=["Version", "Side", "i"]).drop(columns="i")
    for k in ("Person", "ReferenceID", "CheckID"):
        d[k] = k+d.index.astype(str)
    spec["support"] = dict(transferable=True, shift=0., wrong_proposals=d.assign(Confirmed=0))


def test_fixed_study_uses_the_same_people_and_no_audit_means_no_authorization():
    df, spec = setup(4)
    z = run(df, spec)
    pd.testing.assert_frame_equal(z["assignments"], run(df.iloc[::-1], spec)["assignments"])
    a = z["assignments"]
    assert not {"Check", "Side", "Margin", "ReferenceID"} & set(a)
    assert len(a)==16 and a.groupby("Person").Scenario.nunique().eq(4).all()
    assert a.groupby(["Person","Rater"]).Version.nunique().eq(1).all()
    assert a.groupby(["Person","Round"]).Version.nunique().eq(2).all()
    assert z["audit"].MinimumCorrect.eq(72).all()
    assert z["audit"].Status.eq("stop").all()
    spec["scores"] = complete(z, df, spec)
    out = run(df, spec)
    assert out["assignments"].empty and out["grades"]==16
    assert out["units"].AUCChange.eq(1).all()
    s = out["discrimination"].iloc[0]
    assert s.OldAUC==0 and s.RevisedAUC==1 and s.GradientChange>0
    v = out["effects"].query('First=="both"')
    assert v.CorrectChange.tolist()==[1.,0.]
    assert out["transitions"].People.sum()==8
    assert out["comparison"].query('Stage=="with_audit"').Risk.isna().all()
    assert out["workload"].Audit.sum()==0


def test_exact_limits_and_independent_corroboration_veto():
    df, spec = setup(6)
    support(df, spec)
    z = run(df, spec)
    assert z["audit"].Status.eq("collect").all()
    for _ in range(60):
        if z["assignments"].empty:
            break
        spec["scores"] = complete(z, df, spec)
        z = run(df, spec)
    assert z["assignments"].empty
    a = z["audit"].set_index("Version")
    assert a.loc["old"].Status.eq("stop").all()
    assert a.loc["revised"].Status.eq("approved").all()
    assert a.loc["revised"].Correct.eq(6).all()
    assert a.loc["old"].TestedErrors.sum()>0 and a.loc["old"].Wrong.sum()==0
    assert z["comparison"].query('Stage=="with_audit" and Version=="revised"').CorrectRate.eq(1.).all()
    assert z["grades"]==z["workload"][["Study","Audit"]].values.sum()
    assert z["grades"]<z["workload"].Maximum.sum()
    # All successes among 6. Exact numerator uses an independent bound.
    b = 1-(.01/4)**(1/120)
    np.testing.assert_allclose(a.loc["revised"].TestP, (19*b/(1+19*b))**6)
    spec["support"]["shift"] = .1
    with pytest.raises(ValueError, match="PlanID"):
        run(df, spec)


def test_missing_research_ratings_count_as_holds_and_do_not_create_pairs():
    df,spec = setup()
    scores = complete(run(df,spec),df,spec)
    scores.loc[scores.Person=="p3", "Grade"] = np.nan
    spec["scores"] = scores
    z = run(df,spec)
    assert z["discrimination"].Complete.item()==3
    assert z["comparison"].query('Stage=="as_scored" and Side=="at_or_above"').Held.eq(1).all()
    assert z["transitions"].People.sum()==8


@pytest.mark.parametrize("problem",["interval","key","empty","reuse","archive","transfer","people","role",
                                    "origin","task","reader","direction","mix","older","phase","scores","grade","plan"])
def test_bad_revision_inputs(problem):
    df,spec=setup()
    support(df,spec)
    z=run(df,spec)
    scores=complete(z,df,spec)
    if problem=="interval": spec["pass_min"]=2
    if problem=="key": spec["independent"]=False
    if problem=="empty": spec["forms"]=[]
    if problem=="reuse": spec["forms"][1]=("B","C")
    if problem=="archive": spec["support"]["wrong_proposals"].loc[0,"Person"]="p0"
    if problem=="transfer": spec["support"]["transferable"]=False
    if problem=="people": df.loc[0,"Person"]="p1"
    if problem=="role": df.loc[0,"ReferenceID"]="p1"
    if problem=="direction": df.loc[0,"Check"]="yes"
    if problem=="mix": spec["support"]["wrong_proposals"].loc[0,"Confirmed"]=2
    if problem=="older": df.loc[0,"Margin"]=-.11
    if problem=="phase": df.loc[0,"Phase"]="audit"
    if problem in ("origin","task","reader","scores","grade","plan"):
        if problem=="origin": scores.loc[1,"Origin"]=scores.Origin.iat[0]
        if problem=="task": scores.loc[0,"Scenario"]="wrong"
        if problem=="reader": scores.loc[0,"Rater"]="wrong"
        if problem=="grade": scores.loc[0,"Grade"]=4
        if problem=="scores": scores.loc[0,"Slot"]=100
        if problem=="plan": spec["width"]=.2
        spec["scores"]=scores
    with pytest.raises(ValueError):
        run(df,spec)


def test_exact_futility_from_all_completions():
    for grades in product(range(4),repeat=3):
        answer=lambda total: -1 if total<=3 else 1 if total>=6 else 0
        for used in range(1,4):
            lo=sum(grades[:used])
            possible={answer(lo+sum(x)) for x in product(range(4),repeat=3-used)}
            assert _proposal(lo,3-used,4,3,6)==(possible.pop() if len(possible)==1 else 2)
    for errors in range(3):
        c=np.tile([80,errors,errors],(2,2,1))
        stop,ready,p=_audit(c,np.zeros((2,2)),np.ones((2,2)),.025)
        assert ready.all()==(binom.cdf(errors,80+errors,.05)<.025)
        np.testing.assert_array_equal(stop,~ready)
