from itertools import product

import numpy as np
import pandas as pd
import pytest

import mfrmpy as mf
from mfrmpy._panel import (_limit, _minority, _options, _path, _sum_tail, _band)


def inputs(n=12):
    people = pd.DataFrame(dict(Person=[f"P{i}" for i in range(n+4)],
                               Phase=["audit"]*n+["study"]*4))
    return people, dict(sources=list("ABCDE"), deviation=.005, spread=.02,
                        supported=True, cost=.01)


def run(people, spec, seed=86):
    return mf.allocate_double_ratings(people, work="Person", n=int((people.Phase=="audit").sum()),
                                      seed=seed, review={"panel":spec})


def fill(people, spec, disagree=False):
    plan = run(people, spec)["plan_id"]
    refs = people[people.Phase=="study"].Person.tolist()
    spec["references"] = pd.DataFrame(dict(Person=refs, ReferenceID=["R"+p for p in refs],
                                           Reference=["pass", "fail", "pass", "fail"]))
    spec["reference_error"] = .25
    spec["readings"] = pd.DataFrame([
        (plan,p,s,p+s,"fail" if (p in refs[1::2] or (disagree and s in "AB")) else "pass")
        for p in people.Person for s in spec["sources"]],
        columns=["PlanID","Person","Source","Origin","Vote"])


def test_sequential_replay_and_independent_diagnostics():
    people,spec = inputs()
    fill(people,spec)
    full = run(people,spec)
    records = spec.pop("readings")
    assert full["status"]=="research_only"
    seen = []
    while True:
        z = run(people,spec)
        if z["assignments"].empty:
            break
        assert "plan" not in z or len(seen) >= 12
        batch = z["assignments"].merge(records, validate="one_to_one")
        assert len(batch)==len(z["assignments"])
        seen.append(batch)
        spec["readings"] = pd.concat(seen)
        assert len(seen)<=17
    assert len(spec["readings"]) < len(records)
    for name in ["plan","research","scores","comparison"]:
        pd.testing.assert_frame_equal(full[name],z[name])
    assert z["comparison"].Risk.iat[0] == 0
    assert z["comparison"].RiskUpper.iat[0] == .25
    spec["references"]["Reference"] = "fail"
    changed = run(people,spec)
    pd.testing.assert_frame_equal(z["research"],changed["research"])
    assert changed["scores"].Brier.iat[0] > z["scores"].Brier.iat[0]


def test_no_approval_for_incomplete_or_unsupported_panel():
    people,spec = inputs()
    fill(people,spec,True)
    z = run(people,spec)
    assert z["status"]=="stop" and z["assignments"].empty and "research" not in z
    assert "benchmark" in z
    people,spec = inputs()
    spec["supported"] = False
    assert run(people,spec)["status"]=="unsupported"
    spec["supported"] = True
    fill(people,spec)
    spec["readings"] = spec["readings"].iloc[1:]
    z = run(people,spec)
    assert z["status"]=="collect" and len(z["assignments"])==1 and "research" not in z


def test_compare_only_reached_people_and_paired_bounds():
    people,spec = inputs()
    spec["task_floor"] = .4
    fill(people,spec)
    z = run(people,spec)
    ids = z["needs_proposals"].Person
    spec["proposals"] = pd.DataFrame(dict(Person=ids, OldID="O"+ids, RevisedID="N"+ids,
                                          Old=["fail","pass"]*2, Revised=["pass","fail"]*2))
    z = run(people,spec)
    assert z["comparison"].Issued.tolist()==[0,4]
    assert np.isnan(z["comparison"].Risk.iat[0])
    assert z["scores"].CorrectChange.iat[0]==1
    assert z["scores"].ChangeLower.iat[0]==.75
    spec["proposals"] = spec["proposals"].iloc[:2]
    assert len(run(people,spec)["needs_proposals"])==2


@pytest.mark.parametrize("change", ["spread","deviation","source","copy","id","vote","phase",
                                     "plan","support","floor","duplicate","rho","check","leak"])
def test_reject_bad_panel_inputs(change):
    people,spec = inputs()
    fill(people,spec)
    tab = spec["readings"]
    if change=="spread": spec["spread"] = np.nan
    if change=="deviation": spec["deviation"] = -1.
    if change=="source": spec["sources"] = list("AABCD")
    if change=="copy": tab.loc[0,"Origin"] = tab.Origin.iat[1]
    if change=="id": tab.loc[0,"Origin"] = people.Person.iat[1]
    if change=="vote": tab.loc[0,"Vote"] = "hold"
    if change=="phase": people.loc[0,"Phase"] = "study"
    if change=="plan": spec["cost"] = .05
    if change=="support": spec["supported"] = "yes"
    if change=="floor": spec["task_floor"] = .8
    if change=="duplicate": tab.loc[0,"Source"] = "B"
    if change=="rho": spec["reference_error"] = True
    if change=="check": spec["references"].loc[0,"Person"] = "P0"
    if change=="leak": spec["references"].loc[0,"ReferenceID"] = tab.Origin.iat[0]
    with pytest.raises(ValueError):
        run(people,spec)


def test_exact_lower_tail_and_upper_coverage():
    for m in (2,3,4,5):
        n = 6
        for e in (.1,.2,.32,.5):
            pmf = _minority(m,e,.01)
            mass = np.array([1.])
            for _ in range(n):
                mass = np.convolve(mass,pmf)
            upper = np.array([_limit(n,m,i,0,.01) for i in range(len(mass))])
            assert (np.diff(upper)>=0).all()
            assert mass[upper<e].sum() <= .05+1e-12
            assert np.allclose(mass.cumsum(),[_sum_tail(n,pmf,i) for i in range(len(mass))])


def test_all_paths_and_error_bounds():
    for m in (3,6):
        for row in _options(.22,m,.01,.01):
            h,t = row["Lead"], row["Limit"]
            c,w = 0.,0.
            for seq in product([-1,1],repeat=t):
                used, lead, call = _path(seq,h,t)
                p = .22**seq.count(-1)*.78**seq.count(1)
                full = next((np.sign(x) for x in np.cumsum(seq) if abs(x)==h),0)
                assert call==full and sum(seq[:used])==lead
                c += p*(call==1)
                w += p*(call==-1)
            assert row["CorrectLower"]==pytest.approx(max(0,c-.01))
            assert row["WrongUpper"]==pytest.approx(w+.01)


def test_adversarial_brier_band_is_sharp():
    p = np.array([.31,.48,.68,.99])
    y = np.array([1,0,1,0])
    values = [((p-t)**2).mean() for t in product([0,1],repeat=4) if (t!=y).sum()<=2]
    assert _band((p-y)**2,(p-1+y)**2,.5,0,1)==pytest.approx((min(values),max(values)))


def test_guarded_ceiling_never_relaxed_by_lucky_agreement():
    people,spec = inputs()
    del spec["spread"]
    spec["ceiling"] = .30
    fill(people,spec)
    z = run(people,spec)
    assert z["status"]=="approved" and z["plan"].RiskUpper.iat[0]<.05
    assert z["plan"].Lead.iat[0]==5
    assert z["audit"].ErrorUpper.iat[0]==.30
    spec["ceiling"] = .45
    spec.pop("readings")
    assert run(people,spec)["status"]=="stop"
    spec.update(spread=.02)
    with pytest.raises(ValueError,match="never both"):
        run(people,spec)


def test_conflict_can_veto_never_validate_a_ceiling():
    people,spec = inputs()
    del spec["spread"]
    spec["ceiling"] = .15
    fill(people,spec,True)
    z = run(people,spec)
    assert z["status"]=="conflict" and z["audit"].ConflictP.iat[0]<.05
    assert z["assignments"].empty and "plan" not in z


def test_stochastic_conflict_check_matches_explicit_distribution():
    from mfrmpy._panel import _alarm
    # With two sources and zero deviation the dominating count equals
    # the indicator of at least one error in a pair.
    from scipy.stats import binom
    for i in range(12):
        assert _alarm(11,2,i,.3,0)==pytest.approx(binom.sf(i-1,11,1-.7**2))
