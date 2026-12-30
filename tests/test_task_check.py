import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom
import mfrmpy as mf
from mfrmpy._core.task_check import _inverse, _ratio


def read(data, option, **kw):
    flags = dict(person="Person", facets=["Rater","Task","Criterion"], score="Score",
                 rating_min=0, rating_max=5, rater="Rater", difference=("R1","R2"),
                 work_facets=["Task"], compare_methods=option,
                 selection="planned", allocation="independent")
    out = mf.check_rater_contrast(data, **(flags | kw))
    q = out["same_work" if "step_spacing" in option else "task_check"]
    assert out["review"] == q["summary"] and not q["supports_formal_inference"]
    return q


def test_pilot_counts_people_and_bounds():
    d = mf.load_example()
    opt = dict(max_change=1, max_rate=.2)
    p = read(d, opt)
    assert p["people"] == 30 and p["exceeded"] == 15 and p["status"] == "above_limit"
    assert binom.cdf(15, 30, p["upper"]) == pytest.approx(.05)
    assert binom.sf(14, 30, p["lower"]) == pytest.approx(.05)
    assert read(d.iloc[1:],opt)["reason"] == "unmatched_tasks"
    assert read(d,opt,allocation="unknown")["reason"] == "allocation_review"
    assert read(d,opt,selection="score")["use"] == "withheld"
    x = d.query("Rater in ['R1','R2'] and Criterion=='Content'").copy()
    x["Score"] = x.groupby(["Person","Rater"]).Score.transform("first")
    assert read(x,opt)["status"] == "within_limit"
    small = x[x.Person.isin(x.Person.unique()[:12])]
    p = read(small,opt)
    assert p["status"] == "inconclusive" and p["zero_event_n"] == 14
    assert p["upper"] == pytest.approx(1-.05**(1/12))
    assert read(d,opt,work_facets=["Criterion"])["reason"] == "two_tasks"


def test_spacing_orientation_and_guards():
    d = mf.load_example()
    opts = dict(step_spacing=(0,2))
    x = read(d,opts)
    assert x["observed_gap"] > 0 and x["upper"] < 0 and x["people"] == 30
    y = read(d.iloc[::-1],opts,difference=("R2","R1"))
    assert x["lower"] == pytest.approx(-y["upper"])
    assert read(d,dict(step_spacing=None))["lower"] is None
    scaled = read(d.assign(Score=3*d.Score-7), opts, rating_min=None, rating_max=None,
                  rating_levels=list(range(-7,10,3)))
    assert x["upper"] == pytest.approx(scaled["upper"])
    assert read(d,opts,selection=None)["use"] == "withheld"
    assert read(pd.concat([d,d.iloc[:1]]),opts)["reason"] == "repeated_cells"
    assert read(d.iloc[1:],opts,planned_assignments=d.drop(columns="Score"))["reason"] == "reconcile_roster"
    assert read(d[d.Person.isin(d.Person.unique()[:9])],opts)["reason"] == "few_people"
    mid = d.query("Criterion=='Content'").assign(Score=1)
    assert read(mid,opts,rating_max=2)["reason"] == "spacing_conflict"
    assert read(mid.assign(Score=0),opts,rating_max=2)["reason"] == "weak_support"
    assert _ratio(np.ones(12),np.arange(12)/12) is None
    for bad in ({},dict(step_spacing=(1,0)),dict(step_spacing=(False,2)),dict(max_rate=.2),
                dict(max_rate=0,max_change=1),dict(step_spacing=(1,float("inf")))):
        with pytest.raises(ValueError):
            read(d,bad)


def test_spacing_contains_exact_marginal_contrasts():
    rng = np.random.default_rng(22)
    for m in [2,3,4,8]:
        for _ in range(30):
            delta = rng.uniform(-2,2)
            step = np.cumsum(np.r_[0.,rng.uniform(.2,1.7,m-1)])
            levels = np.arange(m+1)
            mid = rng.normal()+step.mean()
            eta = np.array([mid-delta/2,mid+delta/2])
            p = np.exp(eta[:,None]*levels - np.cumsum(np.r_[0.,step]))
            p /= p.sum(axis=1,keepdims=True)
            ratio = (p[1]-p[0])@levels/p[:,1:-1].sum()
            if abs(ratio)<1:
                assert _inverse(ratio,m,(.2,1.7),False) <= delta+1.e-10
                assert _inverse(ratio,m,(.2,1.7),True) >= delta-1.e-10


def test_spread_roster():
    works = pd.DataFrame([(str(i)+'-'+t,str(i),t) for i in range(24) for t in ('x','y')],
                         columns=['Work','Unit','Task'])
    for n in [0,1,12,25,48,50]:
        plan = mf.allocate_double_ratings(works,work="Work",n=n,seed=5,
                     plan=dict(difference=("A","B"),crossover="spread"))
        extra = plan["assignments"]
        assert len(extra)==min(n,48) and extra.Unit.nunique()==min(n,24)
        assert not plan["roster"].duplicated(["Work","Rater"]).any()
        log = plan["roster"][["Work","Rater"]].assign(Grade=2)
        audit = mf.audit_double_ratings(plan,log,work="Work",difference=("A","B"))
        assert "people have shared work" in audit["summary"]
        if n==12:
            assert extra.groupby("Task").size().tolist()==[6,6]
            assert extra.groupby("Rater").size().tolist()==[6,6]
