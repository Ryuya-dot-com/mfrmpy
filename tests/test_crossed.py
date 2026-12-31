"""Four dependence classes, randomized scoring checks and negative controls."""
from itertools import product

import numpy as np
import pandas as pd
import pytest
from scipy.special import softmax

import mfrmpy as mf
from mfrmpy._crossed import _Pairs
from mfrmpy._scoring_experiment import _tetrachoric


def panel(rotate=False):
    rng = np.random.default_rng([63011,1])
    z = rng.normal(size=(120,1,1,1)) + .65*rng.normal(size=(120,2,1,1))
    z = z + .8*rng.normal(size=(120,1,4,1)) + .4*rng.normal(size=(120,2,4,1))
    z -= np.array([-.35,.35])[None,:,None,None]
    eta = z - np.array([.6,-.6,.3,-.3])[None,None,:,None] - [-.2,.2]
    p = softmax(eta[...,None]*np.arange(4)+[0,.9,.9,0],axis=-1)
    y = (rng.random(eta.shape)[...,None] > p.cumsum(-1)[...,:3]).sum(-1)
    teams = ("AB","AC","AD","BD","CD","BC")
    return pd.DataFrame([(i,t,r,c,y[i,t,"ABCD".index(r),c])
                         for i,t,r,c in product(range(120),range(2),"ABCD",range(2))
                         if (r in teams[i%6]) != (rotate and bool(t))],
                        columns=["Person","Task","Reader","Criterion","Grade"])


def compare(data, **kw):
    opts = dict(person="Person",rater="Reader",facets=["Reader","Task","Criterion"],score="Grade",
                work_facets=["Task"],rating_min=0,rating_max=3,difference=("A","B"),
                reader_errors="independent",selection="planned",allocation="independent",
                estimator="Pairwise-impression",target="severity",criterion_errors="dependent")
    return mf.compare_raters(data, **(opts|kw))


def test_all_four_covariances_and_singleton_score():
    d = panel().iloc[:24].drop(index=[9,10,11,12,13,14,15,19])
    m = _Pairs(d,d.Grade.to_numpy(),"Reader","Criterion",3,"Task")
    np.testing.assert_allclose(np.asarray(m.units.sum(axis=1)).ravel(),1.)
    assert all(len(v) for v in m.parts)
    b = np.r_[np.linspace(-.4,.4,len(m.observed)),np.log1p([.64,.36,.49,.25])]
    p, jac = m.probabilities(b,13)
    for j,step in enumerate(np.eye(len(b))*1.e-5):
        numeric = (m.probabilities(b+step,13)[0]-m.probabilities(b-step,13)[0])/2.e-5
        np.testing.assert_allclose(jac[:,j],numeric,atol=2.e-9)
    # Integrate directly over the second location conditional on the first.
    x,w = np.polynomial.hermite.hermgauss(55)
    x,w = x*np.sqrt(2),w/np.sqrt(np.pi)
    n = m.design.shape[1]
    def prob(cell,z):
        loc = m.design[cell//4] @ b[:n]
        return softmax((z-loc)[...,None]*np.arange(4)+np.r_[0.,b[n:-4],0.],axis=-1)[...,cell%4]
    v = .64+.36+.49+.25
    p,_ = m.probabilities(b,49)
    for group,cov in zip(m.parts,[.64,.64+.49,.64+.36,v,v],strict=True):
        for j in group:
            a = prob(m.left[j],np.sqrt(v)*x)
            z = x[:,None]*cov/np.sqrt(v)+np.sqrt(max(0.,v-cov**2/v))*x
            other = prob(m.right[j],z)@w if m.right[j]>=0 else 1.
            assert p[j] == pytest.approx(w@(a*other),abs=2.e-7)


def test_r_reproduction_and_invariance():
    d = panel()
    a = compare(d)
    x = a.evidence.iloc[-1]
    assert x.SEType=="person_cluster_sandwich" and a.less_severe_reader=="B"
    assert x.Estimate==pytest.approx(-.9422545,abs=.0004)
    assert x.SE==pytest.approx(.2938843,abs=.00015)
    assert x.PersistentSD==pytest.approx(.849496,abs=.0004)
    assert x.ImpressionSD==pytest.approx(.450912,abs=.0007)
    assert x.PersistentSD_SE>0 and x.ImpressionSD_SE>0
    assert x.ReturningReaderPeople==120 and "temporary" in str(a)
    d = d.sample(frac=1,random_state=3).replace({"Reader":{"A":"Z"}})
    q = compare(d.assign(Task=1-d.Task,Criterion=1-d.Criterion,Grade=d.Grade+1),
                difference=("B","Z"),rating_min=1,rating_max=4).evidence.iloc[-1]
    np.testing.assert_allclose([x.Estimate,x.Lower,x.Upper,x.PersistentSD,x.ImpressionSD],
                               [-q.Estimate,-q.Upper,-q.Lower,q.PersistentSD,q.ImpressionSD],atol=3.e-5)


def test_rotating_panel_maintains_budget_but_cannot_separate_shifts():
    a = compare(panel(True))
    assert a.details["impression"]["support"]["returning_reader"]["pairs"]==0
    assert "no_returning_reader" in a.reasons and a.less_severe_reader is None
    assert pd.notna(a.evidence.loc["Median","Estimate"])
    assert pd.isna(a.evidence.iloc[-1].Estimate)
    d = panel()
    assert "no_repeated_people" in compare(d[d.Task==0]).reasons
    assert "no_repeated_criteria" in compare(d[d.Criterion==0]).reasons
    with pytest.raises(ValueError,match="task facet"):
        compare(d,work_facets=[],facets=["Reader","Criterion"])


@pytest.mark.parametrize("options,why",[
    (dict(reader_errors="shared"),"reader_errors"),(dict(criterion_errors="unknown"),"criterion_errors"),
    (dict(allocation="ability"),"allocation_review"),(dict(selection="score"),"score_selection")])
def test_no_assumption_switch(options,why,monkeypatch):
    monkeypatch.setattr(_Pairs,"evaluate",lambda *a:pytest.fail("unexpected estimation"))
    a = compare(panel(),**options)
    assert why in a.reasons and a.status=="withheld" and a.evidence.iloc[-1].Use=="withheld"


def test_illustration_boundary():
    a = compare(mf.load_example(),facets=["Rater","Criterion","Task"],score="Score",rating_max=5,
                difference=("R1","R2"),rater="Rater")
    q = a.evidence.iloc[-1]
    assert q.VarianceBoundary=="work" and q.Use=="sensitivity_only"
    assert a.less_severe_reader is None and pd.isna(q.SE)


def experiment():
    roster = pd.DataFrame({"ID":np.arange(400)})
    plan = mf.plan_scoring_experiment(roster,person="ID",seed=400)
    rng = np.random.default_rng(481)
    x = rng.integers(0,4,400)
    y = rng.integers(0,4,400)
    shown = plan.Display.eq("shown") & plan.Rubric.eq("revised")
    y[shown & (plan.ID%5!=0)] = x[shown & (plan.ID%5!=0)]
    return plan,plan.assign(X=x,Y=y)


def check(d,plan,**kw):
    opts = dict(person="ID",criteria=("X","Y"),cutoffs=(2,2),rating_min=0,rating_max=3,
                design="randomized",planned_assignments=plan)
    return mf.compare_scoring_experiment(d,**(opts|kw))


def test_assignment_reconciliation_and_boundaries():
    plan,d = experiment()
    assert plan.groupby(["Rubric","Display"]).size().eq(100).all()
    pd.testing.assert_frame_equal(plan,mf.plan_scoring_experiment(plan[["ID"]],person="ID",seed=400))
    a = check(d.sample(frac=1,random_state=4),plan)
    assert len(a["contrasts"])==22
    assert a["contrasts"].iloc[-1].Estimate>.4
    # The interaction is nominally significant, but does not survive the family of 22.
    tests = a["contrasts"].sort_values("P")
    holm = (tests.P*np.arange(len(tests),0,-1)).cummax().clip(upper=1.)
    np.testing.assert_allclose(tests.HolmP, holm)
    interaction = a["contrasts"].iloc[-1]
    assert interaction.P < .05 < interaction.HolmP
    assert (a["contrasts"].HolmP>=a["contrasts"].P).all()
    b = check(d.assign(X=d.X-1,Y=d.Y-1),plan,cutoffs=(1,1),rating_min=-1,rating_max=2)
    pd.testing.assert_series_equal(a["contrasts"].HolmP,b["contrasts"].HolmP)
    switched = d.copy()
    pair = [0,d.index[d.Display!=d.Display.iloc[0]][0]]
    switched.loc[pair,"Display"] = d.loc[pair[::-1],"Display"].values
    for out in (check(switched,plan),check(d,plan,design="unknown"),check(d,None),check(d.iloc[1:],plan)):
        assert out["use"]=="descriptive" and out["contrasts"].P.isna().all()
        assert out["contrasts"].HolmP.isna().all()


def test_tetrachoric_known_solution_and_empty_cells():
    rho,var = _tetrachoric(np.array([[33,17],[17,33]]))
    assert rho==pytest.approx(np.sin(2*np.pi*(.33-.25)),abs=1.e-10)
    assert var>0
    plan,d = experiment()
    a = check(d.assign(Y=d.X),plan)
    assert a["contrasts"].tail(4).HolmP.isna().all()
    assert a["contrasts"].tail(4).Reason.eq("empty_or_unstable_cell").all()
    assert a["contrasts"].iloc[:18].P.notna().all()


@pytest.mark.parametrize("bad",["duplicate","missing","cutoff","protocol","criterion","seed"])
def test_invalid_protocol(bad):
    plan,d = experiment()
    with pytest.raises(ValueError):
        if bad=="duplicate":
            check(pd.concat([d,d.iloc[:1]]),plan)
        if bad=="missing":
            check(d.assign(Y=d.Y.mask(d.ID==1)),plan)
        if bad=="cutoff":
            check(d,plan,cutoffs=(0,2))
        if bad=="protocol":
            check(d.assign(Display="unknown"),plan)
        if bad=="criterion":
            check(d,plan,criteria=("X","X"))
        if bad=="seed":
            mf.plan_scoring_experiment(plan,person="ID",seed=True)
