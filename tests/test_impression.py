"""Reader-by-work variation, common-scale orientation and fixed-budget exchanges."""
from itertools import combinations, product

import numpy as np
import pandas as pd
import pytest
from scipy.special import softmax
from scipy.stats import norm

import mfrmpy as mf
from mfrmpy import _impression as model


def data(shift=1., rep=1):
    rng = np.random.default_rng([6002, rep])
    ability = rng.normal(size=(60,1,1))
    u = rng.random((60,2,2))
    rng.random((60,2))
    eta = (ability + shift*rng.normal(size=(60,2,1))
           - np.array([.6,-.6])[None,:,None] - np.array([-.2,.2]))
    p = softmax(eta[...,None]*np.arange(4)+[0,.9,.9,0],axis=3)
    y = (u[...,None]>p.cumsum(3)[:,:,:,:3]).sum(3)
    d = pd.DataFrame(product(range(60),"AB","XY"),columns=["ID","Reader","Criterion"])
    return d.assign(Grade=y.ravel())


def compare(d, **kw):
    opts = dict(person="ID", rater="Reader", facets=["Reader","Criterion"], score="Grade",
                difference=("A","B"), work_facets=[], rating_min=0, rating_max=3,
                reader_errors="independent", criterion_errors="dependent", target="severity",
                estimator="MML-impression", allocation="independent", selection="planned")
    return mf.compare_raters(d, **(opts|kw))


def test_marginal_gradient_and_pattern_probabilities():
    # Compare actual pattern products to grouped sufficient statistics on an incomplete panel.
    d=data().iloc[:12].drop(index=[1,6,7]).rename(columns={"ID":"Person"})
    d["Grade"]=[0,2,1,3,0,1,2,1,2]
    lik=model._Likelihood(d, d.Grade.to_numpy(), "Reader","Criterion",3)
    b=np.array([.2,-.31,.35,.5,.7,np.log1p(.8**2),np.log1p(.6**2)])
    f,g=lik.evaluate(b,(25,21))
    numeric=[(lik.evaluate(b+e,(25,21))[0]-lik.evaluate(b-e,(25,21))[0])/.00002
             for e in np.eye(len(b))*.00001]
    np.testing.assert_allclose(g,numeric,atol=1.e-7)
    z=np.arange(-8.,8.01,.08)
    grid=z[:,None]*.8+z*.6
    w=norm.pdf(z)*.08
    ll=0.
    for _,group in d.groupby("Person"):
        prob=np.ones(len(z))
        for r,marks in group.groupby("Reader"):
            part=np.ones_like(grid)
            for _,row in marks.iterrows():
                eta=grid-b["AB".index(r)]-b[2]*(row.Criterion=="Y")
                part*=softmax(eta[...,None]*np.arange(4)+[0,.5,.7,0],axis=2)[:,:,row.Grade]
            prob*=part@w
        ll+=np.log(prob@w)
    assert f==pytest.approx(-ll,abs=2.e-6)


def test_direction_labels_and_variances():
    d=data()
    a=compare(d)
    x=a.evidence.loc["MML-impression"]
    assert x.Estimate==pytest.approx(-1.162,abs=.001)
    assert x.Lower<x.Estimate<x.Upper<0 and a.less_severe_reader=="B"
    assert x.ImpressionSD==pytest.approx(1.043,abs=.001)
    assert x.TieOpportunities==38 and x.ObservedTies==16
    assert x.ExpectedTies==pytest.approx(19.202,abs=.001)
    assert "exaggerate" in a.summary
    b=d.sample(frac=1,random_state=3).replace({"Reader":{"A":"Z","B":"Y"},
                                               "Criterion":{"X":"second","Y":"first"}})
    q=compare(b,difference=("Y","Z")).evidence.loc["MML-impression"]
    np.testing.assert_allclose([x.Estimate,x.SE,x.Lower,x.Upper,x.WorkSD,x.ExpectedTies],
                               [-q.Estimate,q.SE,-q.Upper,-q.Lower,q.WorkSD,q.ExpectedTies],atol=2.e-5)
    shifted=compare(d.assign(Grade=d.Grade+2),rating_min=2,rating_max=5)
    assert shifted.evidence.loc["MML-impression"].Estimate==pytest.approx(x.Estimate)
    assert a.details["impression"]["history"][-1]["curvature_change"]<=.02


@pytest.mark.parametrize("kw,reason",[
    ({"reader_errors":"unknown"},"reader_errors"),({"reader_errors":"shared"},"reader_errors"),
    ({"criterion_errors":"unknown"},"criterion_errors"),
    ({"allocation":"ability"},"allocation_review"),({"allocation":"unknown"},"allocation_review"),
    ({"selection":"score"},"score_selection"),({"selection":None},"selection_unconfirmed")])
def test_no_assumption_switch(monkeypatch,kw,reason):
    monkeypatch.setattr(model,"_solve",lambda *a: pytest.fail("unjustified fit"))
    x=compare(data(),**kw)
    assert reason in x.reasons and x.status=="withheld"
    assert list(x.evidence.index)==["Median","MML-impression"]
    assert pd.isna(x.evidence.iloc[1].Estimate)


def test_data_and_model_limits():
    d=data()
    with pytest.raises(ValueError,match="one work"):
        compare(d,work_facets=["Criterion"])
    with pytest.raises(ValueError,match="ordinary MML"):
        compare(d,criterion_errors="independent")
    assert "repeated_cells" in compare(pd.concat([d,d.iloc[[0]]])).reasons
    assert "reconcile_roster" in compare(d.assign(Grade=d.Grade.mask(d.index==0))).reasons
    assert "unused_category" in compare(d,rating_max=4).reasons
    assert "insufficient_blocks" in compare(d[d.Criterion=="X"]).reasons
    assert "identical_profiles" in compare(d.assign(Grade=np.repeat(d.Grade.values[::2],2))).reasons
    q=compare(data(shift=0,rep=0))
    r=q.evidence.loc["MML-impression"]
    assert r.Reason=="variance_boundary" and r.Use=="sensitivity_only"
    assert r.VarianceBoundary=="impression" and pd.notna(r.Estimate) and pd.isna(r.Lower)
    assert q.less_severe_reader is None
    assert compare(d,estimator=None).status=="withheld"


def test_numerical_failure_keeps_original_scores(monkeypatch):
    d=data()
    original=model._Likelihood.evaluate
    def perturbed(self,b,order):
        val,g=original(self,b,order)
        if order[0]>=25:
            val+=order[0]
        return val,g
    monkeypatch.setattr(model._Likelihood,"evaluate",perturbed)
    q=compare(d)
    assert "impression_quadrature" in q.reasons and pd.isna(q.evidence.iloc[1].Estimate)
    assert q.evidence.iloc[0].Use=="descriptive"


def roster():
    panels=[p for p,n in zip(combinations("ABCD",2),(1,8,1,1,8,1)) for _ in range(n)]
    d=pd.DataFrame([(i,r) for i,p in enumerate(panels) for r in p],columns=["Item","Judge"])
    return d.astype({"Judge":"category"})


def plan(d,**kw):
    return mf.plan_overlap(d,work="Item",rater="Judge",**kw)


def test_budget_objectives_and_labels():
    d=roster()
    old=d.copy()
    target=plan(d,difference=("A","B"))
    p=target["plan"]
    pd.testing.assert_frame_equal(d,old)
    for col in d:
        pd.testing.assert_series_equal(p[col].value_counts(),d[col].value_counts())
    assert not p.duplicated().any()
    q=target["metrics"]
    assert q.loc["After","TargetResistance"]<q.loc["Before","TargetResistance"]
    assert q.loc["After","WorstResistance"]<=q.loc["Before","WorstResistance"]
    assert not q.Fragile.any()
    avg=plan(d)["metrics"]
    assert avg.loc["After","MeanResistance"]<q.loc["After","MeanResistance"]
    assert plan(d,eligible=d)["swaps"].empty
    assert plan(d,max_swaps=1)["limit_reached"]
    renamed=d.assign(Judge=d.Judge.cat.rename_categories(["Z","Y","P","Q"]))
    rev=plan(renamed,difference=("Y","Z"))
    pd.testing.assert_frame_equal(q,rev["metrics"])
    np.testing.assert_array_equal(p.Judge.cat.codes,rev["plan"].Judge.cat.codes)


def test_pairwise_loss_and_input_contract():
    d=roster()
    q=plan(d.iloc[:4],difference=("B","C"))
    assert q["metrics"].Fragile.all()
    for invalid in [d.assign(Grade=0),d.assign(Item=" "),pd.concat([d,d]),d.iloc[[0,1,-1,-2]]]:
        with pytest.raises(ValueError):
            plan(invalid)
    with pytest.raises(ValueError):
        plan(d,difference=("A","A"))
    with pytest.raises(ValueError):
        plan(d,eligible=d.iloc[1:])
    with pytest.raises(ValueError):
        plan(d,eligible=d.assign(Item=d.Item.astype(str)))
    with pytest.raises(ValueError):
        plan(d,max_swaps=True)
