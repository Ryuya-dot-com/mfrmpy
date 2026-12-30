"""Repeated tasks, distinct units of replication and independent protocol arms."""
from itertools import product
from math import comb

import numpy as np
import pandas as pd
import pytest
from scipy.special import softmax, ndtr

import mfrmpy as mf
from mfrmpy import _impression as model


def sample():
    rng = np.random.default_rng([62011, 1])
    th = rng.normal(size=(60,1,1,1))
    work = rng.normal(size=(60,2,1,1))
    h = rng.normal(size=(60,2,2,1))
    eta = (th+.65*work+.8*h - np.array([-.35,.35])[None,:,None,None]
           - np.array([.6,-.6])[None,None,:,None] - [-.2,.2])
    p = softmax(eta[...,None]*np.arange(4)+[0,.9,.9,0],axis=-1)
    noise = rng.normal(size=(60,2,2,2))
    y = (ndtr(noise)[...,None] > p.cumsum(-1)[...,:3]).sum(-1)
    d = pd.DataFrame(product(range(60),"UV","AB","XY"),columns=["Person","Task","Reader","Criterion"])
    return d.assign(Grade=y.ravel())


def fit(d, **kwargs):
    opts = dict(person="Person", facets=["Task","Reader","Criterion"], rater="Reader", score="Grade",
                work_facets=["Task"], rating_min=0, rating_max=3, difference=("A","B"),
                target="severity", reader_errors="independent", allocation="independent",
                selection="planned", criterion_errors="dependent", estimator="MML-impression")
    return mf.compare_raters(d, **(opts | kwargs))


def test_unequal_masks_nested_integral_and_score():
    d = sample().iloc[:32].drop(index=[1,4,5,6,7,10,12,13,26])
    m = model._Likelihood(d, d.Grade.to_numpy(), "Reader", "Criterion", 3, "Task")
    b = np.r_[.4,-.5,.3,.6,.8,.9,np.log1p([.81,.49,.64])]
    order = (15,11,9)
    value, gradient = m.evaluate(b, order)
    numeric = [(m.evaluate(b+e,order)[0]-m.evaluate(b-e,order)[0])/.00002
               for e in np.eye(len(b))*.00001]
    np.testing.assert_allclose(gradient, numeric, atol=1.e-7)
    # No sufficient-statistic grouping. Form every category probability directly.
    nodes, weights = zip(*(np.polynomial.hermite.hermgauss(q) for q in order))
    x,y,h = [np.sqrt(2)*s*a for a,s in zip(nodes,(.9,.7,.8))]
    px,py,ph = [v/np.sqrt(np.pi) for v in weights]
    ll = 0.
    for _, person in d.groupby("Person"):
        joint = np.ones_like(x)
        for t, work in person.groupby("Task"):
            part = np.ones((len(x),len(y)))
            for r, marks in work.groupby("Reader"):
                z = x[:,None,None]+y[:,None]+h-b["AB".index(r)]-.6*(t=="V")
                prob = np.ones_like(z)
                for mark in marks.itertuples():
                    eta = z-.3*(mark.Criterion=="Y")
                    prob *= softmax(eta[...,None]*np.arange(4)+[0,.8,.9,0],axis=-1)[...,mark.Grade]
                part *= prob@ph
            joint *= part@py
        ll += np.log(joint@px)
    assert -value == pytest.approx(ll,abs=1.e-10)


def test_same_rsm_as_independent_testlet_fit_and_renaming():
    d = sample()
    a = fit(d)
    x = a.evidence.loc["MML-impression"]
    # R 0.4.4, centered facet levels, observed-information model SE.
    keys = ["Estimate","SE","PersonSD","WorkSD","ImpressionSD"]
    np.testing.assert_allclose(x[keys[:2]].to_numpy(float),[-1.0046344,.20485545],atol=1.e-5)
    # The default 13-node optimum differs from the finer R result. Check the
    # reported quadrature displacement against that independent difference.
    reference = np.array([1.025775,.683359,.931850])
    step = a.details["impression"]["history"][-1]["sd_step"]
    actual = x[keys[2:]].to_numpy(float)
    assert max(abs(actual-reference)) < .0002
    np.testing.assert_allclose(actual+list(step.values()), reference, atol=2.e-6)
    assert x.Lower < x.Upper < 0 and a.less_severe_reader=="B"
    assert x.PersonSD_SE > 0 and x.WorkSD_SE > 0 and x.ImpressionSD_SE > 0
    assert a.details["impression"]["shared_works"] == 120
    changed = d.sample(frac=1,random_state=44).replace({"Reader":{"A":"Z"},"Task":{"U":"W"},
                                                         "Criterion":{"Y":"C"}})
    q = fit(changed.assign(Grade=changed.Grade-1),rating_min=-1,rating_max=2,
            difference=("B","Z"),facets=["Criterion","Reader","Task"]).evidence.iloc[-1]
    np.testing.assert_allclose(x[keys].to_numpy(float),q[keys].to_numpy(float)*[-1,1,1,1,1],atol=2.e-5)
    assert q.Lower == pytest.approx(-x.Upper,abs=2.e-5)


def test_clear_boundaries_on_bundled_example():
    a = fit(mf.load_example(),facets=["Task","Rater","Criterion"],rater="Rater",score="Score",
            rating_max=5,difference=("R1","R2"))
    x = a.evidence.iloc[-1]
    assert x.VarianceBoundary == "work, impression" and "at boundary" in a.summary
    assert x.Estimate == pytest.approx(.61373,abs=.0001)
    assert pd.isna(x.Lower) and pd.isna(x.WorkSD_SE) and x.Use=="sensitivity_only"
    assert a.less_severe_reader is None


def test_no_fallback_without_required_replication():
    d = sample()
    assert "no_repeated_people" in fit(d[d.Task=="U"]).reasons
    assert "no_repeated_criteria" in fit(d[d.Criterion=="X"]).reasons
    one = d[(d.Reader=="A")==((d.Person%2 == 0) == (d.Task=="U"))]
    assert "no_shared_works" in fit(one).reasons
    assert "repeated_cells" in fit(pd.concat([d,d.iloc[:1]])).reasons
    assert "reconcile_roster" in fit(d.assign(Grade=d.Grade.mask(d.index==3))).reasons
    assert "criterion_errors" in fit(d,criterion_errors="unknown").reasons
    assert "allocation_review" in fit(d,allocation="unknown").reasons
    with pytest.raises(ValueError,match="work_facets"):
        fit(d,work_facets=["Reader"])
    with pytest.raises(ArithmeticError,match="rank_deficient"):
        sub = d[(d.Task=="U")==(d.Reader=="A")]
        model._Likelihood(sub,sub.Grade.to_numpy(),"Reader","Criterion",3,"Task")


def panel():
    # At totals 2 and 4 there are 3 of 6 and 2 of 5 ties, all in the first arm.
    marks = [(1,1)]*3 + [(2,0)]*3 + [(2,2)]*2 + [(1,3)]*3 + [(0,0),(0,1)]
    d = pd.DataFrame(marks, columns=["X","Y"])
    return d.assign(ID=range(len(d)), Arm=list("AAABBBAABBBAB"))


def compare(d, **extra):
    kw = dict(person="ID",protocol="Arm",procedures=("A","B"),criteria=("X","Y"),
              rating_min=0,rating_max=3,design="randomized")
    return mf.compare_criterion_ties(d,**(kw | extra))


def test_conditional_product_and_orientation():
    d = panel()
    x = compare(d)
    assert x["conditional_p"] == pytest.approx(2/(comb(6,3)*comb(5,2)))
    assert x["informative_people"] == 11 and x["observed_ties"] == 5
    assert x["expected_ties"] == pytest.approx(1.5+.8)
    q = compare(d.sample(frac=1,random_state=2),procedures=("B","A"),criteria=("Y","X"))
    assert q["conditional_p"] == pytest.approx(x["conditional_p"]) and q["observed_ties"] == 0
    assert compare(d,design="unknown")["conditional_p"] is None
    assert compare(d.assign(X=0,Y=1))["reason"] == "no_informative_totals"


@pytest.mark.parametrize("problem",["missing","repeated","extra","outside","blank","same","fraction"])
def test_protocol_restrictions(problem):
    d = panel()
    if problem == "fraction":
        d["Y"] = d.Y.astype(float)
        d.loc[0,"Y"] = .3
    elif problem == "missing":
        d.loc[0,"X"] = np.nan
    elif problem == "extra":
        d.loc[0,"Arm"] = "C"
    elif problem == "repeated":
        d.loc[0,"ID"] = 4
    elif problem == "outside":
        d.loc[0,"X"] = 4
    elif problem == "blank":
        d.loc[0,"Arm"] = " "
    with pytest.raises(ValueError):
        compare(d, criteria=("X","X") if problem=="same" else ("X","Y"))
