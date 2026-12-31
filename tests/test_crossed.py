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
    last = a.details["impression"]["history"][-1]
    assert last["points"] >= 49 and last["scaled_score"] <= 1.e-5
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


def test_absence_and_blank_cells_are_identical_under_independent_losses():
    d = panel()
    roster = d.drop(columns="Grade")
    lost = (d.Person == 0) | ((d.Task == 1) & (d.Reader == "D"))
    partial = (d.Person == 1) & (d.Task == 1) & (d.Criterion == 1) & (d.Reader == "A")
    kept = d[~(lost | partial)]
    blank = d.assign(Grade=d.Grade.mask(lost | partial))
    held = compare(blank, planned_assignments=roster)
    assert "reconcile_roster" in held.reasons and held.less_severe_reader is None
    for mode in ("rating","person"):
        args = dict(missing="independent", pair_weighting=mode, planned_assignments=roster)
        a = compare(kept, **args)
        b = compare(blank.sample(frac=1,random_state=7), **args)
        assert a.details["returns"] == b.details["returns"] == dict(
            verified=True,lost_people=1,lost_reader_works=64,partial_reader_works=1,lost_returning_people=1)
        x = a.evidence.iloc[-1]
        assert x.ReturningReaders==3 and x.ReturningReaderPeople==119
        assert x.PartialReaderWorks==1 and x.PairWeighting==mode and x.LostPeople==1
        assert pd.notna(x.Estimate) and pd.isna(a.evidence.loc["Median","Lower"])
        assert "No grades imputed" in str(a)
        for col in ["Estimate","SE","WorkSD","PersistentSD","ImpressionSD","PersonSD"]:
            np.testing.assert_allclose(x[col],b.evidence.iloc[-1][col],atol=2e-5)
        point = compare(kept,pair_weighting=mode).evidence.iloc[-1]
        assert point.Estimate == pytest.approx(x.Estimate,abs=1e-6)


def test_loss_checks_do_not_waive_identity_or_selection(monkeypatch):
    d = panel()
    plan = d.drop(columns="Grade")
    kept = d.iloc[1:].copy()
    options = dict(missing="independent",planned_assignments=plan)
    monkeypatch.setattr(_Pairs,"evaluate",lambda *a:pytest.fail("unexpected estimation"))
    for args,reason in [(dict(selection="score"),"score_selection"),
                        (dict(selection="unknown"),"selection_unconfirmed"),
                        (dict(allocation="unknown"),"allocation_review"),
                        (dict(criterion_errors="unknown"),"criterion_errors")]:
        result = compare(kept,**(options|args))
        assert reason in result.reasons and result.status=="withheld"
    na = d.iloc[:1].assign(Grade=np.nan)
    for extra in (na.assign(Person=999),na.assign(Reader=""),na.assign(Reader="D"),
                  kept.iloc[:1],kept.iloc[:1].assign(Grade=np.nan)):
        q = compare(pd.concat([kept, extra],ignore_index=True),**options)
        assert "unverified_returns" in q.reasons and q.status=="withheld"
    with pytest.raises(ValueError,match="Ambiguous numeric IDs"):
        compare(pd.concat([kept,na.assign(Person=np.nan)],ignore_index=True),**options)
    for bad in (dict(missing="independent"),dict(missing="drop"),dict(pair_weighting="pair"),
                dict(pair_weighting="rating",estimator="MML-impression"),
                options|dict(planned_assignments=pd.concat([plan,plan.iloc[:1]]))):
        with pytest.raises(ValueError):
            compare(kept,**bad)
    with pytest.raises(ValueError):
        compare(d.assign(Grade=d.Grade.astype(str).mask(d.index==0,"oops")),**options)


def test_repeat_support_depends_on_returned_grades():
    d = panel(True)
    extra = panel().query("Person==0 and Task==1 and Reader=='A'")
    observed = pd.concat([d,extra],ignore_index=True)
    plan = observed.drop(columns="Grade")
    a = compare(d,planned_assignments=plan,missing="independent")
    assert "no_returning_reader" in a.reasons
    assert a.evidence.iloc[-1].LostReturningPeople==1
    b = compare(observed)
    assert b.evidence.iloc[-1].ReturningReaderPeople==1
    assert b.less_severe_reader is None and pd.isna(b.evidence.iloc[-1].Lower)
    assert set(b.reasons) & {"variance_boundary","single_replication"}


def test_projected_probabilities_and_both_scores_agree_with_nested_integration():
    from mfrmpy._wide_pairs import project
    d = panel().iloc[:32].drop(index=list(range(1,8)))
    for mode in ("person","rating"):
        m = _Pairs(d,d.Grade.to_numpy(),"Reader","Criterion",3,"Task",weighting=mode)
        target = np.ones(4) if mode=="person" else np.array([1,8,8,8])/6.25
        np.testing.assert_allclose(np.asarray(m.units.sum(axis=1)).ravel(),target)
        b = np.r_[np.linspace(-.2,.4,len(m.observed)),np.log1p([.36,.16,.25,.16])]
        prob,grad = m.probabilities(b,65)
        p,j = project(m,b,97,individual=True)
        np.testing.assert_allclose(prob,p,atol=2.e-9)
        np.testing.assert_allclose(grad,j,atol=2.e-8)
        value,g = project(m,b,97,individual=False)
        assert value==pytest.approx(-m.weights @ np.log(prob),abs=2.e-9)
        np.testing.assert_allclose(g,-(m.weights/p)@j,atol=1.e-10)
        def objective(x):
            return project(m,x,97,individual=False)[0]
        numeric = [(objective(b+step)-objective(b-step))/2.e-5 for step in np.eye(len(b))*1e-5]
        np.testing.assert_allclose(g,numeric,atol=2.e-8)
        assert m.shared_works==6


def test_many_reader_design_uses_observed_pairs_only():
    d = panel()
    # Extend the reader labels without changing the rating scale.
    d["Reader"] += (d.Person//12).astype(str)
    m = _Pairs(d,d.Grade.to_numpy(),"Reader","Criterion",3,"Task")
    assert m.wide and not hasattr(m, "incidence")
    assert not hasattr(m,"mask")
    # Check the large-panel integration and the covariance, not just initialization.
    from mfrmpy._crossed import fit
    result = fit(m,("A0","B0"))
    assert result["integration"]=="hermite_projection" and len(result["history"])>0
    assert np.isfinite(result["estimate"])


def test_separate_steps_and_raw_total_diagnostics():
    d = panel()
    a = compare(d, step_structure="criterion")
    q = a.evidence.iloc[-1]
    assert q.StepStructure == "criterion" and not q.Reason
    assert a.centered_steps.shape == (3, 2)
    np.testing.assert_allclose(a.centered_steps.sum(), 0, atol=1.e-12)
    cells = a.criterion_ties
    assert cells.Pairs.sum() == q.TieOpportunities and cells.Observed.sum() == q.ObservedTies
    assert cells.Expected.sum() == pytest.approx(q.ExpectedTies)
    wide = d.pivot(index=["Person", "Task", "Reader"], columns="Criterion", values="Grade")
    for row in cells.itertuples():
        pair = wide.loc[wide.sum(axis=1).eq(row.Total)]
        assert row.Pairs == len(pair) and row.Observed == (pair[0] == pair[1]).sum()
        assert row.Excess == pytest.approx(row.Observed-row.Expected)
    b = compare(d.assign(Grade=d.Grade-2, Criterion=d.Criterion.map({0:"Z", 1:"A"})).sample(
        frac=1, random_state=5), rating_min=-2, rating_max=1, difference=("B","A"),
        step_structure="criterion")
    assert b.evidence.iloc[-1].Estimate == pytest.approx(-q.Estimate, abs=2.e-5)
    np.testing.assert_allclose(a.centered_steps["0"], b.centered_steps["Z"], atol=2.e-5)
    np.testing.assert_array_equal(b.criterion_ties.Total, cells.Total-4)
    np.testing.assert_allclose(b.criterion_ties.Expected, cells.Expected, atol=2.e-4)
    assert not a.variance_components.NearZero.any()
    assert len(a.variance_components) == 4 and a.criterion_returns.empty
    assert compare(d).centered_steps.columns.tolist() == ["shared"]


def test_separate_step_scores_match_finite_differences_and_sparse_integrals():
    from mfrmpy._wide_pairs import project
    d = panel().iloc[:40].drop(index=list(range(1,8)))
    m = _Pairs(d, d.Grade.to_numpy(), "Reader", "Criterion", 3, "Task", steps="criterion",
               weighting="rating")
    b = np.r_[np.linspace(-.2,.4,len(m.observed)),np.log1p([.36,.16,.25,.16])]
    p,j = m.probabilities(b,65)
    u,v = project(m,b,97,individual=True)
    np.testing.assert_allclose(p,u,atol=2.e-9)
    np.testing.assert_allclose(j,v,atol=2.e-8)
    value,g = project(m,b,97,individual=False)
    np.testing.assert_allclose(g,-(m.weights/u)@v,atol=1.e-10)
    for ix,step in enumerate(np.eye(len(b))*1.e-5):
        a = project(m,b+step,97,individual=False)[0]
        c = project(m,b-step,97,individual=False)[0]
        assert g[ix] == pytest.approx((a-c)/2.e-5, abs=1.e-8)
        z = (m.probabilities(b+step,13)[0]-m.probabilities(b-step,13)[0])/2.e-5
        np.testing.assert_allclose(m.probabilities(b,13)[1][:,ix],z,atol=2.e-9)


def test_missing_criterion_does_not_identify_mechanism_or_change_bounds():
    d = panel()
    plan = d.drop(columns="Grade").sample(frac=1, random_state=11)
    lost = ((d.Criterion == 0) & (d.index < 12)) | (d.index < 2)
    a = compare(d[~lost], planned_assignments=plan)
    b = compare(d.assign(Grade=d.Grade.mask(lost)).sample(frac=1, random_state=43),
                planned_assignments=plan)
    assert "reconcile_roster" in a.reasons
    assert a.criterion_ties.empty and a.variance_components.empty
    pd.testing.assert_frame_equal(a.criterion_returns,b.criterion_returns)
    r = a.criterion_returns.set_index("Criterion").loc["0"]
    assert r.Planned == 480 and r.Missing == 6 and r.NoOtherWhenMissing == 1
    assert r.OtherCountWhenMissing == 5 and r.OtherCountWhenReturned == 474
    assert r.OtherMeanWhenMissing == pytest.approx(d.Grade.iloc[3:12:2].mean())
    total = d.loc[(~lost)&d.Criterion.eq(0), "Grade"].sum()
    assert r.MinimumMean == total/480 and r.MaximumMean == (total+18)/480
    bad = pd.concat([d,d.iloc[:1].assign(Grade=np.nan)])
    assert compare(bad,planned_assignments=plan).criterion_returns.empty


def test_distinguish_absent_grade_and_boundary():
    d = panel()
    with pytest.raises(ValueError, match="step_structure"):
        compare(d,step_structure="free")
    with pytest.raises(ValueError, match="step_structure"):
        compare(d,step_structure="criterion",estimator="MML-impression")
    a = compare(d.assign(Grade=d.Grade.mask((d.Grade==1)&(d.Criterion==1),2)),step_structure="criterion")
    assert "unused_criterion_category" in a.reasons and a.centered_steps.empty
    b = compare(d.assign(Grade=(d.Grade>=2).astype(int)),rating_max=1,step_structure="criterion")
    assert "binary_steps" in b.reasons
    data = mf.load_example()
    a = mf.compare_raters(data,person="Person",facets=["Rater","Task","Criterion"],score="Score",
        rater="Rater",difference=("R1","R2"),work_facets=["Task"],rating_min=0,rating_max=5,
        target="severity",estimator="Pairwise-impression",allocation="independent",
        selection="planned",reader_errors="independent",criterion_errors="dependent")
    row = a.variance_components.set_index("Component").loc["work"]
    assert row.NearZero and row.AtFloor and row.LossSlope>0
    assert pd.isna(a.evidence.iloc[-1].Lower) and a.less_severe_reader is None


@pytest.mark.parametrize("seed, temporary, boundary", [(498, .4, True), (341, 0., False)])
def test_precision_changes_small_variance_in_both_directions(seed, temporary, boundary):
    # The coarse rule returns an interval in the first case and holds
    # it in the second. Independent 97-point optimizations reverse both.
    from scipy.special import ndtr
    rng = np.random.default_rng([65001, seed])
    z = rng.normal(size=(120,1,1,1)) + .65*rng.normal(size=(120,2,1,1))
    z = z + .8*rng.normal(size=(120,1,4,1)) + temporary*rng.normal(size=(120,2,4,1))
    eta = z - np.array([-.35,.35])[None,:,None,None]
    eta = eta - np.array([.6,-.6,.3,-.3])[None,None,:,None] - [-.2,.2]
    p = softmax(eta[...,None]*np.arange(4)+[0,.9,.9,0], axis=-1)
    u = ndtr(rng.normal(size=eta.shape))
    y = (u[...,None] > p.cumsum(-1)[...,:3]).sum(-1)
    d = panel()
    d["Grade"] = y[d.Person, d.Task, d.Reader.map("ABCD".index), d.Criterion]
    a = compare(d)
    last = a.details["impression"]["history"][-1]
    assert last["points"] >= 49 and last["scaled_score"] <= 1.e-5
    row = a.evidence.iloc[-1]
    assert bool(pd.isna(row.Lower)) == boundary
    assert row.ImpressionSD == pytest.approx(.001 if boundary else .02018, abs=.0005)
