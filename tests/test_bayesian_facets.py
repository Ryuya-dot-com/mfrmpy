"""Independent design screens, conditional grade laws and public type surface."""
import itertools

import numpy as np
import pandas as pd
import pytest
import mfrmpy as mf
from mfrmpy._core import bayes_facets as b

BASIC = dict(person="p", design="judge + task", score="y", rating_levels=[.5, 2, 3.5],
             hierarchy=dict(performance="w", rater="judge"), random=["task","judge"])


def ratings():
    return pd.DataFrame([(f"P{p}", f"W{p}{t}", str(t), r, [.5,2,3.5][(p+t+(r=="B"))%3])
                         for p,t,r in itertools.product(range(3), range(2), "AB")],
                        columns=["p","w","task","judge","y"])


@pytest.mark.parametrize("variant, reason", [
    ("single", "no_independent_co_ratings"), ("disjoint", "disconnected_co_ratings"),
    ("constant", "insufficient_replication"), ("tied", "no_grade_variation"),
    ("adaptive", "selection_not_planned"), ("binary", "binary_requires_calibrated_spread"),
    ("rank", "additive_design_rank_deficient"),
])
def test_hold_precedes_pymc(variant, reason, monkeypatch, tmp_path):
    d = ratings()
    spec = BASIC.copy()
    if variant == "single":
        d = d.groupby("w").head(1).assign(judge=list("ABBABA")).reset_index(drop=True)
    elif variant == "disjoint":
        d.loc[d.p=="P2", "judge"] = ["C","D"]*2
    elif variant == "constant":
        d = d[d.task=="1"].reset_index(drop=True)
    elif variant == "tied":
        d["y"] = 2
    elif variant == "adaptive":
        spec.update(selection="score")
    elif variant == "binary":
        d.y = (d.y > 1).astype(int)
        spec.update(rating_levels=[0,1])
    elif variant == "rank":
        d.task = d.p
    monkeypatch.setattr(b, "_sample", lambda _: pytest.fail("invalid design reached sampler"))
    audit = mf.check_design(d, **spec)
    assert not audit["ok"] and reason in audit["reason"]
    assert reason in audit["summary"] and "Design withheld" in audit["summary"]
    fit = mf.fit(d, method="Bayes", **spec)
    assert not fit.tables("measures") and reason in fit.report()
    path = tmp_path/"hold.mfrm"
    fit.save(path)
    restored = mf.load_project(path)
    assert reason in str(restored) and "withheld" in restored.summary().Value.tolist()
    with pytest.raises(ValueError, match="tables only"):
        restored.plot()
    with pytest.raises(ValueError, match="fit time"):
        restored.diagnose()
    restored["bayes_analysis"]["reason"] = ""
    with pytest.raises(mf.ProjectError):
        restored.tables()


def test_units_ordinal_scores_and_criterion():
    d = ratings()
    d.index = [4]*len(d)
    audit = mf.check_design(d, **BASIC)
    assert audit["ok"] and audit["design"]["SharedUnits"] == 6
    d.iloc[0,-1] = 99.
    out = mf.check_design(d, missing_codes=99., **BASIC)
    assert out["ok"] and out["design"]["Missing"]==1 and out["design"]["SharedUnits"]==5
    d = ratings()
    both = pd.concat([d.assign(trait="a"),d.assign(trait="b")])
    args = dict(BASIC, design="task + judge + trait", hierarchy=dict(BASIC["hierarchy"],criterion="trait"))
    assert mf.check_design(both,**args)["design"]["SharedUnits"]==12
    with pytest.raises(ValueError, match="Repeated reader"):
        mf.check_design(pd.concat([d,d]), **BASIC)
    with pytest.raises(ValueError, match="Each performance"):
        mf.check_design(d.assign(w="x"), **BASIC)
    with pytest.raises(ValueError, match="Repeated person"):
        mf.check_design(pd.concat([d,d]), **dict(BASIC,hierarchy=None))


@pytest.mark.parametrize("change", [
    dict(model="PCM"),dict(method="MML"),dict(random="task"),dict(control={"seed":True}),
    dict(control={"target_accept":1}),dict(hierarchy={"performance":"w"}),
    dict(control={"tun":90}),dict(random=["judge","judge"]),dict(random=["X"]),
    dict(anchors=[dict(Facet="task",Level="0",Anchor=0)]),dict(hierarchy=dict(BASIC["hierarchy"],spread=-1)),
    dict(interval_requests=[dict(facet="judge",difference=["A","absent"])]),
    dict(population_prior_sd=-1),dict(outputs="pca"),
])
def test_no_silent_fallback(change):
    with pytest.raises(ValueError):
        mf.fit(ratings(),**(dict(BASIC,method="Bayes") | change))


def test_ideal_grades_and_replication_match_direct_sums():
    data = ratings()
    options = dict(person_col="p",facet_cols=["judge","task"],score_col="y")
    plan = b._prepare(data,options,["judge"],BASIC["hierarchy"],None,[.5,2,3.5],None,None)
    dims = (2,4)
    draws = dict(steps=np.broadcast_to([-.5,.5],dims+(2,)),effect0=np.zeros(dims+(3,)),
                 effect1=np.broadcast_to([.4,-.25],dims+(2,)),effect2=np.zeros(dims+(2,)),
                 noise=np.full(dims+(1,),.8),sd1=np.zeros(dims))
    grades = np.arange(3.)
    def classify(s):
        p = np.exp(-.5*((grades[None,:] - grades[:,None]+s)/.8)**2)
        return p / p.sum(axis=1,keepdims=True)
    mass = np.exp([0.,.5,0.])*classify(.4)[:,0]*classify(-.25)[:,1]
    mass /= mass.sum()
    mean, probs = b._quality(plan,draws)
    np.testing.assert_allclose(probs[0],mass)
    np.testing.assert_allclose(mean[...,0],mass@grades)
    preds = b._predictions(plan,draws)
    assert len(preds)==2*len(data)
    assert preds.iloc[0].Row==1 and preds.iloc[1].ReplacedFacet=="judge"
    assert list(preds.filter(regex=r"^P\(")) == ["P(0.5)", "P(2)", "P(3.5)"]
    assert list(b._grade_columns([0.,1.,2.], [0.,0.,1.])) == ["P(0)", "P(1)", "P(2)"]
    pred = preds.filter(regex=r"^P\(").to_numpy()
    np.testing.assert_allclose(pred.sum(axis=1),1)
    np.testing.assert_allclose(pred[0],mass@classify(.4))
    np.testing.assert_allclose(pred[1],mass@classify(0.))
    plan = b._prepare(data,options,["judge"],None,None,[.5,2,3.5],None,None)
    pred = b._predictions(plan,draws).filter(regex=r"^P\(").to_numpy()
    for i, x in enumerate((-.4,0)):
        q = np.exp([0.,x+.5,2*x])
        np.testing.assert_allclose(pred[i],q/q.sum())


def test_posterior_intervals_and_hold_in_manifest(monkeypatch, tmp_path):
    from types import SimpleNamespace

    draws = dict(steps=np.zeros((2,4,2)), effect0=np.zeros((2,4,3)),
                 effect1=np.zeros((2,4,2)), effect2=np.zeros((2,4,2)),
                 noise=np.full((2,4,1),.8), sd1=np.ones((2,4)), sd2=np.ones((2,4)))
    dataset = SimpleNamespace(data_vars={k: SimpleNamespace(values=v) for k,v in draws.items()})
    trace = SimpleNamespace(posterior=SimpleNamespace(to_dataset=lambda: dataset))
    monkeypatch.setattr(b, "_sample", lambda plan: (trace, "fixture"))
    monkeypatch.setattr(b, "_diagnostics", lambda *args: dict(Status="sampled", Reason=""))
    fit = mf.fit(ratings(), **BASIC, method="Bayes", outputs="predictions")
    audit = mf.check_design(ratings().assign(memo="private"), **BASIC)
    assert audit["ok"] and audit["save_input_issues"]
    assert "Default project saving is blocked" in audit["summary"]
    assert "grade positions" in str(fit) and "logits" in str(fit)
    assert 'tables("variance")' in str(fit) and "replicate ratings" in str(fit)
    assert "MeanVariance is variance" in str(fit)
    fit.export(tmp_path, format="csv")
    manifest = pd.read_csv(tmp_path/"00_manifest.csv", keep_default_na=False)
    assert set(manifest.RunQualificationState) == {"bayes_sampled"}
    assert not manifest[["CoverageQualified","SupportsFormalInference"]].any().any()
    assert manifest.CIEligible.sum() == 4
    for row in manifest.itertuples():
        frame = pd.read_csv(tmp_path/row.File)
        assert row.CIEligible == ("Lower" in frame and "Upper" in frame)
        if row.CIEligible:
            assert set(frame.IntervalType) == {row.IntervalBasis} == {"posterior_equal_tailed"}
    held = mf.fit(ratings(), **BASIC, method="Bayes", selection="score")
    held.export(tmp_path, format="csv")
    manifest = pd.read_csv(tmp_path/"00_manifest.csv")
    assert manifest.RunQualificationState.tolist() == ["bayes_withheld"]
    assert not manifest.CIEligible.any()
    assert "No sampling" in str(held) and "replicate ratings" not in str(held)
    monkeypatch.setattr(b, "_diagnostics", lambda *args: dict(
        Status="withheld", Reason="divergence_or_depth_limit", Divergences=1, DepthHits=0))
    failed = mf.fit(ratings(), **BASIC, method="Bayes")
    assert "Divergences 1" in str(failed) and "Population SDs" not in str(failed)
