"""Anchors and the one-task mean. Test available predictions and required holds."""
import numpy as np
import pandas as pd
import pytest
from scipy.special import softmax, roots_hermitenorm

import mfrmpy as mf
from mfrmpy import _single_task
from mfrmpy._core import engine


def sample():
    rng = np.random.default_rng(1789)
    p,j,t = np.indices((48, 3, 2)).reshape(3, -1)
    x = rng.normal(.3, 1, len(set(p)))[p] - np.array([-.4,.3,.1])[j] - np.array([-.1,.1])[t]
    prob = softmax(np.c_[x*0,x+.4,2*x], axis=1)
    s = (rng.random(len(p))[:,None] > prob.cumsum(axis=1)[:,:2]).sum(axis=1)
    return pd.DataFrame(dict(p=p,j=np.array(list("ABC"))[j],t=t,s=np.array([1,1.5,4])[s]))


BASE = dict(person="p", facets=["j","t"], score="s", rating_levels=[1,1.5,4],
            method="MML", outputs="measures", anchors=[dict(Facet="j", Level="A", Anchor=-.4)])


@pytest.mark.parametrize("model", ["RSM","PCM"])
def test_fixed_predictions_reopen_and_higher_order(tmp_path, model, monkeypatch):
    raw = sample()
    opts = dict(BASE, model=model)
    if model=="PCM":
        opts["step_facet"] = "t"
    analysis = mf.fit(raw, **opts)
    r = analysis["result"]
    review = r["numerical_review"]
    assert review["anchor_prediction"] and not review["passed"] and review["covariance"] is None
    assert r["params"]["facets"]["j"][0] == -.4
    assert analysis["fit_settings"]["population_mean"] == "estimate"
    assert analysis.tables("quadrature")[0][1].Passed.iloc[-1]
    a = analysis.tables("person_scores")[0][1].set_index("Person").sort_index()
    assert a.RawFairM.between(1,4).all() and not a.SupportsFormalInference.any()
    assert a.PosteriorSD.isna().all()
    fine = mf.fit(raw, quad_points=121, **opts)
    b = fine.tables("person_scores")[0][1].set_index("Person").sort_index()
    assert np.max(abs(a.RawFairM-b.RawFairM)) < .001
    path = tmp_path/"anchors.mfrm"
    analysis.save(path)
    monkeypatch.setattr(engine,"mfrm_estimate",lambda *a,**k: pytest.fail("refit"))
    restored = mf.load_project(path)
    pd.testing.assert_frame_equal(a,restored.tables("person_scores")[0][1].set_index("Person").sort_index())
    pytest.importorskip("matplotlib")
    assert "conditional on supplied anchors" in restored.report("html")


def test_anchor_does_not_justify_failed_quadrature_or_optimization():
    raw = sample()
    for change in (dict(maxit=1),dict(quad_points=3)):
        fit = mf.fit(raw,**BASE,**change)
        assert not fit["result"]["numerical_review"].get("anchor_prediction")
        fair = fit.tables("fair_average")[0][1]
        assert fair.RawFairM.isna().all() and fair.FairZ.isna().all()
    repeated = pd.concat([raw,raw.iloc[[0]]],ignore_index=True)
    with pytest.warns(UserWarning,match="Repeated"):
        fit = mf.fit(repeated, **BASE)
    assert fit.tables("fair_average")[0][1].RawFairM.isna().all()


def test_mean_anchor_and_fixed_origin_preserve_constraints():
    raw = sample()
    group = [dict(Facet="j",Level=j,Group="pair",GroupValue=-.05) for j in "AB"]
    for cfg in [dict(BASE,anchors=None,group_anchors=group),
                dict(BASE,population_mean="fixed_zero"),
                dict(BASE,facets=["t","j"],positive_facets=["j"],anchors=[dict(Facet="j", Level="A", Anchor=.4)])]:
        a = mf.fit(raw, **cfg)
        r = a["result"]
        assert r["numerical_review"]["anchor_prediction"]
        if cfg.get("group_anchors"):
            assert np.mean(r["params"]["facets"]["j"][:2])==pytest.approx(-.05)
        assert a.tables("fair_average")[0][1].RawFairM.notna().all()


GROUP = dict(tasks={"u":(0.,.5)}, groups=("A","B"), work="id", group="g",
             assume_calibrated=True,ability_bounds=(-6,6), margin=.1,
             normal_sd=1.,contamination=0.,location_bounds=(-1.,1.))


def marks(a, b):
    s = np.repeat([0,1,2,0,1,2],[*a,*b])
    return pd.DataFrame(dict(id=range(len(s)),g=np.repeat(["A","B"],[sum(a),sum(b)]),u=s))


def test_category_limits_and_separate_score_decision():
    d = marks([4941,9999,15060],[9467,11066,9467])
    raw = mf.calibrated_group_contrast(d, **GROUP)
    assert raw["lower"] < -.326 < 0 < .8 < raw["upper"]
    assert raw["decision"] == "withheld" and raw["task_score"]["decision"] is None
    opts = dict(GROUP, max_population_variance=1.5,score_margin=.12)
    x = mf.calibrated_group_contrast(d, **opts)
    assert x["variance_sensitive"] and x["without_variance_bound"]["lower"]==raw["lower"]
    assert x["lower"]>.1 and x["lower"] < .8 < x["upper"]
    assert x["decision"] == x["task_score"]["decision"] == "first_higher"
    assert x["task_score"]["unit"] == "rating points"
    y = mf.calibrated_group_contrast(d, **dict(opts,groups=("B","A")))
    assert [x["lower"],x["upper"]] == pytest.approx([-y["upper"],-y["lower"]])
    assert y["task_score"]["decision"]=="second_higher"
    big = mf.calibrated_group_contrast(marks([4941,9999,15060],[15060,9999,4941]),**GROUP)
    assert big["lower"]>.1 and big["decision"]=="first_higher"
    for invalid in (dict(max_population_variance=-1),dict(max_population_variance=.5),
                    dict(max_population_variance=True),dict(score_margin=3),
                    dict(max_population_variance=1.,sensitivity_bound=.1)):
        with pytest.raises(ValueError):
            mf.calibrated_group_contrast(d,**GROUP,**invalid)


def test_bounds_contain_true_means_of_off_grid_mixtures():
    # Independent integration for each pure normal, mixed with off-grid atoms.
    rng = np.random.default_rng(748)
    x,w = roots_hermitenorm(181)
    for b,t in [(0.,.5), (2.,-1.), (-3.,2.)]:
        tasks = ((b,t),)
        model = ((-6.,6.),(-1.,1.,1.),1.)
        mu = rng.uniform(-1,1,150)
        def law(z):
            return softmax(np.stack([0*z,z-b+t,2*(z-b)],axis=-1), axis=-1)
        p = (law(mu[:,None]+x)*w[None,:,None]).sum(axis=1)/w.sum()
        atom = rng.uniform(-6,6,len(mu))
        mass = rng.random(len(mu))
        v = (1-mass)*(1+mass*(mu-atom)**2)
        truth = (1-mass)*mu+mass*atom
        f = (1-mass[:,None])*p+mass[:,None]*law(atom)
        for cap in [None,1.5,3.]:
            spec = dict(mean_range=(-6.,6.),level=.95,max_population_variance=cap)
            lo,hi = _single_task._range(tasks,model,spec,f,10**15)
            assert np.all((lo<=truth)&(truth<=hi) | (v>(cap or np.inf)))


def test_unjustified_cap_stops_recommendation_and_scores_never_replace_ability():
    good = ([(1.,.8,1.)],[(1.,0.,1.)])
    bad = ([(.5,-4.,0.),(.5,4.,0.)],good[1])
    args = dict(designs={"one":GROUP["tasks"]},budget=60000,replicates=100,seed=338,
                margin=.1,score_margin=.1,ability_bounds=(-6.,6.),normal_sd=1.,
                location_bounds=(-1.,1.),contamination=0.)
    plan = mf.plan_calibrated_contrast(**args,scenarios={"expected":good})
    x = plan["designs"]["one"]["scenarios"]["expected"]
    assert x["withheld"]==100 and x["task_score"]["correct"]==100 and plan["recommended"] is None
    p = mf.plan_calibrated_contrast(**args,scenarios={"expected":good,"violation":bad},
                                    max_population_variance=1.5)
    row = p["designs"]["one"]
    assert p["recommended"] is None and row["unsupported_scenarios"]==["violation"]
    assert row["scenarios"]["expected"]["correct"]==100
    assert row["scenarios"]["violation"]["variance_exceeded"]


EXTERNAL = dict(kind="independent", source="Separate calibration", work_ids=["X", "Y", "Z"])


def test_separate_blocks_give_only_origin_interval_and_reopen(monkeypatch, tmp_path):
    from scipy.stats import t
    from mfrmpy._core import project
    blocks = pd.DataFrame({"A": [-.5, -.4, -.3]})
    a = mf.fit(sample(), **dict(BASE, outputs=()), anchor_calibration=dict(EXTERNAL, blocks=blocks, bias_bound=.2))
    _, people, note = a.tables("person_scores")[0]
    assert "not an ability interval" in note and a["anchor_calibration"]["refits"] == 0
    assert np.allclose(people.EAPCalibrationSD, .1/np.sqrt(3))
    assert np.allclose(people.EAPCalibrationHigh-people.EAP, t.ppf(.975, 2)*.1/np.sqrt(3)+.2)
    assert np.allclose(people.EAPCalibrationLow+people.EAPCalibrationHigh, 2*people.EAP)
    assert not people.RawFairMCalibrationSD.any() and people.PosteriorSD.isna().all()
    assert not people.SupportsFormalInference.any()
    path = tmp_path/"anchor.mfrm"
    a.save(path)
    monkeypatch.setattr(engine, "mfrm_estimate", lambda *a,**k: pytest.fail("unsolicited refit"))
    b = mf.load_project(path).diagnose(outputs="agreement")
    pd.testing.assert_frame_equal(people, b.tables("person_scores")[0][1])
    pytest.importorskip("matplotlib")
    assert "EAPCalibrationSD" in b.report("html", plots=[])
    tex = b.export(tmp_path/"people.tex", format="latex", kind="person_scores", presentation="explained")
    assert "EAP SD" in tex.read_text(encoding="utf-8")
    b["anchor_calibration"]["results"].iloc[0, 1] += 1
    b["content_fingerprint"] = project.content_fingerprint(b)
    with pytest.raises(mf.ProjectError, match="calibration evidence"):
        b.tables("person_scores")


def test_shared_origin_draws_and_group_means_preserve_direction():
    group = [dict(Facet="j", Level=j, Group="pair", GroupValue=.05) for j in "AB"]
    opts = dict(BASE, anchors=None, group_anchors=group, positive_facets=["j"], population_sd="estimate")
    a = mf.fit(sample(), **opts, anchor_calibration=dict(EXTERNAL, draws=pd.DataFrame({"pair":[.05,.45]})))
    people = a.tables("person_scores")[0][1]
    assert np.allclose(people.EAPCalibrationShift, -.2)
    assert np.allclose(people.EAPCalibrationSD, .2)
    assert "EAPCalibrationHigh" not in people and not people.RawFairMCalibrationSD.any()


def test_joint_draws_refit_with_fixed_population_and_keep_raw_units():
    opts = dict(BASE, population_mean="fixed_zero", model="PCM", step_facet="t")
    d = sample()
    draws = pd.DataFrame({"A":[-.7, -.1]})
    a = mf.fit(d, **opts, anchor_calibration=dict(EXTERNAL, draws=draws))
    p = a.tables("person_scores")[0][1].set_index("Person")
    assert a["anchor_calibration"]["refits"] == 2
    comparison = []
    for x in draws.A:
        args = dict(opts, anchors=[dict(Facet="j", Level="A", Anchor=x)])
        comparison.append(mf.fit(d, **args).tables("person_scores")[0][1].set_index("Person").loc[p.index])
    for name in ("EAP", "FairM", "RawFairM"):
        expected = np.stack([b[name] for b in comparison])
        assert np.allclose(p[name+"CalibrationSD"], expected.std(axis=0))
        assert np.allclose(p[name+"CalibrationShift"], expected.mean(axis=0)-p[name])
    assert p.RawFairMCalibrationSD.max() > 0 and not np.allclose(p.EAPCalibrationSD, .3)
    fair = a.tables("fair_average")[0][1]
    assert fair.loc[fair.Facet!="Person", "FairMCalibrationSD"].isna().all()


def test_covariance_labels_correlations_and_failed_refit(monkeypatch):
    from mfrmpy._core import prediction_calibration
    cfg = dict(BASE, anchors=[*BASE["anchors"], dict(Facet="j",Level="B",Anchor=.3)])
    def run(rho):
        c = pd.DataFrame([[.04,rho*.04],[rho*.04,.04]], index=list("AB"), columns=list("AB"))
        return mf.fit(sample(), **cfg, anchor_calibration=dict(EXTERNAL, covariance=c.iloc[::-1]))
    a = run(1.)
    assert np.allclose(a.tables("person_scores")[0][1].EAPCalibrationSD, .2)
    b = run(-.8)
    assert b["anchor_calibration"]["refits"] == 4
    assert b.tables("person_scores")[0][1].RawFairMCalibrationSD.max() > 0
    original = prediction_calibration._predictions
    count = []
    def stop(fit):
        count.append(1)
        if len(count)==3:
            raise ValueError("Unsupported replicate")
        return original(fit)
    monkeypatch.setattr(prediction_calibration,"_predictions",stop)
    held = run(.1)
    assert held["anchor_calibration"]["results"] is None
    assert "Unsupported replicate" in str(held)
    assert "EAPCalibrationSD" not in held.tables("person_scores")[0][1]


def test_invalid_anchor_evidence_and_original_holds():
    req = dict(EXTERNAL, blocks=pd.DataFrame({"A":[-.5,-.4,-.3]}))
    for bad in (dict(req, bias_bound=-.1),dict(req, work_ids=["0","Y","Z"]),dict(req, kind="shared"),
                dict(req, blocks=pd.DataFrame({"A":[-.4,.1]})),
                dict(req, blocks=pd.DataFrame({"A":[True,False]})),
                dict(EXTERNAL,covariance=pd.DataFrame([[-.1]],index=["A"],columns=["A"])),
                dict(req, source="")):
        with pytest.raises(ValueError):
            mf.fit(sample(), **BASE, anchor_calibration=bad)
    held = mf.fit(sample(), **BASE, quad_points=3, anchor_calibration=req)
    assert held["anchor_calibration"]["status"] == "withheld"
    assert held.tables("fair_average")[0][1].FairM.isna().all()


def source_sample():
    x = np.random.default_rng(891).normal(size=100)
    d = pd.DataFrame(dict(id=["w"+str(i) for i in range(100)], h=["A"]*40+["B"]*60, x=x))
    return dict(data=d, work="id", group="h", value="x", groups=("A","B"), source="Validation",
                method="normal", assume_transportable=True)


def test_external_error_budget_order_and_conflicts():
    from scipy.stats import chi2
    req = source_sample()
    d = marks([14,18,38],[32,18,13])
    region = dict(source="Pilot", difficulty=(-.05,.03), step=(.48,.52), level=.99)
    opts = dict(GROUP, max_population_variance=req, task_calibration=region)
    x = mf.calibrated_group_contrast(d, **opts)
    assert x["sampling_level"] == pytest.approx(.98)
    assert x["calibration_pad"] == pytest.approx(.03)
    assert x["variance_calibration"]["alpha_per_group"] == pytest.approx(.01)
    for g, cap in zip("AB",x["max_population_variance"]):
        y = req["data"].loc[lambda s: s.h==g].x
        assert cap == pytest.approx(y.var()*(len(y)-1)/chi2.ppf(.01,len(y)-1))
    assert x["lower"] is not None
    conflict = mf.calibrated_group_contrast(marks([0,10,60],[52,10,1]), **opts)
    assert conflict["status"]=="model_conflict" and conflict["decision"]=="withheld"
    y = mf.calibrated_group_contrast(d, **dict(opts, groups=("B","A")))
    assert y["max_population_variance"] == x["max_population_variance"][::-1]
    assert [x["lower"],x["upper"]] == pytest.approx([-y["upper"],-y["lower"]])
    req["data"]["x"] *= .1
    held = mf.calibrated_group_contrast(d, **opts)
    assert held["status"]=="variance_conflict" and held["decision"]=="withheld"
    assert held["task_score"] == x["task_score"]


def test_external_variance_planning_and_invalid_assumptions():
    d = marks([1,4,19],[19,4,1])
    req = source_sample()
    for invalid in [dict(req,assume_transportable=False),dict(req,method="auto"),
                    dict(req,groups=("A","C")),dict(req,allowance=-1), dict(req,min_slope=0),
                    dict(req,data=req["data"].assign(id=range(100))),
                    dict(req,method="bounded",bounds=(-1.,1.))]:
        with pytest.raises(ValueError):
            mf.calibrated_group_contrast(d, **GROUP, max_population_variance=invalid)
    for bad in [dict(level=.95),dict(step=(.6,.7))]:
        region = dict(source="Pilot", difficulty=(-.1,.1), step=(.48,.52), level=.99)
        with pytest.raises(ValueError):
            mf.calibrated_group_contrast(d, **GROUP, task_calibration=region|bad)
    x = mf.calibrated_group_contrast(d, **GROUP, max_population_variance=req)
    design = mf.plan_calibrated_contrast(designs={"a":GROUP["tasks"]},
        scenarios={"impossible":([(.5,-5.,0.),(.5,5.,0.)],[(1.,0.,1.)])},
        normal_sd=1., location_bounds=(-1.,1.),contamination=0.,budget=48,margin=.1,ability_bounds=(-6,6),
        replicates=40,seed=456,max_population_variance=req)
    assert design["recommended"] is None
    assert design["designs"]["a"]["max_population_variance"] == x["max_population_variance"]
    assert design["designs"]["a"]["unsupported_scenarios"] == ["impossible"]


def test_bounded_inversion_and_attenuation():
    from mfrmpy._external_calibration import _upper
    from scipy.stats import binom
    # Enumerate skewed endpoint laws and odd sample sizes.
    for n in (3,8,31,100):
        k = np.arange(n+1)
        upper = _upper(k*(n-k)/(n*(n-1)), n, .0125, 1.)
        for p in (.0001,.01,.1,.25,.49):
            assert binom.pmf(k,n,p)[upper < p*(1-p)].sum() <= .0125
    req = dict(source_sample(), method="bounded", bounds=(-4,4), min_slope=.3, allowance=.25)
    x = mf.calibrated_group_contrast(marks([1,4,19],[19,4,1]), **GROUP, max_population_variance=req)
    for row in x["variance_calibration"]["estimates"].values():
        assert row["upper"] == pytest.approx(row["measurement_upper"]/.09+.25)
    low = _single_task._box(np.array([0.,0.,1.]), 8, .975)
    assert low[2] == pytest.approx((.025/12)**(1/8)) and low[5] == 1.
