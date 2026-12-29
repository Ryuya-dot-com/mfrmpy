"""Automatic GH refinement, bounded Louis information, and conservative holds."""
import importlib.util

import numpy as np
import pandas as pd
import pytest

import mfrmpy
from mfrmpy._core import engine, mml_fixed_sd_review, mml_joint, numerical_qualification


WRITING = dict(person="Person", facets=["Rater", "Task", "Criterion"], score="Score",
               rating_min=0, rating_max=5, method="MML")
CONTRAST = [dict(facet="Rater", difference=("R1", "R2"))]


@pytest.mark.parametrize("model", ["RSM", "PCM", "GPCM"])
def test_blocked_information_matches_likelihood_derivatives(model, monkeypatch):
    # Repeated observations, a dependent last level, and a moving log-SD.
    data = pd.DataFrame(dict(Person=list("aaabbccc"), Item=list("xxyyxyyx"),
                             Score=[2, 0, 1, 0, 2, 2, 1, 1]))
    cfg = dict(model=model, facet_names=["Item"], noncenter_facet="Item",
               facet_signs={"Item": -1}, facet_levels={"Item": ["x", "y"]},
               step_facet="Item", slope_facet="Item", n_cat=3, rating_min=0)
    problem = mml_joint.GroupedMmlLikelihood(data, cfg)
    point = np.linspace(-.3, .25, problem.dimension)
    z, w = mml_joint.normal_rule(31)
    nodes, weights = np.r_[z, 1000, -1000], np.r_[w, 0, 0]
    full = problem.evaluate(point, z, w, information=True)
    monkeypatch.setattr(mml_joint, "_BLOCK_ELEMENTS", 1)
    got = problem.evaluate(point, nodes, weights, information=True)
    np.testing.assert_array_equal(got["posterior"][:, -2:], 0)
    np.testing.assert_allclose(got["information"], full["information"], rtol=0, atol=1e-12)
    def grad(x):
        return problem.evaluate(x, z, w)["gradient"]
    h = 1e-5
    numeric = np.column_stack([(grad(point+d)-grad(point-d))/(2*h) for d in h*np.eye(len(point))])
    np.testing.assert_allclose(got["information"], numeric, atol=1e-8, rtol=1e-8)


def test_sparse_review_beyond_old_person_cell_and_score_arrays():
    # 8,000 people x 90 levels x 3 categories. Only two ratings per person.
    persons = np.arange(8000).repeat(2)
    levels = [str(i) for i in range(90)]
    data = pd.DataFrame(dict(Person=persons, Item=((persons+np.arange(len(persons))%2) % 90).astype(str),
                             Score=persons % 3))
    cfg = dict(model="RSM", facet_names=["Item"], noncenter_facet="Item", n_person=8000,
               facet_signs={"Item": -1}, facet_levels={"Item": levels}, n_cat=3, rating_min=0, quad_points=31)
    mml_joint.check_review_size(data, cfg, 92)
    problem = mml_joint.GroupedMmlLikelihood(data, cfg)
    assert problem.counts.nnz == len(data)
    info = problem.evaluate(np.zeros(92), *mml_joint.normal_rule(31), information=True)["information"]
    assert np.isfinite(info).all()
    np.testing.assert_allclose(info, info.T, atol=1e-10)
    with pytest.raises(ValueError, match="memory scope"):
        mml_joint.check_review_size(data, cfg, 3000)


@pytest.mark.parametrize("options,orders", [
    (dict(model="PCM", step_facet="Task", noncenter_facet="Person"), [31, 61, 121]),
    (dict(population_sd="estimate"), [61, 121, 241]),
])
def test_auto_refines_and_reopens_without_refitting(options, orders, tmp_path, monkeypatch):
    data = mfrmpy.load_example()
    a = mfrmpy.fit(data, **WRITING, **options, quad_points="auto", interval_requests=CONTRAST)
    history = a.tables("quadrature")[0][1]
    assert history.Points.tolist() == orders
    assert history.ComparisonPoints.tolist() == [2*q-1 for q in orders]
    assert history.Action.tolist() == ["refit", "refit", "accepted"]
    assert history.Passed.tolist() == [False, False, True]
    assert a["fit_settings"]["quad_points"] == orders[-1]
    assert a.tables("intervals")[0][1].iloc[-1].SE > 0
    explicit = mfrmpy.fit(data, **WRITING, **options, quad_points=orders[-1],
                          mml_engine="Direct", reltol=1e-11)
    np.testing.assert_allclose(a["result"]["opt"].x, explicit["result"]["opt"].x, atol=1e-10)
    assert "numerical_review" not in explicit["result"]
    path = tmp_path / "auto.mfrm"
    a.save(path)
    def unexpected(*args, **kwargs):
        pytest.fail("Unrequested fitting or review")
    monkeypatch.setattr(engine, "mfrm_estimate", unexpected)
    monkeypatch.setattr(numerical_qualification, "compute", unexpected)
    monkeypatch.setattr(mml_fixed_sd_review, "evaluate_fixed_sd_quadrature_check", unexpected)
    reopened = mfrmpy.load_project(path).diagnose(outputs=["measures"], interval_requests=CONTRAST)
    pd.testing.assert_frame_equal(reopened.tables("quadrature")[0][1], history)
    pd.testing.assert_frame_equal(reopened.tables("intervals")[0][1], a.tables("intervals")[0][1])
    if importlib.util.find_spec("matplotlib") is not None:
        assert "MML Quadrature Review" in reopened.report("html")
    _, table = reopened.export(tmp_path / "csv", format="csv", kind="quadrature")
    assert pd.read_csv(table).Points.tolist() == orders


SD_LIMIT = "stat.mml.estimated_sd_at_bound"


def _binary_panel(agree, disagree, **options):
    # Each agreement block has 00 and 11. Each disagreement block has 01 and 10.
    scores = [0, 0, 1, 1] * agree + [0, 1, 1, 0] * disagree
    data = pd.DataFrame(dict(Work=np.repeat(np.arange(len(scores)//2), 2),
                             Rater=list("AB")*(len(scores)//2), Score=scores))
    settings = dict(person="Work", facets=["Rater"], score="Score", rating_min=0, rating_max=1,
                    method="MML", mml_engine="Direct", reltol=1e-12, population_sd="estimate",
                    quad_points="adaptive", outputs="standard",
                    interval_requests=[dict(facet="Rater", difference=["B", "A"])])
    return mfrmpy.fit(data, **(settings | options))


def _assert_sd_hold(a):
    summary = a.summary().set_index("Field").Value
    assert summary.OptimizerTerminated == "True"
    assert summary.ScreeningBlockReason == SD_LIMIT
    assert summary.RunQualificationState == "estimated_sd_at_bound"
    assert float(summary.EstimatedPopulationSD) == pytest.approx(
        a["result"]["config"]["estimated_population_sd"])
    assert "population SD" in str(a) and "bound" in str(a)
    intervals = a.tables("intervals")[0][1]
    assert intervals.Status.eq("withheld").all() and intervals.Reason.eq(SD_LIMIT).all()
    assert intervals[["Estimate", "SE", "Lower", "Upper"]].isna().all().all()
    measures = a.tables("measures")[0][1]
    assert measures.SEUse.eq("withheld").all()
    assert measures[["ModelSE", "RealSE", "SE / SD", "Lower", "Upper"]].eq("").all().all()
    assert a.tables("reliability")[0][1].Use.eq("withheld").all()
    assert engine._reviewed_sd_covariance(a["result"]) is None


@pytest.mark.parametrize("q", ["adaptive", "auto", 61])
@pytest.mark.parametrize("disagree, expected", [(1, .05), (0, 10.)])
def test_estimated_sd_at_limit_is_not_an_interior_solution(q, disagree, expected):
    a = _binary_panel(1, disagree, quad_points=q)
    assert a["result"]["config"]["estimated_population_sd"] == pytest.approx(expected, abs=1e-14)
    _assert_sd_hold(a)
    record = a["result"]["numerical_review"]
    assert not record["passed"] and record["covariance"] is None
    if isinstance(q, str):
        history = a.tables("quadrature")[0][1]
        assert history.Action.tolist() == ["stopped"]
        assert not history.Passed.item() and history.Reason.item() == SD_LIMIT


@pytest.mark.parametrize("solver", ["Direct", "Hybrid", "EM"])
@pytest.mark.parametrize("limit", [1, 2, 3])
def test_estimated_sd_respects_short_iteration_limits(solver, limit, tmp_path):
    a = _binary_panel(2, 1, mml_engine=solver, quad_points=61, maxit=limit)
    opt = a["result"]["opt"]
    assert 0 < opt.nit <= limit
    if solver == "Hybrid":
        assert opt.em_warmup_iterations + opt.direct_iterations == opt.nit
        assert opt.em_warmup_iterations < limit and opt.direct_iterations > 0
    a.save(tmp_path / "short.mfrm")
    b = mfrmpy.load_project(tmp_path / "short.mfrm")
    summary = b.summary().set_index("Field").Value
    assert int(summary.IterationLimit) == limit
    assert int(summary.IterationsUsed) == opt.nit
    assert not opt.success and summary.RunQualificationState == "non_converged"
    assert b.tables("intervals")[0][1].Status.eq("withheld").all()


@pytest.mark.parametrize("limit", [1, 2, 3])
def test_fixed_sd_hybrid_reserves_an_iteration_for_direct(limit):
    a = _binary_panel(2, 1, mml_engine="Hybrid", quad_points=31, population_sd="fixed", maxit=limit)
    opt = a["result"]["opt"]
    assert opt.em_warmup_iterations + opt.direct_iterations == opt.nit <= limit
    assert opt.em_warmup_iterations < limit


def test_automatic_quadrature_stops_after_unsuccessful_estimated_sd_fit():
    a = _binary_panel(2, 1, maxit=1)
    history = a.tables("quadrature")[0][1]
    assert history.Action.tolist() == ["stopped"]
    assert "optimizer_termination" in history.Reason.item()
    assert a["result"]["opt"].nit == 1


def test_fixed_sd_at_estimation_limit_is_a_different_model():
    fixed = _binary_panel(1, 1, population_sd="fixed", population_prior_sd=.05)
    assert fixed.tables("intervals")[0][1].iloc[-1].CIEligible
    assert fixed.tables("quadrature")[0][1].Passed.item()


@pytest.mark.parametrize("q", ["adaptive", "auto"])
def test_interior_sd_against_continuous_pair_probabilities(q):
    from scipy.integrate import quad
    from scipy.optimize import brentq
    from scipy.special import expit

    # With a symmetric pair, P(01) = P(10) = E[p(1-p)]. For 00 and 11
    # twice each and 01 and 10 once each, the fitted probability is 1/6.
    def discordance(sd):
        def integrand(z):
            return np.exp(-z*z/2) * expit(sd*z) * expit(-sd*z) / np.sqrt(2*np.pi)
        return quad(integrand, -np.inf, np.inf, epsabs=1e-12)[0]

    exact = brentq(lambda sd: discordance(sd) - 1/6, .05, 10.)
    a = _binary_panel(2, 1, quad_points=q)
    assert a["result"]["config"]["estimated_population_sd"] == pytest.approx(exact, abs=3e-5)
    # The two discordant patterns have scores +/-1/2 for the difference.
    # The cross-information with log SD vanishes by symmetry.
    pair = a.tables("intervals")[0][1].iloc[-1]
    assert pair.CIEligible and pair.Estimate == pytest.approx(0., abs=1e-6)
    assert pair.SE == pytest.approx(np.sqrt(2.), abs=1e-6)


def test_saved_boundary_review_does_not_release_uncertainty(tmp_path, monkeypatch):
    from mfrmpy._core import output_qualification, project

    # Reproduce the earlier success on the balanced four-work panel.
    with monkeypatch.context() as patch:
        patch.setattr(output_qualification, "estimated_sd_at_bound", lambda cfg: False)
        source = _binary_panel(1, 1)
        assert source.tables("intervals")[0][1].iloc[-1].CIEligible
        source.save(tmp_path / "old.mfrm")

    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected refit or quadrature evaluation")

    monkeypatch.setattr(engine, "mfrm_estimate", unexpected)
    monkeypatch.setattr(numerical_qualification, "compute", unexpected)
    old = mfrmpy.load_project(tmp_path / "old.mfrm")
    _assert_sd_hold(old)
    history = old.tables("quadrature")[0][1]
    assert history.Action.item() == "accepted" and history.CurrentHoldReason.item() == SD_LIMIT
    assert old["result"]["numerical_review"]["passed"]
    assert project.content_fingerprint(old) == source["content_fingerprint"]
    extra = old.diagnose(outputs=[], interval_requests=[
        dict(facet="Rater", contrasts={"A-B": {"A": 1, "B": -1}})])
    extra.save(tmp_path / "checked.mfrm")
    checked = mfrmpy.load_project(tmp_path / "checked.mfrm")
    for _, frame, _ in checked.tables("intervals"):
        assert frame.Status.eq("withheld").all() and frame.SE.isna().all()
    paths = checked.export(tmp_path / "csv", format="csv", kind="intervals")
    assert all(pd.read_csv(path).SE.isna().all() for path in paths[1:])
    assert SD_LIMIT in checked.report(kind="intervals")
    assert project.content_fingerprint(old) == source["content_fingerprint"]


def test_auto_stops_on_initial_success_or_optimizer_failure():
    data = mfrmpy.load_example()
    a = mfrmpy.fit(data, **WRITING, quad_points="auto", population_prior_sd=.3,
                   mml_engine="EM", reltol=1e-10)
    assert a["fit_settings"]["mml_engine"] == "EM" and a["fit_settings"]["reltol"] == 1e-10
    assert a.tables("quadrature")[0][1].Action.tolist() == ["accepted"]
    b = mfrmpy.fit(data, **WRITING, quad_points="auto", maxit=1)
    table = b.tables("quadrature")[0][1]
    assert table.Action.tolist() == ["stopped"] and "optimizer_termination" in table.iloc[0].Reason
    assert b["result"]["numerical_review"]["covariance"] is None


def test_auto_limit_does_not_release_unstable_intervals():
    a = mfrmpy.fit(mfrmpy.load_example(), **WRITING, quad_points="auto",
                   noncenter_facet="Person", population_prior_sd=2.5, interval_requests=CONTRAST)
    end = a.tables("quadrature")[0][1].iloc[-1]
    assert end.Points == 241 and not end.Passed and "order_limit" in end.Reason
    assert a["result"]["numerical_review"]["covariance"] is None
    assert a.tables("intervals")[0][1].SE.isna().all()


def test_auto_scope_is_explicit():
    data = mfrmpy.load_example()
    with pytest.raises(ValueError, match="only to MML"):
        mfrmpy.fit(data, **dict(WRITING, method="JMLE"), quad_points="auto")
    with pytest.raises(ValueError, match="unanchored"):
        mfrmpy.fit(data, **WRITING, quad_points="adaptive", anchors=[dict(Facet="Rater", Level="R1", Anchor=0.)])


def test_public_fixed_sd_table_keeps_numerical_precision_and_interval_flags(tmp_path):
    a = mfrmpy.fit(mfrmpy.load_example(), **WRITING, mml_engine="Direct",
                   quad_points="adaptive", interval_requests=CONTRAST)
    saved = tmp_path / "precision.mfrm"
    a.save(saved)
    raw = a["interval_analyses"][0]["record"]["table"]
    for analysis in (a, mfrmpy.load_project(saved)):
        t = analysis.tables("intervals")[0][1]
        for field in ("Estimate", "SE", "Lower", "Upper", "CIEligible", "CoverageQualified"):
            np.testing.assert_array_equal(t[field].to_numpy(), [r[field] for r in raw])
        assert t.IntervalLevel.eq(.95).all() and t.CIEligible.all()
        assert not t.CoverageQualified.any()
        assert (t.SE.round(3) != t.SE).any()


def test_interval_text_and_extreme_levels_preserve_interpretation():
    from mfrmpy._core.desktop_analysis import _interval_text
    for lo, hi in [(.00002, .004), (-.01, -.00001), (1.2335, 1.2336), (-.0002, .0001)]:
        a, b = map(float, _interval_text(lo, hi)[1:-1].split(", "))
        assert a < b and (np.sign(a), np.sign(b)) == (np.sign(lo), np.sign(hi))
    for level in (np.nextafter(1., 0.), 1e-30):
        with pytest.raises(ValueError, match="quantile"):
            mfrmpy.fit(mfrmpy.load_example(), **WRITING,
                       interval_requests=[dict(CONTRAST[0], level=level)])
