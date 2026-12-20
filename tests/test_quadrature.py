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
    (dict(model="PCM", step_facet="Task"), [31, 61, 121]),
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
                   population_prior_sd=2.5, interval_requests=CONTRAST)
    end = a.tables("quadrature")[0][1].iloc[-1]
    assert end.Points == 241 and not end.Passed and "order_limit" in end.Reason
    assert a["result"]["numerical_review"]["covariance"] is None
    assert a.tables("intervals")[0][1].SE.isna().all()


def test_auto_scope_is_explicit():
    data = mfrmpy.load_example()
    with pytest.raises(ValueError, match="only to MML"):
        mfrmpy.fit(data, **dict(WRITING, method="JMLE"), quad_points="auto")
    with pytest.raises(ValueError, match="unanchored"):
        mfrmpy.fit(data, **WRITING, quad_points="auto", anchors=[dict(Facet="Rater", Level="R1", Anchor=0.)])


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
