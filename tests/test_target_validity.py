"""Report only identified, finite and numerically resolved targets."""
from math import log

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.special import expit
from scipy.stats import norm

import mfrmpy as mf
from mfrmpy._core import engine, jmle_boundary, numerical_qualification


def fit(d, facets, **kw):
    return mf.fit(d, person="p", facets=facets, score="s", rating_min=0, rating_max=1,
                  outputs="measures", **kw)


def reopen(a, tmp_path, monkeypatch):
    path = tmp_path / "test.mfrm"
    a.save(path)
    with monkeypatch.context() as patch:
        patch.setattr(engine, "mfrm_estimate", lambda **k: pytest.fail("unexpected refit"))
        restored = mf.load_project(path)
        for (_, x, _), (_, y, _) in zip(a.tables(), restored.tables(), strict=True):
            pd.testing.assert_frame_equal(x, y, check_dtype=False)
        return restored


def crossed(interior=False):
    return pd.DataFrame([(p, r, i, value) for p in range(40)
                         for r, i, value in [("A", "X", int(p != 0 or not interior)),
                                             ("B", "Y", int(p == 0 and interior)),
                                             ("A", "Y", p % 2), ("B", "X", 1-p % 2)]],
                        columns=list("pris"))


@pytest.mark.parametrize("algorithm", ["Direct", "EM"])
def test_joint_separation_with_both_outcomes_per_level(algorithm, tmp_path, monkeypatch):
    requests = [dict(facet="r", difference=("A", "B")),
                dict(facet="r", contrasts={"gap": {"A": 1, "B": -1}})]
    d = crossed()
    for key in "pri":
        assert d.groupby(key).s.nunique().eq(2).all()
    a = fit(d, ["r", "i"], method="MML", interval_requests=requests, mml_engine=algorithm)
    assert a["interval_analyses"][0]["record"]["boundary"]["no_finite_mle_certified"]
    b = reopen(a, tmp_path, monkeypatch)
    for _, t, _ in b.tables("intervals"):
        assert t.Estimate.isna().all() and not t.CIEligible.any()
        assert t.Reason.eq("stat.mml.no_finite_structural_mle").all()
    t = b.tables("measures")[0][1]
    assert t.loc[t.Facet.ne("Person"), "Estimate"].eq("").all()
    ax = b.category_design(levels=dict(r="A", i="X"))
    assert ax["categories"].Probability.isna().all() and "separation" in ax["withheld_reason"]
    # The logit of the mixed cell is invariant even when both locations move.
    ay = b.category_design(levels=dict(r="A", i="Y"))
    np.testing.assert_allclose(ay["categories"].Probability, .5, atol=1e-5)
    assert ay["terms"].loc[ay["terms"].Kind.eq("facet"), "Estimate"].isna().all()


def test_profile_review_on_a_face_with_two_independent_separation_directions():
    d = pd.DataFrame([(p, r, y) for p in range(20)
                      for r, y in zip("ABCD", [1, 1, p % 2, 1-p % 2])], columns=list("prs"))
    result = fit(d, ["r"], method="MML")["result"]
    prepared = numerical_qualification.review.prepare_fixed_sd_check(result)
    cfg, sizes = prepared["config"], prepared["sizes"]
    quad = engine.make_mml_quadrature(cfg, cfg["quad_points"])

    def check_at(b, c):
        # Saturate the separated coordinates exactly in floating point.
        # This is independent of where a given optimizer happens to stop.
        point = np.array([-800., b, c, 0.])
        result["opt"].x = point
        result["params"] = engine.expand_params(point, sizes, cfg)
        result["opt"].fun = engine.mfrm_loglik_mml_value_grad(
            point, prepared["idx"], cfg, sizes, quad)[0]
        record = result["numerical_review"] = numerical_qualification.compute(result)
        assert not record["passed"] and record["covariance"] is None
        assert "positive_information" in record["reason"]
        return numerical_qualification.prediction_hold(result)

    assert not check_at(-800., 0.)
    assert "scaled_gradient" in check_at(-800., 1.)  # C is off its optimum.
    assert check_at(0., 0.)  # B is still moving.
    result["opt"].success = False
    assert "optimizer_termination" in check_at(-800., 0.)


def test_interior_crossing_and_unverified_cone(monkeypatch):
    a = fit(crossed(True), ["r", "i"], method="MML", quad_points=61,
            interval_requests=[dict(facet="r", difference=("A", "B"))])
    assert a.tables("intervals")[0][1].CIEligible.all()
    b = fit(crossed(), ["r", "i"], method="MML")
    monkeypatch.setattr(jmle_boundary, "_invariant_space", lambda *a, **k: None)
    assert "verified" in b.category_design(levels=dict(r="A", i="Y"))["withheld_reason"]


def chain(n):
    rows = []
    for j in range(1, n+1):
        rows += [(f"x{j}", f"r{j}", "t0", 1), (f"x{j}", "r0", f"t{j}", 0),
                 (f"y{j}", f"r{j+1}", "t0", 1), (f"y{j}", f"r{j}", f"t{j}", 0)]
    return pd.DataFrame(rows, columns=list("pris"))


@pytest.mark.parametrize("n", [2, 40, 42, 64])
def test_exact_assignment_and_repair(n):
    d = chain(n)
    # Delta r_j = Delta t_j = 2**(j-1) for j>=1 preserves every within-work
    # difference, even though the unit vector in this direction is tiny at r1.
    d = pd.concat([d, d.assign(p=d.p+"b", s=1-d.s)], ignore_index=True)
    complete = pd.concat([d, pd.DataFrame([("x1", "r0", "t0", 0)], columns=d.columns)])
    for frame, expected in [(d, False), (complete, True)]:
        a = mf.check_rater_contrast(frame.sample(frac=1, random_state=n), person="p",
                                    facets=["r","i"], score="s", rater="r", difference=("r1","r0"),
                                    planned_assignments=complete)
        assert a["observation_estimable"] is expected
        assert a["plan"]["planned_observation_estimable"] is True
        if not expected:
            assert a["plan"]["missing"][0]["restores_contrast"] is True


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_minque_zero_and_small_positive_denominator(seed, tmp_path, monkeypatch):
    g = pd.DataFrame([(p, r, r+1.) for p in range(5) for r in range(4)], columns=list("prs"))
    g = g.sample(frac=1, random_state=seed, ignore_index=True)
    for signal in (0., 2.**-30):
        x = g.assign(s=(g.s + g.p*signal) * 8 - 16)
        a = mf.fit(x, workflow="gd", gd_settings=dict(object_facet="p", random_facets=["r"],
                   method="minque0", score_col="s", n_max_per_facet=4))
        b = reopen(a, tmp_path, monkeypatch)
        result = b["gd_analysis"]["result"]
        plans = result["d_study"]
        raw = result["variance_components"].RawVariance
        assert raw.iloc[0] == 2.5 * (8*signal)**2 and raw.iloc[-1] == 0
        if signal:
            assert plans.G.eq(1).all() and plans.GStatus.eq("point_estimate").all()
        else:
            assert plans.G.isna().all() and plans.GStatus.eq("undefined_zero_denominator").all()
            assert plans.Phi.eq(0).all() and np.isnan(result["observed_coefficients"]["G"])


@pytest.mark.figures
def test_short_mml_default_and_explicit_plugin(tmp_path, monkeypatch):
    d = pd.DataFrame([(p, r, s) for p, pair in enumerate([(1,1),(0,0)]*70+[(1,0),(0,1)]*30)
                      for r, s in zip("AB", pair)], columns=list("prs"))
    b = reopen(fit(d, ["r"], method="MML", population_prior_sd=2., quad_points=121), tmp_path, monkeypatch)
    # Independent continuous integration over each observed response pattern.
    def integral(f):
        return quad(lambda z: norm.pdf(z)*f(expit(2*z)), -10, 10)[0]
    var = residual = 0.
    for y, other, count in [(1,1,70),(0,0,70),(1,0,30),(0,1,30)]:
        def likelihood(p):
            return p**(y+other)*(1-p)**(2-y-other)
        mass = integral(likelihood)
        residual += count*integral(lambda p: likelihood(p)*(y-p)**2)/mass
        var += count*integral(lambda p: likelihood(p)*p*(1-p))/mass
    for kind in ["pathway", "fit_pathway", "bubble"]:
        for options, reference in [({}, residual/var), ({"statistic":"Infit"}, .55265706)]:
            ax = b.plot(kind, facet="r", **options).axes[0]
            assert ("PostInfit" in ax.get_xlabel()) is (not options)
            np.testing.assert_allclose(ax.collections[0].get_offsets()[:, 0], reference, atol=1e-6)
    assert "PostInfit" in b.report("html", plots=["pathway"])


@pytest.mark.parametrize("facet", ["r", "score_k", "_score_k"])
def test_pair_column_renaming(facet, tmp_path, monkeypatch):
    d = pd.DataFrame([(p, r, y) for p in range(40) for r, y in
                      [("A",int(p>=30)),("B",int(8<=p<30))]], columns=["p",facet,"s"])
    a = fit(d, [facet], method="JMLE", interval_requests=[
        dict(facet=facet, difference=pair) for pair in [("A","B"),("B","A")]])
    b = reopen(a, tmp_path, monkeypatch)
    for sign, (_, t, _) in zip([1,-1], b.tables("intervals"), strict=True):
        assert t.DiscordantPairs.iloc[-1] == 32
        assert t.ConditionalEstimate.iloc[-1] == pytest.approx(sign*log(22/10))
    assert not b.summary().empty and b.report()
    assert b.export(tmp_path/"csv", format="csv", kind="intervals")
    check = mf.check_rater_contrast(d, person="p", facets=[facet], rater=facet, score="s",
              rating_min=0, rating_max=1, difference=("A","B"), compare_methods=True)
    assert check["status"] == "observed"

def test_distinct_separation_rays_and_invariant_contrast():
    # Both A and B can move independently. One common improving direction
    # leaves A-B unchanged and would miss this failure.
    d = pd.DataFrame([(p,r,y) for p in range(20)
                      for r,y in zip("ABCD",[1,1,p%2,1-p%2])], columns=list("prs"))
    requests = [dict(facet="r", difference=tuple(pair)) for pair in ("AB","CD")]
    a = fit(d, ["r"], method="MML", interval_requests=requests)
    ab, cd = [t.iloc[-1] for _,t,_ in a.tables("intervals")]
    assert np.isnan(ab.Estimate) and not ab.CIEligible
    assert cd.Estimate == pytest.approx(0., abs=1e-5) and not cd.CIEligible
