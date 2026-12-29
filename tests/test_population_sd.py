"""Population-SD estimation for ordinary MML (0.3.0 整備4).

Covers the ``population_sd="estimate"`` setting: recovery at true SD 0.6 and
1.5 (the fixed-SD fit's known step compression must disappear), equivalence
with the fixed-SD fit at true SD 1.0, an independent brute-force profile of
the marginal likelihood over sigma, both engines, metadata, save/load,
anchor combinations, and the numerical-qualification path (the retained
review covers the log-SD coordinate; where it cannot, SEs stay withheld).
"""
import numpy as np
import pandas as pd
import pytest

import mfrmpy
from mfrmpy._core import engine, project


STEPS = np.array([-0.9, 0.0, 0.9])
SEVERITY = np.linspace(-0.6, 0.6, 4)
DIFFICULTY = np.linspace(-0.5, 0.5, 6)


def gen_rsm(rng, n_person=300, theta_sd=1.0):
    """Probe-style crossed RSM generator (4 raters x 6 tasks, scores 0..3)."""
    theta = rng.normal(0.0, theta_sd, n_person)
    rows = []
    for i in range(n_person):
        for r in range(4):
            for t in range(6):
                eta = theta[i] - SEVERITY[r] - DIFFICULTY[t]
                # Adjacent-category (RSM) cumulative logits -> category probs.
                cum = np.cumsum([0.0] + [eta - STEPS[k] for k in range(3)])
                probs = np.exp(cum - cum.max())
                probs /= probs.sum()
                rows.append((f"P{i:03d}", f"R{r}", f"T{t}",
                             int(rng.choice(4, p=probs))))
    return pd.DataFrame(rows, columns=["Person", "Rater", "Task", "Score"])


BASE = dict(person_col="Person", facet_cols=["Rater", "Task"], score_col="Score",
            rating_min=0, rating_max=3, model="RSM", method="MML",
            quad_points=31, maxit=300)

_CACHE = {}


@pytest.mark.parametrize("population_sd, reason", [
    ("fixed", "stat.mml_fixed_sd"),
    ("estimate", "stat.mml_estimated_sd"),
])
def test_eap_and_reliability_report_the_fitted_sd_mode(population_sd, reason, tmp_path):
    data = gen_rsm(np.random.default_rng(445), n_person=30, theta_sd=.7)
    fit = mfrmpy.fit(data, outputs="measures", person="Person", facets=["Rater", "Task"],
                     score="Score", rating_min=0, rating_max=3, method="MML",
                     population_sd=population_sd, quad_points=121, maxit=400, reltol=1e-11)
    path = tmp_path / "scores.mfrm"
    fit.save(path)
    for result in (fit, mfrmpy.load_project(path)):
        measures = result.tables("measures")[0][1]
        people = measures.loc[measures.Facet.eq("Person")]
        assert len(people) == 30 and people.Basis.eq("Posterior SD").all()
        assert people.StatusReason.eq(reason + ".eap_posterior_sd_screening_only").all()
        assert people.SEUse.eq("screening_only").all() and not people.SupportsFormalInference.any()
        series = result.tables("reliability")[0][1]
        screened = series.loc[series.Use.eq("screening_only")]
        assert set(screened.Facet) == {"Person", "Rater", "Task"}
        assert not screened.SupportsFormalInference.any()
        for is_person, rows in screened.groupby(screened.Facet.eq("Person")):
            suffix = ".eap_empirical_reliability_screening_only" if is_person else ".se_reliability_screening_only"
            assert rows.StatusReason.eq(reason + suffix).all()


def test_em_inner_iteration_limit_and_failed_update(monkeypatch):
    from scipy.optimize import OptimizeResult

    data = gen_rsm(np.random.default_rng(445), n_person=12)
    observed = []
    def stalled(fun, x, *, options, **kwargs):
        observed.append(options["maxiter"])
        return OptimizeResult(x=x, nfev=1, nit=1, status=1, success=False, message="iteration limit")

    monkeypatch.setattr(engine, "minimize", stalled)
    for limit in (125, 5):
        result = mfrmpy.fit(data, **(BASE | dict(mml_engine="EM", maxit=limit)))["result"]
        opt = result["opt"]
        assert not opt["success"] and opt["m_step_failure"]["iteration"] == 1
        assert opt["em_m_step_options"]["maxiter"] == observed[-1]
    assert observed == [125, 50]


def fit(sd, seed, **overrides):
    key = (sd, seed, repr(sorted(overrides.items(), key=repr)))
    if key not in _CACHE:
        df = gen_rsm(np.random.default_rng(seed), theta_sd=sd)
        _CACHE[key] = mfrmpy.fit(df, outputs="standard", **{**BASE, **overrides})
    return _CACHE[key]


def steps(analysis):
    return np.asarray(analysis["result"]["params"]["steps"], dtype=float)


def spread(values):
    return float(np.max(values) - np.min(values))


def estimated_sd(analysis):
    return float(analysis["result"]["config"]["estimated_population_sd"])


# ---------------------------------------------------------------- recovery

def test_recovers_large_sd_and_uncompresses_steps():
    estimated = fit(1.5, 555, population_sd="estimate", mml_engine="Direct")
    fixed = fit(1.5, 555)
    assert abs(estimated_sd(estimated) - 1.5) < 0.15
    est_steps, fixed_steps = steps(estimated), steps(fixed)
    # The fixed-SD fit shows the known compression toward zero ...
    assert np.max(np.abs(fixed_steps - STEPS)) > 0.10
    assert spread(fixed_steps) < 0.9 * spread(STEPS)
    # ... and the estimated-SD fit removes most of it.
    assert np.max(np.abs(est_steps - STEPS)) < 0.13
    assert spread(est_steps) > spread(fixed_steps) + 0.10


def test_recovers_small_sd():
    estimated = fit(0.6, 888, population_sd="estimate", mml_engine="Direct")
    assert abs(estimated_sd(estimated) - 0.6) < 0.10


def test_equivalence_at_sd_one():
    estimated = fit(1.0, 777, population_sd="estimate", mml_engine="Direct")
    fixed = fit(1.0, 777)
    assert abs(estimated_sd(estimated) - 1.0) < 0.12
    assert np.max(np.abs(steps(estimated) - steps(fixed))) < 0.08
    for facet in ("Rater", "Task"):
        est = np.asarray(estimated["result"]["params"]["facets"][facet], dtype=float)
        fix = np.asarray(fixed["result"]["params"]["facets"][facet], dtype=float)
        assert np.max(np.abs(est - fix)) < 0.08


# ------------------------------------------------------- independent check

def _design_arrays(df):
    """Score matrix (persons x 24 crossed slots) in generation order."""
    ordered = df.sort_values(["Person", "Rater", "Task"], kind="stable")
    scores = ordered["Score"].to_numpy().reshape(-1, 24)
    sev_idx = np.tile(np.repeat(np.arange(4), 6), len(scores))
    dif_idx = np.tile(np.tile(np.arange(6), 4), len(scores))
    return scores, sev_idx.reshape(-1, 24), dif_idx.reshape(-1, 24)


def _own_marginal_loglik(scores, sev_idx, dif_idx, sigma, params, n_nodes=41):
    """Marginal RSM log-likelihood from scratch (own Gauss-Hermite rule)."""
    from numpy.polynomial.hermite_e import hermegauss

    sev, dif, stp = params
    z, w = hermegauss(n_nodes)
    log_w = np.log(w / np.sqrt(2 * np.pi))
    # eta is identical across persons (fully crossed design); shape (J, 24).
    eta = sigma * z[:, None] - sev[sev_idx[0]][None, :] - dif[dif_idx[0]][None, :]
    cum = np.stack([np.zeros_like(eta), eta - stp[0],
                    2 * eta - stp[0] - stp[1],
                    3 * eta - stp[0] - stp[1] - stp[2]])  # (4, J, 24)
    # log P(k) = cum_k - logsumexp_k(cum).
    m = cum.max(axis=0, keepdims=True)
    log_p = cum - (m + np.log(np.exp(cum - m).sum(axis=0, keepdims=True)))
    # L[j, p, r] = log_p[score[p, r], j, r]
    picked = np.take_along_axis(
        np.transpose(log_p, (1, 2, 0)), scores.T[None, :, :], axis=2)  # (J, 24, P)
    summed = picked.sum(axis=1)  # (J, P)
    mx = (log_w[:, None] + summed).max(axis=0)
    return float((mx + np.log(np.exp(log_w[:, None] + summed - mx).sum(axis=0))).sum())


def _own_profile(df, sigmas):
    """Maximize the own marginal loglik over structural params per sigma."""
    from scipy.optimize import minimize

    scores, sev_idx, dif_idx = _design_arrays(df)

    def unpack(x):
        return x[:4] - x[:4].mean(), x[4:10] - x[4:10].mean(), x[10:13]

    profile, x0 = [], np.zeros(13)
    for sigma in sigmas:
        opt = minimize(lambda x: -_own_marginal_loglik(
            scores, sev_idx, dif_idx, sigma, unpack(x)), x0,
            method="L-BFGS-B", options=dict(maxiter=200))
        profile.append(-opt.fun)
        x0 = opt.x
    return np.asarray(profile)


def test_bruteforce_sigma_profile_agrees():
    df = gen_rsm(np.random.default_rng(999), n_person=80, theta_sd=1.5)
    analysis = mfrmpy.fit(df, outputs="standard", **{**BASE, "quad_points": 61},
                              population_sd="estimate", mml_engine="Direct")
    sigma_hat = estimated_sd(analysis)
    grid = np.array([1.1, 1.25, 1.4, 1.5, 1.6, 1.75])
    profile = _own_profile(df, grid)
    best = grid[int(np.argmax(profile))]
    # The package's estimated sigma sits at/near the independent profile max.
    assert abs(sigma_hat - best) < 0.20
    ll_at_hat = _own_profile(df, [sigma_hat])[0]
    assert profile.max() - ll_at_hat < 0.5


# ------------------------------------------------------------- engines/meta

def test_all_engines_estimate_and_record_metadata():
    for engine in ("EM", "Direct", "Hybrid"):
        analysis = fit(0.6, 888, population_sd="estimate", mml_engine=engine)
        assert abs(estimated_sd(analysis) - 0.6) < 0.12
        cfg = analysis["result"]["config"]
        # The fitted SD is threaded into the prior used downstream, with the
        # caller's input preserved alongside.
        assert cfg["population_prior_sd"] == pytest.approx(estimated_sd(analysis))
        assert cfg["population_prior_sd_input"] == pytest.approx(1.0)
        assert cfg["estimate_population_sd"] is True
        summary = analysis["result"]["summary"].iloc[0]
        assert summary["PopulationSDMode"] == "estimated"
        assert float(summary["EstimatedPopulationSD"]) == pytest.approx(estimated_sd(analysis))
        settings = analysis["fit_settings"]
        assert settings["population_sd"] == "estimate"
        assert settings["estimate_population_sd"] is True


def test_default_fixed_sd_metadata():
    """population_sd defaults to "fixed" and records the fixed mode."""
    analysis = fit(1.0, 777)
    assert analysis["fit_settings"]["population_sd"] == "fixed"
    assert analysis["fit_settings"]["estimate_population_sd"] is False
    cfg = analysis["result"]["config"]
    assert cfg["estimate_population_sd"] is False
    assert cfg["population_prior_sd"] == pytest.approx(1.0)
    summary = analysis["result"]["summary"].iloc[0]
    assert summary["PopulationSDMode"] == "fixed"


def test_save_load_roundtrip(tmp_path):
    analysis = fit(0.6, 888, population_sd="estimate", mml_engine="Direct")
    path = tmp_path / "estimated_sd.mfrm"
    analysis.save(path)
    loaded = mfrmpy.load_project(path)
    assert loaded["fit_settings"]["population_sd"] == "estimate"
    assert loaded["fit_settings"]["estimate_population_sd"] is True
    assert estimated_sd(loaded) == pytest.approx(estimated_sd(analysis))
    assert np.allclose(steps(loaded), steps(analysis), atol=1e-10)


# ------------------------------------------------------------------ anchors

def test_facet_anchor_with_estimated_sd_fits_but_se_stay_withheld():
    analysis = fit(0.6, 888, population_sd="estimate",
                   anchors=[{"Facet": "Rater", "Level": "R1", "Anchor": 0.3}])
    assert np.isfinite(estimated_sd(analysis))
    record = analysis["result"].get("numerical_review") or {}
    # The conditional check includes log SD but leaves general SEs blocked.
    assert not record["passed"] and record["anchor_prediction"]
    assert record["covariance"] is None
    assert analysis["qualification_at_save"]["screening_block_reason"] == \
        "stat.mml.general_numerical_review_unavailable"
    fields = analysis.summary().set_index("Field").Value
    assert float(fields.EstimatedPopulationSD) == pytest.approx(estimated_sd(analysis))
    rows = analysis.tables("measures")[0][1]
    anchored = rows.Facet.eq("Rater") & rows.Level.eq("R1")
    assert float(rows.loc[anchored, "Estimate"].item()) == pytest.approx(.3)
    assert rows.loc[~anchored, "SEUse"].eq("withheld").all()
    assert analysis.tables("person_scores")[0][1].FairM.notna().all()


def test_group_anchor_with_estimated_sd_fits():
    group = [dict(Facet="Rater", Level=level, Group="panel", GroupValue=0.1)
             for level in ("R0", "R1")]
    analysis = fit(0.6, 888, population_sd="estimate", group_anchors=group)
    assert np.isfinite(estimated_sd(analysis))


def test_mean_and_sd_estimate_together_direct():
    analysis = fit(0.6, 888, population_sd="estimate", population_mean="estimate",
                   mml_engine="Direct",
                   anchors=[{"Facet": "Rater", "Level": "R1", "Anchor": 0.0}])
    assert np.isfinite(estimated_sd(analysis))
    assert analysis["result"]["config"]["population_model"]["enabled"] is True


def test_mean_estimate_with_sd_still_requires_direct_or_hybrid():
    df = gen_rsm(np.random.default_rng(888), theta_sd=0.6)
    with pytest.raises(ValueError, match="estimated population mean requires"):
        mfrmpy.fit(df, outputs="standard", **BASE, population_sd="estimate",
                       population_mean="estimate", mml_engine="EM",
                       anchors=[{"Facet": "Rater", "Level": "R1", "Anchor": 0.0}])


@pytest.mark.parametrize("population", [
    {"population_sd": "estimate"},
    {"population_prior_sd": 0.9},
    {"population_mean": "estimate", "anchors": [{"Facet": "Rater", "Level": "R1", "Anchor": 0.3}]},
    {"anchors": [{"Facet": "Rater", "Level": "R1", "Anchor": 0.3}]},
])
def test_joint_interactions_require_fixed_standard_normal(population):
    df = gen_rsm(np.random.default_rng(888), n_person=60, theta_sd=0.6)
    settings = {**BASE, "quad_points": 21, **population}
    joint = dict(facet_a="Rater", facet_b="Task")
    phases = []
    with pytest.raises(ValueError, match=r"fixed N\(0,1\) population"):
        mfrmpy.fit(df, outputs="standard", **settings, joint_settings=joint, progress=phases.append)
    assert phases == []

    fitted = mfrmpy.fit(df, **settings)
    if population.get("population_sd") == "estimate":
        # A fitted SD of exactly one must still fail the fixed-population gate.
        cfg = fitted["result"]["config"]
        cfg.update(population_prior_sd=1., estimated_population_sd=1.)
        fitted["analysis_id"] = engine.build_result_analysis_identity(fitted["result"]).analysis_id
        fitted["content_fingerprint"] = project.content_fingerprint(fitted)
    with pytest.raises(ValueError, match=r"fixed N\(0,1\) population"):
        fitted.diagnose(joint_settings=joint, progress=phases.append)
    assert phases == []


# The reference gradients and the failure at GH31 below use the original
# sum-zero rater coordinates (R3 is derived). Keep this calibration fixed.
# ------------------------------------------------------------ qualification

def test_review_covers_sigma_and_releases_screening_ses():
    analysis = fit(0.6, 888, population_sd="estimate", mml_engine="Direct", noncenter_facet="Person")
    record = analysis["result"]["numerical_review"]
    assert record["passed"] is True
    checks = {row["check"] for row in record["checks"]}
    assert any(name.endswith("population_sd_stationarity") for name in checks)
    # Joint (structural + log-SD) evidence is retained; the released
    # covariance is its structural block, and the SD has its own SE.
    joint = np.asarray(record["joint_information"])
    structural = np.asarray(record["covariance"])
    assert joint.shape[0] == structural.shape[0] + 1
    assert record["population_sd"]["estimate"] == pytest.approx(estimated_sd(analysis))
    assert record["population_sd"]["se"] > 0
    state = analysis["qualification_at_save"]
    assert state["screening_block_reason"] == ""
    assert state["run_state"] == "estimated_sd_mml_exploratory"
    assert state["calibration_hold_reason"] == \
        "stat.mml_estimated_sd.numerical_qualification_pending"
    # Three free raters, five free tasks and two free steps. Include the
    # negative-sum levels, and invert before dropping the log-SD coordinate.
    cov = np.linalg.inv(joint)[:-1, :-1]
    np.testing.assert_allclose(structural, cov, atol=1e-10)
    for kind, block in (("measures", cov[:3, :3]), ("steps", cov[-2:, -2:])):
        frame = analysis.tables(kind=kind)[0][1]
        if kind == "measures":
            frame = frame.loc[frame.Facet == "Rater"]
        expected = np.sqrt(np.r_[np.diag(block), block.sum()])
        values = frame["ModelSE" if kind == "measures" else "SE"]
        np.testing.assert_allclose(values.astype(float), expected, atol=.0005)
        assert frame.Basis.eq("Observed info (estimated-SD)").all()
        assert frame.CIUse.eq("screening_only").all()
        assert not frame.SupportsFormalInference.any()


def test_estimated_sd_intervals_use_joint_covariance_without_refitting(tmp_path, monkeypatch):
    a = fit(0.6, 888, population_sd="estimate", mml_engine="Direct", noncenter_facet="Person")
    joint = np.asarray(a["result"]["numerical_review"]["joint_information"])
    # R3 is the negative sum of the three free coefficients.
    g = np.array([-2., -1., -1.])
    se = np.sqrt(g @ np.linalg.inv(joint)[:3, :3] @ g)
    points = a["result"]["params"]["facets"]["Rater"]
    monkeypatch.setattr(engine, "mfrm_estimate", lambda *args, **kw: pytest.fail("unexpected refit"))
    b = a.diagnose(outputs=[], interval_requests=[
        dict(facet="Rater", difference=["R3", "R0"]),
        dict(facet="Rater", contrasts={"delta": {"R3": 1, "R0": -1}})])
    path = tmp_path / "mml.mfrm"
    b.save(path)
    pair, named = [frame for _, frame, _ in mfrmpy.load_project(path).tables("intervals")]
    assert len(pair) == 5 and len(named) == 1
    for row in [pair.iloc[-1], named.iloc[0]]:
        assert row.Status == "provided" and row.CIUse == "screening_only"
        assert not row.SupportsFormalInference and not row.CoverageQualified
        assert row.Estimate == pytest.approx(points[3] - points[0])
        assert row.SE == pytest.approx(se)


def test_review_withholds_when_quadrature_cannot_cover_sigma():
    analysis = fit(1.5, 555, population_sd="estimate", mml_engine="Direct", noncenter_facet="Person")
    record = analysis["result"]["numerical_review"]
    # At GH31 on SD-1.5 data the doubled rule moves the log-SD score beyond
    # the retained limits, so the review fails closed and SEs stay withheld.
    assert record["passed"] is False
    assert record["covariance"] is None
    failed = {row["check"] for row in record["checks"] if not row["passed"]}
    assert any("population_sd_stationarity" in name or "quadrature" in name
               for name in failed)
    state = analysis["qualification_at_save"]
    assert state["screening_block_reason"] == \
        "stat.mml.general_numerical_review_unavailable"
    assert state["run_state"] == "mml_numerical_review_withheld"
    requested = analysis.diagnose(outputs=[], interval_requests=[
        dict(facet="Rater", difference=["R3", "R0"])])
    held = requested.tables("intervals")[0][1]
    assert held.Status.eq("withheld").all() and held.Reason.str.len().gt(0).all()
    assert held[["Estimate", "SE", "Lower", "Upper"]].isna().all().all()
    for _, frame, _ in analysis.tables(kind=["measures", "steps"]):
        assert frame.CIUse.eq("withheld").all()
        assert frame[["Lower", "Upper"]].eq("").all().all()


# --------------------------------------------------------------- validation

def test_population_sd_validation():
    df = gen_rsm(np.random.default_rng(1), n_person=30, theta_sd=1.0)
    with pytest.raises(ValueError, match="population_sd fixed/estimate"):
        mfrmpy.fit(df, outputs="standard", **BASE, population_sd="sometimes")
    with pytest.raises(ValueError, match="require method='MML'"):
        mfrmpy.fit(df, outputs="standard", **{**BASE, "method": "JMLE"}, population_sd="estimate")
    with pytest.raises(ValueError, match="population_sd='estimate'"):
        mfrmpy.fit(df, outputs="standard", **BASE, estimate_population_sd=True)


@pytest.mark.parametrize("model", ["RSM", "PCM"])
@pytest.mark.parametrize("method", ["Direct", "EM", "Hybrid"])
def test_sd_only_with_fixed_calibration(model, method, tmp_path):
    # P(00)=P(11)=r, P(01)=P(10)=.5-r. The sample optimum is r=.3.
    from scipy.special import expit
    from scipy.integrate import quad

    data = pd.DataFrame(dict(Work=np.repeat(np.arange(10), 2), Rater=list("AB"*10),
                             Score=list(map(int, "00"*3 + "01"*2 + "10"*2 + "11"*3))))
    settings = dict(model=model, step_facet="Rater" if model == "PCM" else None,
                    person="Work", facets=["Rater"], score="Score", rating_min=0, rating_max=1,
                    anchors=[dict(Facet="Rater", Level=r, Anchor=0.) for r in "AB"], outputs="measures")
    opts = dict(settings, method="MML", population_mean="fixed_zero", mml_engine=method, quad_points=91)
    with pytest.raises(ValueError, match="No free parameters"):
        mfrmpy.fit(data, **opts)
    fit = mfrmpy.fit(data, **opts, population_sd="estimate", reltol=1e-11)
    path = tmp_path / "sd.mfrm"
    fit.save(path)
    r = mfrmpy.load_project(path)["result"]
    assert r["config"]["parameter_count"] == 1 and r["opt"].success
    sigma = r["config"]["population_prior_sd"]
    p11 = quad(lambda x: np.exp(-x*x/2)*expit(sigma*x)**2/np.sqrt(2*np.pi), -np.inf, np.inf)[0]
    assert p11 == pytest.approx(.3, abs=5e-6)
    assert -r["opt"].fun == pytest.approx(6*np.log(.3)+4*np.log(.2), abs=1e-8)
    if method == "EM":
        assert not r["opt"].m_step_failure
        stalled = mfrmpy.fit(data, **opts, population_sd="estimate", maxit=1)
        assert not stalled["result"]["opt"].success
        settings["anchors"] += [dict(Facet="Person", Level=str(i), Anchor=0.) for i in range(10)]
        with pytest.raises(ValueError, match="No free parameters"):
            mfrmpy.fit(data, **settings, method="JMLE")
