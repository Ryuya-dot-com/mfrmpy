"""Counterexamples for calibration, centered precision and conditional agreement."""
from itertools import product

import numpy as np
import pandas as pd
import pytest
from scipy.special import softmax

import mfrmpy
from mfrmpy._core.conditional_agreement import _expected_counts


def fit(counts, *, q=0, sd=1., origin="Rater"):
    k = len(counts).bit_length() - 1
    d = pd.DataFrame(np.repeat(list(product([0, 1], repeat=k)), counts, axis=0),
                     columns=list("ABCD"[:k])).rename_axis("p").reset_index()
    d = d.melt(id_vars="p", var_name="Rater", value_name="y")
    options = dict(method="MML", population_prior_sd=sd, quad_points=q) if q else dict(method="JMLE")
    return mfrmpy.fit(d, person="p", facets=["Rater"], score="y", rating_min=0, rating_max=1,
                      noncenter_facet=origin, outputs=["measures", "agreement"],
                      reltol=1.e-11, maxit=1500, **options)


def table(a, prefix):
    return next(t for name, t, note in a.tables() if name.startswith(prefix))


@pytest.mark.parametrize("q", [5, 31, 121])
def test_profile_requires_stable_calibration_not_person_sd(q, tmp_path):
    a = fit([129, 15, 15, 41], q=q, sd=4.)
    if q == 31:
        failed = [v["check"] for v in a["result"]["numerical_review"]["checks"] if not v["passed"]]
        assert failed == ["posterior_sd_change"]
    path = tmp_path / "profile.mfrm"
    a.save(path)
    for model in [a, mfrmpy.load_project(path)]:
        profile = model.category_design(levels={"Rater": "A"}, theta=2.)
        if q == 5:
            assert "quadrature" in profile["withheld_reason"]
            assert profile["terms"].Estimate.isna().all()
            assert profile["categories"].Probability.isna().all()
        else:
            assert not profile["withheld_reason"]
            assert profile["categories"].Probability.iloc[-1] == pytest.approx(.36473667, abs=.0004)


@pytest.mark.parametrize("origin", ["Person", "Rater"])
def test_facet_precision_uses_contrast_variance(origin):
    a = fit([70, 35, 25, 70], q=51, origin=origin)
    rows = table(a, "Separation").query("Facet == 'Rater'")
    # ConQuest, two free rater locations. The same contrast has the same
    # error in the sum-to-zero parameterization.
    expected = 1 - .221365**2 / .244575**2
    assert len(rows) == 4 and rows.Basis.str.startswith("Centered MML").all()
    np.testing.assert_allclose(rows.Reliability.to_numpy(float), expected, atol=.00051)
    model = rows.query("SEMode == 'model'").set_index("DistributionBasis")
    assert model.loc["sample", "RMSE"] == pytest.approx(.221365 / np.sqrt(2), abs=.00051)
    assert model.loc["population", "RMSE"] == pytest.approx(.221365 / 2, abs=.00051)


@pytest.mark.parametrize("counts,exact,plugin", [
    ([25]*4, 50., 75.), ([0]+[10]*14+[0], 42.86, 57.14)])
def test_agreement_given_total_and_legacy_plugin(counts, exact, plugin, tmp_path):
    a = fit(counts, origin="Person")
    path = tmp_path / "agreement.mfrm"
    a.save(path)
    for model in [a, mfrmpy.load_project(path)]:
        for prefix in ("Inter-rater", "Pairwise"):
            rows = table(model, prefix)
            assert (rows.ExactPct == exact).all() and (rows.ExpectedExactPct == exact).all()
            assert (rows.PlugInExactPct == plugin).all()
            assert rows.ExpectationBasis.eq("shared_context_total").all()


def test_conditional_pair_marginals_match_full_enumeration():
    logw = np.array([[0., -3., -1.], [0., 1., 2.], [0., 3., -.5], [0., -.3, 2.]])
    patterns = np.array(list(product(range(3), repeat=4)))
    totals = {0: 1, 1: 5, 3: 2, 5: 7, 8: 1}
    out = list(_expected_counts(logw, totals))
    assert len(out) == 6
    for i, j, mass in out:
        expected = 0.
        for t, n in totals.items():
            x = patterns[patterns.sum(axis=1) == t]
            p = softmax(logw[np.arange(4), x].sum(axis=1))
            expected += n * p[x[:, i] == x[:, j]].sum()
        assert mass == pytest.approx(expected, abs=1e-12)


def test_missing_or_damaged_review_cannot_supply_a_profile_or_precision():
    from mfrmpy._core import numerical_qualification, reliability

    a = fit([70, 35, 25, 70], q=51)
    result = a["result"]
    record = result["numerical_review"]
    for evidence in [None, {}, dict(record, covariance=[[1., 0.], [0., 1.]])]:
        damaged = dict(result, numerical_review=evidence)
        assert numerical_qualification.prediction_hold(damaged)
        series = reliability.calculate_reliability_series(a["diagnostics"]["measures"], damaged)
        assert series.loc[series.Facet.eq("Rater"), "Reliability"].isna().all()
