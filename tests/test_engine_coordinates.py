"""Regression examples with independently calculable answers."""
from itertools import permutations

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

import mfrmpy as mf
from mfrmpy._core import engine, jmle_coordinates


SETTINGS = dict(person="Work", facets=["Rater"], score="Score", rating_min=0, rating_max=1)


def binary():
    return pd.DataFrame([(str(i), r, (i+j) % 2) for i in range(12)
                         for j, r in enumerate("AB")], columns=["Work", "Rater", "Score"])


@pytest.mark.parametrize("method", ["JMLE", "MML"])
def test_exact_mean_squares_do_not_require_zstd(method, tmp_path):
    extra = dict(population_mean="fixed_zero", mml_engine="Direct") if method == "MML" else {}
    a = mf.fit(binary(), method=method, outputs="measures", **SETTINGS, **extra)
    path = tmp_path / "balanced.mfrm"
    a.save(path)
    for fit in (a, mf.load_project(path)):
        rows = fit.tables("measures")[0][1]
        readers = rows[rows.Facet == "Rater"]
        assert len(readers) == 2
        for stat in ("Infit", "Outfit"):
            np.testing.assert_allclose(readers[stat+"MnSq"].astype(float), 1.)
            assert readers[stat+"ZSTD"].eq("").all()
        assert readers.FitReason.str.contains("undefined").all()
    obs = a["diagnostics"]["obs"].copy()
    obs.loc[0, "Var"] = np.nan
    assert np.isnan(engine.calc_overall_fit(obs).Infit.item())


@pytest.mark.parametrize("sd", ["fixed", "estimate"])
def test_direct_records_the_actual_start(sd):
    data = binary()
    data.loc[[1, 3, 5, 7], "Score"] = 1
    a = mf.fit(data, method="MML", population_sd=sd, mml_engine="Direct",
               population_mean="fixed_zero", population_prior_sd=1.3, quad_points=31,
               outputs=[], **SETTINGS)
    nodes, weights = np.polynomial.hermite.hermgauss(31)
    p = expit(nodes*np.sqrt(2)*1.3)
    expected = sum(np.log((p**score * (1-p)**(2-score)) @ weights / np.sqrt(np.pi))
                   for score in data.groupby("Work").Score.sum())
    row = a["result"]["convergence"].iloc[0]
    assert row.LogLikStart == pytest.approx(expected, abs=1e-11)
    assert row.LogLikChange == pytest.approx(row.FinalLogLik-expected, abs=1e-11)
    assert row.LogLikChange > .1
    opt = a["result"]["opt"].copy()
    from scipy.optimize import OptimizeResult
    opt["ll_trace"] = [row.FinalLogLik]
    assert np.isnan(engine.build_convergence_summary(OptimizeResult(opt), {}, row.FinalLogLik).LogLikStart.item())


@pytest.mark.parametrize("order", list(permutations("ABC")))
def test_profiled_binary_jmle_is_independent_of_the_derived_reader(order):
    # For each discordant pair the free person is the midpoint. The
    # two scores then give two identical Bernoulli factors in half the
    # severity difference. Each edge contributes variance 2/(n*p*(1-p)).
    rows = []
    for j, wins in enumerate((1, 2)):
        for i in range(4):
            rows.extend([(str(4*j+i), order[j], int(i<wins)),
                         (str(4*j+i), order[j+1], int(i>=wins))])
    data = pd.DataFrame(rows, columns=["Work", "Rater", "Score"]).sample(frac=1, random_state=3)
    pair = dict(facet="Rater", difference=[order[0], order[-1]])
    a = mf.fit(data, **SETTINGS, outputs=[], interval_requests=[pair], reltol=1e-14)
    result = a["result"]
    row = a.tables("intervals")[0][1].iloc[-1]
    assert row.Status == "provided"
    assert row.Estimate == pytest.approx(2*np.log(3), abs=1e-6)
    assert row.SE == pytest.approx(np.sqrt(8/3+2), abs=1e-6)
    cfg = result["config"]
    assert float(a.summary().set_index("Field").Value.JMLEObjectiveTolerance) == 1e-14
    native = engine.mfrm_loglik_jmle_value_grad(result["opt"].x, engine.build_indices(result["prep"]),
                                               cfg, engine.build_param_sizes(cfg))
    np.testing.assert_allclose(result["opt"].jac, native[1], atol=1e-12)
    assert result["convergence"].LogLikStart.item() == pytest.approx(-16*np.log(2))


def test_group_origins_and_two_way_margins_are_isometric():
    person = engine.build_facet_constraint(["p"], centered=False)
    rater = engine.build_facet_constraint(list("ABCDE"), anchors={"A": .6},
                                         groups=dict.fromkeys("ABCD", "g"), group_values={"g": -.3})
    task = engine.build_facet_constraint(list("XYZ"))
    config = dict(theta_spec=person, facet_specs=dict(R=rater, T=task), facet_names=["R","T"],
                  interaction_specs={"R:T": dict(n_levels_a=5, n_levels_b=3)})
    sizes = {"theta": 1, "R": 3, "T": 2, "R:T": 8}
    origin, transform = jmle_coordinates.location_transform(config, sizes)
    x = np.arange(14)/10
    y = transform(x)
    np.testing.assert_allclose(transform(y, inverse=True), x, atol=1e-15)
    baseline = engine.expand_facet_with_constraints(origin[1:4], rater)
    np.testing.assert_allclose(baseline, [.6, -.6, -.6, -.6, 0])
    r = engine.expand_facet_with_constraints((origin+y)[1:4], rater)-baseline
    t = engine.expand_facet_with_constraints(y[4:6], task)
    interactions = engine.expand_interaction_free(y[6:], 5, 3)
    assert r@r+t@t+np.sum(interactions**2) == pytest.approx(x@x)


def test_weighted_audit_and_factor_without_intercept():
    data = binary().assign(w=.2)
    data.loc[0, "Rater"] = "  "
    prep = engine.prepare_mfrm_data(data, "Work", ["Rater"], "Score", weight_col="w")
    assert prep["n_obs"] == pytest.approx(4.6)
    assert prep["excluded_rows"].InputRow.tolist() == [1]
    people = pd.DataFrame(dict(Person=prep["levels"]["Person"], Site=list("AB"*6), Type=list("XXYY"*3)))
    for formula in ["~ 0 + Site + Type", "~ 1 + Site + Type"]:
        model = engine.build_population_model(prep, people, population_formula=formula)
        x = model["X"]
        assert x.shape == (12,3)
        target = np.where(people.Site == "A", 1., -2.) + .2*(people.Type == "Y")
        np.testing.assert_allclose(x @ np.linalg.lstsq(x, target, rcond=None)[0], target)


def test_two_interactions_cannot_share_a_storage_key():
    with pytest.raises(ValueError, match="ambiguous"):
        engine.normalize_facet_interactions([("A:B", "C"), ("A", "B:C")], ["A:B","C","A","B:C"])


@pytest.mark.parametrize("model", ["RSM","PCM"])
def test_mml_exact_jacobians_and_joint_information(model, monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("Affine targets do not need numerical derivatives")
    monkeypatch.setattr(engine, "_finite_difference_gradient", fail)
    fit = mf.fit(mf.load_example(), person="Person", score="Score", facets=["Rater","Task","Criterion"],
                 rating_min=0, rating_max=5, method="MML", model=model, population_sd="estimate",
                 step_facet="Task" if model=="PCM" else None, quad_points="adaptive", outputs="measures")
    record = fit["result"]["numerical_review"]
    assert record["passed"], record["reason"]
    inverse = np.linalg.inv(record["joint_information"])
    diag = fit["diagnostics"]
    audit = diag["uncertainty"]["covariance_audit"].iloc[0]
    assert audit.ParamCount == audit.Rank == len(inverse)
    assert "Louis" in audit.Method and "log population SD" in audit.Method
    measures = diag["uncertainty"]["structural_se"]
    # Four direct raters, one free task, three free criteria, then four free steps per scale.
    np.testing.assert_allclose(measures.StructuralSE[:4]**2, np.diag(inverse)[:4], atol=1e-12)
    assert measures.StructuralSE.iloc[9]**2 == pytest.approx(inverse[5:8,5:8].sum(), abs=1e-12)
    steps = fit["result"]["steps"]
    for i in range(1 if model=="RSM" else 2):
        j = 8+4*i
        assert steps.SE.iloc[5*i+4]**2 == pytest.approx(inverse[j:j+4,j:j+4].sum(), abs=1e-12)
