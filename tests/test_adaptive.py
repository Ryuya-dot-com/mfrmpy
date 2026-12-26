"""Continuous integral and differentiation checks for adaptive quadrature."""
import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad_vec
from scipy.special import log_softmax

import mfrmpy
from mfrmpy._core import engine, mml_adaptive


ARGS = dict(person="Person", facets=["Rater", "Task", "Criterion"], score="Score",
            rating_min=0, rating_max=5, method="MML", quad_points="adaptive")
INTERVAL = [dict(facet="Rater", difference=("R1", "R2"))]


@pytest.mark.parametrize("options", [dict(population_prior_sd=2.5),
                                     dict(model="PCM", step_facet="Criterion", population_sd="estimate")])
def test_adaptive_likelihood_scores_and_information(options, tmp_path, monkeypatch):
    a = mfrmpy.fit(mfrmpy.load_example(), **ARGS, **options, interval_requests=INTERVAL)
    rec = a["result"]
    cfg, prep, params = rec["config"], rec["prep"], rec["params"]
    history = a.tables("quadrature")[0][1]
    assert history.Rule.tolist() == ["adaptive"] and history.Passed.all()
    assert history.Points.tolist() == [15] and history.ComparisonPoints.tolist() == [29]
    assert a.tables("intervals")[0][1].iloc[-1].SE > 0
    data = prep["data"]
    n = cfg["n_person"]
    sigma = cfg["population_prior_sd"]
    # Integrate the rating likelihood directly over the real line. Scale each
    # integrand near its mass to avoid absolute-tolerance loss on long forms.
    location = -sum(params["facets"][f][data[f].cat.codes] for f in cfg["facet_names"])
    steps = (np.r_[0., params["steps"].cumsum()] if cfg["model"] == "RSM" else
             np.c_[np.zeros(4), params["steps_mat"].cumsum(axis=1)][data.Criterion.cat.codes])
    def log_density(theta):
        lp = log_softmax((location+theta)[:, None]*np.arange(6)-steps, axis=1)
        obs = lp[np.arange(len(data)), data.Score.to_numpy(dtype=int)]
        return np.bincount(data.Person.cat.codes, weights=obs, minlength=n)-.5*(theta/sigma)**2
    offset = np.max([log_density(x) for x in np.arange(-6, 7)], axis=0)
    def integrand(theta):
        return np.exp(log_density(theta)-offset)*np.array([1., theta, theta**2])[:, None]
    normal, first, second = quad_vec(integrand, -np.inf, np.inf, epsrel=1e-11)[0]
    exact = -(np.log(normal/(np.sqrt(2*np.pi)*sigma))+offset).sum()
    assert rec["opt"].fun == pytest.approx(exact, abs=1e-7)
    mean = first/normal
    np.testing.assert_allclose(rec["facets"]["person"].Estimate, mean, atol=1e-8, rtol=0)
    np.testing.assert_allclose(rec["facets"]["person"].SD, np.sqrt(second/normal-mean**2), atol=1e-8, rtol=0)

    idx = engine.build_indices(prep, cfg.get("step_facet"))
    sizes = engine.build_param_sizes(cfg)
    x = np.r_[rec["opt"].x, np.log(sigma)]
    h = 1e-5
    basis = h*np.eye(len(x))
    def value_grad(u, q):
        grid = engine.gauss_hermite_normal(q, np.exp(u[-1]))
        return mml_adaptive.value_gradient(u[:-1], idx, cfg, sizes, grid, include_log_sigma=True)
    # Low order deliberately exposes missed mode/scale derivatives.
    trial = x+.14
    numeric = [(value_grad(trial+d, 3)[0]-value_grad(trial-d, 3)[0])/(2*h) for d in basis]
    np.testing.assert_allclose(value_grad(trial, 3)[1], numeric, atol=1e-6, rtol=0)
    hessian = np.column_stack([(value_grad(x+d, 15)[1]-value_grad(x-d, 15)[1])/(2*h) for d in basis])
    joint = cfg["estimate_population_sd"]
    retained = rec["numerical_review"]["joint_information" if joint else "information"]
    np.testing.assert_allclose(retained, hessian if joint else hessian[:-1, :-1], atol=2e-6, rtol=0)

    path = tmp_path/"adaptive.mfrm"
    a.save(path)
    monkeypatch.setattr(engine, "mfrm_estimate", lambda *a, **k: pytest.fail("Unexpected refit"))
    reopened = mfrmpy.load_project(path).diagnose(outputs="standard")
    pd.testing.assert_frame_equal(a.tables("intervals")[0][1], reopened.tables("intervals")[0][1])
    pd.testing.assert_frame_equal(history, reopened.tables("quadrature")[0][1])
    assert reopened["result"]["config"]["adaptive_quadrature"] is True
    assert "quadrature" in reopened.summary().set_index("Field").loc["AvailableTables", "Value"]
    import importlib.util
    if importlib.util.find_spec("matplotlib"):
        assert "adaptive" in reopened.report("html", plots=[])


def test_adaptive_increases_person_specific_order():
    data = pd.DataFrame(dict(Person=np.repeat(np.arange(100), 2), Rater=np.tile(["A", "B"], 100),
                             Score=np.repeat([0, 1, 1, 0], 50)))
    data.loc[::5, "Score"] = 1-data.loc[::5, "Score"]
    a = mfrmpy.fit(data, person="Person", facets=["Rater"], score="Score", rating_min=0,
                   rating_max=1, method="MML", population_prior_sd=10., quad_points="adaptive", noncenter_facet="Person")
    review = a.tables("quadrature")[0][1]
    assert review.Action.tolist() == ["refit", "accepted"]
    assert review.Points.tolist() == [15, 29]
    assert "full_covariance_change" in review.iloc[0].Reason


def test_adaptive_rejects_incompatible_requests():
    with pytest.raises(ValueError, match="Direct"):
        mfrmpy.fit(mfrmpy.load_example(), **ARGS, mml_engine="EM")
    with pytest.raises(ValueError, match="unanchored"):
        mfrmpy.fit(mfrmpy.load_example(), **ARGS, anchors=[dict(Facet="Rater", Level="R1", Anchor=0.)])
