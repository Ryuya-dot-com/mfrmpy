"""Withholding of unidentified cross-component contrasts (JMLE).

When a plain sum-to-zero facet's Person x facet graph splits into several
connected components, contrasts between components are not identified under
JMLE: the optimizer places the components on an arbitrary relative origin.
The fit therefore re-centers each component on its own origin (absorbing
the shift into the Person estimates, which leaves every linear predictor
unchanged) and records the split in ``params`` so that a consumer of
``params`` can no longer silently read a cross-component contrast as
identified. Within-component contrasts remain available and unchanged.

The data generator mirrors the diagnosis probes that exposed the issue:
an RSM with six raters in two groups that share no Persons.
"""
import numpy as np
import pandas as pd
import pytest

import mfrmpy
from mfrmpy._core import engine

SEVERITIES = np.array([-1.0, -0.6, -0.2, 0.2, 0.6, 1.0])
DIFFICULTIES = np.array([-0.75, -0.25, 0.25, 0.75])
STEPS = np.array([-0.9, 0.0, 0.9])


def gen_rsm(rng, n_person=200):
    theta = rng.normal(0, 1.0, n_person)
    step_cum = np.concatenate([[0.0], np.cumsum(STEPS)])
    rows = []
    for p in range(n_person):
        for r in range(len(SEVERITIES)):
            for t in range(len(DIFFICULTIES)):
                eta = theta[p] - SEVERITIES[r] - DIFFICULTIES[t]
                logits = np.arange(4) * eta - step_cum
                logits -= logits.max()
                pr = np.exp(logits)
                pr /= pr.sum()
                rows.append((f"P{p:03d}", f"R{r}", f"T{t}", int(rng.choice(4, p=pr))))
    return pd.DataFrame(rows, columns=["Person", "Rater", "Task", "Score"])


def disconnected_ratings():
    """Persons 0-99 are rated only by R0-R2; persons 100-199 only by R3-R5."""
    rng = np.random.default_rng(7)
    df = gen_rsm(rng)
    pid = df.Person.str[1:].astype(int)
    keep = ((pid < 100) & df.Rater.isin(["R0", "R1", "R2"])) | (
        (pid >= 100) & df.Rater.isin(["R3", "R4", "R5"])
    )
    return df[keep].reset_index(drop=True)


def sparse_connected_ratings():
    """Each Person is rated by two of six raters in an overlapping rotation."""
    rng = np.random.default_rng(100)
    df = gen_rsm(rng)
    keep = []
    for i, person in enumerate(df.Person.unique()):
        pair = (
            {f"R{i % 6}", f"R{(i + 1) % 6}"}
            if i % 2 == 0
            else {f"R{i % 6}", f"R{(i + 3) % 6}"}
        )
        keep.append(df.Person.eq(person) & df.Rater.isin(pair))
    sparse = df[np.logical_or.reduce(keep)].copy()
    mask = rng.random(len(sparse)) > 0.40
    return sparse[mask].reset_index(drop=True)


def fit_jmle(data):
    return mfrmpy.fit(
        data, outputs="standard",
        person_col="Person",
        facet_cols=["Rater", "Task"],
        score_col="Score",
        rating_min=0,
        rating_max=3,
        model="RSM",
        method="JMLE",
        quad_points=15,
        maxit=200,
    )


@pytest.fixture(scope="module")
def disconnected_fit():
    return fit_jmle(disconnected_ratings())


def test_disconnected_facet_records_withheld_contrasts(disconnected_fit):
    params = disconnected_fit["result"]["params"]
    records = params["unidentified_contrasts"]
    assert len(records) == 1
    record = records[0]
    assert record["Facet"] == "Rater"
    assert record["Components"] == 2
    assert record["Withheld"] == "cross_component_contrasts"
    assert record["ComponentLevels"] == [["R0", "R1", "R2"], ["R3", "R4", "R5"]]
    components = params["facet_components"]["Rater"]
    assert components.tolist() == [0, 0, 0, 1, 1, 1]
    # The connected Task facet is not withheld.
    assert "Task" not in params["facet_components"]
    # The pre-existing identifiability metadata still flags the design.
    identifiability = disconnected_fit["result"]["identifiability"]
    assert identifiability["status"] == "eta_rank_deficient"
    assert identifiability["inference_ready"] is False


def test_disconnected_components_have_separate_origins(disconnected_fit):
    params = disconnected_fit["result"]["params"]
    severity = np.asarray(params["facets"]["Rater"], dtype=float)
    components = np.asarray(params["facet_components"]["Rater"], dtype=int)
    for component in (0, 1):
        assert severity[components == component].mean() == pytest.approx(0.0, abs=1e-8)


def test_within_component_contrasts_remain_available(disconnected_fit):
    params = disconnected_fit["result"]["params"]
    severity = np.asarray(params["facets"]["Rater"], dtype=float)
    # True contrasts: R1 - R0 = 0.4 and R5 - R3 = 0.8.
    assert severity[1] - severity[0] == pytest.approx(0.4, abs=0.1)
    assert severity[5] - severity[3] == pytest.approx(0.8, abs=0.1)


def test_recentring_preserves_linear_predictors(disconnected_fit):
    result = disconnected_fit["result"]
    config = result["config"]
    sizes = engine.build_param_sizes(config)
    raw = engine.expand_params(result["opt"].x, sizes, config)
    idx = engine.build_indices(
        result["prep"],
        step_facet=config["step_facet"],
        slope_facet=config.get("slope_facet"),
    )
    eta_reported = engine.compute_eta(idx, result["params"], config)
    eta_raw = engine.compute_eta(idx, raw, config)
    assert np.max(np.abs(eta_reported - eta_raw)) < 1e-8


def test_withholding_survives_save_load_roundtrip(disconnected_fit, tmp_path):
    path = tmp_path / "disconnected.mfrm"
    disconnected_fit.save(path)
    loaded = mfrmpy.load_project(path)
    params = loaded["result"]["params"]
    original = disconnected_fit["result"]["params"]
    assert params["unidentified_contrasts"] == original["unidentified_contrasts"]
    assert np.array_equal(
        params["facet_components"]["Rater"], original["facet_components"]["Rater"]
    )
    assert np.allclose(params["facets"]["Rater"], original["facets"]["Rater"])
    severity = np.asarray(params["facets"]["Rater"], dtype=float)
    assert severity[1] - severity[0] == pytest.approx(0.4, abs=0.1)


def test_connected_sparse_design_params_are_unchanged():
    analysis = fit_jmle(sparse_connected_ratings())
    result = analysis["result"]
    params = result["params"]
    assert "facet_components" not in params
    assert "unidentified_contrasts" not in params
    raw = engine.expand_params(
        result["opt"].x, engine.build_param_sizes(result["config"]), result["config"]
    )
    assert np.array_equal(np.asarray(params["facets"]["Rater"], float), raw["facets"]["Rater"])
    assert np.array_equal(np.asarray(params["theta"], float), raw["theta"])
    connectivity = result["identifiability"]["connectivity"]
    rater_row = connectivity[connectivity["Facet"] == "Rater"].iloc[0]
    assert int(rater_row["Components"]) == 1


def test_mml_disconnected_design_is_not_recentered():
    # MML identification runs through the Person population distribution,
    # not free Person effects, so the params-level withholding is JMLE-only.
    analysis = mfrmpy.fit(
        disconnected_ratings(), outputs="standard",
        person_col="Person",
        facet_cols=["Rater", "Task"],
        score_col="Score",
        rating_min=0,
        rating_max=3,
        model="RSM",
        method="MML",
        quad_points=15,
        maxit=200,
    )
    params = analysis["result"]["params"]
    assert "facet_components" not in params
    assert "unidentified_contrasts" not in params
