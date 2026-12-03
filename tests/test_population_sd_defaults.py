"""Cause-informed defaults for estimated-SD MML (0.3.0 整備4 follow-up).

When ``population_sd="estimate"`` is requested without an explicit engine
or quadrature order, the fit defaults to the Hybrid engine at GH61 and the
fit settings record that defaulting (``mml_engine_defaulted`` /
``quad_points_defaulted``). Evidence (sim_sd/hybrid_gate,
sim_sd/sigma15_cause): Hybrid passes the numerical review 40/40 at
sigma <= 1.0 where EM passes 0/40 (the EM stopping rule never reaches the
retained stationarity limits on the log-SD coordinate), and at sigma = 1.5
the GH31 optimum is displaced from the exact marginal-likelihood optimum
by at most 0.067 SE -- concentrated in log-sigma -- because the global
grid theta = sigma*z_k resolves each person's posterior with ~2 nodes;
fitting natively at GH61 (reviewed against GH121) passes the full review
with sigma-hat moving <= 0.0024. Explicit choices are always honored, and
fixed-SD defaults are unchanged.

The two qualification tests reuse the gate study's generator and seed
scheme (replicated below from sim_sd/common_sim.py) so they run on the
exact datasets the root-cause study verified.
"""
import numpy as np
import pandas as pd
import pytest

import mfrmpy


# ------------------------------------------------------- gate-study data

SEV = np.array([-1.0, -0.6, -0.2, 0.2, 0.6, 1.0])
DIFF = np.array([-0.5, 0.5])
TAU = np.array([-0.9, 0.0, 0.9])
MASTER_SEED = 20261201
CONDITIONS = [(s, n) for s in (0.6, 1.0, 1.5) for n in (200, 500)]


def gen_dataset(rng, n_person, sigma_true):
    """Gate-study generator: RSM 0-3, 3 of 6 raters x 2 tasks per person."""
    theta = rng.normal(0.0, sigma_true, n_person)
    step_cum = np.concatenate([[0.0], np.cumsum(TAU)])
    rows = []
    for p in range(n_person):
        raters = [(p + k) % 6 for k in range(3)]  # rotating consecutive triples
        for r in raters:
            for t in range(2):
                eta = theta[p] - SEV[r] - DIFF[t]
                logits = np.arange(4) * eta - step_cum
                logits -= logits.max()
                pr = np.exp(logits)
                pr /= pr.sum()
                rows.append((f"P{p:04d}", f"R{r}", f"T{t}",
                             int(rng.choice(4, p=pr))))
    return pd.DataFrame(rows, columns=["Person", "Rater", "Task", "Score"])


def gate_dataset(cond_index, rep=0):
    sigma, n = CONDITIONS[cond_index]
    seed = MASTER_SEED * 100000 + cond_index * 1000 + rep
    return gen_dataset(np.random.default_rng(seed), n, sigma)


BASE = dict(person_col="Person", facet_cols=["Rater", "Task"], score_col="Score",
            rating_min=0, rating_max=3, model="RSM", method="MML", maxit=200)

_CACHE = {}


def gate_fit(cond_index, **overrides):
    key = (cond_index, repr(sorted(overrides.items(), key=repr)))
    if key not in _CACHE:
        _CACHE[key] = mfrmpy.analyze(gate_dataset(cond_index),
                                     **{**BASE, **overrides})
    return _CACHE[key]


def small_df():
    return gen_dataset(np.random.default_rng(7), 60, 1.0)


def estimated_sd(analysis):
    return float(analysis["result"]["config"]["estimated_population_sd"])


def steps(analysis):
    return np.asarray(analysis["result"]["params"]["steps"], dtype=float)


# ------------------------------------------------------------- recording

def test_defaulted_fit_records_hybrid_61_and_matches_explicit():
    defaulted = gate_fit(2, population_sd="estimate")
    explicit = gate_fit(2, population_sd="estimate",
                        mml_engine="Hybrid", quad_points=61)
    settings = defaulted["fit_settings"]
    assert settings["mml_engine"] == "Hybrid"
    assert settings["quad_points"] == 61
    assert settings["mml_engine_defaulted"] is True
    assert settings["quad_points_defaulted"] is True
    explicit_settings = explicit["fit_settings"]
    assert explicit_settings["mml_engine"] == "Hybrid"
    assert explicit_settings["quad_points"] == 61
    assert "mml_engine_defaulted" not in explicit_settings
    assert "quad_points_defaulted" not in explicit_settings
    # The defaulted fit is the explicit Hybrid/GH61 fit, bit for bit.
    assert defaulted["analysis_id"] == explicit["analysis_id"]
    assert estimated_sd(defaulted) == estimated_sd(explicit)
    assert np.array_equal(steps(defaulted), steps(explicit))
    for facet in ("Rater", "Task"):
        assert np.array_equal(
            np.asarray(defaulted["result"]["params"]["facets"][facet], dtype=float),
            np.asarray(explicit["result"]["params"]["facets"][facet], dtype=float))


def test_explicit_choices_are_honored_for_estimated_sd():
    df = small_df()
    both = mfrmpy.fit(df, **BASE, population_sd="estimate",
                      mml_engine="EM", quad_points=31)
    settings = both["fit_settings"]
    assert settings["mml_engine"] == "EM" and settings["quad_points"] == 31
    assert "mml_engine_defaulted" not in settings
    assert "quad_points_defaulted" not in settings

    engine_only = mfrmpy.fit(df, **BASE, population_sd="estimate",
                             mml_engine="EM")
    settings = engine_only["fit_settings"]
    assert settings["mml_engine"] == "EM"
    assert settings["quad_points"] == 61
    assert settings["quad_points_defaulted"] is True
    assert "mml_engine_defaulted" not in settings

    quad_only = mfrmpy.fit(df, **BASE, population_sd="estimate",
                           quad_points=31)
    settings = quad_only["fit_settings"]
    assert settings["mml_engine"] == "Hybrid"
    assert settings["mml_engine_defaulted"] is True
    assert settings["quad_points"] == 31
    assert "quad_points_defaulted" not in settings


def test_fixed_sd_defaults_unchanged():
    df = small_df()
    defaulted = mfrmpy.fit(df, **BASE)
    settings = defaulted["fit_settings"]
    assert settings["population_sd"] == "fixed"
    assert settings["mml_engine"] == "EM"
    assert settings["quad_points"] == 31
    assert "mml_engine_defaulted" not in settings
    assert "quad_points_defaulted" not in settings

    explicit = mfrmpy.fit(df, **BASE, mml_engine="Hybrid", quad_points=61)
    settings = explicit["fit_settings"]
    assert settings["mml_engine"] == "Hybrid"
    assert settings["quad_points"] == 61
    assert "mml_engine_defaulted" not in settings
    assert "quad_points_defaulted" not in settings


# ---------------------------------------------------------- qualification

def test_defaulted_fit_qualifies_at_sigma_1_5():
    # Gate condition 4 (sigma=1.5, N=200), rep 0: the root-cause study
    # verified the explicit Hybrid GH61 fit passes the full review on this
    # dataset (GH31's worst doubled-order scaled gradient, 0.077, drops to
    # 0.0016 at GH61 reviewed against GH121; sigma-hat 1.5333).
    analysis = gate_fit(4, population_sd="estimate")
    settings = analysis["fit_settings"]
    assert settings["mml_engine"] == "Hybrid"
    assert settings["quad_points"] == 61
    assert estimated_sd(analysis) == pytest.approx(1.5333, abs=0.01)
    record = analysis["result"]["numerical_review"]
    assert record["passed"] is True
    assert record["population_sd"]["se"] > 0
    state = analysis["qualification_at_save"]
    assert state["screening_block_reason"] == ""
    assert state["run_state"] == "estimated_sd_mml_exploratory"


def test_defaulted_fit_qualifies_at_sigma_1_0():
    analysis = gate_fit(2, population_sd="estimate")
    record = analysis["result"]["numerical_review"]
    assert record["passed"] is True
    assert record["population_sd"]["se"] > 0
    assert analysis["qualification_at_save"]["screening_block_reason"] == ""


# -------------------------------------------------------------- archives

def test_defaulted_settings_survive_save_load(tmp_path):
    analysis = gate_fit(2, population_sd="estimate")
    path = tmp_path / "defaulted.mfrm"
    mfrmpy.save_project(path, analysis)
    loaded = mfrmpy.load_project(path)
    settings = loaded["fit_settings"]
    assert settings["mml_engine_defaulted"] is True
    assert settings["quad_points_defaulted"] is True
    assert settings["mml_engine"] == "Hybrid"
    assert settings["quad_points"] == 61
    assert estimated_sd(loaded) == pytest.approx(estimated_sd(analysis))


def test_pre_defaulting_archive_shape_still_loads(tmp_path):
    # An explicit Hybrid/GH61 estimated-SD archive carries no provenance
    # flags; that is the shape archives written before this change have.
    analysis = gate_fit(2, population_sd="estimate",
                        mml_engine="Hybrid", quad_points=61)
    path = tmp_path / "explicit.mfrm"
    mfrmpy.save_project(path, analysis)
    loaded = mfrmpy.load_project(path)
    assert "mml_engine_defaulted" not in loaded["fit_settings"]
    assert "quad_points_defaulted" not in loaded["fit_settings"]
    assert estimated_sd(loaded) == pytest.approx(estimated_sd(analysis))


def test_defaulting_provenance_must_be_true_when_present():
    from copy import deepcopy

    from mfrmpy._core import project

    altered = deepcopy(gate_fit(2, population_sd="estimate"))
    altered["fit_settings"]["quad_points_defaulted"] = False
    altered["content_fingerprint"] = project.content_fingerprint(altered)
    with pytest.raises(mfrmpy.ProjectError):
        project.validate_analysis(altered)
