"""Regression tests for mfrmpy 0.3.0.dev5 alignment with mfrmr 0.4.0."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import pytest

import mfrmpy
from mfrmpy._core import bias_analysis, decision_stability, engine, project
from mfrmpy._core._resources import metric_note


def _synthetic_rsm_probe(*, seed: int = 20260401, r0_t1_strict_shift: float = 1.2) -> pd.DataFrame:
    """Generate RSM ratings where R0 is stricter on T1 by `r0_t1_strict_shift` logits."""
    rng = np.random.default_rng(seed)
    persons = [f"P{i:02d}" for i in range(40)]
    raters = ["R0", "R1", "R2", "R3"]
    tasks = ["T0", "T1", "T2"]
    theta = np.linspace(-1.4, 1.4, len(persons))
    b_r = {"R0": 0.10, "R1": -0.25, "R2": 0.05, "R3": 0.10}
    b_t = {"T0": -0.35, "T1": 0.05, "T2": 0.30}
    cum_steps = np.r_[0.0, np.cumsum([-1.10, 0.00, 1.10])]
    rows = []
    for p, th in zip(persons, theta):
        for r in raters:
            for t in tasks:
                extra_strict = r0_t1_strict_shift if (r == "R0" and t == "T1") else 0.0
                eta = th - b_r[r] - b_t[t] - extra_strict
                probs = engine.category_prob_rsm(np.array([eta]), cum_steps)[0]
                score = int(rng.choice(4, p=probs)) + 1
                rows.append({"Person": p, "Rater": r, "Task": t, "Score": score})
    df = pd.DataFrame(rows)
    # Guarantee interior person totals for JMLE stability
    for p, m in df.groupby("Person")["Score"].mean().items():
        if m <= 1.0:
            df.loc[df.index[df["Person"] == p][0], "Score"] = 2
        elif m >= 4.0:
            df.loc[df.index[df["Person"] == p][0], "Score"] = 3
    return df


@pytest.mark.figures
def test_cell_bias_sign_convention_matches_mfrmr_and_converts_legacy_archives(tmp_path, monkeypatch):
    df = _synthetic_rsm_probe(seed=20260401, r0_t1_strict_shift=1.2)

    # 1) Default orientation (Rater & Task have negative sign = -1): stricter cell has ObsExpAvg < 0 and BiasSize > 0
    an = mfrmpy.analyze(
        df,
        person_col="Person",
        facet_cols=["Rater", "Task"],
        score_col="Score",
        rating_min=1,
        rating_max=4,
        model="RSM",
        method="JMLE",
        bias_requests=[{"facet_a": "Rater", "facet_b": "Task"}],
    )
    pub_bias = mfrmpy.tables(an, "bias")[0][1]
    cell = pub_bias.loc[pub_bias["Level A"].eq("R0") & pub_bias["Level B"].eq("T1")].iloc[0]
    obs_exp = float(cell["ObsExpAvg"])
    bias_size = float(cell["BiasSize"])
    z_val = float(cell["Z"])
    assert obs_exp < -0.15
    assert bias_size > 0.35
    assert z_val > 0.0
    assert np.sign(bias_size) == -np.sign(obs_exp)

    raw_res = an["bias_analyses"][0]["result"]
    assert raw_res["sign_convention"] == bias_analysis.BIAS_SIGN_CONVENTION
    raw_tbl = raw_res["table"]
    raw_cell = raw_tbl.loc[raw_tbl["FacetA_Level"].eq("R0") & raw_tbl["FacetB_Level"].eq("T1")].iloc[0]
    assert float(raw_cell["Eta Shift"]) == pytest.approx(-float(raw_cell["Bias Size"]), abs=1e-12)
    assert float(raw_cell["Target Measure"]) == pytest.approx(
        float(raw_cell["FacetA_Measure"]) + float(raw_cell["Bias Size"]), abs=1e-12
    )
    assert float(raw_cell["Profile CI Lower"]) < float(raw_cell["Bias Size"]) < float(raw_cell["Profile CI Upper"])

    # DFF screening table keeps Direction anchored to Observed - Expected while BiasSize is on FacetA measure scale
    dff_tbl = bias_analysis.build_dff_bias_screening_table(raw_res)
    dff_cell = dff_tbl.loc[dff_tbl["FacetA_Level"].eq("R0") & dff_tbl["FacetB_Level"].eq("T1")].iloc[0]
    assert float(dff_cell["BiasSize"]) == pytest.approx(float(raw_cell["Bias Size"]), abs=1e-12)
    assert dff_cell["Direction"] == "Observed lower than expected"

    # Pairwise layer does not double-flip for either FacetA or FacetB targets
    pw_rater = bias_analysis.calc_bias_pairwise(raw_tbl, "Rater", "Task")
    r0_t0_vs_t1 = pw_rater.loc[
        pw_rater["Target"].eq("R0") & pw_rater["Context1"].eq("T0") & pw_rater["Context2"].eq("T1")
    ].iloc[0]
    assert float(r0_t0_vs_t1["Contrast"]) < -0.4  # R0 is stricter on T1 than on T0 (Local Measure2 > Local Measure1)

    pw_task = bias_analysis.calc_bias_pairwise(raw_tbl, "Task", "Rater")
    t1_r0_vs_r1 = pw_task.loc[
        pw_task["Target"].eq("T1") & pw_task["Context1"].eq("R0") & pw_task["Context2"].eq("R1")
    ].iloc[0]
    assert float(t1_r0_vs_r1["Contrast"]) > 0.4  # T1 is harder under R0 than under R1

    # Figures use FacetA measure scale and updated label
    fig_heat = mfrmpy.plot(an, "bias")
    fig_rank = mfrmpy.plot(an, "bias_ranked")
    assert "Local Rater measure shift (logits)" in fig_rank.axes[0].get_xlabel()
    assert any(t.get_text() == f"{float(raw_cell['Bias Size']):.2f}" for t in fig_heat.axes[0].texts)

    # 2) Under positive_facets=["Rater"], positive Rater = lenient, so stricter R0xT1 has BiasSize < 0 (same sign as ObsExpAvg)
    an_pos = mfrmpy.analyze(
        df,
        person_col="Person",
        facet_cols=["Rater", "Task"],
        score_col="Score",
        rating_min=1,
        rating_max=4,
        model="RSM",
        method="JMLE",
        positive_facets=["Rater"],
        bias_requests=[{"facet_a": "Rater", "facet_b": "Task"}],
    )
    pos_cell = mfrmpy.tables(an_pos, "bias")[0][1]
    pos_r0_t1 = pos_cell.loc[pos_cell["Level A"].eq("R0") & pos_cell["Level B"].eq("T1")].iloc[0]
    assert float(pos_r0_t1["ObsExpAvg"]) < -0.15
    assert float(pos_r0_t1["BiasSize"]) == pytest.approx(-bias_size, abs=2e-3)

    # 3) Legacy pre-0.3.0.dev5 archive storing raw eta-shift converts on read with zero refitting
    legacy = deepcopy(an)
    leg_res = legacy["bias_analyses"][0]["result"]
    leg_res.pop("sign_convention", None)
    leg_tbl = leg_res["table"].copy()
    leg_tbl["Bias Size"] = -leg_tbl["Bias Size"]
    leg_tbl["Standardized Bias"] = -leg_tbl["Standardized Bias"]
    old_lo = leg_tbl["Profile CI Lower"].copy()
    leg_tbl["Profile CI Lower"] = -leg_tbl["Profile CI Upper"]
    leg_tbl["Profile CI Upper"] = -old_lo
    leg_tbl["Target Measure"] = leg_tbl["FacetA_Measure"] - leg_tbl["Bias Size"]
    leg_tbl = leg_tbl.drop(columns=["Eta Shift", "Bias Sign Convention"], errors="ignore")
    leg_res["table"] = leg_tbl
    legacy["content_fingerprint"] = project.content_fingerprint(legacy)
    legacy_path = tmp_path / "legacy_bias.mfrm"
    mfrmpy.save_project(legacy_path, legacy)

    monkeypatch.setattr(engine, "mfrm_estimate", lambda *a, **k: pytest.fail("Unexpected refit"))
    loaded_legacy = mfrmpy.load_project(legacy_path)
    orig_fp = loaded_legacy["content_fingerprint"]
    loaded_bias = mfrmpy.tables(loaded_legacy, "bias")[0][1]
    loaded_r0_t1 = loaded_bias.loc[
        loaded_bias["Level A"].eq("R0") & loaded_bias["Level B"].eq("T1")
    ].iloc[0]
    assert float(loaded_r0_t1["BiasSize"]) == pytest.approx(bias_size, abs=1e-12)
    pw_leg_rater = bias_analysis.calc_bias_pairwise(loaded_legacy["bias_analyses"][0]["result"]["table"], "Rater", "Task")
    np.testing.assert_allclose(pw_leg_rater["Contrast"].to_numpy(dtype=float), pw_rater["Contrast"].to_numpy(dtype=float), rtol=1e-12, atol=1e-12)
    fig_leg = mfrmpy.plot(loaded_legacy, "bias")
    assert any(t.get_text() == f"{float(raw_cell['Bias Size']):.2f}" for t in fig_leg.axes[0].texts)
    assert loaded_legacy["content_fingerprint"] == orig_fp


def _reference_posterior_fit(res: dict) -> pd.DataFrame:
    """Independent first-principles Gauss-Hermite posterior fit calculation."""
    from scipy.special import logsumexp, roots_hermite

    prep = res["prep"]
    cfg = res["config"]
    df = prep["data"]
    n_q = int(cfg["quad_points"])
    sigma = float(cfg["population_prior_sd"])
    gh_x, gh_w = roots_hermite(n_q)
    nodes = gh_x * np.sqrt(2.0) * sigma
    log_prior = np.log(gh_w / np.sqrt(np.pi))

    n_obs = len(df)
    n_person = len(prep["levels"]["Person"])
    n_cat = int(cfg["n_cat"])
    rmin = int(prep["rating_min"])
    p_codes = df["Person"].cat.codes.to_numpy(dtype=int)
    y_idx = (df["Score"].to_numpy(dtype=int) - rmin)
    y = y_idx.astype(float)
    w_obs = df["Weight"].to_numpy(dtype=float)

    offset = np.zeros(n_obs, dtype=float)
    for f in cfg["facet_names"]:
        s_f = float(cfg["facet_signs"].get(f, -1))
        vals = np.asarray(res["params"]["facets"][f], dtype=float)
        offset += s_f * vals[df[f].cat.codes.to_numpy(dtype=int)]

    ks = np.arange(n_cat, dtype=float)
    if cfg["model"] == "RSM":
        step_2d = np.r_[0.0, np.cumsum(np.asarray(res["params"]["steps"], dtype=float))][None, :]
    else:
        sf = cfg["step_facet"]
        sf_codes = df[sf].cat.codes.to_numpy(dtype=int)
        steps_mat = np.asarray(res["params"]["steps_mat"], dtype=float)
        cum_mat = np.hstack([np.zeros((steps_mat.shape[0], 1)), np.cumsum(steps_mat, axis=1)])
        step_2d = cum_mat[sf_codes]

    ll_person = np.zeros((n_person, n_q), dtype=float)
    probs_by_q = []
    for q in range(n_q):
        eta = offset + float(nodes[q])
        lin = eta[:, None] * ks[None, :] - step_2d
        log_p = lin - logsumexp(lin, axis=1, keepdims=True)
        probs_by_q.append(np.exp(log_p))
        np.add.at(ll_person[:, q], p_codes, w_obs * log_p[np.arange(n_obs), y_idx])

    log_post = log_prior[None, :] + ll_person
    w_pq = np.exp(log_post - logsumexp(log_post, axis=1, keepdims=True))

    e_sq = np.zeros(n_obs, dtype=float)
    e_v = np.zeros(n_obs, dtype=float)
    e_f4i = np.zeros(n_obs, dtype=float)
    e_std = np.zeros(n_obs, dtype=float)
    e_f4o = np.zeros(n_obs, dtype=float)

    for q in range(n_q):
        probs = probs_by_q[q]
        exp_q = probs @ ks
        diff = ks[None, :] - exp_q[:, None]
        var_q = np.sum(probs * (diff ** 2), axis=1)
        f4_q = np.sum(probs * (diff ** 4), axis=1)
        wq = w_pq[p_codes, q]
        sq = (y - exp_q) ** 2
        e_sq += wq * sq
        e_v += wq * var_q
        e_f4i += wq * (f4_q - var_q ** 2)
        ok_v = var_q > 1e-12
        e_std[ok_v] += wq[ok_v] * (sq[ok_v] / var_q[ok_v])
        e_f4o[ok_v] += wq[ok_v] * (f4_q[ok_v] / (var_q[ok_v] ** 2) - 1.0)

    def _wh_z(mnsq: float, q_sd: float) -> float:
        z = 3.0 * (np.cbrt(mnsq) - 1.0) / q_sd + q_sd / 3.0
        return float(np.clip(z, -9.0, 9.0))

    rows = []
    for facet in [*cfg["facet_names"], "Person"]:
        levels = prep["levels"][facet]
        codes = df[facet].cat.codes.to_numpy(dtype=int)
        for lv_idx, lv_name in enumerate(levels):
            m = codes == lv_idx
            wm = w_obs[m]
            sw_v = float(np.sum(wm * e_v[m]))
            infit = float(np.sum(wm * e_sq[m]) / sw_v) if sw_v > 1e-12 else np.nan
            f4_in = float(np.sum(wm * e_f4i[m]))
            z_in = _wh_z(infit, np.sqrt(f4_in) / sw_v) if sw_v >= 1.0 and f4_in > 1e-18 else np.nan
            sw_o = float(np.sum(wm))
            outfit = float(np.sum(wm * e_std[m]) / sw_o) if sw_o > 0 else np.nan
            f4_out = float(np.sum(wm * e_f4o[m]))
            z_out = _wh_z(outfit, np.sqrt(f4_out) / sw_o) if sw_o >= 1.0 and f4_out > 1e-18 else np.nan
            rows.append({
                "Facet": facet,
                "Level": str(lv_name),
                "PostInfitMnSq": infit,
                "PostOutfitMnSq": outfit,
                "PostInfitZSTD": z_in,
                "PostOutfitZSTD": z_out,
            })
    return pd.DataFrame(rows)


@pytest.mark.figures
def test_mml_posterior_integrated_fit_matches_quadrature_definition_and_public_tables(tmp_path, monkeypatch):
    df = _synthetic_rsm_probe(seed=20260402, r0_t1_strict_shift=0.5)

    mml_fixed = mfrmpy.analyze(
        df, person="Person", facets=["Rater", "Task"], score="Score",
        rating_min=1, rating_max=4, model="RSM", method="MML", quad_points=31,
    )
    mml_est_pcm = mfrmpy.analyze(
        df, person="Person", facets=["Rater", "Task"], score="Score",
        rating_min=1, rating_max=4, model="PCM", step_facet="Task",
        method="MML", population_sd="estimate",
    )
    jmle = mfrmpy.analyze(
        df, person="Person", facets=["Rater", "Task"], score="Score",
        rating_min=1, rating_max=4, model="RSM", method="JMLE",
    )

    for an in (mml_fixed, mml_est_pcm):
        ref = _reference_posterior_fit(an["result"]).set_index(["Facet", "Level"])
        got = an["diagnostics"]["measures"].set_index(["Facet", "Level"]).loc[ref.index]
        for col in ("PostInfitMnSq", "PostOutfitMnSq", "PostInfitZSTD", "PostOutfitZSTD"):
            np.testing.assert_allclose(got[col].to_numpy(dtype=float), ref[col].to_numpy(dtype=float), rtol=1e-12, atol=1e-12)

        # RealSE stays based on plug-in InfitMnSq (matching mfrmr)
        rater_rows = got.loc["Rater"]
        expected_real_se = rater_rows["ModelSE"] * np.maximum(1.0, np.sqrt(rater_rows["Infit"]))
        np.testing.assert_allclose(rater_rows["RealSE"].to_numpy(dtype=float), expected_real_se.to_numpy(dtype=float), rtol=1e-12)

        pub_mf = mfrmpy.tables(an, "measures")[0][1]
        assert {"InfitMnSq", "OutfitMnSq", "PostInfitMnSq", "PostOutfitMnSq", "PostInfitZSTD", "PostOutfitZSTD"}.issubset(pub_mf.columns)
        assert "Infit" not in pub_mf.columns and "Outfit" not in pub_mf.columns
        assert (pub_mf["PostInfitMnSq"] != "").all()

    # JMLE public table uses InfitMnSq / OutfitMnSq and omits Post* columns
    jmle_mf = mfrmpy.tables(jmle, "measures")[0][1]
    assert {"InfitMnSq", "OutfitMnSq", "InfitZSTD", "OutfitZSTD"}.issubset(jmle_mf.columns)
    assert "Infit" not in jmle_mf.columns and "Outfit" not in jmle_mf.columns
    assert not any(c.startswith("Post") for c in jmle_mf.columns)

    # Plotting with Post* statistics works on MML and raises ValueError on JMLE
    for stat in ("InfitMnSq", "OutfitMnSq", "PostInfitMnSq", "PostOutfitMnSq", "PostInfitZSTD", "PostOutfitZSTD"):
        assert mfrmpy.plot(mml_fixed, "pathway", statistic=stat).axes
        assert mfrmpy.plot(mml_fixed, "bubble", statistic=stat).axes
    with pytest.raises(ValueError, match="method='MML'"):
        mfrmpy.plot(jmle, "pathway", statistic="PostInfitMnSq")

    # Legacy pre-dev5 MML archive without stored Post* columns loads with blank Post* cells and zero refitting
    legacy_mml = deepcopy(mml_fixed)
    legacy_mml["diagnostics"]["measures"] = legacy_mml["diagnostics"]["measures"].drop(
        columns=["PostInfitMnSq", "PostOutfitMnSq", "PostInfitZSTD", "PostOutfitZSTD"]
    )
    for k, tbl in list(legacy_mml["report_tables"].items()):
        legacy_mml["report_tables"][k] = tbl.drop(
            columns=["PostInfitMnSq", "PostOutfitMnSq", "PostInfitZSTD", "PostOutfitZSTD"], errors="ignore"
        )
    legacy_mml["content_fingerprint"] = project.content_fingerprint(legacy_mml)
    p = tmp_path / "legacy_mml.mfrm"
    mfrmpy.save_project(p, legacy_mml)
    monkeypatch.setattr(engine, "mfrm_estimate", lambda *a, **k: pytest.fail("Unexpected refit"))
    loaded_mml = mfrmpy.load_project(p)
    _, loaded_mf, loaded_note = mfrmpy.tables(loaded_mml, "measures")[0]
    assert (loaded_mf["PostInfitMnSq"] == "").all()
    assert "older MML archive" in loaded_note and "without refitting" in loaded_note


def test_repeated_cells_warn_and_name_unused_facet_columns():
    base = _synthetic_rsm_probe(seed=20260403, r0_t1_strict_shift=0.0)
    rng = np.random.default_rng(42)
    wave1 = base.assign(Occasion="Pre", ContinuousCovariate=rng.normal(size=len(base)))
    wave2 = base.assign(Occasion="Post", ContinuousCovariate=rng.normal(size=len(base)))
    repeated = pd.concat([wave1, wave2], ignore_index=True)

    with pytest.warns(UserWarning, match=r"Occasion \(2 levels\)") as rec_chk:
        chk = mfrmpy.check_design(repeated, person="Person", facets=["Rater", "Task"], score="Score", rating_min=1, rating_max=4)
    assert len(rec_chk) == 1
    assert "ContinuousCovariate" not in str(rec_chk[0].message)
    assert chk["repeated_cell_rows"] == len(base)
    assert ("Occasion", 2) in chk["omitted_facet_candidates"]

    with pytest.warns(UserWarning, match=r"Occasion \(2 levels\)") as rec_fit:
        mfrmpy.fit(repeated, person="Person", facets=["Rater", "Task"], score="Score", rating_min=1, rating_max=4)
    assert len(rec_fit) == 1

    with pytest.warns(UserWarning, match=r"Occasion \(2 levels\)") as rec_an:
        mfrmpy.analyze(repeated, person="Person", facets=["Rater", "Task"], score="Score", rating_min=1, rating_max=4)
    assert len(rec_an) == 1

    # Including Occasion resolves the repeated cells without warning
    with warnings.catch_warnings(record=True) as clean_rec:
        warnings.simplefilter("always")
        mfrmpy.check_design(
            repeated, person="Person", facets=["Rater", "Task", "Occasion"], score="Score", rating_min=1, rating_max=4
        )
    assert not any("Repeated person-facet cells" in str(w.message) for w in clean_rec)


def test_population_covariate_inf_names_term_and_person_ids():
    df = _synthetic_rsm_probe(seed=20260404, r0_t1_strict_shift=0.0)
    prep = engine.prepare_mfrm_data(df, "Person", ["Rater", "Task"], "Score", rating_min=1, rating_max=4, keep_original=True)
    persons = list(prep["levels"]["Person"])
    person_data = pd.DataFrame({
        "Person": persons,
        "SES": [np.inf if p == "P02" else (-np.inf if p == "P05" else float(i) * 0.1) for i, p in enumerate(persons)],
        "Group": ["A" if i % 2 == 0 else "B" for i in range(len(persons))],
    })
    with pytest.raises(ValueError, match=r"population covariate 'SES' has non-finite values \(Inf/-Inf\) for fitted persons: P02, P05"):
        engine.build_population_model(prep, population_formula="~ SES + Group", person_data=person_data, person_id_col="Person")


@pytest.mark.figures
def test_public_fit_column_names_and_070_130_screening_band():
    assert decision_stability.DEFAULT_MNSQ_RANGE == (0.7, 1.3)
    assert decision_stability.classify_fit_mnsq(0.69) == "overfit"
    assert decision_stability.classify_fit_mnsq(0.70) == "acceptable"
    assert decision_stability.classify_fit_mnsq(1.30) == "acceptable"
    assert decision_stability.classify_fit_mnsq(1.31) == "noisy"
    assert decision_stability.classify_fit_mnsq(2.00) == "noisy"
    assert decision_stability.classify_fit_mnsq(2.01) == "distorting"
    assert decision_stability.classify_fit_mnsq(0.60, mnsq_range=(0.5, 1.5)) == "acceptable"

    note = metric_note("fit")
    details = metric_note("fit_details")
    assert "InfitMnSq" in note and "OutfitMnSq" in note
    assert "0.70–1.30" in details

    df = _synthetic_rsm_probe(seed=20260405, r0_t1_strict_shift=0.0)
    an = mfrmpy.analyze(df, person="Person", facets=["Rater", "Task"], score="Score", rating_min=1, rating_max=4)
    for kind in ("pathway", "bubble"):
        fig = mfrmpy.plot(an, kind, statistic="InfitMnSq")
        vlines = [
            round(float(line.get_xdata()[0]), 2)
            for line in fig.axes[0].lines
            if len(set(np.round(line.get_xdata(), 6))) == 1
        ]
        assert 0.70 in vlines and 1.30 in vlines


def test_gd_selected_plan_accepts_plural_and_n_prefix_aliases():
    df = _synthetic_rsm_probe(seed=20260406, r0_t1_strict_shift=0.0)
    canon = mfrmpy.analyze(
        df,
        workflow="gd",
        gd_settings={"object_facet": "Person", "random_facets": ["Rater", "Task"], "selected_plan": {"Rater": 5, "Task": 4}},
    )
    for alias_plan in (
        {"Raters": 5, "Tasks": 4},
        {"n_Rater": 5, "n_Task": 4},
        {"n_Raters": 5, "Tasks": 4},
    ):
        aliased = mfrmpy.analyze(
            df,
            workflow="gd",
            gd_settings={"object_facet": "Person", "random_facets": ["Rater", "Task"], "selected_plan": alias_plan},
        )
        assert aliased["gd_analysis"]["settings"]["selected_plan"] == {"Rater": 5, "Task": 4}
        assert aliased["analysis_id"] == canon["analysis_id"]
        assert aliased["gd_analysis"]["result"]["selected_plan"] == canon["gd_analysis"]["result"]["selected_plan"]

    # Irregular plurals: Criterion -> Criteria, Category -> Categories
    crit_df = df.rename(columns={"Task": "Criterion"})
    crit_an = mfrmpy.analyze(
        crit_df,
        workflow="gd",
        gd_settings={"object_facet": "Person", "random_facets": ["Rater", "Criterion"], "selected_plan": {"n_Rater": 4, "Criteria": 3}},
    )
    assert crit_an["gd_analysis"]["settings"]["selected_plan"] == {"Rater": 4, "Criterion": 3}

    cat_df = df.rename(columns={"Task": "Category"})
    cat_an = mfrmpy.analyze(
        cat_df,
        workflow="gd",
        gd_settings={"object_facet": "Person", "random_facets": ["Rater", "Category"], "selected_plan": {"Raters": 4, "Categories": 3}},
    )
    assert cat_an["gd_analysis"]["settings"]["selected_plan"] == {"Rater": 4, "Category": 3}

    # Unbalanced MINQUE(0) and multivariate G/D also inherit normalized selected_plan
    unbal = mfrmpy.analyze(
        df.iloc[:-3],
        workflow="gd",
        gd_settings={
            "object_facet": "Person",
            "random_facets": ["Rater", "Task"],
            "method": "minque0",
            "selected_plan": {"Raters": 6, "n_Task": 3},
        },
    )
    assert unbal["gd_analysis"]["settings"]["selected_plan"] == {"Rater": 6, "Task": 3}

    # Ambiguous, missing, or unknown keys fail clearly
    for bad_plan in (
        {"Rater": 4, "Raters": 5},
        {"Raters": 4},
        {"Raters": 4, "Unknown": 3},
    ):
        with pytest.raises(ValueError, match="A selected D plan must specify positive integer counts"):
            mfrmpy.analyze(
                df,
                workflow="gd",
                gd_settings={"object_facet": "Person", "random_facets": ["Rater", "Task"], "selected_plan": bad_plan},
            )


def test_archive_records_package_version_and_actionable_schema_errors(tmp_path, monkeypatch):
    df = _synthetic_rsm_probe(seed=20260407, r0_t1_strict_shift=0.0)
    an = mfrmpy.fit(df, person="Person", facets=["Rater", "Task"], score="Score", rating_min=1, rating_max=4)
    assert an["source"]["mfrmpy_version"] == mfrmpy.__version__
    assert an["source"]["app_version"] == engine.APP_VERSION
    core = Path(engine.__file__).parent
    assert an["source"]["source_sha256"] == {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in core.glob("*.py")
    }

    raw_bytes = project.serialize_project(an, compress=False)
    doc = json.loads(raw_bytes)
    assert list(doc.keys()) == ["format", "schema_version", "package_version", "analysis"]
    assert doc["package_version"] == mfrmpy.__version__

    out_path = tmp_path / "saved.mfrm"
    mfrmpy.save_project(out_path, an)
    monkeypatch.setattr(engine, "mfrm_estimate", lambda *a, **k: pytest.fail("Unexpected refit"))
    restored = mfrmpy.load_project(out_path)
    assert restored["content_fingerprint"] == an["content_fingerprint"]

    # Legacy 3-key JSON document without package_version still loads cleanly
    legacy_doc = {"format": doc["format"], "schema_version": doc["schema_version"], "analysis": doc["analysis"]}
    restored_legacy = project.loads_project(json.dumps(legacy_doc).encode("utf-8"))
    assert restored_legacy["content_fingerprint"] == an["content_fingerprint"]

    # Future schema_version with recorded package_version gives actionable error
    future_doc = dict(doc, schema_version=99, package_version="0.9.0")
    with pytest.raises(mfrmpy.ProjectError) as exc_future:
        project.loads_project(json.dumps(future_doc).encode("utf-8"))
    msg_future = str(exc_future.value)
    assert "99" in msg_future
    assert "mfrmpy 0.9.0" in msg_future
    assert mfrmpy.__version__ in msg_future
    assert "1, 2, 3" in msg_future
    assert "Upgrade mfrmpy" in msg_future

    # Unsupported schema_version without top-level package_version or mfrmpy_version reports pre-0.3.0.dev5 provenance
    old_doc = {"format": doc["format"], "schema_version": 99, "analysis": ["dict", [["source", ["dict", [["app_version", "0.2.19-beta"]]]]]]}
    with pytest.raises(mfrmpy.ProjectError, match=r"pre-0\.3\.0\.dev5 archive"):
        project.loads_project(json.dumps(old_doc).encode("utf-8"))

    # Unsupported analysis kind also reports producer/current versions and guidance
    bad_kind = dict(an, kind="mfrm-analysis-v99")
    with pytest.raises(mfrmpy.ProjectError, match=r"Unsupported desktop analysis kind 'mfrm-analysis-v99'.*Upgrade mfrmpy"):
        project.validate_analysis(bad_kind)
