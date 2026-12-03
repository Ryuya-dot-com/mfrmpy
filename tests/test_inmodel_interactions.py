"""In-model two-way facet interactions (JMLE) and public dummy facets.

The main engine fits interaction blocks inside the single JMLE model under
two-way zero margins (row-major cells, as in mfrmr's
``facet_interactions``), and a facet whose main effect is fixed at zero is
requested with ``dummy_facets`` -- the combination behind mfrmr's headline
formula case ``~ Rater + Task + Rater:Group``. These tests pin the fit
against an independent brute-force likelihood, simulation recovery with a
dummy facet, the finite-difference gradient, the extended rank audit, the
policy gates (MML, split member facet, DFF composite, GPCM slope facet),
and the save/load round-trip.
"""
import numpy as np
import pandas as pd
import pytest
from scipy.linalg import null_space
from scipy.optimize import minimize
from scipy.special import logsumexp

import mfrmpy
from mfrmpy._core import engine

SEVERITIES = np.array([-0.8, 0.0, 0.8])
TASK_EFFECTS = np.array([-0.45, -0.15, 0.15, 0.45])
STEPS = np.array([-0.9, 0.0, 0.9])
GAMMA = np.array([[0.5, -0.5], [0.0, 0.0], [-0.5, 0.5]])


def gen_ratings(rng, n_person=160, *, gamma=GAMMA, group_main=0.0):
    """RSM ratings: raters and tasks crossed, group nested in persons."""
    step_cum = np.concatenate([[0.0], np.cumsum(STEPS)])
    rows = []
    for p in range(n_person):
        group = p % 2
        theta = rng.normal(0, 1.0)
        for r in range(len(SEVERITIES)):
            for t in range(len(TASK_EFFECTS)):
                eta = (theta - SEVERITIES[r] - TASK_EFFECTS[t]
                       - group_main * (1 if group else -1) - gamma[r, group])
                logits = np.arange(4) * eta - step_cum
                logits -= logits.max()
                pr = np.exp(logits)
                pr /= pr.sum()
                rows.append((f"P{p:03d}", f"R{r}", f"T{t}", f"G{group}",
                             int(rng.choice(4, p=pr))))
    return pd.DataFrame(rows, columns=["Person", "Rater", "Task", "Group", "Score"])


def fit_kw(**overrides):
    settings = dict(person_col="Person", score_col="Score", rating_min=0,
                    rating_max=3, model="RSM", method="JMLE",
                    maxit=600, reltol=1e-9)
    settings.update(overrides)
    return settings


@pytest.fixture(scope="module")
def recovery_data():
    return gen_ratings(np.random.default_rng(11), n_person=160)


@pytest.fixture(scope="module")
def recovery_fit(recovery_data):
    return mfrmpy.fit(
        recovery_data,
        facet_cols=["Rater", "Task", "Group"],
        facet_interactions=[("Rater", "Group")],
        dummy_facets=["Group"],
        **fit_kw(),
    )


# ------------------------------------------------------------- recovery ---

def test_dummy_main_effect_is_exactly_zero(recovery_fit):
    params = recovery_fit["result"]["params"]
    np.testing.assert_array_equal(params["facets"]["Group"], np.zeros(2))


def test_interaction_recovery(recovery_fit):
    params = recovery_fit["result"]["params"]
    fitted = params["interactions"]["Rater:Group"]
    np.testing.assert_allclose(fitted, GAMMA, atol=0.2)
    # Two-way zero margins hold exactly under the identification.
    np.testing.assert_allclose(fitted.sum(axis=1), np.zeros(3), atol=1e-10)
    np.testing.assert_allclose(fitted.sum(axis=0), np.zeros(2), atol=1e-10)
    np.testing.assert_allclose(params["facets"]["Rater"], SEVERITIES, atol=0.2)
    support = recovery_fit["result"]["interaction_support"]
    assert support.iloc[0]["SupportStatus"] == "ok"
    table = recovery_fit["result"]["interactions"]
    assert len(table) == 6
    assert table["SE"].isna().all()
    assert set(table["SE_Status"]) == {"interaction_se_withheld"}


def test_multiple_interaction_pairs_fit(recovery_data):
    analysis = mfrmpy.fit(
        recovery_data,
        facet_cols=["Rater", "Task", "Group"],
        facet_interactions=[("Rater", "Group"), ("Rater", "Task")],
        dummy_facets=["Group"],
        **fit_kw(),
    )
    interactions = analysis["result"]["params"]["interactions"]
    assert set(interactions) == {"Rater:Group", "Rater:Task"}
    np.testing.assert_allclose(interactions["Rater:Group"], GAMMA, atol=0.2)


def test_pcm_interaction_fits(recovery_data):
    analysis = mfrmpy.fit(
        recovery_data,
        facet_cols=["Rater", "Task", "Group"],
        facet_interactions=[("Rater", "Group")],
        dummy_facets=["Group"],
        **fit_kw(model="PCM", step_facet="Task"),
    )
    fitted = analysis["result"]["params"]["interactions"]["Rater:Group"]
    np.testing.assert_allclose(fitted, GAMMA, atol=0.25)


@pytest.mark.parametrize("model,positive", [("RSM", []), ("PCM", ["Rater"])])
def test_category_design_uses_all_fitted_interactions(recovery_data, model, positive, tmp_path):
    kwargs = fit_kw(model=model, positive_facets=positive)
    if model == "PCM":
        kwargs["step_facet"] = "Task"
    analysis = mfrmpy.analyze(recovery_data, design="Rater + Task + Rater:Group + Rater:Task", **kwargs)
    path = tmp_path / "category-interactions.mfrm"
    mfrmpy.save_project(path, analysis)
    restored = mfrmpy.load_project(path)
    result = restored["result"]
    cfg, params = result["config"], result["params"]
    cells = mfrmpy.tables(restored, "interactions")[0][1].set_index(["FacetA", "LevelA", "FacetB", "LevelB"])
    for group in ("G0", "G1"):
        levels = dict(Rater="R0", Task="T1", Group=group)
        theta = 0.27
        design = mfrmpy.category_design(restored, levels=levels, theta=theta)
        assert not design["withheld_reason"]
        assert design["interaction_constraint"] == "zero_row_and_column_sums"
        terms = design["terms"]
        interactions = terms[terms.Kind.eq("interaction")]
        assert len(interactions) == 2
        for term in interactions.itertuples():
            key = (term.Facet, term.Level, term.OtherFacet, term.OtherLevel)
            assert term.Estimate == pytest.approx(cells.at[key, "Estimate"])
        idx = {f: np.array([cfg["facet_levels"][f].index(level)]) for f, level in levels.items()}
        eta = theta + engine.compute_base_eta(dict(score_k=np.array([0]), facets=idx), params, cfg)
        steps = params["steps"] if model == "RSM" else params["steps_mat"][idx["Task"][0]]
        logits = np.arange(cfg["n_cat"]) * eta[0] - np.r_[0., np.cumsum(steps)]
        reconstructed = design["A"] @ terms.Estimate + design["categories"].B * theta
        np.testing.assert_allclose(reconstructed, logits, atol=1e-12)
        np.testing.assert_allclose(design["categories"].Probability, np.exp(logits - logsumexp(logits)), atol=1e-12)


def test_no_interaction_fit_has_no_interaction_params(recovery_data):
    analysis = mfrmpy.fit(recovery_data, facet_cols=["Rater", "Task"], **fit_kw())
    assert "interactions" not in analysis["result"]["params"]
    assert "interactions" not in analysis["result"]


def test_fair_average_tables_use_zero_interaction_reference(recovery_data):
    analysis = mfrmpy.analyze(
        recovery_data,
        facet_cols=["Rater", "Task", "Group"],
        facet_interactions=[("Rater", "Group")],
        dummy_facets=["Group"],
        **fit_kw(),
    )
    config = analysis["result"]["config"]
    assert config["interaction_fair_reference"] == "held_at_zero_two_way_margins"
    rater_tbl = analysis["report_tables"]["Rater"]
    observed = rater_tbl[rater_tbl["TotalCount"] > 0]
    assert np.isfinite(observed["FairM"]).all()


def test_low_cell_support_is_flagged(recovery_data):
    cell = (recovery_data["Rater"] == "R2") & (recovery_data["Group"] == "G1")
    trimmed = pd.concat([recovery_data[~cell], recovery_data[cell].head(5)])
    analysis = mfrmpy.fit(
        trimmed,
        facet_cols=["Rater", "Task", "Group"],
        facet_interactions=[("Rater", "Group")],
        dummy_facets=["Group"],
        **fit_kw(),
    )
    support = analysis["result"]["interaction_support"]
    assert support.iloc[0]["SupportStatus"] == "low_cell_support"
    assert support.iloc[0]["CellsBelowMinimum"] >= 1
    table = analysis["result"]["interactions"]
    low = table[(table["LevelA"] == "R2") & (table["LevelB"] == "G1")]
    assert low.iloc[0]["Observations"] == 5
    assert low.iloc[0]["SupportStatus"] == "below_min_obs"


# ----------------------------------------------------------- brute force ---

def test_brute_force_cell_parameterized_fit_agrees():
    data = gen_ratings(np.random.default_rng(5), n_person=36)
    analysis = mfrmpy.fit(
        data,
        facet_cols=["Rater", "Task", "Group"],
        facet_interactions=[("Rater", "Group")],
        dummy_facets=["Group"],
        **fit_kw(maxit=1000, reltol=1e-10),
    )
    result = analysis["result"]
    params = result["params"]

    persons = sorted(data["Person"].unique())
    p_idx = data["Person"].map({p: i for i, p in enumerate(persons)}).to_numpy()
    r_idx = data["Rater"].str[1].astype(int).to_numpy()
    t_idx = data["Task"].str[1].astype(int).to_numpy()
    g_idx = data["Group"].str[1].astype(int).to_numpy()
    score = data["Score"].to_numpy(dtype=int)
    n_person = len(persons)

    def unpack(x):
        theta = x[:n_person]
        sev = x[n_person:n_person + 3]
        task = x[n_person + 3:n_person + 7]
        gamma = x[n_person + 7:n_person + 13].reshape(3, 2)
        steps = x[n_person + 13:n_person + 16]
        return theta, sev, task, gamma, steps

    def nll_and_grad(x):
        theta, sev, task, gamma, steps = unpack(x)
        step_cum = np.concatenate([[0.0], np.cumsum(steps)])
        eta = theta[p_idx] - sev[r_idx] - task[t_idx] - gamma[r_idx, g_idx]
        log_num = np.outer(eta, np.arange(4)) - step_cum
        log_denom = logsumexp(log_num, axis=1)
        ll = float(np.sum(log_num[np.arange(len(eta)), score] - log_denom))
        probs = np.exp(log_num - log_denom[:, None])
        deta = -(score - probs @ np.arange(4))
        grad = np.zeros_like(x)
        grad[:n_person] = np.bincount(p_idx, weights=deta, minlength=n_person)
        grad[n_person:n_person + 3] = -np.bincount(r_idx, weights=deta, minlength=3)
        grad[n_person + 3:n_person + 7] = -np.bincount(t_idx, weights=deta, minlength=4)
        grad[n_person + 7:n_person + 13] = -np.bincount(
            r_idx * 2 + g_idx, weights=deta, minlength=6)
        observed_gt = score[:, None] > np.arange(3)[None, :]
        prob_gt = np.cumsum(probs[:, :0:-1], axis=1)[:, ::-1]
        grad[n_person + 13:n_person + 16] = np.sum(observed_gt - prob_gt, axis=0)
        # `grad` was accumulated as the gradient of the negative loglik.
        return -ll, grad

    rows = []
    # Sum-to-zero on each facet, two-way zero margins on the cell matrix,
    # and sum-to-zero steps: the same identification, stated as explicit
    # linear constraints on full (unreduced) parameter blocks. The fit is
    # optimized in a generic SVD null-space basis of that constraint
    # system -- a different parameterization from the engine's corner
    # coordinates, so the comparison is not a re-run of the same code.
    def add(indices):
        row = np.zeros(n_person + 16)
        row[list(indices)] = 1.0
        rows.append(row)
    add(range(n_person, n_person + 3))
    add(range(n_person + 3, n_person + 7))
    for r in range(3):
        add([n_person + 7 + r * 2, n_person + 7 + r * 2 + 1])
    for g in range(2):
        add([n_person + 7 + g, n_person + 7 + 2 + g, n_person + 7 + 4 + g])
    add(range(n_person + 13, n_person + 16))
    basis = null_space(np.array(rows))

    def reduced(y):
        value, grad = nll_and_grad(basis @ y)
        return value, basis.T @ grad

    opt = minimize(reduced, np.zeros(basis.shape[1]), jac=True,
                   method="L-BFGS-B",
                   options=dict(maxiter=2000, ftol=1e-15))
    assert opt.success
    theta_b, sev_b, task_b, gamma_b, steps_b = unpack(basis @ opt.x)
    engine_loglik = float(result["summary"]["LogLik"].iloc[0])
    assert -opt.fun == pytest.approx(engine_loglik, abs=1e-4)
    np.testing.assert_allclose(params["interactions"]["Rater:Group"], gamma_b, atol=5e-3)
    np.testing.assert_allclose(params["facets"]["Rater"], sev_b, atol=5e-3)
    np.testing.assert_allclose(params["facets"]["Task"], task_b, atol=5e-3)
    np.testing.assert_allclose(params["steps"], steps_b, atol=5e-3)


# -------------------------------------------------------------- gradient ---

def test_interaction_gradient_matches_finite_differences():
    data = gen_ratings(np.random.default_rng(9), n_person=30)
    result = engine.mfrm_estimate(
        data, person_col="Person", facet_cols=["Rater", "Task", "Group"],
        score_col="Score", rating_min=0, rating_max=3, model="RSM",
        method="JMLE", dummy_facets=["Group"],
        facet_interactions=[("Rater", "Group")], maxit=600, reltol=1e-10,
    )
    config = result["config"]
    sizes = engine.build_param_sizes(config)
    idx = engine.build_indices(
        result["prep"], step_facet=config["step_facet"],
        slope_facet=config.get("slope_facet"),
        interactions=[("Rater:Group", "Rater", "Group")],
    )
    rng = np.random.default_rng(0)
    par = result["opt"].x + rng.normal(0, 0.05, size=result["opt"].x.shape)
    _, analytic = engine.mfrm_loglik_jmle_value_grad(par, idx, config, sizes)
    numeric = engine._finite_difference_gradient(
        lambda p: engine.mfrm_loglik_jmle(p, idx, config, sizes), par)
    np.testing.assert_allclose(analytic, numeric, atol=1e-4)


# ----------------------------------------------------------------- audit ---

def nested_block_ratings():
    """Raters R0/R1 see only tasks T0/T1; R2/R3 only T2/T3.

    Every Person meets every rater and every task (both member facets'
    Person graphs are connected), but the Rater x Task incidence splits
    into two blocks, so interaction contrasts across blocks are not
    identified.
    """
    rng = np.random.default_rng(21)
    step_cum = np.concatenate([[0.0], np.cumsum(STEPS)])
    rows = []
    for p in range(40):
        theta = rng.normal(0, 1.0)
        for r in range(4):
            for t in (0, 1) if r < 2 else (2, 3):
                eta = theta - 0.2 * r - 0.1 * t
                logits = np.arange(4) * eta - step_cum
                logits -= logits.max()
                pr = np.exp(logits)
                pr /= pr.sum()
                rows.append((f"P{p:03d}", f"R{r}", f"T{t}", int(rng.choice(4, p=pr))))
    return pd.DataFrame(rows, columns=["Person", "Rater", "Task", "Score"])


def test_nested_interaction_incidence_is_rank_deficient():
    data = nested_block_ratings()
    analysis = mfrmpy.fit(
        data,
        facet_cols=["Rater", "Task"],
        facet_interactions=[("Rater", "Task")],
        **fit_kw(),
    )
    identifiability = analysis["result"]["identifiability"]
    assert identifiability["status"] == "eta_rank_deficient"
    assert identifiability["inference_ready"] is False
    coordinate_null = identifiability["coordinate_null_weight"]
    interaction_rows = coordinate_null[coordinate_null["Block"] == "Rater:Task"]
    assert len(interaction_rows) == 9
    assert interaction_rows["NullProjectionWeight"].max() > 1e-6
    args = dict(person="Person", score="Score", rating_min=0, rating_max=3)
    additive = mfrmpy.check_design(data, design="Rater + Task", **args)
    preflight = mfrmpy.check_design(data, design="Rater + Task + Rater:Task", **args)
    assert preflight["status"] == "rank_deficient"
    assert preflight["nullity"] == identifiability["summary"]["EtaStructuralNullity"].iloc[0]
    assert preflight["nullity"] > additive["nullity"]
    _, cells, note = mfrmpy.tables(analysis, "interactions")[0]
    assert cells["Estimate"].isna().all()
    assert "eta_rank_deficient" in note
    profile = {f: data[f].iloc[0] for f in ("Rater", "Task")}
    prediction = mfrmpy.category_design(analysis, levels=profile)
    assert prediction["withheld_reason"]
    assert prediction["categories"].Probability.isna().all()
    assert prediction["terms"].Kind.eq("interaction").sum() == 1


def test_connected_sparse_interaction_design_is_identified():
    data = gen_ratings(np.random.default_rng(13), n_person=60)
    rng = np.random.default_rng(4)
    sparse = data[rng.random(len(data)) > 0.3].reset_index(drop=True)
    analysis = mfrmpy.fit(
        sparse,
        facet_cols=["Rater", "Task", "Group"],
        facet_interactions=[("Rater", "Group")],
        dummy_facets=["Group"],
        **fit_kw(),
    )
    assert analysis["result"]["identifiability"]["status"] == "eta_identified"
    preflight = mfrmpy.check_design(sparse, person="Person", score="Score", rating_min=0, rating_max=3,
                                     design="Rater + Task + Rater:Group")
    assert preflight["ok"] and preflight["nullity"] == 0
    assert preflight["status"] == "ok"


def disconnected_ratings():
    """Persons 0-99 rated only by R0-R2; persons 100-199 only by R3-R5."""
    rng = np.random.default_rng(7)
    severities = np.array([-1.0, -0.6, -0.2, 0.2, 0.6, 1.0])
    step_cum = np.concatenate([[0.0], np.cumsum(STEPS)])
    rows = []
    for p in range(200):
        theta = rng.normal(0, 1.0)
        raters = range(3) if p < 100 else range(3, 6)
        for r in raters:
            for t in range(4):
                eta = theta - severities[r] - TASK_EFFECTS[t]
                logits = np.arange(4) * eta - step_cum
                logits -= logits.max()
                pr = np.exp(logits)
                pr /= pr.sum()
                rows.append((f"P{p:03d}", f"R{r}", f"T{t}", int(rng.choice(4, p=pr))))
    return pd.DataFrame(rows, columns=["Person", "Rater", "Task", "Score"])


def test_split_member_facet_is_gated():
    with pytest.raises(ValueError, match="splits into 2 disconnected Person components"):
        mfrmpy.fit(
            disconnected_ratings(),
            facet_cols=["Rater", "Task"],
            facet_interactions=[("Rater", "Task")],
            **fit_kw(),
        )


# ----------------------------------------------------------------- gates ---

def test_mml_interactions_are_gated(recovery_data):
    with pytest.raises(ValueError, match="JMLE-only"):
        mfrmpy.fit(
            recovery_data,
            facet_cols=["Rater", "Task", "Group"],
            facet_interactions=[("Rater", "Group")],
            dummy_facets=["Group"],
            **fit_kw(method="MML"),
        )


def test_dff_composite_plus_inmodel_interaction_is_rejected(recovery_data):
    prepared = mfrmpy.prepare_rater_dff_data(
        recovery_data, rater="Rater", group="Group", cell_facet="Cell")
    with pytest.raises(ValueError, match="double-count"):
        mfrmpy.fit(
            prepared,
            facet_cols=["Rater", "Group", "Cell"],
            facet_interactions=[("Rater", "Group")],
            **fit_kw(),
        )


def test_gpcm_slope_facet_is_excluded_from_interactions(recovery_data):
    with pytest.raises(ValueError, match="step/slope"):
        engine.mfrm_estimate(
            recovery_data, person_col="Person",
            facet_cols=["Rater", "Task", "Group"], score_col="Score",
            rating_min=0, rating_max=3, model="GPCM", method="JMLE",
            step_facet="Task", slope_facet="Task",
            facet_interactions=[("Task", "Rater")],
        )


def test_dummy_facet_cannot_also_be_anchored(recovery_data):
    with pytest.raises(ValueError, match="cannot be both a dummy facet"):
        mfrmpy.fit(
            recovery_data,
            facet_cols=["Rater", "Task", "Group"],
            dummy_facets=["Group"],
            anchors=[{"Facet": "Group", "Level": "G0", "Anchor": 0.0}],
            **fit_kw(),
        )


# ------------------------------------------------------------- round trip ---

def test_interactions_survive_save_load(recovery_fit, tmp_path, monkeypatch):
    path = tmp_path / "interactions.mfrm"
    mfrmpy.save_project(path, recovery_fit)
    loaded = mfrmpy.load_project(path)
    original = recovery_fit["result"]["params"]["interactions"]["Rater:Group"]
    restored = loaded["result"]["params"]["interactions"]["Rater:Group"]
    np.testing.assert_array_equal(restored, original)
    np.testing.assert_array_equal(
        loaded["result"]["params"]["facets"]["Group"], np.zeros(2))
    assert loaded["fit_settings"]["facet_interactions"] == [["Rater", "Group"]]
    assert loaded["fit_settings"]["dummy_facets"] == ["Group"]
    assert loaded["result"]["interactions"].shape[0] == 6
    monkeypatch.setattr(engine, "mfrm_estimate", lambda **_: pytest.fail("report refitted"))
    (title, cells, note), (support_title, support, _) = mfrmpy.tables(loaded, "interactions")
    np.testing.assert_array_equal(cells["Estimate"].to_numpy(), -original.ravel())
    assert cells["SE"].isna().all()
    assert "raises the expected coded score" in note
    assert "FacetA's local measure scale" in note
    pd.testing.assert_frame_equal(support, loaded["result"]["interaction_support"])
    assert mfrmpy.tables(loaded, "joint") == []
    assert title in mfrmpy.report_text(loaded, kind="interactions")
    assert "interactions" in mfrmpy.summary(loaded).set_index("Field").at["AvailableTables", "Value"]
    _, estimates_csv, support_csv = mfrmpy.export_csv(loaded, tmp_path / "csv", kind="interactions")
    exported = pd.read_csv(estimates_csv)
    np.testing.assert_allclose(exported["Estimate"], cells["Estimate"])
    assert exported["Note"].eq(note).all()
    assert pd.read_csv(support_csv)["Table"].eq(support_title).all()


@pytest.mark.figures
def test_interactions_html_uses_score_increasing_eta(recovery_fit):
    pytest.importorskip("matplotlib")
    html = mfrmpy.report_html(recovery_fit)
    assert "In-model Interaction Estimates" in html
    assert "In-model Interaction Support" in html
    assert "raises the expected coded score" in html


def test_public_interaction_eta_is_independent_of_facet_orientation(recovery_data, recovery_fit):
    oriented = mfrmpy.fit(recovery_data, design="Rater + Task + Rater:Group",
                          positive_facets=["Rater"], **fit_kw())
    default_cells = mfrmpy.tables(recovery_fit, "interactions")[0][1]
    oriented_cells = mfrmpy.tables(oriented, "interactions")[0][1]
    np.testing.assert_allclose(oriented_cells["Estimate"], default_cells["Estimate"], atol=1e-7)
