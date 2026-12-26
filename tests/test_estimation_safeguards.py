"""Accuracy of reported quantities under changes that preserve their estimands."""
from itertools import permutations

import numpy as np
import pandas as pd
import pytest

import mfrmpy as mf
import mfrmpy.explanatory as ex
from mfrmpy._core import engine, project


def fit(data, **options):
    return mf.fit(data, person="p", facets=["r"], score="s", rating_min=0,
                  rating_max=1, method="JMLE", **options)


def bridge(m):
    rows = []
    for pair in ("AB", "BC", "CD"):
        outcomes = [0, 0, 1] if pair == "BC" else [0, 1] * m
        for i, y in enumerate(outcomes):
            rows.extend([(pair+str(i), pair[0], y), (pair+str(i), pair[1], 1-y)])
    return pd.DataFrame(rows, columns=["p", "r", "s"])


def test_profile_likelihood_of_a_sparse_bridge(tmp_path):
    # Profiling the free ability in a discordant pair gives two equal
    # success probabilities. Only the three BC pairs determine this jump.
    a = fit(bridge(500), outputs="measures")
    result = a["result"]
    b, c = result["params"]["facets"]["r"][1:3]
    assert b-c == pytest.approx(2*np.log(2), abs=1e-4)
    assert result["config"]["jmle_point_check"] == "provided"
    assert result["opt"].success
    saved = tmp_path/"linked.mfrm"
    a.save(saved)
    restored = mf.load_project(saved)
    fair = next(t for name, t, _ in restored.tables() if "Fair Average Scores" in name)
    pair = fair.loc[fair.Facet.eq("r")].set_index("Level")
    assert pair.loc[["B", "C"], "FairM"].tolist() == pytest.approx([1/3, 2/3], abs=1e-4)
    interval = restored.diagnose(interval_requests=[dict(facet="r", difference=["B", "C"])])
    assert interval.tables("intervals")[0][1].Status.eq("provided").all()


def test_unresolved_score_check_cannot_report_even_after_optimizer_success(monkeypatch):
    real = engine.minimize
    budgets = []
    def early(*args, **kwargs):
        budgets.append(kwargs["options"]["maxiter"])
        answer = real(*args, **kwargs)
        answer.x[:] = 0.
        answer.success = True
        return answer
    monkeypatch.setattr(engine, "minimize", early)
    with pytest.raises(project.ProjectError, match="stationarity_unverified"):
        fit(bridge(4), maxit=80, outputs="measures")
    assert len(budgets) == 2 and 0 < budgets[1] < budgets[0] == 80


def test_legacy_failed_fit_is_rechecked_without_optimization(monkeypatch):
    a = fit(bridge(5))
    result = a["result"]
    result["config"].pop("jmle_point_check")
    result["params"]["facets"]["r"][:] = 0.
    a["analysis_id"] = engine.build_result_analysis_identity(result).analysis_id
    a["content_fingerprint"] = project.content_fingerprint(a)
    monkeypatch.setattr(engine, "minimize", lambda *a, **kw: pytest.fail("refit"))
    assert "stationarity_unverified" in str(a)
    with pytest.raises(project.ProjectError, match="stationarity_unverified"):
        a.tables()


def composite(frame, scores, method, scale):
    return mf.fit(frame, workflow="gd", gd_settings=dict(
        object_facet="p", random_facets=["r"], n_max_per_facet=3, score_cols=list(scores),
        composite_weights=dict.fromkeys(scores, scale), **method))


@pytest.mark.parametrize("method", [{}, {"method":"minque0"}])
def test_constant_composite_and_person_signal(method):
    rng = np.random.default_rng(1)
    data = pd.DataFrame([(p, r, *rng.multinomial(10, [.3, .3, .4])) for p in range(8)
                         for r in range(3)], columns=list("prABC"))
    for scores in permutations("ABC"):
        a = composite(data, scores, method, .1)
        result = a["gd_analysis"]["result"]
        assert result["available"], result.get("reason")
        assert result["variance_components"].RawVariance.eq(0).all()
        plans = result["d_study"]
        assert plans[["G", "Phi"]].isna().all().all()
        assert plans.GStatus.eq("undefined_zero_denominator").all()
        assert result["multivariate"]["observed"].query("TargetType=='score'").G.notna().any()
    data["A"] += data.p
    control = composite(data, "ABC", method, .1)["gd_analysis"]["result"]
    assert control["observed_coefficients"]["G"] == pytest.approx(1.)
    assert control["observed_coefficients"]["Phi"] == pytest.approx(1.)


def test_constant_composite_with_psd_components_and_legacy_reader(tmp_path):
    scores = [[3,5,2],[1,6,3],[2,3,5],[4,2,4],[3,1,6],[4,3,3],[2,5,3],[2,3,5]]
    frame = pd.DataFrame([(p,r,*row) for p,row in enumerate(scores) for r in range(3)],
                         columns=list("prABC"))
    a = composite(frame, "ABC", {}, 1.)
    path = tmp_path/"constant.mfrm"
    a.save(path)
    restored = mf.load_project(path)
    table = next(t for name, t, _ in restored.tables() if "observed_coefficients" in name)
    row = table[table.TargetType.eq("composite")].iloc[0]
    assert row.ComponentPSD and pd.isna(row.G) and pd.isna(row.Phi)
    result = restored["gd_analysis"]["result"]
    result["multivariate"].pop("composite_checked")
    result["variance_components"].loc[0,"RawVariance"] = 1e-16
    result["observed_coefficients"]["G"] = 1.
    restored["content_fingerprint"] = project.content_fingerprint(restored)
    assert "rounding error" in project.input_refit_reason(restored)
    for action in (restored.tables, restored.report,
                   lambda: restored.export(tmp_path/"csv", format="csv")):
        with pytest.raises(project.ProjectError, match="rounding error"):
            action()


@pytest.mark.parametrize("origin", [0, 10000, 130_000_000_000_000])
def test_prompt_shift_does_not_create_a_second_slope(origin):
    rows = []
    for i in range(6):
        for j in range(4):
            for r, y in zip("AB", (int(j < 1+i%3), int(j >= 1+i%3))):
                rows.append((f"{i}x{j}", str(i), r, origin+2*i, y))
            rows.append((f"{i}z{j}", str(i), "A", origin, 0))
    frame = pd.DataFrame(rows, columns=list("wprxy"))
    args = dict(work="w", prompt="p", rater="r", feature="x", score="y", difference=("A","B"))
    check = ex.check_prompt_contrast(frame, **args)["contrasts"]
    assert check.status.eq("not_estimable").all() and not check.all_deletions_supported.any()
    changes = ex.estimate_prompt_contrast(frame, **args, between=(origin, origin+5), within=(0,5))["changes"]
    assert changes.status.eq("not_estimable").all()
    assert changes[["slope", "change_logit"]].isna().all().all()
    extra = frame[frame.w.str.contains("z")].assign(r="B", y=1)
    control = pd.concat([frame, extra], ignore_index=True)
    assert ex.check_prompt_contrast(control, **args)["contrasts"].estimable.all()


def design():
    q = pd.DataFrame({"ability":[1.,1.]}, index=pd.Index(["I","J"], name="item"))
    ix = pd.MultiIndex.from_product([["I","J"], [0,1]], names=["item","y"])
    return mf.RatingDesign(q_matrix=q, a_matrix=pd.DataFrame({"difficulty":[0.,-1.,0.,0.]}, index=ix))


@pytest.mark.parametrize("ids", [[np.inf]*2, [-np.inf]*2, pd.Series(pd.arrays.FloatingArray(
    np.full(2, np.nan), np.zeros(2, dtype=bool)))])
def test_nonfinite_ids_cannot_link_work_or_enter_exports(ids):
    d = pd.DataFrame(dict(p=ids, item=["I","J"], r=["A","B"], s=[0,1]))
    model = design()
    with pytest.raises(ValueError, match="finite"):
        model.check_contrast(d, person="p", score="s", weights={"difficulty":1})
    with pytest.raises(ValueError, match="finite"):
        model.tam_inputs(d, person="p", score="s")
    with pytest.raises(ValueError, match="finite"):
        model.rater_model(d, person="p", rater="r", score="s", units={"ability":"p"})
    with pytest.raises(ValueError, match="finite"):
        fit(d)


def test_literal_id_is_not_a_numeric_nan():
    d = pd.DataFrame(dict(p=["nan","nan"], item=["I","J"], s=[0,1]))
    assert design().check_contrast(d, person="p", score="s", weights={"difficulty":1})["estimable"]


@pytest.mark.parametrize("n", [0, 24, 96])
def test_free_endpoints_do_not_dilute_outfit(n):
    patterns = [(0,0,1),(0,1,0),(1,0,0),(1,1,0),(0,1,1),(0,1,1)]*4
    patterns += [(i%2,)*3 for i in range(n)]
    data = pd.DataFrame([(str(i), r, y) for i, ys in enumerate(patterns)
                         for r, y in zip("ABC", ys)], columns=list("prs"))
    a = fit(data, outputs="measures", reltol=1e-11)
    result = a["result"]
    theta = dict(zip(result["prep"]["levels"]["Person"], result["params"]["theta"]))
    eta = np.array([theta[str(i)] for i in range(24)]) - result["params"]["facets"]["r"][0]
    p = 1/(1+np.exp(-eta))
    outfit = np.mean((np.array(patterns[:24])[:, 0]-p)**2/(p*(1-p)))
    assert outfit == pytest.approx(1.35513, abs=1e-4)
    row = a["diagnostics"]["measures"].query("Facet=='r' and Level=='A'").iloc[0]
    assert row.Outfit == pytest.approx(outfit)
    assert (row.FitResponseRows, row.FitAvailableRows, row.FitBoundaryRows) == (24+n, 24, n)
    assert row.DF_Outfit_ENGINE == 24
    assert a["diagnostics"]["overall_fit"].FitAvailableRows.item() == 72
    if n:
        assert np.isnan(row.OutfitZSTD)
        result["config"].pop("jmle_point_check")
        raw = a["diagnostics"]["measures"].copy()
        raw["Outfit"] = 0.
        refreshed = engine.qualify_fit_table(raw, result, a["diagnostics"]["obs"])
        assert refreshed.query("Facet=='r' and Level=='A'").Outfit.item() == pytest.approx(outfit)


def test_zero_information_cannot_hide_invalid_residuals_or_remove_anchors():
    df = pd.DataFrame(dict(r=["A"]*3, Weight=[2., 1., 50.], StdSq=[4., 1., 0.],
                           FourthCentralMoment=[.09, .09, .001], Var=[.25, .25, .001], FitBoundaryProxy=[False, False, True]))
    assert engine.calc_overall_fit(df).Outfit.item() == pytest.approx(3.)
    df.loc[1, "StdSq"] = np.nan
    assert np.isnan(engine.calc_overall_fit(df).Outfit.item())
    data = pd.DataFrame(dict(p=list("abcdef"), r=list("AAABBB"), s=[0,1,0,1,0,1]))
    a = fit(data, outputs="measures", noncenter_facet="r",
            anchors=[dict(Facet="Person", Level=x, Anchor=0.) for x in "abcdef"])
    overall = a["diagnostics"]["overall_fit"].iloc[0]
    assert overall.FitBoundaryRows == 0 and overall.FitAvailableRows == 6
    assert overall.Outfit == pytest.approx(1., abs=1e-5)
