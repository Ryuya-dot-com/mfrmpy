"""Finite calibration, score separation and fixed benchmarks."""

import numpy as np
import pandas as pd
import pytest

import mfrmpy
from mfrmpy._core import engine, jmle_boundary, project


def analyze(works, raters, scores, *, model="RSM", **kwargs):
    data = pd.DataFrame(dict(Work=list(works), Rater=list(raters), Score=scores))
    return mfrmpy.fit(data, outputs="standard", person="Work", facets=["Rater"], score="Score",
                          rating_min=0, rating_max=max(scores), model=model, method="JMLE",
                          step_facet="Rater" if model == "PCM" else None, **kwargs)


def table(a, kind="measures", facet="Rater"):
    frame = a.tables(kind=kind)[0][1]
    return frame.loc[frame.Facet == facet].set_index("Level")


@pytest.mark.parametrize("model", ["RSM", "PCM"])
def test_same_assignment_different_scores_change_finiteness(model):
    # Each panel has both directions and a middle category on each rater.
    def panel(bridge):
        return analyze("aabbccddeeffgg", "ABABABCDCDCDBC",
                       [2, 0, 0, 2, 1, 1] * 2 + bridge, model=model)

    separated = panel([2, 0])
    assert separated["result"]["identifiability"]["status"] == "eta_identified"
    assert not separated["result"]["facet_boundary"].RequiresReview.any()
    raters = table(separated)
    assert raters.StatusReason.eq("stat.jmle.no_finite_structural_mle").all()
    assert raters[["Estimate", "ModelSE", "Lower", "Upper"]].eq("").all().all()
    assert separated.tables(kind="steps")[0][1].CIUse.eq("withheld").all()
    assert table(separated, "fair_average").FairZ.isna().all()
    finite = table(panel([1, 1]))
    assert finite.CIUse.eq("screening_only").all()
    np.testing.assert_allclose(finite.Estimate.astype(float), 0, atol=.0005)


def test_one_way_bridge_legacy_reload_and_anchors(tmp_path):
    args = ("aabbccddee", "ABABCDCDBC", [1, 0, 0, 1, 1, 0, 0, 1, 1, 0])
    a = analyze(*args)
    assert a["qualification_at_save"]["run_state"] == "jmle_separation"
    assert "Score separation" in str(a) and "withheld" in repr(a)
    assert table(a).CIUse.eq("withheld").all()
    # Earlier projects contain all ratings, but predate the joint check.
    del a["result"]["config"]["jmle_separation_reason"]
    a["analysis_id"] = engine.build_result_analysis_identity(a["result"]).analysis_id
    a["content_fingerprint"] = project.content_fingerprint(a)
    path = tmp_path / "bridge.mfrm"
    a.save(path)
    loaded = mfrmpy.load_project(path)
    assert table(loaded).Estimate.eq("").all()
    assert project.content_fingerprint(loaded) == a["content_fingerprint"]
    fixed = [dict(Facet="Rater", Level=x, Anchor=0.) for x in "AD"]
    linked = table(analyze(*args, anchors=fixed))
    assert linked.loc[["B", "C"], "CIUse"].eq("screening_only").all()
    assert linked.loc[["A", "D"], "Basis"].eq("Fixed constraint").all()


def test_failed_separation_check_does_not_release_estimates(monkeypatch):
    from scipy.optimize import OptimizeResult

    monkeypatch.setattr(jmle_boundary, "linprog", lambda *args, **kwargs: OptimizeResult(success=False))
    a = analyze("aabbccddeeff", "ABABCDCDBCBC", [1, 0, 0, 1] * 3)
    assert table(a).StatusReason.eq("stat.jmle.separation_check_unavailable").all()
    assert table(a).Estimate.eq("").all()


@pytest.mark.figures
def test_separated_fit_withholds_map_and_exported_measures(tmp_path):
    a = analyze("aabbccddee", "ABABCDCDBC", [1, 0, 0, 1] * 2 + [1, 0])
    fig = a.plot(kind="wright")
    assert not fig.axes[0].collections
    assert "Score separation" in fig.axes[0].texts[0].get_text()
    assert "stat.jmle.no_finite_structural_mle" in a.report("html")
    a.export(tmp_path / "report", format="csv", kind="measures")
    manifest = pd.read_csv(tmp_path / "report/00_manifest.csv")
    rows = pd.read_csv(tmp_path / "report" / manifest.File.item())
    assert rows[["Estimate", "ModelSE", "Lower", "Upper"]].isna().all().all()


def test_fixed_benchmarks_have_finite_reference_and_no_se(tmp_path):
    anchors = [dict(Facet="Person", Level=w, Anchor=0.) for w in "abcdefgh"]
    a = analyze("abcdefgh", "AAAABBBB", [0, 0, 0, 1, 0, 0, 1, 1],
                anchors=anchors, noncenter_facet="Rater", reltol=1e-12)
    path = tmp_path / "benchmarks.mfrm"
    a.save(path)
    loaded = mfrmpy.load_project(path)
    persons = table(loaded, facet="Person")
    assert persons.Basis.eq("Fixed constraint").all()
    assert persons.ModelSE.eq("").all()
    assert loaded["result"]["person_boundary"]["summary"].ExtremePersons.item() == 0
    for metric in ("FairM", "FairZ"):
        np.testing.assert_allclose(table(loaded, "fair_average")[metric], [.25, .5], atol=1e-6)


def test_only_free_extreme_person_invalidates_fair_mean():
    scores = [2, 2, 0, 0, 0, 1, 2, 1, 0, 2, 1, 1, 1, 2, 2, 0]
    anchors = [dict(Facet="Person", Level=w, Anchor=v)
               for w, v in zip("abcd", [1.2, -1.4, -.7, .4])]

    def predict(fixed):
        a = analyze("aabbccddeeffgghh", "AB" * 8, scores, anchors=fixed, noncenter_facet="Rater")
        return table(a, "fair_average")

    assert predict(anchors).FairM.notna().all()
    free_max = predict(anchors[1:])
    assert free_max.FairM.isna().all() and free_max.FairZ.notna().all()


@pytest.mark.parametrize("model", ["RSM","PCM"])
@pytest.mark.parametrize("reverse", [False,True])
def test_mean_constraint_preserves_finite_endpoint_persons(model, reverse, tmp_path):
    groups = [dict(Facet="Person", Level=w, Group="all", GroupValue=0.) for w in "abcd"]
    y = np.array([1,1,0,1,1,1,1,0])
    fit = analyze("aabbccdd", "AB"*4, 1-y if reverse else y, model=model,
                  group_anchors=groups, reltol=1e-11)
    fit.save(tmp_path/"group.mfrm")
    saved = mfrmpy.load_project(tmp_path/"group.mfrm")
    rows = saved["result"]["person_boundary"]["persons"]
    assert rows.ExtremeScorePattern.sum()==2 and rows.FiniteJMLEEstimate.all()
    sign = -1 if reverse else 1
    np.testing.assert_allclose(rows.ReportableEstimate, np.log(3)*sign*np.array([1,-1,1,-1]), atol=1e-6)
    assert table(saved, facet="Person").Estimate.ne("").all()
    np.testing.assert_allclose(table(saved, "fair_average").FairM, .5, atol=1e-6)
    separated = analyze("aabbccdd", "AB"*4, [1,1,0,0,1,1,0,0], model=model, group_anchors=groups)
    assert not separated["result"]["person_boundary"]["persons"].PersonInferenceReady.any()
    assert table(separated, facet="Person").Estimate.eq("").all()
