"""Cross-check reporting choices independently of the fitting code."""
import numpy as np
import pandas as pd
import pytest
from scipy.special import softmax

import mfrmpy as mf


@pytest.fixture(scope="module")
def pcm():
    d = mf.load_example()
    thin = d[(d.Person > "E15") | d.Criterion.isin(["Content", "Mechanics"])]
    return mf.fit(thin.reset_index(drop=True), person="Person", facets=["Rater", "Task", "Criterion"], score="Score",
                  rating_min=0, rating_max=5, method="JMLE", model="PCM", step_facet="Criterion",
                  outputs="measures", reltol=1e-12, maxit=2000)


def people(fit):
    return fit.tables("fair_average")[0][1].query("Facet == 'Person'").set_index("Level")


def test_mixed_predictions_without_refitting(pcm, tmp_path):
    result = pcm["result"]
    data, levels, p = result["prep"]["data"], result["prep"]["levels"], result["params"]
    freq = pd.crosstab(data.Person, data.Criterion, normalize="index").loc[levels["Person"], levels["Criterion"]]
    # Sum-zero facets in this fixture, exponential category weights computed directly.
    steps = np.c_[np.zeros(4), np.cumsum(p["steps_mat"], axis=1)]
    k = np.arange(6)
    predicted = softmax(p["theta"][:, None, None]*k - steps, axis=2) @ k
    base = people(pcm)
    equal = pcm.with_fair_average("equal")
    observed = equal.with_fair_average("observed")
    assert observed["result"] is result and "person_reference" not in pcm
    path = tmp_path / "pcm.mfrm"
    observed.save(path)
    restored = mf.load_project(path)
    for view in (observed, restored):
        table = people(view).loc[freq.index]
        np.testing.assert_allclose(table.FairM, (predicted * freq.values).sum(axis=1), atol=1e-10)
        np.testing.assert_allclose(table.FairMEqual, predicted.mean(axis=1), atol=1e-10)
        np.testing.assert_array_equal(table.FairMMeanSteps, base.loc[freq.index].FairM)
        np.testing.assert_array_equal(table.FairZ, base.loc[freq.index].FairZ)
        assert table.PersonReference.eq("observed").all()
        assert abs(table.loc["E14", "FairM"] - table.loc["E14", "FairMEqual"]) > .01
        np.testing.assert_allclose(table.loc["E16":].FairM, table.loc["E16":].FairMEqual)
    np.testing.assert_allclose(people(equal).loc[freq.index].FairM, predicted.mean(axis=1))
    pd.testing.assert_frame_equal(base, people(restored.with_fair_average("mean_steps")))
    with pytest.raises(ValueError, match="mean_steps"):
        pcm.with_fair_average("pool")


def ledger_fit(rule):
    a = np.tile(np.arange(3), 12)
    keep = a < 2
    first = pd.DataFrame(dict(id=np.arange(1, 37), r="A", y=a))
    second = first.assign(r="B", y=np.tile(np.repeat(np.arange(3), 3), 4))[keep]
    fit = mf.fit(pd.concat([first, second], ignore_index=True), person="id", facets=["r"],
                 score="y", rating_min=0, rating_max=2, method="MML", outputs="measures",
                 selection=rule, noncenter_facet="Person", reltol=1e-11,
                 interval_requests=[dict(facet="r", difference=("A", "B"))])
    ledger = pd.DataFrame(dict(id=first.id, FirstScore=a, DoubleScore=keep, InclusionProbability=keep*1.))
    return fit, ledger


@pytest.mark.parametrize("rule,reason", [("score", "score_selection"), ("quota", "fixed_quota"),
                                         ("unknown", "selection_unconfirmed")])
def test_ledger_is_not_interval_permission(rule, reason, tmp_path):
    fit, ledger = ledger_fit(rule)
    reviewed = fit.with_selection_ledger(ledger.iloc[::-1], rater="r", first="A", second="B")
    reviewed.save(tmp_path / "s.mfrm")
    assert "selection_review" not in fit
    for x in (reviewed, mf.load_project(tmp_path / "s.mfrm")):
        _, row, note = x.tables("intervals")[0]
        assert "24/36" in note and "12 with zero" in note and "specified" in note
        assert row.Estimate.notna().all() and row.Reason.eq(reason).all()
        assert row[["SE", "Lower", "Upper"]].isna().all().all() and not row.CIEligible.any()
        pd.testing.assert_frame_equal(row, fit.tables("intervals")[0][1])
        pd.testing.assert_frame_equal(people(x), people(x.with_fair_average("observed")))


def test_tampered_or_incomplete_initial_ledger():
    fit, ledger = ledger_fit("score")
    for key, value in [("FirstScore", 2), ("DoubleScore", False), ("InclusionProbability", .4),
                       ("InclusionProbability", -1), ("id", 2), ("SecondRater", "C")]:
        wrong = ledger.copy()
        wrong.loc[0, key] = value
        with pytest.raises(ValueError):
            fit.with_selection_ledger(wrong, rater="r", first="A", second="B")
    with pytest.raises(ValueError):
        fit.with_selection_ledger(ledger.iloc[:-1], rater="r", first="A", second="B")


@pytest.mark.figures
def test_rater_card_is_scoped_and_includes_holds():
    pytest.importorskip('matplotlib')
    fit, ledger = ledger_fit("score")
    checked = fit.with_selection_ledger(ledger, rater="r", first="A", second="B")
    card = checked.report("html", rater="B", facet="r")
    assert "24 ratings" in card and "24/36" in card and "Intervals remain withheld" in card
    assert "noncenter_facet=Person" in card and "<svg" not in card and "<pre" not in card
    import re
    from xml.etree import ElementTree
    fig = checked.plot("interval")
    assert "Interval withheld" in fig.axes[1].texts[0].get_text()
    assert "Diagnostic estimate 0.290 logits" in fig.axes[1].texts[0].get_text()
    assert not fig.axes[0].containers
    html = checked.report("html", plots=["interval"])
    columns = next(frame.columns for title, frame, _ in checked.tables()
                   if title.startswith("Specified intervals: "))
    assert any([th.text for th in ElementTree.fromstring(t).findall("./thead/tr/th")] == list(columns)
               for t in re.findall(r"<table\b.*?</table>", html, re.S))
    with pytest.raises(ValueError):
        checked.report("html", rater="C", facet="r")
    with pytest.raises(ValueError):
        checked.report("html", rater="B", facet="r", plots=["interval"])


@pytest.mark.figures
def test_mixed_wright_and_facet_panels(pcm):
    pytest.importorskip("matplotlib")
    observed = pcm.with_fair_average("observed")
    fig = observed.plot("wright", level="Content")
    assert "Own mix" in fig.axes[0].child_axes[0].get_xlabel()
    with pytest.raises(ValueError, match="common|observed"):
        observed.plot("wright", view="panels", statistic="FairM")
    facets = pcm.plot("pathway", view="panels").axes
    assert {ax.get_title() for ax in facets} == {"Person", "Rater", "Task", "Criterion"}
    assert sum(len(a.get_offsets()) for ax in facets for a in ax.collections) == 40
    observed.with_fair_average("equal").plot("wright", view="panels", statistic="FairM")
    html = observed.report("html", rater="R2")
    assert "180 ratings from 30 people" in html and "E14" not in html
    report = observed.report("html", plots=[])
    assert "All rows" in report and "FairMObservedMix" in report
    assert "Person SEs are conditional" in report
    assert "stat.jmle.conditional_se_screening_only" not in report
    assert "weight expected scores" in report


def test_ordinal_pcm_uses_original_grades_at_mml_person_locations():
    d = mf.load_example()
    grades = np.array([0, 1, 3, 6, 10, 15])
    d["Score"] = grades[d.Score]
    fit = mf.fit(d, person="Person", facets=["Rater", "Task", "Criterion"], score="Score",
                 rating_levels=grades.tolist(), method="MML", model="PCM", step_facet="Criterion",
                 outputs="measures", reltol=1e-11, quad_points="auto").with_fair_average("equal")
    raw = people(fit)
    result = fit["result"]
    p = result["params"]
    x = result["facets"]["person"].set_index("Person").Estimate.loc[raw.index].values
    shift = sum(result["config"]["facet_signs"][f]*np.mean(v) for f, v in p["facets"].items())
    steps = np.c_[np.zeros(4), np.cumsum(p["steps_mat"], axis=1)]
    probs = softmax((x + shift)[:, None, None]*np.arange(6) - steps, axis=2).mean(axis=1)
    np.testing.assert_allclose(raw.RawFairM, probs @ grades)
    np.testing.assert_allclose(raw.FairM, probs @ np.arange(6))
    np.testing.assert_allclose(raw.FairMObservedMix, raw.FairM)
    person = fit.tables("person_scores")[0][1].set_index("Person")
    assert person.RawFairM.notna().all()
    np.testing.assert_allclose(person.loc[raw.index].RawFairM, raw.RawFairM)


def test_shared_status_does_not_hide_an_exception():
    from mfrmpy._core.measure_reporting import common_qualifications

    table = pd.DataFrame(dict(Facet=["Person", "Person", "Rater"],
                              Level=["A", "B", "R1"], Basis=["Conditional", "Conditional", "Joint"],
                              SEUse=["screening_only"]*3,
                              StatusReason=["stat.jmle.conditional_se_screening_only", "review",
                                            "stat.jmle.joint_se_screening_only"]))
    compact, note = common_qualifications(table)
    assert "SEUse" in note and "conditional" not in note
    assert compact.StatusReason.tolist() == table.StatusReason.tolist()
