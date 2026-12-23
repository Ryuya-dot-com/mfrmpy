"""Scope and independent checks for opt-in FACETS-style person scoring."""
import numpy as np
import pandas as pd
import pytest

import mfrmpy as mf
from mfrmpy._core import engine, project


SETTINGS = dict(person="Work", facets=["Judge"], score="Mark", rating_min=1, rating_max=2)


def ratings():
    return pd.DataFrame([
        (f"W{p}", f"J{j}", int(x) + 1)
        for p, row in enumerate(["1111", "0000", "1100", "0011", "1001", "0110"])
        for j, x in enumerate(row)
    ], columns=["Work", "Judge", "Mark"])


def test_facets_person_scoring_is_separate_and_reopens_without_refitting(tmp_path, monkeypatch):
    data = ratings()
    # The analytic identity uses a stricter tolerance for all three fits.
    options = dict(SETTINGS, reltol=1e-11)
    ordinary = mf.fit(data, **options)
    assert ordinary.tables("facets") == []
    a = mf.fit(data, method="FACETS", **options)
    custom = mf.fit(data, method="JMLE", facets_xtreme=.4, **options)
    assert len({x["analysis_id"] for x in (ordinary, a, custom)}) == 3
    assert a["fit_settings"]["method"] == "JMLE"
    assert a["fit_settings"]["facets_xtreme"] == .3
    assert "facets" in a.summary().set_index("Field").loc["AvailableTables", "Value"]
    for analysis, delta in [(a, .3), (custom, .4)]:
        _, frame, note = analysis.tables("facets")[0]
        assert "descriptive only" in note
        assert frame.Status.tolist()[:3] == ["Maximum", "Minimum", "Interior"]
        assert frame.ScoredTotal.tolist() == pytest.approx([8-delta, 4+delta, 6, 6, 6, 6])
        expected = np.log((4-delta) / delta)
        assert frame.Measure.tolist() == pytest.approx([expected, -expected, 0, 0, 0, 0], abs=1e-5)
        assert analysis["result"]["facets"]["person"].ReportableEstimate.iloc[:2].isna().all()
        pd.testing.assert_frame_equal(ordinary["result"]["facets"]["others"],
                                      analysis["result"]["facets"]["others"])
    path = tmp_path / "profile.mfrm"
    a.save(path)

    def forbidden(*args, **kwargs):
        pytest.fail("Retained measures must reopen without scoring or fitting")

    from mfrmpy._core import facets_scoring
    monkeypatch.setattr(facets_scoring, "score", forbidden)
    monkeypatch.setattr(engine, "mfrm_estimate", forbidden)
    restored = mf.load_project(path)
    report = restored.report(kind="facets")
    assert "Table 7 " in report and "Xtreme = 0.3" in report
    pd.testing.assert_frame_equal(restored.tables("facets")[0][1], a.tables("facets")[0][1])
    restored["fit_settings"]["facets_xtreme"] = 0.1
    restored["content_fingerprint"] = project.content_fingerprint(restored)
    with pytest.raises(mf.ProjectError, match="FACETS"):
        restored.tables()


@pytest.mark.parametrize("model", ["RSM", "PCM"])
def test_ordinal_score_equation_for_unequal_assignments(model):
    rng = np.random.default_rng(114)
    data = pd.DataFrame([
        (str(p), str(r), 1 if p == 0 else 3 if p == 1 else int(rng.integers(1, 4)))
        for p in range(35) for r in range(5) if (p + r) % 4
    ], columns=["Work", "Judge", "Mark"])
    a = mf.fit(data, method="FACETS", model=model, step_facet="Judge" if model == "PCM" else None,
               positive_facets=["Judge"], **dict(SETTINGS, rating_max=3))
    frame = a.tables("facets")[0][1].set_index("Person")
    result = a["result"]
    params = result["params"]
    for person in ("0", "1"):
        row = frame.loc[person]
        total = 0
        for judge in data.loc[data.Work == person, "Judge"]:
            j = result["config"]["facet_levels"]["Judge"].index(judge)
            eta = row.Measure + params["facets"]["Judge"][j]
            s, t = params["steps"] if model == "RSM" else params["steps_mat"][j]
            probs = np.array([1, np.exp(eta - s), np.exp(2 * eta - s - t)])
            total += probs @ [1, 2, 3] / probs.sum()
        assert total == pytest.approx(row.ScoredTotal, abs=1e-9)
        assert abs(row.Total - row.ScoredTotal) == pytest.approx(.3)


def test_facets_454_linked_rsm_reference():
    # Synthetic linked-half-tight, FACETS 4.5.4, Newton=.5, Converge=.00001
    # Table 7 Rater, Criterion. The printed values have four decimal places.
    data = pd.DataFrame([
        (f"P{p+1}", pair[j // 2], ["Content", "Language"][j % 2], int(s))
        for p, pair in enumerate(["AB", "AB", "AB", "AD", "CB", "CD", "CD", "CD"])
        for j, s in enumerate(["2001", "0112", "1220"][p % 3])
    ], columns=["Person", "Rater", "Criterion", "Score"])
    a = mf.fit(data, method="FACETS", reltol=1e-11, person="Person", facets=["Rater", "Criterion"],
               score="Score", rating_min=0, rating_max=2)
    levels = a["result"]["facets"]["others"].set_index("Level")
    expected = dict(A=-.6073, B=-.7021, C=.7021, D=.6073, Content=.0538, Language=-.0538)
    for level, measure in expected.items():
        assert levels.loc[level, "Estimate"] == pytest.approx(measure, abs=.0001)


@pytest.mark.parametrize("all_extreme", [True, False])
def test_extreme_rows_cannot_identify_a_common_calibration(all_extreme):
    data = ratings()
    if all_extreme:
        data = data[data.Work.isin(["W0", "W1"])]
    else:
        # Each half has both binary categories. Only W0 and W1 link them.
        data = data[data.Work.isin(["W0", "W1"]) |
                    (data.Work.isin(["W2", "W3"]) & data.Judge.isin(["J0", "J2"])) |
                    (data.Work.isin(["W4", "W5"]) & data.Judge.isin(["J1", "J3"]))]
    a = mf.fit(data, method="FACETS", **SETTINGS)
    _, frame, note = a.tables("facets")[0]
    assert frame.Total.notna().all() and frame.ScoredTotal.isna().all()
    assert frame.Measure.isna().all() and frame.Status.eq("Withheld").all()
    assert "excluding persons with extreme totals" in note


def test_withhold_conditional_scores_when_calibration_fails():
    analysis = mf.fit(ratings(), method="FACETS", maxit=1, **SETTINGS)
    _, frame, note = analysis.tables("facets")[0]
    assert frame.Measure.isna().all() and frame.Status.eq("Withheld").all()
    assert "withheld" in note


@pytest.mark.parametrize("options", [
    dict(method="MML", facets_xtreme=.3), dict(method="FACETS", noncenter_facet="Judge"),
    *(dict(facets_xtreme=x) for x in [0, -1, 1., 1.2, True, np.nan, np.inf, "0.3"]),
])
def test_invalid_scoring_options(options):
    with pytest.raises(ValueError, match="FACETS|facets_xtreme"):
        mf.fit(ratings(), **options, **SETTINGS)


@pytest.mark.parametrize("options", [{}, {"reltol": 1e-11}])
def test_scoring_does_not_change_calibration_or_tolerance(options):
    data = mf.load_example()
    settings = dict(person="Person", facets=["Rater", "Task", "Criterion"],
                    score="Score", rating_min=0, rating_max=5, **options)
    ordinary = mf.fit(data, method="JMLE", **settings)
    for special in (dict(method="FACETS"), dict(method="JMLE", facets_xtreme=.9)):
        scored = mf.fit(data, **special, **settings)
        tol = options.get("reltol", 1e-6)
        assert scored["fit_settings"]["reltol"] == ordinary["fit_settings"]["reltol"] == tol
        assert float(scored.summary().set_index("Field").loc["RelativeTolerance", "Value"]) == tol
        for name in ("person", "others"):
            pd.testing.assert_frame_equal(scored["result"]["facets"][name],
                                          ordinary["result"]["facets"][name], check_exact=True)


def test_adjustment_depends_on_observed_range_and_cannot_reverse_endpoints():
    data = ratings()
    measures = mf.fit(data, method="FACETS", facets_xtreme=.9, **SETTINGS).tables("facets")[0][1]
    assert measures.Measure.iloc[:2].tolist() == pytest.approx([np.log(3.1/.9), -np.log(3.1/.9)])
    single = data[~data.Work.isin(["W0", "W1"]) | (data.Judge == "J0")]
    for delta in (.5, .9, np.nextafter(.5, 0.), 1e-30):
        with pytest.raises(ValueError, match="facets_xtreme"):
            mf.fit(single, method="FACETS", facets_xtreme=delta, **SETTINGS)
    frame = mf.fit(single, method="FACETS", **SETTINGS).tables("facets")[0][1]
    assert frame.Measure.iloc[0] > frame.Measure.iloc[1]
