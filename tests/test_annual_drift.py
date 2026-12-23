"""Annual contrasts with repeated calibration estimates and retained provenance."""
from copy import deepcopy
from pathlib import Path
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

import mfrmpy
from mfrmpy._core import project


@pytest.fixture(scope="module")
def annual():
    # M5b repeat6 / anchors_drift / replicate 44; synthetic retained design.
    data = pd.read_csv(Path(__file__).with_name("annual_drift.csv"))
    settings = dict(person="Recording", score="Score", rating_min=1, rating_max=5,
                    method="MML", quad_points=61, reltol=1e-12)
    base = mfrmpy.fit(data, outputs="standard", **settings, facets=["WorkYear", "RaterYear"],
                         noncenter_facet="RaterYear", positive_facets=["WorkYear"])
    source = mfrmpy.fit(data.loc[data.RatingYear.eq("A")], outputs="standard", **settings, facets=["Rater"], noncenter_facet="Rater")
    values = dict(zip(source["result"]["config"]["facet_levels"]["Rater"], source["result"]["params"]["facets"]["Rater"]))
    fixed = [dict(Facet="RaterYear", Level=f"{year}-{rater}", Anchor=float(values[rater]), Source="Previous year")
             for year in ("A", "B") for rater in ("R1", "R2")]
    calibration = dict(kind="shared", analysis=source, facet="Rater", rating_id="Event",
                       level_map={f"{year}-{rater}": rater for year in ("A", "B") for rater in ("R1", "R2", "R3")})
    scenario = dict(anchors=fixed, calibration=calibration)
    args = dict(rater="RaterYear", difference=("B-R3", "A-R3"), intervals=True,
                occasion="RatingYear", important_difference=.5)
    linked = base.with_anchor_sensitivity(**args, scenarios={"Previous values": scenario})
    return base, source, scenario, args, linked, settings


def test_omit_shared_anchor_across_both_years(annual, tmp_path, monkeypatch):
    base, _, scenario, args, _, _ = annual
    auto = base.with_anchor_sensitivity(**args, scenarios={"Full": dict(scenario, leave_one_out=True)})
    manual = base.with_anchor_sensitivity(**args, scenarios={
        r: dict(scenario, anchors=[a for a in scenario["anchors"] if a["Level"] in (f"A-{r}", f"B-{r}")])
        for r in ("R2", "R1")
    })
    from mfrmpy._core import engine
    monkeypatch.setattr(engine, "mfrm_estimate", lambda *a, **k: pytest.fail("Unexpected refit"))
    path = tmp_path / "omit.mfrm"
    auto.save(path, include_extra_data=True)
    saved = mfrmpy.load_project(path)
    frame = saved.tables("Anchor sensitivity")[0][1]
    assert frame.OmittedAnchor.dropna().tolist() == ["R1", "R2"]
    assert frame.OmittedFacet.dropna().tolist() == ["Rater", "Rater"]
    assert frame.OmittedKind.dropna().tolist() == ["calibration"] * 2
    assert frame.FullScenario.dropna().tolist() == ["Full"] * 2
    np.testing.assert_allclose(frame.ChangeFromFull[2:], frame.Estimate[2:] - frame.Estimate[1])
    np.testing.assert_allclose(frame.Estimate[1:], [-.702902, -.638080, -.478882], atol=5e-6)
    def shared(obj):
        rows = obj.tables("Anchor sensitivity intervals")[0][1]
        return rows.loc[rows.Basis.eq("shared_calibration"), ["Estimate", "SE", "Lower", "Upper"]]
    np.testing.assert_allclose(shared(saved).iloc[1:], shared(manual), atol=1e-10, rtol=0)
    assert len(scenario["anchors"]) == 4
    saved["anchor_sensitivity"]["scenarios"][-1]["omission"]["label"] = "R1"
    saved["content_fingerprint"] = project.content_fingerprint(saved)
    with pytest.raises(mfrmpy.ProjectError, match="Omitted anchor"):
        saved.tables("Anchor sensitivity")


def test_old_shared_quadrature_evidence_is_held_without_refitting(annual, tmp_path, monkeypatch):
    linked = deepcopy(annual[4])
    for scenario in linked['anchor_sensitivity']['scenarios']:
        scenario.get('interval', {}).pop('quadrature', None)
    linked['content_fingerprint'] = project.content_fingerprint(linked)
    import scipy.optimize
    monkeypatch.setattr(scipy.optimize, 'minimize', lambda *a, **k: pytest.fail('Unexpected refit'))
    path = tmp_path/'legacy-shared.mfrm'
    linked.save(path, include_extra_data=True)
    restored = mfrmpy.load_project(path)
    contrast = restored.tables('Anchor sensitivity intervals')[0][1]
    shared = contrast.loc[contrast.Basis.eq('shared_calibration')].iloc[0]
    assert shared.Status == 'withheld' and pd.isna(shared.SE)
    assert pd.notna(shared.Estimate) and 'quadrature evidence' in shared.Reason
    levels = restored.tables('Anchor sensitivity levels')[0][1]
    shared_levels = levels.loc[levels.Basis.eq('shared_calibration')]
    assert shared_levels.SE.isna().all() and shared_levels.JointCovariance.isna().all()
    assert shared_levels.Estimate.notna().all()


def test_annual_contrast_matches_independent_saved_calculation(annual, tmp_path, monkeypatch):
    base, source, scenario, args, linked, _ = annual
    _, table, _ = linked.tables("Anchor sensitivity intervals")[0]
    rows = table.set_index("Basis")
    np.testing.assert_allclose(rows.Estimate, [.203173, -.7029019585632107, -.7029019585632107], atol=5e-6, rtol=0)
    np.testing.assert_allclose(rows.SE, [.492023, .333616556491211, .31439649784347057], atol=2e-6, rtol=0)
    shared = rows.loc["shared_calibration"]
    np.testing.assert_allclose([shared.CalibrationVariance, shared.ReceivingVariance, shared.SharedCrossTerm],
                              [.00012019444991346627, .0986685965084029, .000056366897923034966], atol=2e-7, rtol=0)
    assert shared.CalibrationWorks == shared.OverlapWorks == 60 and shared.ReusedRatings == 120
    assert shared.SE**2 == pytest.approx(shared.CalibrationVariance + shared.ReceivingVariance + shared.SharedCrossTerm)
    assert json.loads(shared.CalibrationLevelMap)["A-R1"] == json.loads(shared.CalibrationLevelMap)["B-R1"] == "R1"
    assert table.Status.eq("model_approximation").all() and not table.CoverageQualified.any()
    overlap = linked.tables("Anchor sensitivity occasion overlap")[0][1].iloc[0]
    assert overlap.SharedWorks == 6 and overlap.FirstOccasion == "B" and overlap.SecondOccasion == "A"
    assert len(json.loads(overlap.WorkIDs)) == 6
    inverted = base.with_anchor_sensitivity(**(args | dict(difference=("A-R3", "B-R3"))), scenarios={"Previous values": scenario})
    reverse = inverted.tables("Anchor sensitivity intervals")[0][1]
    np.testing.assert_allclose(reverse.Estimate, -table.Estimate, atol=1e-10)
    np.testing.assert_allclose(reverse.SE, table.SE, atol=1e-10)
    from mfrmpy._core import engine
    monkeypatch.setattr(engine, "mfrm_estimate", lambda *a, **k: pytest.fail("Refit on export"))
    path = tmp_path / "annual.mfrm"
    linked.save(path, include_extra_data=True)
    loaded = mfrmpy.load_project(path)
    pd.testing.assert_frame_equal(table, loaded.tables("Anchor sensitivity intervals")[0][1])
    text = loaded.export(tmp_path / "annual.out", format="out", kind="anchor_sensitivity").read_text(encoding="utf-8")
    assert "shared_calibration" in text and "occasion overlap" in text and "CalibrationLevelMap" in text
    loaded.export(tmp_path / "annual.zip", format="zip", kind="anchor_sensitivity", plots=[])
    assert loaded["content_fingerprint"] == linked["content_fingerprint"]


def test_annual_mapping_and_event_validation_precede_fitting(annual, monkeypatch):
    base, source, scenario, args, _, _ = annual
    from mfrmpy._core import engine
    monkeypatch.setattr(engine, "mfrm_estimate", lambda *a, **k: pytest.fail("Validation should precede fitting"))
    for mapping in ({"A-R1": "R1"}, {key: "absent" for key in scenario["calibration"]["level_map"]}):
        with pytest.raises(ValueError, match="level_map"):
            base.with_anchor_sensitivity(**args, scenarios={"Invalid": dict(scenario, calibration=scenario["calibration"] | dict(level_map=mapping))})
    # Even identical works, rater and score cannot make a new occasion the old rating event.
    wrong_year = deepcopy(source)
    wrong_year["input_data"]["RatingYear"] = "B"
    wrong_year["content_fingerprint"] = project.content_fingerprint(wrong_year)
    with pytest.raises(ValueError, match="same rating ID"):
        base.with_anchor_sensitivity(**args, scenarios={"Wrong events": dict(scenario, calibration=scenario["calibration"] | dict(analysis=wrong_year))})
    with pytest.raises(ValueError, match="occasion"):
        base.with_anchor_sensitivity(**(args | dict(occasion="absent")), scenarios={"Previous values": scenario})
    with pytest.raises(ValueError, match="distinct occasions"):
        base.with_anchor_sensitivity(**(args | dict(difference=("A-R3", "A-R1"))), scenarios={"Previous values": scenario})


@pytest.mark.parametrize("field", ["mapping", "overlap", "path", "cross_term", "rating_id_occasion",
                                   "calibration_points", "receiving_points"])
def test_annual_retained_mapping_and_overlap_cannot_disagree(annual, field):
    changed = deepcopy(annual[4])
    entry = changed["anchor_sensitivity"]
    row = entry["scenarios"][1]
    if field == "mapping":
        row["calibration"]["source"]["level_map"]["A-R1"] = "R2"
    elif field == "overlap":
        entry["occasion"]["shared_works"].pop()
    elif field == "path":
        entry["overlap"]["path"][0]["persons"].append("Missing")
    elif field == "cross_term":
        row["interval"]["shared"]["cross_term"] += .01
    elif field == "rating_id_occasion":
        entry[field] = "WorkYear"
    else:
        row["interval"]["quadrature"][field] = [3, 5]
    changed["content_fingerprint"] = project.content_fingerprint(changed)
    with pytest.raises(mfrmpy.ProjectError):
        project.validate_analysis(changed)


@pytest.fixture(scope="module")
def direct_link():
    data = pd.DataFrame([
        dict(Work=str(i), Rater=f"R{r}", Task=f"T{j}", Score=(i+2*r+j) % 3,
             Occasion="B" if r == 2 else "A", Event=f"E{i}-{r}-{j}")
        for i in range(30) for r in range(3) for j in range(2)
    ])
    settings = dict(person="Work", facets=["Rater", "Task"], score="Score", rating_min=0,
                    rating_max=2, method="MML", quad_points=61, reltol=1e-11, outputs=[])
    base = mfrmpy.fit(data, **settings)
    args = dict(rater="Rater", difference=("R2", "R0"), intervals=True, occasion="Occasion")
    # Balanced score patterns give equal calibrated coefficients.
    fixed = [dict(Facet="Rater", Level=r, Anchor=0., Source="Balanced calibration") for r in ("R1", "R2")]
    return base, settings, args, fixed


@pytest.mark.parametrize("fault, message", [
    ("year", "different occasions"), ("missing", "occasion"), ("blank", "nonblank"),
    ("type", "Ambiguous IDs"), ("facet", "selected rater facet"),
])
def test_direct_link_checks_fitted_ids_before_refitting(direct_link, fault, message, monkeypatch):
    from mfrmpy._core import engine
    base, settings, args, fixed = direct_link
    data = base["input_data"].copy()
    if fault == "type":
        data["Work"] = data.Work.astype(int)
    elif fault == "missing":
        data = data.drop(columns="Occasion")
    elif fault == "facet":
        fixed = [dict(fixed[0], Facet="Task", Level="T1")]
    else:
        data["Occasion"] = pd.Categorical(np.where(data.Rater == "R2", " " if fault == "blank" else "A", "A"))
    source = mfrmpy.fit(data, **settings)
    calibration = dict(kind="shared", analysis=source)
    if fault != "type":  # Work IDs also determine covariance without event IDs.
        calibration["rating_id"] = "Event"
    monkeypatch.setattr(engine, "mfrm_estimate", lambda *a, **k: pytest.fail("Unexpected refit"))
    with pytest.raises(ValueError, match=message):
        base.with_anchor_sensitivity(**args, scenarios={"Shared": dict(anchors=fixed, calibration=calibration)})


@pytest.fixture(scope="module")
def ambiguous_work_project(direct_link, tmp_path_factory):
    from mfrmpy._core import anchor_sensitivity, engine

    reference, settings, args, fixed = direct_link
    data = reference["input_data"].copy()
    data["Work"] = data.Work.astype(int)
    base = mfrmpy.fit(data, **settings)
    src = data.assign(Work=data.Work.where(data.Work % 3 == 0, data.Work + 100))
    extra = pd.concat([src, src.iloc[:1].assign(Work=np.nan)], ignore_index=True)

    def link(source):
        shared = dict(kind="shared", analysis=source)
        return base.with_anchor_sensitivity(**args, scenarios={"Test": dict(anchors=fixed, calibration=shared)})

    title = "Anchor sensitivity intervals"
    good = link(mfrmpy.fit(src, **settings)).tables(title)[0][1]
    assert good.iloc[-1].OverlapWorks == 10
    cleaned = extra.assign(Work=extra.Work.astype("Int64"))
    restored = link(mfrmpy.fit(cleaned, **settings)).tables(title)[0][1]
    assert restored.iloc[-1].OverlapWorks == 10
    assert restored.iloc[-1].SE == pytest.approx(good.iloc[-1].SE)

    promoted = mfrmpy.fit(extra, **settings)
    with pytest.MonkeyPatch.context() as stop:
        stop.setattr(engine, "mfrm_estimate", lambda **kw: pytest.fail("Unexpected fit"))
        with pytest.raises(ValueError, match="Ambiguous numeric IDs"):
            link(promoted)
    path = tmp_path_factory.mktemp("work_ids") / "previous.mfrm"
    with pytest.MonkeyPatch.context() as old:
        old.setattr(anchor_sensitivity, "_work_id_issue", lambda *a: "")
        link(promoted).save(path, include_extra_data=True)
    return path, good


def test_excluded_row_cannot_erase_work_overlap(ambiguous_work_project, monkeypatch):
    from mfrmpy._core import engine

    path, good = ambiguous_work_project
    title = "Anchor sensitivity intervals"
    monkeypatch.setattr(engine, "mfrm_estimate", lambda **kw: pytest.fail("Unexpected refit"))
    before = path.read_bytes()
    saved = mfrmpy.load_project(path)
    rows = saved.tables(title)[0][1].set_index("Basis")
    assert rows.at["conditional", "SE"] == pytest.approx(good.iloc[-2].SE)
    row = rows.loc["shared_calibration"]
    assert row.Status == "withheld" and "Ambiguous numeric IDs" in row.Reason
    assert row[["OverlapWorks", "OverlapWorkIDs", "SharedCrossTerm", "SE", "Lower", "Upper"]].isna().all()
    levels = saved.tables("Anchor sensitivity levels")[0][1]
    assert levels.loc[levels.Basis == "shared_calibration", ["SE", "JointCovariance"]].isna().all().all()
    assert path.read_bytes() == before


@pytest.mark.figures
def test_unverified_calibration_overlap_in_figure(ambiguous_work_project):
    pytest.importorskip("matplotlib")
    saved = mfrmpy.load_project(ambiguous_work_project[0])
    fig = saved.plot("anchor_sensitivity", view="support")
    shown = [text.get_text() for text in fig.axes[1].texts]
    assert "Unverified" in shown and shown.count("0.000") == 2


def test_partial_overlap_controls_signed_cross_term_and_event_replay(direct_link, tmp_path, monkeypatch):
    from mfrmpy._core import engine
    base, settings, args, fixed = direct_link
    data = base["input_data"]
    labels = ["R2", "R1"]
    covariance = pd.DataFrame([[.02, -.01], [-.01, .03]], index=labels, columns=labels)
    independent = dict(kind="independent", work_ids=["outside"], covariance=covariance)
    scenarios = {"Known": dict(anchors=fixed, calibration=dict(kind="known")),
                 "Independent": dict(anchors=fixed, calibration=independent)}
    for k, name in enumerate(["Positive", "Negative"]):
        common = data.Work.astype(int) % 3 == k
        source = data.assign(Work=data.Work.where(common, "C"+data.Work),
                             Event=data.Event.where(common, "C"+data.Event))
        source = pd.concat([source.iloc[::-1], data.iloc[:1].assign(Score=np.nan, Occasion="B")])
        fit = mfrmpy.fit(source, **dict(settings, quad_points=91))
        scenarios[name] = dict(anchors=fixed, calibration=dict(kind="shared", analysis=fit, rating_id="Event"))
    analysis = base.with_anchor_sensitivity(**args, scenarios=scenarios)
    title = "Anchor sensitivity intervals"
    table = analysis.tables(title)[0][1]
    rows = table.set_index(["Scenario", "Basis"])
    known = rows.loc["Known", "conditional"]
    independent = rows.loc["Independent", "calibration_propagated"]
    # Sensitivity is (+1/2, -1/2) in the order R2, R1.
    assert independent.SE**2 == pytest.approx(known.SE**2 + (.02 + .03 + 2*.01)/4)
    for sign, name in ((1, "Positive"), (-1, "Negative")):
        row = rows.loc[name, "shared_calibration"]
        assert row.OverlapWorks == 10 and row.ReusedRatings == 60
        assert row.Estimate == pytest.approx(known.Estimate)
        assert rows.loc[(name, "conditional"), "SE"] == pytest.approx(known.SE)
        assert sign * row.SharedCrossTerm > 0
        assert row.SE**2 == pytest.approx(row.CalibrationVariance + row.ReceivingVariance + row.SharedCrossTerm)
    monkeypatch.setattr(engine, "mfrm_estimate", lambda *a, **k: pytest.fail("Unexpected refit"))
    path = tmp_path / "shared.mfrm"
    analysis.save(path, include_extra_data=True)
    loaded = mfrmpy.load_project(path)
    pd.testing.assert_frame_equal(loaded.tables(title)[0][1], table)
    del loaded["anchor_sensitivity"]["rating_id_occasion"]
    loaded["content_fingerprint"] = project.content_fingerprint(loaded)
    loaded.save(tmp_path / "legacy.mfrm", include_extra_data=True)
    legacy = mfrmpy.load_project(tmp_path / "legacy.mfrm")
    _, displayed, note = legacy.tables(title)[0]
    assert displayed.ReusedRatings.isna().all() and "did not check occasions" in note
    pd.testing.assert_frame_equal(displayed.drop(columns="ReusedRatings"), table.drop(columns="ReusedRatings"))
    assert legacy["anchor_sensitivity"]["scenarios"][-1]["calibration"]["source"]["reused_ratings"] == 60


def test_annual_mode_confounding_is_withheld(annual, tmp_path):
    base, _, scenario, args, _, settings = annual
    data = base["input_data"].assign(Mode=lambda d: d.RatingYear.map({"A": "live", "B": "video"}))
    fit = mfrmpy.fit(data, outputs="standard", **settings, facets=["WorkYear", "RaterYear", "Mode"],
                        noncenter_facet="RaterYear", positive_facets=["WorkYear"])
    previous_only = [item for item in scenario["anchors"] if item["Level"].startswith("A-")]
    held = fit.with_anchor_sensitivity(**args, scenarios={"Previous year only": dict(anchors=previous_only)})
    table = held.tables("Anchor sensitivity")[0][1]
    assert table.AssignmentSupport.eq("unsupported").all() and table.Estimate.isna().all()
    path = tmp_path / "confounded.mfrm"
    held.save(path, include_extra_data=True)
    assert "unidentified" in mfrmpy.load_project(path).report(kind="anchor_sensitivity")


def test_native_levels_recover_contrast_and_fixed_anchor_uncertainty(annual):
    entry = annual[4]["anchor_sensitivity"]
    for scenario in entry["scenarios"]:
        info = scenario["level_estimates"]
        labels = info["labels"]
        w = np.zeros(len(labels))
        w[labels.index("B-R3")], w[labels.index("A-R3")] = 1, -1
        assert w @ info["estimates"] == pytest.approx(scenario["estimate"])
        for key, se in (("covariance", "se"), ("propagated_covariance", "propagated_se")):
            if info[key] is not None:
                assert w @ np.array(info[key]) @ w == pytest.approx(scenario["interval"][se]**2)
    table = annual[4].tables("Anchor sensitivity levels")[0][1]
    fixed = table.loc[table.Scenario.eq("Previous values") & table.Level.isin(["A-R1", "B-R1", "A-R2", "B-R2"])]
    assert fixed.loc[fixed.Basis.eq("conditional"), "Status"].eq("fixed").all()
    assert fixed.loc[fixed.Basis.eq("conditional"), "SE"].eq(0.).all()
    assert fixed.loc[fixed.Basis.eq("shared_calibration"), "SE"].gt(0.).all()
    info = entry["scenarios"][1]["level_estimates"]
    covariance = np.asarray(info["propagated_covariance"])
    # The same previous-year estimate anchors A-R1 and B-R1, not two independent estimates.
    a, b = info["labels"].index("A-R1"), info["labels"].index("B-R1")
    assert covariance[a, a] == pytest.approx(covariance[a, b])
    assert covariance[b, b] == pytest.approx(covariance[a, b])


def test_native_level_anchor_derivative_matches_refits(annual):
    from mfrmpy._core import anchor_intervals
    base, _, scenario, _, linked, _ = annual
    info = linked["anchor_sensitivity"]["scenarios"][1]["level_estimates"]
    audit = dict(rater="RaterYear", anchors=scenario["anchors"])
    epsilon = .001
    fitted = []
    for direction in (-1, 1):
        anchors = deepcopy(scenario["anchors"])
        anchors[0]["Anchor"] += direction*epsilon
        result = anchor_intervals.fit_with_anchor_origin(base["input_data"], base["fit_settings"], dict(audit, anchors=anchors))
        fitted.append(result["params"]["facets"]["RaterYear"])
    np.testing.assert_allclose((fitted[1]-fitted[0])/(2*epsilon), np.asarray(info["sensitivity"])[:, 0], atol=.001, rtol=0)
    shifted = [dict(a, Anchor=a["Anchor"]+.3) for a in scenario["anchors"]]
    result = anchor_intervals.fit_with_anchor_origin(base["input_data"], base["fit_settings"], dict(audit, anchors=shifted))
    np.testing.assert_allclose(result["params"]["facets"]["RaterYear"], np.array(info["estimates"])+.3, atol=2e-6, rtol=0)


def test_level_evidence_validation_and_legacy_reopen(annual, tmp_path, monkeypatch):
    from mfrmpy._core import engine, anchor_intervals
    linked = annual[4]
    for field in ("estimate", "covariance", "sensitivity", "scores"):
        changed = deepcopy(linked)
        info = changed["anchor_sensitivity"]["scenarios"][1]["level_estimates"]
        if field == "estimate":
            info["estimates"][-1] += .1
        elif field == "covariance":
            info["covariance"][-1][-1] += .1
        elif field == "sensitivity":
            info["sensitivity"][-1][0] += .1
        else:
            next(iter(info["shared"]["calibration"].values()))[-1] += .1
        changed["content_fingerprint"] = project.content_fingerprint(changed)
        with pytest.raises(mfrmpy.ProjectError):
            project.validate_analysis(changed)
    monkeypatch.setattr(engine, "mfrm_estimate", lambda *a, **k: pytest.fail("Refit on reopen"))
    monkeypatch.setattr(anchor_intervals, "intervals", lambda *a, **k: pytest.fail("Interval recalculation on reopen"))
    old = deepcopy(linked)
    for scenario in old["anchor_sensitivity"]["scenarios"]:
        scenario.pop("level_estimates")
    old["content_fingerprint"] = project.content_fingerprint(old)
    path = tmp_path / "old.mfrm"
    old.save(path, include_extra_data=True)
    reopened = mfrmpy.load_project(path)
    table = reopened.tables("Anchor sensitivity levels")[0][1]
    assert table.loc[table.Scenario.eq("No anchors"), "Estimate"].notna().all()
    assert table.loc[table.Scenario.eq("Previous values"), "Estimate"].isna().all()
    assert table.SE.isna().all() and table.Reason.str.contains("not retained").all()
    pd.testing.assert_frame_equal(linked.tables("Anchor sensitivity intervals")[0][1],
                                  reopened.tables("Anchor sensitivity intervals")[0][1])


@pytest.mark.figures
def test_annual_figure_and_bundle_use_retained_intervals(annual, tmp_path, monkeypatch):
    linked = annual[4]
    from mfrmpy._core import engine
    monkeypatch.setattr(engine, "mfrm_estimate", lambda *a, **k: pytest.fail("Refit on drawing"))
    fig = linked.plot("anchor_sensitivity", view="difference")
    table = linked.tables("Anchor sensitivity intervals")[0][1]
    bars = [item for item in fig.axes[0].containers if type(item).__name__ == "ErrorbarContainer"]
    assert len(bars) == len(table) == 3
    for artist, row in zip(bars, table.itertuples(), strict=True):
        assert artist.lines[0].get_xdata()[0] == pytest.approx(row.Estimate)
        np.testing.assert_allclose(artist.lines[2][0].get_segments()[0][:, 0], [row.Lower, row.Upper])
    assert "CoverageQualified=False" in " ".join(fig._mfrm_caption["notes"])
    assert "important difference = 0.5 logits" in " ".join(fig._mfrm_caption["notes"])
    fig.clear()
    path = linked.export(tmp_path / "annual.zip", format="zip", kind="anchor_sensitivity", plots=["anchor_sensitivity"])
    with zipfile.ZipFile(path) as archive:
        assert archive.read("plots/01_anchor_sensitivity.png").startswith(b"\x89PNG")
        assert b"shared_calibration" in archive.read("report.out")
    html = linked.report("html")
    assert "Anchor sensitivity occasion overlap" in html and "shared_calibration" in html


@pytest.mark.figures
def test_annual_assignment_support_and_selected_reports(annual, tmp_path, monkeypatch):
    from mfrmpy._core import engine

    path = tmp_path / "shared.mfrm"
    annual[4].save(path, include_extra_data=True)
    monkeypatch.setattr(engine, "mfrm_estimate", lambda *a, **k: pytest.fail("Refit on drawing"))
    linked = mfrmpy.load_project(path)
    assert "B-R3 − A-R3" in str(linked)
    data = linked["input_data"]
    r3 = data.loc[data.Rater.eq("R3")]
    shared = [frame.groupby("Recording").RatingYear.nunique().eq(2).sum() for frame in (r3, data)]
    assert shared == [4, 6]
    selection = [dict(kind="anchor_sensitivity", view=v) for v in ("support", "difference")]
    overlap, audit = linked.plot(**selection[0]).axes
    assert [bar.get_width() for bar in overlap.patches] == shared
    shown = [label.get_text() for label in audit.texts]
    assert shown.count("60") == 2 and "+0.203" in shown and "-0.703" in shown
    assert "RaterYear" in linked.plot("rater_severity")._mfrm_caption["title"]
    for invalid in (dict(style="halfeye"), dict(levels=["A-R1"]), dict(level="A-R1")):
        with pytest.raises(ValueError):
            linked.plot(**selection[0], **invalid)
    html = linked.report("html", plots=selection)
    assert html.count("<svg") == 2 and "shared works and constraints" in html
    assert "Anchor sensitivity intervals" in html and "Wright map" not in html
    assert "<svg" not in linked.report("html", plots=[])
    assert selection == [dict(kind="anchor_sensitivity", view=v) for v in ("support", "difference")]
    with zipfile.ZipFile(linked.export(tmp_path / "views.zip", format="zip", plots=selection)) as archive:
        records = json.loads(archive.read("manifest.json"))["Files"]
        assert [r["Options"] for r in records if r["File"].endswith(".svg")] == selection


@pytest.mark.figures
def test_colored_forest_default_and_explicit_choices(annual, monkeypatch):
    from mfrmpy._core import engine, anchor_intervals
    monkeypatch.setattr(engine, "mfrm_estimate", lambda *a, **k: pytest.fail("Refit on drawing"))
    monkeypatch.setattr(anchor_intervals, "intervals", lambda *a, **k: pytest.fail("Recalculation on drawing"))
    linked = annual[4]
    fig = linked.plot("anchor_sensitivity")
    table = linked.tables("Anchor sensitivity levels")[0][1]
    assert len(fig.axes) == 2
    assert all("coefficient" in ax.get_xlabel() and not any(line.get_linestyle() == "--" for line in ax.lines) for ax in fig.axes)
    assert "important difference" not in " ".join(fig._mfrm_caption["notes"])
    assert "Interval overlap does not test" in " ".join(" ".join(fig._mfrm_caption["notes"]).split())
    for ax, name in zip(fig.axes, ["No anchors", "Previous values"], strict=True):
        rows = table.loc[table.Scenario.eq(name)].set_index(["Basis", "Level"])
        bars = [item for item in ax.containers if type(item).__name__ == "ErrorbarContainer"]
        expected = [rows.loc[(basis, level)] for basis in rows.index.get_level_values(0).unique() for level in ["B-R3", "A-R3"]]
        for artist, row in zip(bars, expected, strict=True):
            assert artist.lines[0].get_xdata()[0] == pytest.approx(row.Estimate)
            np.testing.assert_allclose(artist.lines[2][0].get_segments()[0][:, 0], [row.Lower, row.Upper])
        assert bars[0].lines[0].get_color() != bars[1].lines[0].get_color()
        assert not any(type(c).__name__ == "FillBetweenPolyCollection" or type(c).__name__ == "PolyCollection" for c in ax.collections)
    fig.clear()
    other = linked.plot("anchor_sensitivity", levels=["A-R1", "A-R3", "B-R3"], style="halfeye")
    assert len(other.axes[0].get_legend().get_texts()) == 3
    assert "normal approximation" in " ".join(other._mfrm_caption["notes"])
    assert any("PolyCollection" in type(c).__name__ for c in other.axes[0].collections)
    other.clear()
    for options in (dict(view="both"), dict(style="posterior"), dict(levels=["absent"]),
                    dict(levels=["A-R3", "A-R3"]), dict(view="difference", levels=["A-R3"])):
        with pytest.raises(ValueError):
            linked.plot("anchor_sensitivity", **options)
    with pytest.raises(ValueError):
        linked.plot("wright", style="halfeye")


def test_formula_and_positive_orientation_recover_shared_severity(annual, tmp_path):
    base, source, scenario, args, linked, settings = annual
    positive = mfrmpy.fit(base["input_data"], **settings, design="WorkYear + RaterYear",
                          noncenter_facet="RaterYear", positive_facets=["WorkYear", "RaterYear"])
    calibration = mfrmpy.fit(source["input_data"], **settings, facets=["Rater"],
                             noncenter_facet="Rater", positive_facets=["Rater"])
    values = dict(zip(calibration["result"]["config"]["facet_levels"]["Rater"],
                      calibration["result"]["params"]["facets"]["Rater"], strict=True))
    mapping = scenario["calibration"]["level_map"]
    anchors = [dict(row, Anchor=values[mapping[row["Level"]]]) for row in scenario["anchors"]]
    spec = dict(anchors=anchors, calibration=dict(scenario["calibration"], analysis=calibration))
    result = positive.with_anchor_sensitivity(**dict(args, difference=[" B-R3 ", " A-R3"]),
                                           scenarios={"Previous values": spec})
    path = tmp_path / "signed.mfrm"
    result.save(path, include_extra_data=True)
    restored = mfrmpy.load_project(path)
    assert restored["fit_settings"]["design"] == "WorkYear + RaterYear"
    assert restored["anchor_sensitivity"]["occasion"] == linked["anchor_sensitivity"]["occasion"]
    assert restored["anchor_sensitivity"]["difference"] == ["B-R3", "A-R3"]
    for title, cols in (("Anchor sensitivity intervals", ["Estimate", "SE", "Lower", "Upper", "SharedCrossTerm"]),
                        ("Anchor sensitivity levels", ["Estimate", "SE"])):
        actual, expected = [x.tables(title)[0][1] for x in (restored, linked)]
        assert actual.Estimate.notna().all() and actual.SE.notna().all()
        if title.endswith("levels"):
            assert actual.FacetSign.eq(1).all() and expected.FacetSign.eq(-1).all()
            expected = expected.assign(Estimate=-expected.Estimate)
        np.testing.assert_allclose(actual[cols], expected[cols], atol=3e-6, rtol=0, equal_nan=True)


def test_dummy_rater_holds_all_contrasts_and_reopens(annual, tmp_path, monkeypatch):
    from mfrmpy._core import basic_analysis
    base, _, _, args, _, settings = annual
    dummy = mfrmpy.fit(base["input_data"], **settings, facets=["WorkYear", "RaterYear"],
                       noncenter_facet="RaterYear", dummy_facets=["RaterYear"], positive_facets=["WorkYear"])
    monkeypatch.setattr(basic_analysis, "run_basic_analysis", lambda *a, **k: pytest.fail("Unexpected refit"))
    result = dummy.with_anchor_sensitivity(**args, scenarios={"Alternate SD": {"population_prior_sd": 1.2}})
    path = tmp_path / "dummy.mfrm"
    result.save(path, include_extra_data=True)
    loaded = mfrmpy.load_project(path)
    main, intervals, levels = [loaded.tables(title)[0][1] for title in
                               ("Anchor sensitivity", "Anchor sensitivity intervals", "Anchor sensitivity levels")]
    assert main.AssignmentSupport.eq("fixed_by_model").all() and main.FitID.isna().all()
    for table in (main, intervals, levels):
        assert table.Estimate.isna().all() and table.Reason.str.contains("at zero").all()
    assert intervals.SE.isna().all() and levels.SE.isna().all()
    assert "fixed_by_model" in loaded.report(kind="anchor_sensitivity")
    _, csv = loaded.export(tmp_path / "csv", format="csv", kind="Anchor sensitivity")
    pd.testing.assert_series_equal(pd.read_csv(csv).AssignmentSupport, main.AssignmentSupport)

    # Older fits retained zeroes as observed estimates, even after a round trip.
    old = deepcopy(loaded)
    entry = old["anchor_sensitivity"]
    for number, row in enumerate(entry["scenarios"]):
        row.update(estimate=0., support="observed", observation_estimable=True, reason="",
                   fit_id=old["analysis_id"] if number == 0 else "prior_scenario_fit")
        info = row["level_estimates"]
        info["estimates"] = [0.] * len(info["labels"])
    old["content_fingerprint"] = project.content_fingerprint(old)
    old.save(path, include_extra_data=True)
    reopened = mfrmpy.load_project(path)
    for title in ("Anchor sensitivity", "Anchor sensitivity levels", "Anchor sensitivity intervals"):
        table = reopened.tables(title)[0][1]
        assert table.Estimate.isna().all() and table.Reason.str.contains("at zero").all()
    assert reopened["content_fingerprint"] == project.content_fingerprint(reopened) == old["content_fingerprint"]
    assert reopened["anchor_sensitivity"]["scenarios"][0]["estimate"] == 0.


def test_fixed_population_sd_checked_before_refits_and_reference_audit(annual, monkeypatch):
    from mfrmpy._core import anchor_sensitivity, basic_analysis
    base, source, scenario, args, _, settings = annual
    estimated_base = mfrmpy.fit(base["input_data"], **settings, facets=["WorkYear", "RaterYear"],
                                noncenter_facet="RaterYear", population_sd="estimate", positive_facets=["WorkYear"])
    estimated_source = mfrmpy.fit(source["input_data"], **settings, facets=["Rater"],
                                  noncenter_facet="Rater", population_sd="estimate")
    monkeypatch.setattr(basic_analysis, "run_basic_analysis", lambda *a, **k: pytest.fail("Unexpected refit"))
    invalid = dict(scenario, calibration=dict(scenario["calibration"], analysis=estimated_source))
    with pytest.raises(ValueError, match="fixed-SD"):
        base.with_anchor_sensitivity(**args, scenarios={"Previous values": invalid})
    monkeypatch.setattr(anchor_sensitivity, "check_rater_contrast", lambda *a, **k: pytest.fail("Unexpected audit"))
    with pytest.raises(ValueError, match="fixed-SD"):
        estimated_base.with_anchor_sensitivity(**args, scenarios={"Previous values": scenario})


def test_selective_level_covariance_export(annual, monkeypatch):
    from mfrmpy._core import anchor_levels, anchor_sensitivity
    linked = annual[4]
    with monkeypatch.context() as patch:
        patch.setattr(anchor_sensitivity, "_interval_rows", lambda *a: pytest.fail("Unselected interval table"))
        levels = linked.tables("Anchor sensitivity levels")[0][1]
    for _, group in levels.groupby(["Scenario", "Basis"]):
        assert group.LevelOrder.notna().tolist() == group.JointCovariance.notna().tolist() == [True] + [False]*(len(group)-1)
        assert json.loads(group.LevelOrder.iloc[0]) == group.Level.tolist()
        np.testing.assert_allclose(np.diag(json.loads(group.JointCovariance.iloc[0])), group.SE**2, atol=1e-12)
    monkeypatch.setattr(anchor_levels, "table", lambda *a, **k: pytest.fail("Unselected level table"))
    intervals = linked.tables("Anchor sensitivity intervals")[0][1]
    assert len(intervals) == 3


def test_session_time_columns_survive_public_fit_and_archive(annual, tmp_path):
    from datetime import timedelta, timezone
    base, _, _, _, _, settings = annual
    data = base["input_data"].copy()
    instants = pd.date_range("2024-11-03 05:30:00.000000001", periods=len(data),
                             freq="min", tz="UTC").as_unit("ns")
    data["Clock"] = instants.tz_convert("America/New_York")
    data["UTC"] = instants
    data["Local"] = instants.tz_convert("Asia/Tokyo").as_unit("us")
    data["Offset"] = instants.tz_convert(timezone(timedelta(hours=5, minutes=30), "IST"))
    data["NamedOffset"] = instants.tz_convert(timezone(timedelta(hours=9), "UTC"))
    data["Elapsed"] = instants - instants[0] + pd.Timedelta(1, unit="ns")
    data.loc[0, ["Clock", "Elapsed"]] = pd.NaT
    data["Window"] = pd.cut(data.Elapsed, bins=pd.to_timedelta([-1, 30, 60, len(data)], unit="min").as_unit("ns"), right=False)
    data["ClockWindow"] = pd.cut(data.Clock, bins=data.Clock.dropna().iloc[::25].tolist())
    data["BandEdges"] = pd.arrays.IntervalArray.from_breaks(range(len(data)+1), closed="both")
    fit = mfrmpy.fit(data, **settings, facets=["WorkYear", "RaterYear"], noncenter_facet="RaterYear")
    path = tmp_path / "session.mfrm"
    fit.save(path, include_extra_data=True)
    restored = mfrmpy.load_project(path)
    pd.testing.assert_frame_equal(restored["input_data"], data)
    assert restored["content_fingerprint"] == fit["content_fingerprint"]
