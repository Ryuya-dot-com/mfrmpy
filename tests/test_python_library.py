"""Installed public workflows; runnable independently of the application checkout."""
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import mfrmpy


def ratings():
    return pd.DataFrame([
        dict(Person=f"{p:03d}", Rater=f"R{r}", Task=f"T{t}", Score=(p + 2*r + t) % 3)
        for p in range(30) for r in range(3) for t in range(2)
    ])


def settings(model="RSM", method="JMLE"):
    return dict(person_col="Person", facet_cols=["Rater", "Task"], score_col="Score",
                rating_min=0, rating_max=2, model=model, method=method,
                step_facet="Task" if model == "PCM" else None,
                quad_points=61 if method == "MML" else 15, maxit=100)


def test_fixed_sd_pair_and_named_requests_keep_the_original_output(tmp_path):
    pair = dict(facet="Rater", difference=["R1", "R0"])
    named = dict(facet="Rater", contrasts={"R1-R0": {"R1": 1, "R0": -1}})
    fit = mfrmpy.fit(ratings(), outputs="standard", **settings(method="MML"), interval_requests=[pair])
    combined = fit.diagnose(outputs=[], interval_requests=[named])
    original, contrast = [f for _, f, _ in combined.tables("intervals")]
    pd.testing.assert_frame_equal(original, fit.tables("intervals")[0][1])
    assert contrast.Status.item() == "provided"
    assert original.iloc[-1].SE == pytest.approx(contrast.SE.item(), abs=.0005)
    assert original.iloc[-1].Interval == contrast.Interval.item()
    manifest, first, second = combined.export(tmp_path, format="csv", kind="intervals")
    assert first != second and len(pd.read_csv(manifest)) == 2
    assert pd.read_csv(second).Target.item() == "R1-R0"


def test_agreement_distinguishes_context_ids_containing_separator():
    ordinary = ratings()
    renamed = ordinary.assign(
        Person=ordinary.Person.replace({"000": "P|X", "001": "P"}),
        Task=ordinary.Task.replace({"T0": "Y", "T1": "X|Y"}),
    )
    # (P|X, Y) and (P, X|Y) have the same delimiter-joined label.
    outputs = []
    for data in (ordinary, renamed):
        analysis = mfrmpy.fit(data, outputs="standard", **settings())
        (_, summary, _), (_, pairs, _) = analysis.tables("agreement")
        summary = summary.loc[summary.Facet.eq("Rater")].reset_index(drop=True)
        assert summary.loc[0, "PairableUnits"] == 60
        assert summary.loc[0, "ComparedPairs"] == 180
        assert pairs.SharedContexts.eq(60).all()
        outputs.append((summary, pairs))
    for before, after in zip(*outputs, strict=True):
        pd.testing.assert_frame_equal(before, after)


@pytest.mark.installed
def test_import_keeps_ui_and_plotting_optional(tmp_path):
    # Isolated Python cannot accidentally import modules from the checkout.
    script = """
import importlib.abc, sys
class NoUI(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'streamlit', 'streamlit_app', 'tkinter', 'matplotlib', 'plotly'}:
            raise AssertionError('Core imported optional UI: ' + fullname)
sys.meta_path.insert(0, NoUI())
import mfrmpy
from importlib.metadata import version
assert mfrmpy.__version__ == version('mfrmpy')
data = mfrmpy.load_example()
chk = mfrmpy.check_design(data, person='Person', facets=['Rater', 'Task', 'Criterion'],
                          score='Score', rating_min=data['Score'].min(), rating_max=data['Score'].max())
assert chk['ok']
analysis = mfrmpy.fit(data, outputs="standard", person='Person', facets=['Rater', 'Task', 'Criterion'],
                         score='Score', rating_min=data['Score'].min(), rating_max=data['Score'].max())
assert analysis.tables()
assert len(analysis.tables('measures')) == 1
assert not analysis.summary().empty
"""
    subprocess.run([sys.executable, "-I", "-c", script], cwd=tmp_path, check=True)


def test_example_is_bundled_and_not_shared_mutable_state():
    data = mfrmpy.load_example()
    assert set(data) == {"Person", "Rater", "Task", "Criterion", "Score"}
    assert not data.empty and data.Score.between(0, 5).all()
    data.iloc[0, data.columns.get_loc("Score")] = -100
    assert mfrmpy.load_example().Score.between(0, 5).all()


@pytest.mark.parametrize("key", ["Facet", "Level"])
def test_unidentified_measure_rows_are_withheld_with_a_reason(key):
    from mfrmpy._core.reporting_facts import publication_measure_table

    raw = pd.DataFrame({"Facet": ["Task"], "Level": ["T1"], "Estimate": [4.]})
    for source in (raw.drop(columns=key), raw.assign(**{key: [None]}), raw.assign(**{key: [" "]})):
        table, note = publication_measure_table({}, {"measures": source}, fit_note="")
        assert table.empty and f"{key} identifiers are missing" in note


@pytest.fixture(scope="module", params=[("RSM", "JMLE"), ("PCM", "JMLE"),
                                       ("RSM", "MML"), ("PCM", "MML")])
def fitted(request):
    model, method = request.param
    return mfrmpy.fit(ratings(), outputs="standard", **settings(model, method),
        bias_requests=[dict(facet_a="Rater", facet_b="Task", omit_extreme=False)],
        interval_requests=[dict(facet="Rater", difference=["R0", "R2"], level=.9)]
            if method == "MML" else None)


def forbid_refit(monkeypatch):
    from mfrmpy._core import engine, bias_analysis, generalizability, structural_intervals, joint_interaction
    def forbidden(*args, **kwargs):
        pytest.fail("Reading retained public results must not refit")
    for module, names in (
        (engine, ["mfrm_estimate", "mfrm_diagnostics"]),
        (bias_analysis, ["estimate_bias_interaction"]),
        (generalizability, ["compute_generalizability_from_data"]),
        (structural_intervals, ["compute_structural_intervals"]),
        (joint_interaction, ["fit_joint_interaction"]),
    ):
        for name in names:
            monkeypatch.setattr(module, name, forbidden)


def test_anchor_sensitivity_retains_constraints_and_holds(tmp_path, monkeypatch):
    import json

    from mfrmpy._core import project

    data = ratings()
    opts = settings(method="MML")
    fit = mfrmpy.fit(data, outputs="standard", **opts)
    fixed = [dict(Facet="Rater", Level=level, Anchor=value, Source=f"Reference {level}")
             for level, value in (("R0", -.6), ("R1", .2))]
    group = [dict(Facet="Rater", Level=level, Group="panel", GroupValue=-.2, Source="Panel calibration")
             for level in ("R0", "R1")]
    scenarios = {
        "Two fixed": dict(anchors=fixed),
        "Remove R0": dict(anchors=fixed[1:]),
        "Panel mean": dict(group_anchors=group),
        "Fix the contrast": dict(anchors=[fixed[0], dict(fixed[1], Level="R2")]),
    }
    args = dict(rater="Rater", difference=("R2", "R0"))
    analysis = fit.with_anchor_sensitivity(**args, scenarios=scenarios)
    assert fit.tables("anchor_sensitivity") == []
    before = analysis.tables("anchor_sensitivity")
    points = before[0][1].set_index("Scenario")
    assert points.AssignmentSupport.to_list() == ["observed"]*4 + ["fixed_by_anchors"]
    assert points.loc["Fix the contrast", "Reason"] and pd.isna(points.loc["Fix the contrast", "Estimate"])
    assert points.ObservationEstimable.all()
    assert not points.SupportsFormalInference.any()
    assert np.isfinite(points.iloc[:4].Estimate).all()
    assert points.loc["Two fixed", "ChangeFromNoAnchors"] == pytest.approx(
        points.loc["Two fixed", "Estimate"] - points.loc["No anchors", "Estimate"]
    )
    constraints = before[1][1]
    mean = constraints.loc[constraints.Kind.eq("group_mean")].iloc[0]
    assert constraints.Kind.eq("group_mean").sum() == 1
    assert json.loads(mean.Levels) == ["R0", "R1"] and mean.Value == -.2
    assert mean.Source == "Panel calibration" and mean.FacetSign == -1
    assert before[2][1].SharedWorks.item() == 30

    # Keep the observed overlap, but confound the task with the target rater.
    confounded = data.loc[data.Task.eq(np.where(data.Rater.eq("R2"), "T1", "T0"))]
    compare = mfrmpy.fit(confounded, outputs="standard", **opts)
    forbid_refit(monkeypatch)
    held = compare.with_anchor_sensitivity(**args, scenarios={"Partial": dict(anchors=fixed[:1])})
    status = held.tables("anchor_sensitivity")[0][1]
    assert status.AssignmentSupport.eq("unsupported").all()
    assert status.Estimate.isna().all() and status.Reason.str.contains("unidentified").all()

    path = tmp_path / "anchor-sensitivity.mfrm"
    analysis.save(path)
    restored = mfrmpy.load_project(path)
    for (title, frame, note), (saved_title, saved_frame, saved_note) in zip(
        before, restored.tables("anchor_sensitivity"), strict=True
    ):
        assert (title, note) == (saved_title, saved_note)
        pd.testing.assert_frame_equal(frame, saved_frame)
    manifest = restored.export(tmp_path / "csv", format="csv")[0]
    entries = pd.read_csv(manifest).set_index("Title")
    assert entries.loc["Anchor sensitivity", "Rows"] == len(points)
    csv = pd.read_csv(manifest.parent / entries.loc["Anchor sensitivity constraints", "File"])
    assert csv.loc[csv.Kind.eq("group_mean"), "Source"].item() == mean.Source
    record = restored["anchor_sensitivity"]
    changed = mfrmpy.Analysis(restored, anchor_sensitivity=dict(record, analysis_id="another fit"))
    changed["content_fingerprint"] = project.content_fingerprint(changed)
    with pytest.raises(mfrmpy.ProjectError, match="reference calibration"):
        changed.tables("anchor_sensitivity")


def test_omit_whole_group_and_withhold_changes_for_fixed_contrast(monkeypatch):
    fit = mfrmpy.fit(ratings(), outputs="standard", **settings(method="MML"))
    group = [dict(Facet="Rater", Level=r, Group="panel", GroupValue=-.2, Source="Panel")
             for r in ("R0", "R1")]
    fixed = [dict(Facet="Rater", Level=r, Anchor=value, Source="Prior")
             for r, value in (("R2", .2), ("R0", -.6))]
    args = dict(rater="Rater", difference=("R2", "R0"))
    result = fit.with_anchor_sensitivity(**args, scenarios={
        "Mix": dict(anchors=fixed[:1], group_anchors=group, leave_one_out=True),
        "Fixed": dict(anchors=fixed, leave_one_out=True),
    })
    points = result.tables("Anchor sensitivity")[0][1]
    mix = points.loc[points.FullScenario.eq("Mix")]
    assert mix.OmittedAnchor.tolist() == ["R2", "panel"]
    assert mix.OmittedKind.tolist() == ["fixed", "group_mean"]
    assert mix.ChangeFromFull.notna().all()
    _, _, panel_only, fixed_only, *_ = result["anchor_sensitivity"]["scenarios"]
    assert not panel_only["anchors"] and len(panel_only["group_anchors"]) == 2
    assert fixed_only["anchors"] == fixed[:1] and not fixed_only["group_anchors"]
    assert points.loc[points.Scenario.eq("Fixed"), "AssignmentSupport"].item() == "fixed_by_anchors"
    assert points.loc[points.FullScenario.eq("Fixed"), "ChangeFromFull"].isna().all()
    forbid_refit(monkeypatch)
    for option, reason in ((True, "two distinct"), ("yes", "True or False")):
        with pytest.raises(ValueError, match=reason):
            fit.with_anchor_sensitivity(**args, scenarios={
                "One": dict(group_anchors=group, leave_one_out=option)})
    with pytest.raises(ValueError, match="distinct"):
        fit.with_anchor_sensitivity(**args, scenarios={
            "Full": dict(anchors=fixed, leave_one_out=True),
            "Full · omit Rater R2": dict(anchors=fixed[1:])})


def test_anchor_interval_bases_and_sd_persist(tmp_path, monkeypatch):
    reference = mfrmpy.fit(ratings(), outputs="standard", **(settings(method="MML") | dict(quad_points=121, reltol=1e-11)))
    fixed = [dict(Facet="Rater", Level=rater, Anchor=value, Source="Prior calibration")
             for rater, value in (("R0", -.2), ("R1", .1))]
    labels = ["R1", "R0"]  # Caller order can differ from fitted levels.
    covariance = pd.DataFrame([[.02, -.01], [-.01, .03]], index=labels, columns=labels)
    calibration = dict(kind="independent", covariance=covariance, work_ids=["cal1", "cal2"])
    independent = dict(anchors=fixed, calibration=calibration)
    scenarios = {
        "Independent": dict(independent, leave_one_out=True),
        "Zero covariance": dict(independent, calibration=dict(calibration, covariance=0*covariance)),
        "SD 1.5": dict(independent, population_prior_sd=1.5),
        "Unanchored SD 1.5": dict(population_prior_sd=1.5),
        "Known": dict(anchors=fixed, calibration=dict(kind="known")),
        "Overlapping": dict(independent, calibration=dict(calibration, work_ids=["000", "cal2"])),
    }
    kwargs = dict(rater="Rater", difference=("R2", "R0"), intervals=True, important_difference=.5)
    result = reference.with_anchor_sensitivity(**kwargs, scenarios=scenarios)
    title, frame, note = result.tables("Anchor sensitivity intervals")[0]
    points = frame.set_index(["Scenario", "Basis"])
    base = ("Independent", "conditional")
    propagated = ("Independent", "calibration_propagated")
    assert points.loc[base, "SE"] > 0
    assert points.loc[propagated, "Estimate"] == points.loc[base, "Estimate"]
    assert points.loc[propagated, "SE"] > points.loc[base, "SE"]
    for basis in ("conditional", "calibration_propagated"):
        np.testing.assert_allclose(points.loc[("Zero covariance", basis), ["SE", "Lower", "Upper"]].astype(float),
                                   points.loc[base, ["SE", "Lower", "Upper"]].astype(float), atol=1e-12)
    assert points.loc[("Known", "conditional"), "SE"] == pytest.approx(points.loc[base, "SE"])
    assert points.loc[("SD 1.5", "calibration_propagated"), "PersonSD"] == 1.5
    assert points.loc[("SD 1.5", "calibration_propagated"), "SE"] > 0
    assert points.loc[("Unanchored SD 1.5", "no_anchors"), "SE"] > 0
    assert points.loc[("SD 1.5", "conditional"), "Width"] != pytest.approx(points.loc[base, "Width"])
    assert not points["CoverageQualified"].any()
    shared = points.loc[("Overlapping", "calibration_propagated")]
    assert shared.Status == "withheld" and pd.isna(shared.SE) and '000' in shared.OverlapWorkIDs
    assert "share work" in shared.Reason and points.loc[("Overlapping", "conditional"), "SE"] > 0
    levels = result.tables("Anchor sensitivity levels")[0][1].set_index(["Scenario", "Basis", "Level"])
    assert levels.loc[("Known", "conditional", "R0"), "SE"] == 0
    assert levels.loc[("Known", "conditional", "R0"), "Status"] == "fixed"
    assert levels.loc[("Independent", "calibration_propagated", "R0"), "SE"]**2 == pytest.approx(.03)
    assert levels.loc[("Independent", "calibration_propagated", "R1"), "SE"]**2 == pytest.approx(.02)
    for omitted, remaining in (("R0", "R1"), ("R1", "R0")):
        key = (f"Independent · omit Rater {omitted}", "calibration_propagated", remaining)
        assert levels.loc[key, "SE"]**2 == pytest.approx(covariance.at[remaining, remaining])
    assert frame.loc[frame.SE.notna(), "IncludesImportantDifference"].to_list() == [
        low <= .5 <= high for low, high in frame.loc[frame.SE.notna(), ["Lower", "Upper"]].itertuples(index=False)
    ]

    forbid_refit(monkeypatch)
    bad = pd.DataFrame([[1., 2.], [2., 1.]], index=labels, columns=labels)
    with pytest.raises(ValueError, match="positive semidefinite"):
        reference.with_anchor_sensitivity(**kwargs, scenarios={
            "Invalid": dict(independent, calibration=dict(calibration, covariance=bad))
        })
    path = tmp_path / "independent.mfrm"
    result.save(path)
    restored = mfrmpy.load_project(path)
    other, replayed, other_note = restored.tables(title)[0]
    assert title == other and note == other_note
    pd.testing.assert_frame_equal(frame, replayed)
    manifest = restored.export(tmp_path / "csv", format="csv")[0]
    entries = pd.read_csv(manifest).set_index("Title")
    assert entries.loc[title, "Rows"] == len(frame)


def test_shared_anchor_calibration_links_events_and_reopens(tmp_path, monkeypatch):
    from copy import deepcopy
    from mfrmpy._core import project

    data = ratings()
    data["Event"] = ["event-" + str(i) for i in range(len(data))]
    data["Duplicate"] = "same"
    data["Conflict"] = data.Event
    # Excluded rows and duplicate index labels must not change the fitted event linkage.
    data = pd.concat([data, data.iloc[:1].assign(Score=np.nan)])
    options = settings(method="MML") | dict(quad_points=121, reltol=1e-11)
    target = mfrmpy.fit(data, outputs="standard", **options)
    source_data = data.copy()
    source_data["Conflict"] = list(reversed(data.Event.iloc[:-1])) + [None]
    source_data["Event"] = np.where(source_data.Rater == "R0", source_data.Event, "new-" + source_data.Event)
    source = mfrmpy.fit(source_data.iloc[::-1], outputs="standard", **options)
    result = source["result"]
    values = dict(zip(result["config"]["facet_levels"]["Rater"], result["params"]["facets"]["Rater"], strict=True))
    fixed = [dict(Facet="Rater", Level=k, Anchor=float(values[k]), Source="calibration") for k in ("R1", "R2")]
    kwargs = dict(rater="Rater", difference=("R2", "R0"), intervals=True)
    calibration = dict(kind="shared", analysis=source, rating_id="Event")
    scenario = dict(anchors=fixed, calibration=calibration)
    for field, pattern in (("Duplicate", "uniquely"), ("Conflict", "different work")):
        with pytest.raises(ValueError, match=pattern):
            target.with_anchor_sensitivity(**kwargs, scenarios={
                "shared": dict(scenario, calibration=dict(calibration, rating_id=field))})
    with pytest.raises(ValueError, match="native logit"):
        target.with_anchor_sensitivity(**kwargs, scenarios={
            "shared": dict(scenario, anchors=[dict(fixed[0], Anchor=100.)])})

    other = mfrmpy.fit(source_data.assign(Person="source-" + source_data.Person), outputs="standard", **options)
    coarse = mfrmpy.fit(source_data, outputs="standard", **(options | dict(quad_points=3)))
    coarse_values = dict(zip(coarse["result"]["config"]["facet_levels"]["Rater"],
                             coarse["result"]["params"]["facets"]["Rater"], strict=True))
    covariance = pd.DataFrame(np.eye(2), index=["R1", "R2"], columns=["R1", "R2"])
    analysis = target.with_anchor_sensitivity(**kwargs, scenarios={
        "linked": scenario,
        "disjoint IDs": dict(scenario, calibration=dict(kind="shared", analysis=other)),
        "IDs only": dict(scenario, calibration=dict(kind="shared", work_ids=["000"])),
        "Covariance only": dict(scenario, calibration=dict(kind="shared", work_ids=["000"], covariance=covariance)),
        "Source numerical hold": dict(anchors=[dict(row, Anchor=float(coarse_values[row["Level"]])) for row in fixed],
                                      calibration=dict(kind="shared", analysis=coarse)),
    })
    table = analysis.tables("Anchor sensitivity intervals")[0][1]
    rows = table.set_index(["Scenario", "Basis"])
    linked = rows.loc["linked", "shared_calibration"]
    assert linked.Status == "model_approximation" and not linked.CoverageQualified
    assert linked.ReusedRatings == 60 and linked.CalibrationAnalysisID == source["analysis_id"]
    assert linked.Estimate == rows.loc[("linked", "conditional"), "Estimate"]
    assert linked.SE**2 == pytest.approx(linked.CalibrationVariance + linked.ReceivingVariance + linked.SharedCrossTerm)
    disjoint = rows.loc["disjoint IDs", "shared_calibration"]
    assert disjoint.SharedCrossTerm == 0 and pd.isna(disjoint.ReusedRatings)
    assert rows.loc[("IDs only", "calibration_propagated"), "Status"] == "withheld"
    assert rows.loc[("IDs only", "conditional"), "SE"] > 0
    assert rows.loc[("Covariance only", "calibration_propagated"), "Status"] == "withheld"
    assert "calibration analysis scores" in rows.loc[("Covariance only", "calibration_propagated"), "Reason"]
    assert rows.loc[("Source numerical hold", "conditional"), "SE"] > 0
    assert rows.loc[("Source numerical hold", "shared_calibration"), "Status"] == "withheld"

    forbid_refit(monkeypatch)
    path = tmp_path / "shared.mfrm"
    analysis.save(path, include_extra_data=True)
    replay = mfrmpy.load_project(path)
    pd.testing.assert_frame_equal(replay.tables("Anchor sensitivity intervals")[0][1], table)
    manifest = replay.export(tmp_path / "csv", format="csv")[0]
    files = pd.read_csv(manifest).set_index("Title")
    exported = pd.read_csv(manifest.parent / files.loc["Anchor sensitivity intervals", "File"])
    assert exported.loc[exported.Scenario.eq("linked") & exported.Basis.eq("shared_calibration"), "SE"].item() == pytest.approx(linked.SE)
    broken = deepcopy(replay)
    broken["anchor_sensitivity"]["scenarios"][1]["interval"]["shared"]["cross_term"] += 1
    broken["content_fingerprint"] = project.content_fingerprint(broken)
    with pytest.raises(mfrmpy.ProjectError, match="variance terms"):
        project.validate_analysis(broken)


def test_model_routes_tables_and_zero_refit_roundtrip(fitted, tmp_path, monkeypatch):
    before = fitted.tables()
    forbid_refit(monkeypatch)
    path = tmp_path / "保存.mfrm"
    fitted.save(path)
    restored = mfrmpy.load_project(path)
    assert restored["analysis_id"] == fitted["analysis_id"]
    assert restored["content_fingerprint"] == fitted["content_fingerprint"]
    pd.testing.assert_frame_equal(restored["input_data"], ratings())
    assert restored["input_data"].Person.iloc[0] == "000"
    after = restored.tables()
    assert len(before) == len(after)
    for (title, frame, note), (other_title, other, other_note) in zip(before, after):
        assert (title, note) == (other_title, other_note)
        pd.testing.assert_frame_equal(frame, other)
        if title.startswith("Bias:"):
            assert frame.Use.isin(["screening_only", "withheld"]).all()
            assert frame.SupportsFormalInference.eq(False).all()
            assert {"ObsScore", "ExpScore", "ObsExpAvg", "BiasSize", "SE", "Z", "LR_ChiSq", "LR_Prob", "StatusReason"}.issubset(frame.columns)
        if title.startswith("Specified intervals:"):
            assert frame.Use.eq("Approximate").all()
            assert frame.SupportsFormalInference.eq(False).all()
            assert "Reason" in frame.columns and frame.Reason.eq("").all()
            assert pd.to_numeric(frame.SE).gt(0).all()
            assert "finite-sample" in note
            manifest, exported = restored.export(tmp_path / "csv", format="csv", kind="intervals")
            assert pd.read_csv(exported).Interval.notna().all()
            record = pd.read_csv(manifest).iloc[0]
            assert record.CIEligible and not record.CoverageQualified
    assert {"Step Thresholds", "Separation and Reliability by Facet"}.issubset({title for title, _, _ in after})


@pytest.mark.parametrize("missing_cell", [None, "T0", "T1"])
def test_joint_interaction_and_its_qualified_table(tmp_path, monkeypatch, missing_cell):
    data = ratings()
    if missing_cell:
        data = data.loc[~(data.Rater.eq("R2") & data.Task.eq(missing_cell))].reset_index(drop=True)
    analysis = mfrmpy.fit(data, outputs="standard", **settings(method="MML"),
        joint_settings=dict(facet_a="Rater", facet_b="Task", difference=(("R2", "T0"), ("R0", "T0"))))
    assert analysis["joint_analysis"]["status"] == "computed"
    forbid_refit(monkeypatch)
    path = tmp_path / "joint.mfrm"
    analysis.save(path)
    entries = mfrmpy.load_project(path).tables()
    title, frame, note = next(entry for entry in entries if entry[0].startswith("Joint interaction:"))
    assert not frame.empty and note
    assert "CIEligible" in frame
    assert frame.loc[frame.Target.eq('["R2", "T0"]'), "Ratings"].item() == (0 if missing_cell == "T0" else 30)
    assert frame.loc[frame.Kind.eq("difference"), "Ratings"].isna().all()
    assert "zero-count cell" in note
    assert ("The requested difference includes a cell with no ratings" in note) == (missing_cell == "T0")

    # An old source can still pass the archive content check. It cannot
    # qualify the joint model's estimates under the current implementation.
    from mfrmpy._core import joint_interaction
    implementation = joint_interaction._implementation
    monkeypatch.setattr(joint_interaction, "_implementation",
                        lambda prepared: dict(implementation(prepared), joint_source="other"))
    assert "Joint result withheld" in str(mfrmpy.load_project(path))
    held = mfrmpy.load_project(path).tables("joint")
    assert len(held) == 1 and held[0][1].Use.item() == "Withheld"
    assert "numerical source or runtime changed" in held[0][1].Reason.item()


@pytest.mark.figures
@pytest.mark.parametrize("missing", [False, True])
def test_joint_panels_exclude_contrast_and_reuse_cell_intervals(tmp_path, monkeypatch, missing):
    pytest.importorskip("matplotlib")
    data = ratings()
    if missing:
        data = data.loc[~(data.Rater.eq("R2") & data.Task.eq("T0"))]
    fit = mfrmpy.fit(data, outputs="standard", **settings(method="MML"),
        joint_settings=dict(facet_a="Rater", facet_b="Task", level=.9999, difference=(("R2", "T0"), ("R0", "T0"))))
    fit.save(tmp_path / "joint.mfrm", include_extra_data=True)
    forbid_refit(monkeypatch)
    restored = mfrmpy.load_project(tmp_path / "joint.mfrm")
    assert "positive interaction raises" in str(restored)
    assert "interaction contrast only" in str(restored)
    table = restored.tables("joint")[0][1]
    assert table.Kind.eq("difference").sum() == 1
    rows = table[table.Kind.eq("cell") & table.CIEligible.eq(True)]
    assert len(rows) > 0
    fig = restored.plot("joint", style="halfeye")
    assert fig._suptitle is None and fig._supxlabel is None
    assert len(fig.axes) == ratings().Task.nunique()
    assert len({ax.get_xlim() for ax in fig.axes}) == 1
    from matplotlib.collections import LineCollection, PolyCollection
    bars = [c.get_segments()[0][:, 0] for ax in fig.axes for c in ax.collections if isinstance(c, LineCollection)]
    shapes = [c for ax in fig.axes for c in ax.collections if isinstance(c, PolyCollection)]
    assert len(bars) == len(shapes) == len(rows)
    np.testing.assert_allclose(bars, rows[["Lower", "Upper"]])
    assert all("−" not in t.get_text() for ax in fig.axes for t in ax.get_yticklabels())
    assert "99.99%" in fig._mfrm_caption["notes"][0]
    for plot in (fig, restored.plot("joint", presentation="explained")):
        assert ("no ratings" in plot._mfrm_caption["notes"][0]) == missing
        for ax in plot.axes:
            for tick, bar in zip(ax.get_yticklabels(), ax.containers, strict=True):
                gap = missing and ax.get_title() == "Task · T0" and tick.get_text().startswith("R2")
                assert ("(no ratings)" in tick.get_text()) == gap
                assert bar.lines[0].get_marker() == ("s" if gap else "o")
    with pytest.raises(ValueError):
        restored.plot("joint", view="difference")


@pytest.fixture(scope="module", params=[False, True], ids=["observed", "no_shared_works"])
def group_dff_fit(request):
    import json
    from scipy.special import softmax

    rng = np.random.default_rng(427)
    rows = []
    for school in ("A", "B"):
        for person, ability in enumerate(rng.normal(size=30)):
            raters = [person % 2] if request.param and school == "B" else range(2)
            for task in range(2):
                for rater in raters:
                    label = f"R{rater}"
                    eta = ability + .4*(school == "B") - .4*rater - .3*task - .3*(school == "B")*rater
                    p = softmax(eta*np.arange(5) - np.cumsum([0, -1.2, -.4, .4, 1.2]))
                    rows.append((f"{school}{person}", f"T{task}", label, school, json.dumps([label, school]),
                                 rng.choice(np.arange(1, 6), p=p)))
    data = pd.DataFrame(rows, columns=["Person", "Task", "Rater", "School", "SchoolRater", "Score"])
    analysis = mfrmpy.fit(
        data, outputs="standard", person="Person", facets=["Task", "SchoolRater"], score="Score",
        rating_min=1, rating_max=5, method="MML", noncenter_facet="SchoolRater", quad_points=61, reltol=1e-12,
        interval_requests=[dict(facet="SchoolRater")],
        bias_requests=[dict(facet_a="SchoolRater", facet_b="Task")],
    )
    args = dict(rater="Rater", group="School", difference=("R1", "R0"), group_difference=("B", "A"),
                cell_facet="SchoolRater")
    return analysis, args, request.param


def test_dff_fixed_composite_and_excluded_rating(tmp_path, monkeypatch):
    from mfrmpy._core import project

    data = ratings().assign(School=lambda x: np.where(x.Person.lt("015"), "A", "B"))
    data = mfrmpy.prepare_rater_dff_data(data, rater="Rater", group="School", cell_facet="Cell")
    opts = dict(person="Person", score="Score", facets=["Task", "Cell"], rating_min=0, rating_max=2,
                method="MML", quad_points=61, reltol=1e-11)
    args = dict(rater="Rater", group="School", cell_facet="Cell", difference=("R1", "R0"),
                group_difference=("B", "A"))
    fixed = mfrmpy.fit(data, **opts, dummy_facets=["Cell"])
    data.loc[0, "Cell"] = None  # The rater and school IDs still exist.
    model = mfrmpy.fit(data, **opts, noncenter_facet="Cell")
    forbid_refit(monkeypatch)
    path = tmp_path / "fixed.mfrm"
    fixed.with_rater_dff(**args).save(path)
    saved = mfrmpy.load_project(path)
    row = saved.tables("rater_dff")[0][1].iloc[0]
    assert row.AssignmentSupport == "observed" and row.Status == "withheld"
    assert row[["Estimate", "SE", "Lower", "Upper", "WaldP"]].isna().all()
    assert "fixes the composite facet at zero" in row.Reason and row.Reason in saved.report(kind="rater_dff")
    result = model.with_rater_dff(**args, planned_assignments=data)
    audit = result["rater_dff"]["audit"]
    assert (audit["included_rows"], audit["excluded_rows"]) == (179, 1)
    assert len(audit["plan"]["missing"]) == 1
    counts = result.tables("Group DFF category use")[0][1]
    assert counts.Ratings.sum() == counts.drop_duplicates("Group").GroupRatings.sum() == 179
    # A legacy request counted the excluded row. Keep the fit readable but suppress conflicting tables.
    audit["included_rows"] += 1
    result["content_fingerprint"] = project.content_fingerprint(result)
    (table,) = result.tables("rater_dff")
    assert table[1].AssignmentSupport.item() == "unverified" and table[1].Estimate.isna().all()
    with pytest.raises(ValueError, match="Resupply"):
        result.with_rater_dff(**args)


def test_dff_zero_counts_threshold_and_planned_only_rater(tmp_path, monkeypatch):
    data = ratings().assign(School=lambda x: np.where(x.Person.lt("015"), "A", "B"))
    data = data.loc[(data.School == "A") | (data.Rater == "R0") |
                    ((data.Rater == "R1") & (data.Person == "015"))]
    data = mfrmpy.prepare_rater_dff_data(data, rater="Rater", group="School", cell_facet="Cell")
    args = dict(rater="Rater", group="School", cell_facet="Cell", difference=("R1", "R0"),
                group_difference=("B", "A"))
    fit = mfrmpy.fit(data, person="Person", score="Score", facets=["Task", "Cell"], rating_min=0,
                     rating_max=2, method="MML", noncenter_facet="Cell", quad_points=61)
    forbid_refit(monkeypatch)
    for invalid in (0, -1, True, 2.5):
        with pytest.raises(ValueError, match="min_ratings"):
            fit.with_rater_dff(**args, min_ratings=invalid)
    first = fit.with_rater_dff(**args)
    path = tmp_path / "counts.mfrm"
    fit.with_rater_dff(**args, min_ratings=3).save(path, include_extra_data=True)
    result = mfrmpy.load_project(path)
    pd.testing.assert_frame_equal(first.tables("rater_dff")[0][1], result.tables("rater_dff")[0][1])
    frame = result.tables("Group DFF category use")[0][1]
    assert len(frame) == 2 * 3 * 3 and frame.Ratings.sum() == len(data)
    group = frame.loc[frame.Group.eq("B")].drop_duplicates("Rater").set_index("Rater")
    assert group.RaterRatings.tolist() == [30, 2, 0]
    assert group.RaterWorks.tolist() == [15, 1, 0] and group.SharedWorks.tolist() == [1, 1, 0]
    assert group.CountStatus.tolist() == ["met", "below_min_obs", "no_ratings"]
    assert group.MeetsBothGroups.tolist() == [True, False, False] and frame.MinRatings.eq(3).all()
    assert frame.loc[frame.Rater.eq("R2") & frame.Group.eq("B"), "Ratings"].eq(0).all()
    roster = pd.concat([data, data.iloc[[0]].assign(Rater="R3")], ignore_index=True)
    request = dict(args, difference=("R3", "R0"))
    planned = fit.with_rater_dff(**request, planned_assignments=roster)
    changed = planned.with_rater_dff(**request, min_ratings=2)
    info = changed.tables("Group DFF category use")[0][1]
    assert info.Rater.eq("R3").sum() == 6 and info.loc[info.Rater.eq("R3"), "CountStatus"].eq("no_ratings").all()
    assert changed.tables("rater_dff")[0][1].Status.item() == "withheld"


def test_group_dff_saved_request_tables_and_csv(group_dff_fit, monkeypatch, tmp_path):
    from mfrmpy._core import project

    fit, args, held = group_dff_fit
    forbid_refit(monkeypatch)
    analysis = fit.with_rater_dff(**args)
    assert "rater_dff" not in fit
    before, overlap, categories = [frame for _, frame, _ in analysis.tables("rater_dff")]
    assert overlap.SharedWorks.tolist() == ([0, 30] if held else [30, 30])
    bounds = fit["input_data"].groupby("Person").Score.agg(["min", "max"])
    endpoints = bounds.index[bounds["min"].eq(bounds["max"]) & bounds["min"].isin([1, 5])]
    assert overlap.EndpointWorks.tolist() == [
        0 if held else sum(p.startswith("B") for p in endpoints),
        sum(p.startswith("A") for p in endpoints),
    ]
    # Count the same integer category codes across platform-dependent NumPy integer widths.
    observed = (fit["input_data"].astype({"Score": "int64"}).groupby(["School", "Rater", "Score"])
                .size().rename_axis(["Group", "Rater", "Score"]))
    frequencies = categories.set_index(["Group", "Rater", "Score"]).Ratings.sort_index()
    pd.testing.assert_series_equal(frequencies, observed.reindex(frequencies.index, fill_value=0), check_names=False)
    assert frequencies.sum() == len(fit["input_data"])
    for row in categories.drop_duplicates(["Group", "Rater"]).itertuples():
        group = fit["input_data"].loc[fit["input_data"].School == row.Group]
        works = {r: set(part.Person) for r, part in group.groupby("Rater")}
        others = set().union(*(ids for r, ids in works.items() if r != row.Rater))
        assert (row.GroupRatings, row.GroupWorks) == (len(group), group.Person.nunique())
        assert row.PairSharedWorks == len(works.get("R1", set()) & works.get("R0", set()))
        assert row.RaterRatings == group.Rater.eq(row.Rater).sum()
        assert row.RaterWorks == len(works[row.Rater])
        assert row.SharedWorks == len(works[row.Rater] & others)
    assert (before.RaterFacet.item(), before.GroupFacet.item(), before.WorkColumn.item()) == ("Rater", "School", "Person")
    assert not before.SupportsFormalInference.item() and not before.CoverageQualified.item()
    if held:
        assert before.AssignmentSupport.item() == "common_location_only"
        assert before.Status.item() == "withheld"
        assert before[["Estimate", "SE", "WaldP"]].isna().all().all()
    else:
        assert before.Status.item() == "model_approximation" and before.SE.item() > 0
        inverted = analysis.with_rater_dff(**(args | dict(group_difference=("A", "B"))))
        after = inverted.tables("rater_dff")[0][1].iloc[0]
        np.testing.assert_allclose([after.Estimate, after.SE, after.Lower, after.Upper, after.WaldP],
            [-before.Estimate.item(), before.SE.item(), -before.Upper.item(), -before.Lower.item(), before.WaldP.item()])
        old = mfrmpy.Analysis(fit, interval_analyses=[])
        old["content_fingerprint"] = project.content_fingerprint(old)
        assert "No group contrast interval" in str(old.with_rater_dff(**args))
        point = old.with_rater_dff(**args).tables("rater_dff")[0][1].iloc[0]
        assert point.Status == "point_only" and pd.isna(point.SE)
        assert "No retained information" in point.Reason
        mislabelled = mfrmpy.Analysis(fit, input_data=fit["input_data"].assign(School=fit["input_data"].School.map({"A": "B", "B": "A"})))
        mislabelled["content_fingerprint"] = project.content_fingerprint(mislabelled)
        invalid = mislabelled.with_rater_dff(**args).tables("rater_dff")[0][1].iloc[0]
        assert invalid.Status == "withheld" and "Composite levels disagree" in invalid.Reason
    path = tmp_path / "group-dff.mfrm"
    analysis.save(path)
    loaded = mfrmpy.load_project(path)
    for expected, actual in zip((before, overlap, categories), loaded.tables("rater_dff"), strict=True):
        pd.testing.assert_frame_equal(expected, actual[1])
    manifest = loaded.export(tmp_path / "csv", format="csv")[0]
    records = pd.read_csv(manifest).set_index("Title")
    assert bool(records.loc["Prespecified group DFF contrast", "CIEligible"]) == (not held)
    assert not records.loc["Group DFF category use", "CIEligible"]
    paths = records.File
    category_csv = pd.read_csv(manifest.parent / paths["Group DFF category use"])
    pd.testing.assert_frame_equal(category_csv[categories.columns], categories)
    exported = pd.read_csv(manifest.parent / paths["Prespecified group DFF contrast"], keep_default_na=False)
    assert exported.Status.item() == before.Status.item() and exported.Reason.item() == before.Reason.item()
    if not held:
        assert abs(exported.SE.item() - before.SE.item()) < 1e-12
    text = loaded.report(kind="rater_dff")
    assert "Status: " + before.Status.item() in text
    assert "Reason: " + before.Reason.item() in text
    assert "CoverageQualified: False" in text and "SupportsFormalInference: False" in text
    assert loaded.export(tmp_path / "dff.zip", format="zip", kind="rater_dff", plots=[]).is_file()
    _, bias, note = loaded.tables("bias")[0]
    assert not bias.SupportsFormalInference.any() and "screening" in note.lower()


@pytest.mark.figures
def test_dff_signed_reference_and_interval_selection(group_dff_fit, tmp_path, monkeypatch):
    from mfrmpy._core import project

    fit, args, held = group_dff_fit
    if not held:
        fit = fit.diagnose(outputs=[], interval_requests=[dict(facet="SchoolRater", level=.90)])
    forbid_refit(monkeypatch)
    for options in (dict(important_difference=False), dict(important_difference=np.nan),
                    dict(interval_level=1), dict(interval_level="90%")):
        with pytest.raises(ValueError):
            fit.with_rater_dff(**args, **options)
    result = fit.with_rater_dff(**args, important_difference=-.5, interval_level=.90)
    result.save(tmp_path / "chosen.mfrm")
    result = mfrmpy.load_project(tmp_path / "chosen.mfrm")
    row = result.tables("rater_dff")[0][1].iloc[0]
    assert row.ImportantDifference == -.5 and row.RequestedIntervalLevel == .90
    figure = result.plot("rater_dff", view="difference", style="halfeye")
    ax = figure.axes[0]
    assert "rater_severity" not in result.summary().set_index("Field").Value.AvailablePlots
    with pytest.raises(ValueError, match="facet="):
        result.plot("rater_severity")
    assert result.plot("rater_severity", facet="SchoolRater").axes
    if held:
        assert row.Status == "withheld" and pd.isna(row.IncludesZero) and pd.isna(row.IncludesImportantDifference)
        assert not ax.lines and not ax.collections
    else:
        assert row.CI_Level == .90 and "90% model-based interval" in ax.get_title()
        assert row.IncludesZero == (row.Lower <= 0 <= row.Upper)
        assert row.IncludesImportantDifference == (row.Lower <= -.5 <= row.Upper)
        np.testing.assert_allclose([line.get_xdata()[0] for line in ax.lines if line.get_linestyle() == "--"], [-.5])
        mesh = next(c for c in ax.collections if "PolyCollection" in type(c).__name__)
        x = mesh.get_paths()[0].vertices[:, 0]
        np.testing.assert_allclose([min(x), max(x)], [row.Estimate-3.5*row.SE, row.Estimate+3.5*row.SE])
        for options, reason in (({}, "Multiple"), ({"interval_level": .80}, "80%")):
            other = fit.with_rater_dff(**args, important_difference=-.5, **options).tables("rater_dff")[0][1].iloc[0]
            assert other.Status == "point_only" and reason in other.Reason and pd.isna(other.IncludesImportantDifference)
        reversed_args = args | dict(group_difference=("A", "B"))
        reverse = fit.with_rater_dff(**reversed_args, important_difference=.5, interval_level=.90)
        opposite = reverse.tables("rater_dff")[0][1].iloc[0]
        assert opposite.Estimate == pytest.approx(-row.Estimate)
        assert opposite.IncludesImportantDifference == row.IncludesImportantDifference
    csv = result.export(tmp_path / "dff", format="csv", kind="Prespecified group DFF contrast")[1]
    assert pd.read_csv(csv).ImportantDifference.item() == -.5
    assert "IncludesImportantDifference" in result.report("html", plots=[dict(kind="rater_dff", view="difference")])
    broken = mfrmpy.Analysis(result, rater_dff=dict(result["rater_dff"], interval_level=5))
    broken["content_fingerprint"] = project.content_fingerprint(broken)
    with pytest.raises(mfrmpy.ProjectError, match="interval_level"):
        broken.tables("rater_dff")


@pytest.mark.figures
def test_group_dff_figures_and_html_from_archive(group_dff_fit, monkeypatch, tmp_path):
    pytest.importorskip("matplotlib")
    fit, args, held = group_dff_fit
    data = fit["input_data"]
    planned = data[["Person", "School", "Rater", "Task"]].copy()
    if held:
        planned = pd.concat([planned, pd.DataFrame([dict(Person="B0", School="B", Rater="R1", Task="T0")])],
                            ignore_index=True)
    analysis = fit.with_rater_dff(**args, planned_assignments=planned)
    updated = analysis.with_rater_dff(**args, important_difference=.5)
    assert updated["rater_dff"]["audit"]["plan"] == analysis["rater_dff"]["audit"]["plan"]
    assert "important_difference" not in analysis["rater_dff"]
    path = tmp_path / "plot.mfrm"
    analysis.save(path)
    forbid_refit(monkeypatch)
    restored = mfrmpy.load_project(path)
    _, contrast, note = restored.tables("rater_dff")[0]
    row = contrast.iloc[0]
    figure = restored.plot("rater_dff")
    assert len(figure.axes) == 2
    support = restored.plot("rater_dff", view="support", level="R1")
    pages = [restored.plot("rater_dff", view="support", top_n=1, index=i) for i in range(2)]
    assert [ax.get_text() for page in pages for ax in page.axes[0].get_yticklabels()] == [
        "R0  ·  A", "R0  ·  B", "R1  ·  A", "R1  ·  B"]
    assert pages[0].axes[1].images[0].get_clim() == pages[1].axes[1].images[0].get_clim()
    assert "Page 2 of 2" in pages[1].axes[0].get_title(loc="left")
    for index in (-1, True, 2, 1.5):
        with pytest.raises(ValueError, match="index"):
            restored.plot("rater_dff", view="support", top_n=1, index=index)
    cells = support.axes[1].images[0].get_array()
    panel = support.axes[2]
    assert [bar.get_width() for bar in panel.patches] == ([0, 30] if held else [30, 30])
    assert panel.collections[0].get_offsets()[:, 0].tolist() == ([1, 30] if held else [30, 30])
    for options in (dict(view="support", style="halfeye"), dict(view="levels"), dict(level="R1")):
        with pytest.raises(ValueError):
            restored.plot("rater_dff", **options)
    selection = [dict(kind="rater_dff", view="support", level="R1")]
    chosen = restored.report("html", plots=selection)
    assert chosen.count("<svg") == 1 and "Orange marks" in chosen
    expected = data.loc[data.Rater == "R1"].groupby("School").size()
    np.testing.assert_array_equal(cells.sum(axis=1), expected.to_numpy())
    if held:
        assert "Observed assignments" in figure.axes[0].texts[0].get_text()
        assert not figure.axes[0].containers
    else:
        assert figure.axes[0].containers[0].has_xerr
        assert "95% model-based interval" in figure.axes[0].get_title()
    assert "An interval spanning zero" in note
    assert any(" ".join(text.split()) == note for text in figure._mfrm_caption["notes"])
    report = restored.report("html")
    assert "Prespecified group DFF contrast" in report and "Group DFF shared works" in report
    assert "Group DFF category use" in report and "EndpointWorks" in report
    assert any("at an endpoint" in label.get_text() for label in figure.axes[1].texts)
    assert row.Status in report and row.Reason in report and note in report
    dff = {title: frame for title, frame, _ in restored.tables("rater_dff")}
    assert "Group DFF assignment coverage" in report
    assert dff["Group DFF assignment coverage"].PlannedSupport.all()
    coverage = dff["Group DFF assignment coverage"].set_index("Group")
    assert coverage.RestoringCells.sum() == int(held)
    assert not coverage.InsufficientCells.any() and not coverage.UncheckedCells.any()
    restoration = restored.plot("rater_dff", view="restoration")
    message = restoration.axes[0].texts[0].get_text()
    assert message == ("Yes" if held else "No planned ratings are missing.")
    with pytest.raises(ValueError, match="planned_assignments"):
        fit.with_rater_dff(**args).plot("rater_dff", view="restoration")
    with pytest.raises(ValueError, match="top_n"):
        restored.plot("rater_dff", view="restoration", top_n=0)
    with pytest.raises(ValueError, match="missing planned"):
        restored.plot("rater_dff", view="restoration", level="R7")
    with pytest.raises(ValueError, match="distribution style"):
        restored.plot("rater_dff", view="restoration", style="halfeye")
    gaps = dff["Group DFF assignment discrepancies"]
    if held:
        assert gaps.RestoresContrastOnItsOwn.item()
        assert "RestoresContrastOnItsOwn" in report
    else:
        assert gaps.empty
    manifest = restored.export(tmp_path / "planned-csv", format="csv")[0]
    entries = pd.read_csv(manifest).set_index("Title")
    assert entries.loc["Group DFF assignment discrepancies", "Rows"] == len(gaps)
    assert entries.loc["Prespecified group DFF contrast", "Note"] == note
    contrast_csv = manifest.parent / entries.loc["Prespecified group DFF contrast", "File"]
    assert pd.read_csv(contrast_csv).Note.item() == note


def test_group_dff_missing_assignment_outcomes(group_dff_fit, monkeypatch):
    pytest.importorskip("matplotlib")
    from mfrmpy._core import project, rater_contrast

    fit, args, held = group_dff_fit
    forbid_refit(monkeypatch)
    data = fit["input_data"]
    extra = pd.DataFrame([dict(Person=work, School="B", Rater="R1", Task="T0")
                          for work in ("B-new", "B0")])
    plan = pd.concat([data[extra.columns], extra], ignore_index=True)
    result = fit.with_rater_dff(**args, planned_assignments=plan)
    coverage = result.tables("Group DFF assignment coverage")[0][1].set_index("Group")
    cols = ["RestoringCells", "InsufficientCells", "UncheckedCells"]
    assert coverage.loc["B", cols].tolist() == ([1, 1, 0] if held else [0, 0, 1])
    assert coverage[cols].sum(axis=1).eq(coverage.MissingCells).all()
    opts = dict(kind="rater_dff", view="restoration", level="R1")
    ax = result.plot(**opts).axes[0]
    if held:
        assert [text.get_text() for text in ax.texts] == ["Yes", "No"]
        first = result.plot(**opts, top_n=1).axes[0]
        assert first.texts[0].get_text() == "Yes" and "B0" in first.get_yticklabels()[0].get_text()
        assert "1 of 2 rows shown" in first.get_xlabel()
        second = result.plot(**opts, top_n=1, index=1).axes[0]
        assert second.texts[0].get_text() == "No" and "B-new" in second.get_yticklabels()[0].get_text()
        with pytest.raises(ValueError, match="index"):
            result.plot(**opts, top_n=1, index=2)
        assert "Structural support" in result.report("html", plots=[opts])
        monkeypatch.setattr(rater_contrast, "_restoring_rows", lambda *a: [None, None])
        unknown = fit.with_rater_dff(**args, planned_assignments=plan)
        assert [t.get_text() for t in unknown.plot(**opts).axes[0].texts] == ["?", "?"]
        assert unknown.tables("Group DFF assignment coverage")[0][1].UncheckedCells.sum() == 2
    else:
        assert "already support" in ax.texts[0].get_text()
    result["rater_dff"]["audit"]["plan"]["missing"][0]["restores_contrast"] = "yes"
    result["content_fingerprint"] = project.content_fingerprint(result)
    with pytest.raises(mfrmpy.ProjectError, match="restoration result"):
        result.tables("rater_dff")


@pytest.mark.parametrize("model", ["RSM", "PCM"])
def test_category_design_probabilities_and_severity_contrasts(model, tmp_path, monkeypatch):
    from mfrmpy._core import engine
    from scipy.special import softmax

    rng = np.random.default_rng(436)
    rows = []
    for person, ability in enumerate(rng.normal(size=45)):
        for rater in range(2):
            for task in range(2):
                interaction = .6 if rater == task else -.6
                eta = ability + .2 * rater - .3 * task + interaction
                score = rng.choice([2, 3, 4], p=softmax([0., eta + .4 + .3 * task, 2 * eta]))
                rows.append((person, f"R{rater}", f"T{task}", score))
    data = pd.DataFrame(rows, columns=["Person", "Rater", "Task", "Score"])
    args = settings(model, "MML") | dict(rating_min=2, rating_max=4, noncenter_facet="Task",
                                         reltol=1e-11, positive_facets=["Rater"])
    fit = mfrmpy.fit(data, outputs="standard", **args, joint_settings=dict(facet_a="Rater", facet_b="Task"))
    path = tmp_path / "category-design.mfrm"
    fit.save(path)
    forbid_refit(monkeypatch)
    fit = mfrmpy.load_project(path)
    result = fit["result"]
    cfg = result["config"]
    record = fit["joint_analysis"]["record"]
    dim = record["base_dimension"]
    coords = np.asarray(record["coordinates"])
    joint_params = engine.expand_params(coords[:dim], engine.build_param_sizes(cfg), cfg)
    assert len(coords[dim:]) == 1 and abs(coords[dim]) > .1
    theta = np.log(2)
    for joint in (False, True):
        actual_cells, known_cells, adjacent_logits = {}, {}, {}
        for r in range(2):
            for t in range(2):
                profile = dict(Rater=f"R{r}", Task=f"T{t}")
                out = fit.category_design(levels=profile, theta=theta, joint=joint)
                assert not out["withheld_reason"]
                assert out["population"] == {"mean": 0., "sd": 1.}
                assert out["origins"] == dict(Person="normal_population", Rater="sum_to_zero", Task="free")
                assert out["calibration"] == ("joint" if joint else "baseline")
                cat, terms, A = out["categories"], out["terms"], out["A"]
                np.testing.assert_array_equal(cat.index, [2, 3, 4])
                np.testing.assert_array_equal(cat.B, [0, 1, 2])
                steps = terms.loc[terms.Kind.eq("step")]
                assert steps.ToScore.tolist() == [3, 4]
                assert steps.Level.eq(profile["Task"]).all() if model == "PCM" else steps.Level.isna().all()

                # Use the engine's cumulative step kernel and the native free
                # joint coordinate, independently of the public matrix/term labels.
                p = joint_params if joint else result["params"]
                sign = 1 if r == t else -1
                eta = theta + p["facets"]["Rater"][r] - p["facets"]["Task"][t]
                if joint:
                    eta += sign * coords[dim]
                if model == "RSM":
                    expected = engine.category_prob_rsm(np.array([eta]), np.r_[0., np.cumsum(p["steps"])])[0]
                else:
                    expected = engine.category_prob_pcm(np.array([eta]), engine._build_step_cum_mat(p["steps_mat"]),
                                                        np.array([t]))[0]
                np.testing.assert_allclose(cat.Probability, expected, atol=1e-13, rtol=0)
                np.testing.assert_allclose(softmax(A @ terms.Estimate + cat.B * theta), expected, atol=1e-13, rtol=0)

                # Known coefficients spanning the expanded constraint space.
                # The two adjacent logits imply weights 1, exp(eta+w), exp(2*eta).
                width = np.log(3) if model == "PCM" and t == 1 else theta
                rater_value, task_value = (1 - 2*r) * theta, (1 - 2*t) * theta
                known = [rater_value, task_value]
                effect = sign * theta if joint else 0.
                if joint:
                    known.append(effect)
                    cell_key = (profile["Rater"], profile["Task"])
                    actual_cells[cell_key] = terms.loc[terms.Kind.eq("interaction"), "Estimate"].item()
                    known_cells[cell_key] = effect
                known += [-width, width]
                eta = theta + rater_value - task_value + effect
                weights = np.array([1., np.exp(eta + width), np.exp(2 * eta)])
                np.testing.assert_allclose(softmax(A @ known + cat.B * theta), weights / weights.sum(), atol=1e-14)
                adjacent_logits[r, t] = np.log(cat.Probability.iloc[1] / cat.Probability.iloc[0])
        if joint:
            contrast = mfrmpy.check_rater_contrast(data, person="Person", score="Score", facets=["Rater", "Task"],
                rater="Rater", difference=("R0", "R1"), group="Task", group_difference=("T0", "T1"),
                positive_facets=["Rater"], shared_work_locations=True)
            weights = {(v["rater_level"], v["group_level"]): v["weight"] for v in contrast["contrast_weights"]}
            assert sum(w * known_cells[key] for key, w in weights.items()) == pytest.approx(-4 * theta)
            assert sum(w * actual_cells[key] for key, w in weights.items()) == pytest.approx(
                -(adjacent_logits[0, 0] - adjacent_logits[1, 0] - adjacent_logits[0, 1] + adjacent_logits[1, 1]))


def test_category_design_anchor_origins_and_input_checks():
    anchor = [dict(Facet="Rater", Level="R0", Anchor=.7)]
    group = [dict(Facet="Task", Level=t, Group="tasks", GroupValue=-.2) for t in ["T0", "T1"]]
    fit = mfrmpy.fit(ratings(), outputs="standard", **settings(), anchors=anchor, group_anchors=group)
    profile = dict(Rater="R0", Task="T1")
    out = fit.category_design(levels=profile)
    assert out["population"] is None and out["origins"]["Person"] == "free"
    assert out["origins"]["Rater"] == "absolute_anchor" and out["origins"]["Task"] == "absolute_group_anchor"
    assert out["anchors"] == anchor and out["group_anchors"] == group
    assert out["terms"].Estimate.iloc[0] == pytest.approx(.7)
    for args in (dict(levels={"Task": "T0"}), dict(levels=dict(profile, Task="missing")),
                 dict(levels=profile, theta=np.nan), dict(levels=profile, joint=True)):
        with pytest.raises(ValueError):
            fit.category_design(**args)
    sparse = ratings().assign(Task=lambda d: d.Rater)
    held = mfrmpy.fit(sparse, outputs="standard", **settings()).category_design(levels=dict(Rater="R0", Task="R0"))
    assert held["withheld_reason"] and held["categories"].Probability.isna().all()
    assert held["terms"].Estimate.isna().all() and not held["A"].empty


@pytest.mark.parametrize("two_facets", [False, True])
def test_gd_planning_and_unavailable_design(two_facets, tmp_path, monkeypatch):
    data = pd.DataFrame([
        dict(Person=f"{p:03d}", Rater=f"R{r}", Task=f"T{t}",
             Score=.4*p + .3*r + .2*t + .1*((p+r+t) % 3))
        for p in range(8) for r in range(3) for t in range(2)
    ])
    facets = ["Rater", "Task"] if two_facets else ["Rater"]
    if not two_facets:
        data = data[data.Task.eq("T0")].drop(columns="Task")
    gd_settings = dict(object_facet="Person", random_facets=facets,
                       selected_plan={f: 4 for f in facets}, target_population="Synthetic population")
    analysis = mfrmpy.fit(data, workflow="gd", gd_settings=gd_settings)
    missing = mfrmpy.fit(data.iloc[1:], workflow="gd", gd_settings=gd_settings)
    assert analysis["gd_analysis"]["result"]["available"]
    assert missing["gd_analysis"]["result"]["reason_code"] == "missing_cells"
    forbid_refit(monkeypatch)
    for index, value in enumerate((analysis, missing)):
        path = tmp_path / f"gd-{index}.mfrm"
        value.save(path, include_extra_data=True)
        restored = mfrmpy.load_project(path)
        assert restored["content_fingerprint"] == value["content_fingerprint"]
        assert restored.tables()


def gd_normal_ratings(shape=(12, 6, 5)):
    import itertools
    rng = np.random.default_rng(15)
    y = np.zeros(shape)
    for mask in itertools.product([False, True], repeat=len(shape)):
        if any(mask):
            y += rng.normal(size=tuple(n if v else 1 for n, v in zip(shape, mask)))
    data = pd.DataFrame(list(np.ndindex(shape)), columns=["Person", "Rater", "Task"][:len(shape)])
    return data.assign(Score=y.ravel())


@pytest.mark.parametrize("shape", [(12, 6), (12, 6, 5)])
@pytest.mark.figures
def test_gd_normal_intervals_outputs_and_roundtrip(shape, tmp_path, monkeypatch):
    from mfrmpy._core import gd_intervals
    data = gd_normal_ratings(shape)
    facets = list(data.columns[1:-1])
    settings = dict(object_facet="Person", random_facets=facets,
                    selected_plan={f: 13 for f in facets},
                    coefficient_intervals=dict(method="normal_delta", assumption="normal", confidence=.90))
    analysis = mfrmpy.fit(data, workflow="gd", gd_settings=settings)
    result = analysis["gd_analysis"]["result"]
    transformed = mfrmpy.fit(data.assign(Score=3*data.Score+17).sample(frac=1, random_state=9),
                                workflow="gd", gd_settings=settings)["gd_analysis"]["result"]
    for name in ("G", "Phi"):
        row = result["coefficient_intervals"]["observed"]
        assert row[name+"_lower"] < result["observed_coefficients"][name] < row[name+"_upper"]
        assert row[name+"_interval_status"] == "approximate_normal_delta"
        for suffix in ("SE", "lower", "upper", "width"):
            np.testing.assert_allclose(row[name+"_"+suffix],
                                       transformed["coefficient_intervals"]["observed"][name+"_"+suffix], rtol=1e-10)
    plan = result["selected_plan"]
    grid_row = result["d_study"].loc[result["d_study"][facets[0]].eq(13)].iloc[0]
    for field in gd_intervals.FIELDS:
        assert plan[field] == grid_row[field]
    forbid_refit(monkeypatch)
    path = tmp_path / "normal-intervals.mfrm"
    analysis.save(path)
    restored = mfrmpy.load_project(path)
    pd.testing.assert_frame_equal(restored["gd_analysis"]["result"]["d_study"], result["d_study"])
    observed = restored.tables("gd_observed")[0]
    assert "normal random effects" in observed[2]
    assert "G_lower" in observed[1]
    paths = restored.export(tmp_path / "csv", format="csv")
    assert any("G_lower" in p.read_text() for p in paths[1:])
    assert "normal_delta" in restored.report("html")
    fig = restored.plot("gd")
    assert "pointwise" in " ".join(fig._mfrm_caption["notes"])
    import matplotlib.pyplot as plt
    plt.close(fig)


@pytest.mark.parametrize("shape", [(5, 4), (5, 4, 3)])
def test_gd_covariance_matches_gaussian_quadratic_forms(shape):
    from functools import reduce
    from mfrmpy._core import gd_intervals
    data = gd_normal_ratings(shape)
    analysis = mfrmpy.fit(data, workflow="gd", gd_settings=dict(
        object_facet="Person", random_facets=list(data.columns[1:-1])))
    result = analysis["gd_analysis"]["result"]
    components = result["variance_components"]
    terms, calculated = gd_intervals.component_system(components, result["design"])
    facets = list(result["design"]["levels"])
    covariance_y = np.zeros((len(data), len(data)))
    mean_square_forms = []
    for term, variance, df in zip(terms, components.Variance, components.df):
        kernels = [np.eye(n) if f in term else np.ones((n, n)) for f, n in zip(facets, shape)]
        covariance_y += variance * reduce(np.kron, kernels)
        projections = [(np.eye(n) - np.ones((n, n))/n) if f in term else np.ones((n, n))/n
                       for f, n in zip(facets, shape)]
        mean_square_forms.append(reduce(np.kron, projections) / df)
    # Obtain the ANOVA-to-component map independently from traces of full kernels.
    kernels = [reduce(np.kron, [np.eye(n) if f in term else np.ones((n, n))
                               for f, n in zip(facets, shape)]) for term in terms]
    expected = np.array([[np.trace(q @ kernel) for kernel in kernels] for q in mean_square_forms])
    forms = np.einsum("ij,jkl->ikl", np.linalg.inv(expected), mean_square_forms)
    independent = np.array([[2*np.trace(a @ covariance_y @ b @ covariance_y) for b in forms] for a in forms])
    np.testing.assert_allclose(calculated, independent, atol=2e-12, rtol=2e-12)
    np.testing.assert_allclose(np.linalg.solve(expected, components.MeanSquares), components.RawVariance, atol=2e-12)


def test_gd_interval_boundaries_and_explicit_assumptions():
    from mfrmpy._core import gd_intervals, generalizability
    for request in ({}, {"method": "normal_delta"}, {"method": "bootstrap", "assumption": "normal"},
                    *[dict(method="normal_delta", assumption="normal", confidence=x)
                      for x in (True, 0, 1, np.nan, 1j)]):
        with pytest.raises(ValueError):
            gd_intervals.validate_request(request)
    data = gd_normal_ratings((12, 6))
    settings = dict(object_facet="Person", random_facets=["Rater"],
                    coefficient_intervals=dict(method="normal_delta", assumption="normal"))
    missing = mfrmpy.fit(data.iloc[1:], workflow="gd", gd_settings=settings)
    assert missing["gd_analysis"]["result"]["coefficient_intervals"]["status"] == "design_unavailable"
    result = generalizability.compute_generalizability_from_data(data, object_facet="Person", random_facets=["Rater"])
    vc = result["variance_components"].copy()
    vc.loc[vc.Source.eq("Rater"), ["RawVariance", "Variance"]] = [-1., 0.]
    terms, covariance = gd_intervals.component_system(vc, result["design"])
    row = gd_intervals.coefficient_row(vc, result["design"], terms, covariance, {"Rater": 6}, .95)
    assert row["G_interval_status"] == "approximate_normal_delta"
    assert row["Phi_interval_status"] == "nonpositive_component"
    assert np.isnan(row["Phi_lower"])
    vc.loc[vc.Source.eq("Person"), ["RawVariance", "Variance"]] = 0.
    row = gd_intervals.coefficient_row(vc, result["design"], terms, covariance, {"Rater": 6}, .95)
    assert row["G_interval_status"] == row["Phi_interval_status"] == "boundary_coefficient"
    # Old technical bootstrap endpoints must remain hidden without an explicit new request.
    result["d_study"] = result["d_study"].assign(G_lower=.1, G_upper=.9)
    assert "G_lower" not in generalizability.g_d_study_export_frame(result)


def test_gd_intervals_remain_conditional_on_fixed_composite(tmp_path, monkeypatch):
    data = gd_normal_ratings()
    request = dict(method="normal_delta", assumption="normal")
    settings = dict(object_facet="Person", random_facets=["Rater"], coefficient_intervals=request)
    conditional = mfrmpy.fit(data, workflow="gd", gd_settings=dict(settings,
        fixed_condition=dict(facet="Task", mode="mean", level=None)))
    averaged = data.groupby(["Person", "Rater"], as_index=False).Score.mean()
    direct = mfrmpy.fit(averaged, workflow="gd", gd_settings=settings)
    left = conditional["gd_analysis"]["result"]["coefficient_intervals"]["observed"]
    right = direct["gd_analysis"]["result"]["coefficient_intervals"]["observed"]
    assert left == right
    forbid_refit(monkeypatch)
    path = tmp_path / "fixed-composite.mfrm"
    conditional.save(path)
    restored = mfrmpy.load_project(path)
    assert "Fixed-facet conditioning remains conditional" in restored.tables("gd_observed")[0][2]


def multivariate_ratings(shape=(12, 6, 5)):
    import itertools
    rng = np.random.default_rng(24)
    y = np.zeros((*shape, 3))
    covariance = np.array([[1., .6, -.2], [.6, 1.5, .1], [-.2, .1, .8]])
    for mask in itertools.product([False, True], repeat=len(shape)):
        if any(mask):
            y += rng.multivariate_normal(np.zeros(3), covariance,
                                         size=tuple(n if v else 1 for n, v in zip(shape, mask)))
    data = pd.DataFrame(list(np.ndindex(shape)), columns=["Person", "Rater", "Task"][:len(shape)])
    for i, name in enumerate(("Content", "Language", "Style")):
        data[name] = y[..., i].ravel()
    return data


def multivariate_settings(data):
    return dict(object_facet="Person", random_facets=[f for f in ("Rater", "Task") if f in data],
                score_cols=["Content", "Language", "Style"],
                composite_weights={"Content": .2, "Language": .5, "Style": .3}, n_max_per_facet=2)


@pytest.mark.parametrize("shape", [(12, 6), (12, 6, 5)])
def test_multivariate_gd_matches_scores_and_direct_composite(shape):
    from mfrmpy._core import generalizability as gd
    data = multivariate_ratings(shape)
    cfg = multivariate_settings(data)
    cfg["selected_plan"] = {f: 13 for f in cfg["random_facets"]}
    assert mfrmpy.check_design(data, workflow="gd", gd_settings=cfg)["ok"]
    a = mfrmpy.fit(data, workflow="gd", gd_settings=cfg)
    result = a["gd_analysis"]["result"]
    multi = result["multivariate"]
    composite = sum(data[s]*w for s, w in cfg["composite_weights"].items())
    for kind, target, values in [("score", s, data[s]) for s in cfg["score_cols"]] + [("composite", "Composite", composite)]:
        direct = gd.compute_generalizability_from_data(data.assign(Score=values), object_facet="Person", random_facets=cfg["random_facets"])
        components = multi["variance_components"].loc[lambda x: x.TargetType.eq(kind) & x.Target.eq(target)]
        np.testing.assert_allclose(components.RawVariance, direct["variance_components"].RawVariance, atol=1e-12, rtol=1e-12)
        observed = multi["observed"].loc[lambda x: x.TargetType.eq(kind) & x.Target.eq(target)].iloc[0]
        selected = multi["selected"].loc[lambda x: x.TargetType.eq(kind) & x.Target.eq(target)].iloc[0]
        planned = gd._g_phi_from_variance_components(direct["variance_components"], object_facet="Person", facet_observations=cfg["selected_plan"])
        for key in ("G", "Phi"):
            np.testing.assert_allclose(observed[key], direct["observed_coefficients"][key], atol=1e-12)
            np.testing.assert_allclose(selected[key], planned[key], atol=1e-12)
    assert len(multi["observed"]) == 4
    doubled = dict(cfg, composite_weights={k: 2*v for k,v in cfg["composite_weights"].items()})
    b = mfrmpy.fit(data, workflow="gd", gd_settings=doubled)["gd_analysis"]["result"]
    np.testing.assert_allclose(b["variance_components"].RawVariance, 4*result["variance_components"].RawVariance)
    assert b["observed_coefficients"]["G"] == result["observed_coefficients"]["G"]
    np.testing.assert_allclose(b["selected_plan"]["AbsoluteSEM"], 2*result["selected_plan"]["AbsoluteSEM"])


@pytest.mark.parametrize("shape", [(5, 4), (5, 4, 3)])
def test_multivariate_covariance_full_projection_and_units(shape):
    from functools import reduce
    import itertools
    data = multivariate_ratings(shape)
    cfg = multivariate_settings(data)
    a = mfrmpy.fit(data, workflow="gd", gd_settings=cfg)["gd_analysis"]["result"]
    matrices = a["multivariate"]["covariance_components"]
    subsets = [s for k in range(1, len(shape)+1) for s in itertools.combinations(range(len(shape)),k)]
    kernels = [reduce(np.kron, [np.eye(n) if i in s else np.ones((n,n)) for i,n in enumerate(shape)]) for s in subsets]
    forms = [reduce(np.kron, [(np.eye(n)-np.ones((n,n))/n) if i in s else np.ones((n,n))/n
                             for i,n in enumerate(shape)]) / np.prod([shape[i]-1 for i in s]) for s in subsets]
    expected = np.array([[np.trace(q @ k) for k in kernels] for q in forms])
    y = data[cfg["score_cols"]].to_numpy()
    products = np.array([y.T @ q @ y for q in forms])
    independent = np.linalg.solve(expected, products.reshape(len(subsets), -1)).reshape(len(subsets),3,3)
    np.testing.assert_allclose(np.array(list(matrices.values())), independent, atol=2e-12, rtol=2e-12)
    changed = data.assign(Content=100*data.Content+17, Language=.01*data.Language-5).sample(frac=1, random_state=7)
    cfg2 = dict(cfg, score_cols=list(reversed(cfg["score_cols"])), composite_weights={"Style": .3, "Language": 50., "Content": .002})
    b = mfrmpy.fit(changed, workflow="gd", gd_settings=cfg2)["gd_analysis"]["result"]
    np.testing.assert_allclose(b["variance_components"].RawVariance, a["variance_components"].RawVariance, atol=1e-11, rtol=1e-11)


@pytest.mark.figures
def test_multivariate_outputs_roundtrip_and_boundary_components(tmp_path, monkeypatch):
    data = multivariate_ratings()
    cfg = multivariate_settings(data)
    a = mfrmpy.fit(data, workflow="gd", gd_settings=cfg)
    # Perfect opposite scores cancel in the composite, but signed covariance must survive.
    inverse = data.assign(Language=-data.Content, Style=0.)
    cancel_cfg = dict(cfg, composite_weights={"Content": 1., "Language": 1., "Style": 0.})
    canceled = mfrmpy.fit(inverse, workflow="gd", gd_settings=cancel_cfg)
    result = canceled["gd_analysis"]["result"]
    assert result["multivariate"]["covariance_components"]["Residual"].loc["Content", "Language"] < 0
    assert np.isnan(result["observed_coefficients"]["G"])
    assert result["selected_plan"]["GStatus"] == "undefined_zero_denominator"
    assert not a["gd_analysis"]["result"]["multivariate"]["component_diagnostics"].PositiveSemidefinite.all()
    from mfrmpy._core import multivariate_gd
    forbid_refit(monkeypatch)
    monkeypatch.setattr(multivariate_gd, "study", lambda *a, **k: pytest.fail("must not recompute"))
    for label, original in (("regular", a), ("cancellation", canceled)):
        path = tmp_path / (label+".mfrm")
        original.save(path)
        restored = mfrmpy.load_project(path)
        assert restored["content_fingerprint"] == original["content_fingerprint"]
        assert len(restored.tables("gd")) == 7
        covariance = restored.tables("gd_covariance")[0][1]
        assert len(covariance) == 63
        assert "ComponentPSD" in restored.tables("gd_observed")[0][1]
        paths = restored.export(tmp_path / label, format="csv")
        assert any("Covariance" in p.read_text() for p in paths[1:])
        assert "covariance_components" in restored.report("html")
    import matplotlib.pyplot as plt
    for level in (None, "Content"):
        fig = a.plot("gd", level=level, presentation="explained")
        assert ("Composite" if level is None else "Content") in fig._suptitle.get_text()
        if level is None:
            assert "Content=0.2" in fig._supxlabel.get_text()
            assert "not normalized" in fig._supxlabel.get_text()
        plt.close(fig)
    with pytest.raises(ValueError):
        a.plot("gd", level="not-a-score")
    fig = canceled.plot("gd")
    assert any("zero total variance" in text.get_text() for text in fig.axes[0].texts)
    plt.close(fig)


def test_multivariate_input_support_and_fixed_composite(tmp_path):
    data = multivariate_ratings()
    cfg = multivariate_settings(data)
    assert mfrmpy.check_design(None, workflow="gd", gd_settings=cfg)["reason_code"] == "missing_data"
    alias_cfg = {k:v for k,v in cfg.items() if k not in {"object_facet", "random_facets"}}
    assert mfrmpy.check_design(data, workflow="gd", person="Person", facets=["Rater", "Task"], gd_settings=alias_cfg)["ok"]
    for weights in ({}, {"Content": 1.}, {"Content": 0., "Language": 0., "Style": 0.},
                    *[dict(cfg["composite_weights"], Content=v) for v in (-1., np.nan, True)]):
        with pytest.raises(ValueError):
            mfrmpy.fit(data, workflow="gd", gd_settings=dict(cfg, composite_weights=weights))
    for change in (dict(score_col="Content"), dict(score_cols=["Content", "Content"]),
                   dict(coefficient_intervals=dict(method="normal_delta", assumption="normal"))):
        with pytest.raises(ValueError):
            mfrmpy.fit(data, workflow="gd", gd_settings=dict(cfg, **change))
    bad = data.copy(); bad.loc[0, "Style"] = np.nan
    for frame, reason in ((bad, "invalid_scores"), (data.iloc[:0], "missing_data"), (data.iloc[1:], "missing_cells"),
                          (pd.concat([data,data.iloc[:1]]), "duplicate_cells")):
        assert mfrmpy.check_design(frame, workflow="gd", gd_settings=cfg)["reason_code"] == reason
        unavailable = mfrmpy.fit(frame, workflow="gd", gd_settings=cfg)
        assert unavailable["gd_analysis"]["result"]["reason_code"] == reason
        path = tmp_path / (reason+".mfrm")
        unavailable.save(path, include_extra_data=True)
        assert mfrmpy.load_project(path).tables("gd_metadata")
    fixed_cfg = dict(cfg, random_facets=["Rater"], fixed_condition=dict(facet="Task", mode="mean", level=None))
    conditional = mfrmpy.fit(data, workflow="gd", gd_settings=fixed_cfg)
    averaged = data.groupby(["Person", "Rater"], as_index=False)[cfg["score_cols"]].mean()
    direct = mfrmpy.fit(averaged, workflow="gd", gd_settings=dict(cfg, random_facets=["Rater"]))
    np.testing.assert_allclose(conditional["gd_analysis"]["result"]["variance_components"].RawVariance,
                               direct["gd_analysis"]["result"]["variance_components"].RawVariance)
    path = tmp_path / "fixed.mfrm"; conditional.save(path)
    assert mfrmpy.load_project(path)["gd_analysis"]["settings"]["fixed_condition"]["mode"] == "mean"


def test_multivariate_numeric_range_and_archive_identity():
    from copy import deepcopy
    from mfrmpy._core import project
    data = multivariate_ratings((5,4))
    cfg = multivariate_settings(data)
    huge = dict(cfg, composite_weights={s: 1e308 for s in cfg["score_cols"]})
    unavailable = mfrmpy.fit(data, workflow="gd", gd_settings=huge)
    assert unavailable["gd_analysis"]["result"]["reason_code"] == "invalid_components"
    a = mfrmpy.fit(data, workflow="gd", gd_settings=cfg)
    for change in ("weight", "labels", "missing"):
        altered = deepcopy(a)
        multi = altered["gd_analysis"]["result"]["multivariate"]
        if change == "weight":
            multi["weights"]["Content"] = .1
        elif change == "labels":
            multi["covariance_components"]["Person"].columns = ["Wrong", "Language", "Style"]
        else:
            multi["covariance_components"].pop("Person")
        altered["content_fingerprint"] = project.content_fingerprint(altered)
        with pytest.raises(mfrmpy.ProjectError):
            project.validate_analysis(altered)


@pytest.mark.parametrize("changed", [dict(model="GPCM"), dict(estimate_population_sd=True),
                                     dict(rating_min=0.5), dict(facet_cols=["Unknown"])])
def test_unsupported_or_invalid_requests_are_rejected_before_estimation(changed, monkeypatch):
    from mfrmpy._core import engine
    def forbidden(*args, **kwargs):
        pytest.fail("Invalid request reached estimation")
    monkeypatch.setattr(engine, "mfrm_estimate", forbidden)
    with pytest.raises(ValueError):
        mfrmpy.fit(ratings(), outputs="standard", **(settings() | changed))


def test_corrupt_project_is_not_accepted(tmp_path):
    path = tmp_path / "bad.mfrm"
    path.write_text("not a project", encoding="utf-8")
    with pytest.raises(mfrmpy.ProjectError):
        mfrmpy.load_project(path)


def test_arrow_backend_fit_and_project_roundtrip(tmp_path, monkeypatch):
    import pyarrow as pa

    data = ratings()
    data.loc[0, "Score"] = np.nan
    expected = mfrmpy.fit(data, outputs="standard", **settings())
    arrow = data.convert_dtypes(dtype_backend="pyarrow")
    # Metadata in the original table also survives, including a valid NaN
    # distinct from a null, and timezone-aware integer nanosecond ticks.
    count = len(arrow)
    for name, array in {
        "Quality": pa.array([np.nan, None] + [0.5] * (count - 2), from_pandas=False),
        "When": pa.array([1, None] + [3] * (count - 2), type=pa.timestamp("ns", tz="Asia/Tokyo")),
        "Used": pa.array([False, None] + [True] * (count - 2)),
    }.items():
        arrow[name] = pd.array(array, dtype=pd.ArrowDtype(array.type))
    arrow.index = pd.Index(range(count), dtype="uint64[pyarrow]", name="row")
    assert mfrmpy.check_design(arrow, person="Person", facets=["Rater", "Task"], score="Score")["ok"]
    analysis = mfrmpy.fit(arrow, outputs="standard", **settings())
    forbid_refit(monkeypatch)
    path = tmp_path / "arrow.mfrm"
    analysis.save(path, include_extra_data=True)
    restored = mfrmpy.load_project(path)
    pd.testing.assert_frame_equal(restored["input_data"], arrow)
    values = restored["input_data"]["Quality"].array.__arrow_array__()
    assert values[0].is_valid and np.isnan(values[0].as_py())
    assert not values[1].is_valid
    assert restored["content_fingerprint"] == analysis["content_fingerprint"]
    pd.testing.assert_frame_equal(restored.tables("measures")[0][1],
                                  expected.tables("measures")[0][1])


@pytest.mark.parametrize("storage", ["python", "pyarrow"])
@pytest.mark.parametrize("missing", [pd.NA, np.nan], ids=["NA", "NaN"])
def test_project_retains_string_storage_missing_values_and_fingerprints(storage, missing, tmp_path, monkeypatch):
    try:
        dtype = pd.StringDtype(storage=storage, na_value=missing)
    except TypeError:
        if missing is not pd.NA:
            from mfrmpy._core import project
            with pytest.raises(mfrmpy.ProjectError, match="pandas >= 3.0"):
                project._dtype_decode(["string", storage, project._encode(missing)])
            return
        dtype = pd.StringDtype(storage=storage)
    data = ratings().astype({name: dtype for name in ("Person", "Rater", "Task")})
    data["Label"] = pd.Series(["001", None, "nan"] * (len(data) // 3), dtype=dtype)
    data.columns = data.columns.astype(dtype)
    analysis = mfrmpy.fit(data, outputs="standard", **settings())
    forbid_refit(monkeypatch)
    path = tmp_path / "typed-strings.mfrm"
    analysis.save(path, include_extra_data=True)
    restored = mfrmpy.load_project(path)
    assert restored["content_fingerprint"] == analysis["content_fingerprint"]
    assert restored["analysis_id"] == analysis["analysis_id"]
    pd.testing.assert_frame_equal(restored["input_data"], data)
    assert restored["input_data"].Label.dtype.storage == storage
    assert restored["input_data"].Label.iloc[0] == "001"
    assert restored["input_data"].Label.iloc[2] == "nan"
    assert restored.tables()


@pytest.mark.skipif(importlib.util.find_spec("matplotlib") is None, reason="Optional figures extra")
@pytest.mark.figures
def test_optional_figures_and_report_reuse_retained_results(fitted, monkeypatch):
    forbid_refit(monkeypatch)
    for kind in ("wright", "pathway", "category"):
        level = "T0" if fitted["fit_settings"]["model"] == "PCM" else None
        figure = fitted.plot(kind, level=level)
        assert figure.axes
        import io
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", dpi=72)
        assert buffer.getvalue().startswith(b"\x89PNG")
    report = fitted.report("html")
    assert "<html" in report.lower() and "<svg" in report.lower()


def varied_ratings():
    rng = np.random.default_rng(42)
    rows = [
        dict(Person=f"P{p:02d}", Rater=f"R{r}", Task=f"T{t}",
             Score=int(np.clip(np.round(1.0 + 0.08 * (p - 7.5) - 0.3 * (r - 1) - 0.2 * (t - 0.5) + rng.normal(0, 0.7)), 0, 2)))
        for p in range(16) for r in range(3) for t in range(2)
    ]
    df = pd.DataFrame(rows)
    for _, grp in df.groupby("Person"):
        if grp["Score"].nunique() == 1:
            df.loc[grp.index[0], "Score"] = 1
    return df


def test_screening_only_se_intervals_and_four_series_reliability(fitted, tmp_path, monkeypatch):
    entries = {title: (frame, note) for title, frame, note in fitted.tables()}
    measures, m_note = entries["Measures and Fit"]
    assert {"ModelSE", "RealSE", "Lower", "Upper", "Basis", "SEUse", "CIUse", "SupportsFormalInference", "FitStatus", "FitReason"}.issubset(measures.columns)
    assert measures["SEUse"].eq("screening_only").all()
    assert measures["CIUse"].eq("screening_only").all()
    assert measures["SupportsFormalInference"].eq(False).all()
    model_se = pd.to_numeric(measures["ModelSE"], errors="coerce")
    real_se = pd.to_numeric(measures["RealSE"], errors="coerce")
    est = pd.to_numeric(measures["Estimate"], errors="coerce")
    lo = pd.to_numeric(measures["Lower"], errors="coerce")
    hi = pd.to_numeric(measures["Upper"], errors="coerce")
    assert model_se.gt(0).all() and (real_se + 1e-12 >= model_se).all()
    assert (lo < est).all() and (est < hi).all()
    assert "screening_only" in m_note and "SupportsFormalInference = FALSE" in m_note

    # On varied data, all 4 series (Model/Real × Sample/Population) are finite and ordered.
    model_name = fitted["fit_settings"]["model"]
    method_name = fitted["fit_settings"]["method"]
    varied_fit = mfrmpy.fit(varied_ratings(), outputs="standard", **settings(model_name, method_name))
    rel, r_note = dict((t, (f, n)) for t, f, n in varied_fit.tables())["Separation and Reliability by Facet"]
    assert set(zip(rel["SEMode"], rel["DistributionBasis"])) == {
        ("model", "sample"), ("model", "population"),
        ("fit_adjusted", "sample"), ("fit_adjusted", "population"),
    }
    assert len(rel) == 4 * 3  # Person, Rater, Task × 4 series
    assert rel["Use"].eq("screening_only").all()
    assert rel["SupportsFormalInference"].eq(False).all()
    assert "SupportsFormalInference = FALSE" in r_note

    for facet in ("Person", "Rater", "Task"):
        sub = rel.loc[rel["Facet"].eq(facet)].set_index(["SEMode", "DistributionBasis"])
        assert (sub["EstimateAvailable"] == sub["Levels"]).all()
        assert (sub["ExcludedLevels"] == 0).all()
        assert float(sub.loc[("model", "sample"), "SD"]) > float(sub.loc[("model", "population"), "SD"])
        assert float(sub.loc[("fit_adjusted", "sample"), "RMSE"]) >= float(sub.loc[("model", "sample"), "RMSE"])
        assert float(sub.loc[("fit_adjusted", "sample"), "Reliability"]) <= float(sub.loc[("model", "sample"), "Reliability"]) + 1e-6

    forbid_refit(monkeypatch)
    written = varied_fit.export(tmp_path / "csv_out", format="csv")
    assert written[0].name == "00_manifest.csv"
    manifest = pd.read_csv(written[0])
    assert manifest["SupportsFormalInference"].eq(False).all()
    assert len(written) == 1 + len(varied_fit.tables())


def test_audit_size_limit_rank_deficiency_and_non_convergence_are_separated(tmp_path, monkeypatch):
    from copy import deepcopy
    from mfrmpy._core import basic_analysis, output_qualification, project

    # 1) Connected JMLE where dense SVD hit audit_size_limit: unverified dense rank,
    #    keep conditional errors separate and withhold joint facet intervals.
    base = mfrmpy.fit(ratings(), outputs="standard", **settings("RSM", "JMLE"))
    size_limited = deepcopy(base)
    size_limited["result"]["identifiability"]["status"] = "audit_size_limit"
    size_limited["qualification_at_save"] = basic_analysis.qualification_snapshot(size_limited["result"])
    size_limited["content_fingerprint"] = project.content_fingerprint(size_limited)

    # 2) Actually unidentifiable (disconnected subsets without anchors): SEs/intervals withheld.
    disc_data = pd.DataFrame([
        dict(Person=f"P{p}", Rater=f"R{r}", Task="T0" if p < 4 else "T1", Score=(p + r) % 3)
        for p in range(8)
        for r in ((0, 1) if p < 4 else (2, 3))
    ])
    rank_def = mfrmpy.fit(disc_data, outputs="standard", **settings("RSM", "JMLE"))

    # 3) Non-converged (maxit=1): SEs/intervals withheld and reason is non-convergence,
    #    even when audit_size_limit or fixed-SD MML is also active.
    non_conv_jmle = mfrmpy.fit(ratings(), outputs="standard", **(settings("RSM", "JMLE") | {"maxit": 1}))
    non_conv_mml = mfrmpy.fit(ratings(), outputs="standard", **(settings("RSM", "MML") | {"maxit": 1}))

    st_limit = output_qualification.run_qualification_state(size_limited["result"])
    st_rank = output_qualification.run_qualification_state(rank_def["result"])
    st_nc_j = output_qualification.run_qualification_state(non_conv_jmle["result"])
    st_nc_m = output_qualification.run_qualification_state(non_conv_mml["result"])

    assert st_limit["state"] == "audit_size_limit_unverified"
    assert st_limit["formal_hold_reason"] == "stat.jmle.identifiability_audit_size_limit"
    assert st_limit["screening_block_reason"] == ""

    assert st_rank["state"] == "unidentifiable"
    assert st_rank["formal_hold_reason"] == "stat.jmle.eta_rank_deficient"
    assert st_rank["screening_block_reason"] == "stat.jmle.eta_rank_deficient"

    assert st_nc_j["state"] == st_nc_m["state"] == "non_converged"
    assert st_nc_j["formal_hold_reason"] == st_nc_m["formal_hold_reason"] == "stat.estimation.optimizer_termination_unverified"
    assert st_nc_j["screening_block_reason"] == st_nc_m["screening_block_reason"] == "stat.estimation.optimizer_termination_unverified"

    forbid_refit(monkeypatch)
    m_limit = dict((t, f) for t, f, _ in size_limited.tables())["Measures and Fit"]
    persons = m_limit.Facet.eq("Person")
    assert m_limit.loc[persons, "Basis"].eq("Conditional (audit size limit)").all()
    assert m_limit.loc[persons, "SEUse"].eq("screening_only").all()
    assert m_limit.loc[~persons, "Basis"].eq("Withheld").all()
    assert m_limit.loc[~persons, "SEUse"].eq("withheld").all()
    assert m_limit["SupportsFormalInference"].eq(False).all()
    assert m_limit["StatusReason"].eq("stat.jmle.identifiability_audit_size_limit").all()
    assert pd.to_numeric(m_limit.loc[persons, "SE / SD"], errors="coerce").gt(0).all()
    assert m_limit.loc[~persons, "SE / SD"].eq("").all()
    assert m_limit.loc[~persons, "ConditionalSE"].gt(0).all()

    for label, blocked, expected_reason in (
        ("rank_def", rank_def, "stat.jmle.eta_rank_deficient"),
        ("non_conv_jmle", non_conv_jmle, "stat.estimation.optimizer_termination_unverified"),
        ("non_conv_mml", non_conv_mml, "stat.estimation.optimizer_termination_unverified"),
    ):
        tbls = dict((t, f) for t, f, _ in blocked.tables())
        mf = tbls["Measures and Fit"]
        rel = tbls["Separation and Reliability by Facet"]
        assert mf["SEUse"].eq("withheld").all(), label
        assert mf["SupportsFormalInference"].eq(False).all(), label
        assert mf[["SE / SD", "Lower", "Upper"]].eq("").all().all(), label
        assert mf["StatusReason"].eq(expected_reason).all(), label
        assert rel["Use"].eq("withheld").all(), label
        assert rel["StatusReason"].eq(expected_reason).all(), label


@pytest.mark.figures
def test_boundary_exclusion_counts_low_df_fit_guards_and_legacy_reload(tmp_path, monkeypatch):
    from copy import deepcopy
    from mfrmpy._core import project

    data = varied_ratings()
    data.loc[data["Person"].eq("P00"), "Score"] = 0
    data.loc[data["Person"].eq("P15"), "Score"] = 2
    analysis = mfrmpy.fit(data, outputs="standard", **settings("RSM", "JMLE"))

    tbls = {t: f for t, f, _ in analysis.tables()}
    mf = tbls["Measures and Fit"].set_index(["Facet", "Level"])
    for extreme_p in ("P00", "P15"):
        assert mf.loc[("Person", extreme_p), "Basis"] == "No finite JMLE"
        assert mf.loc[("Person", extreme_p), "FitStatus"] == "unavailable_extreme_score"
        assert mf.loc[("Person", extreme_p), ["Estimate", "SE / SD", "InfitMnSq", "InfitZSTD"]].eq("").all()
    fair = tbls["Fair Average Scores"].set_index(["Facet", "Level"])
    for extreme_p in ("P00", "P15"):
        assert fair.loc[("Person", extreme_p), ["FairM", "FairZ"]].isna().all()
        assert fair.loc[("Person", extreme_p), "FairMStatus"] == "withheld_boundary"
    assert fair.loc["Rater", "FairM"].isna().all()
    assert fair.loc["Rater", "FairMStatus"].eq("unavailable_reference").all()
    assert fair.loc["Rater", "FairZ"].notna().all()
    # Rater rows include observations on extreme persons: MnSq stays descriptive while ZSTD is protected.
    assert mf.loc[("Rater", "R0"), "InfitMnSq"] != ""
    assert mf.loc[("Rater", "R0"), "InfitZSTD"] == ""
    assert mf.loc[("Rater", "R0"), "FitStatus"] == "zstd_unavailable_boundary_proxy"
    assert "JMLE optimizer terminal proxies" in mf.loc[("Rater", "R0"), "FitReason"]

    rel = tbls["Separation and Reliability by Facet"]
    person_rel = rel.loc[rel["Facet"].eq("Person")]
    assert len(person_rel) == 4
    assert (person_rel["Levels"] == 16).all()
    assert (person_rel["EstimateAvailable"] == 14).all()
    assert (person_rel["ExcludedLevels"] == 2).all()
    assert person_rel["AggregationTarget"].str.contains("2 extreme boundary excluded").all()
    assert person_rel["Use"].eq("screening_only").all()
    assert pd.to_numeric(person_rel["Reliability"], errors="coerce").between(0.0, 1.0).all()

    # Simulate an older 0.1.0 saved MML archive with withheld status and a pre-guard df < 1 ZSTD = 9.0.
    mml_legacy = deepcopy(mfrmpy.fit(ratings(), outputs="standard", **settings("RSM", "MML")))
    mml_legacy["qualification_at_save"] = {
        "schema": "mfrm_output_qualification_v1",
        "optimizer_terminated": True,
        "calibration_hold_reason": "stat.mml_fixed_sd.numerical_qualification_pending",
        "calibration_hold_message": "Fixed-population-SD MML numerical accuracy and sampling uncertainty remain unqualified.",
    }
    mml_legacy["diagnostics"]["measures"].loc[0, "DF_Infit"] = 0.25
    mml_legacy["diagnostics"]["measures"].loc[0, "DF_Infit_FACETS"] = 0.25
    mml_legacy["diagnostics"]["measures"].loc[0, "InfitZSTD"] = 9.0
    mml_legacy["diagnostics"]["measures"].loc[0, "InfitZSTD_FACETS"] = 9.0
    mml_legacy["diagnostics"]["measures"] = mml_legacy["diagnostics"]["measures"].drop(
        columns=[c for c in ("ModelSE", "RealSE", "FitStatus", "FitReason") if c in mml_legacy["diagnostics"]["measures"].columns]
    )
    mml_legacy["content_fingerprint"] = project.content_fingerprint(mml_legacy)

    archive_path = tmp_path / "legacy_010_mml.mfrm"
    project.save_project(archive_path, mml_legacy, compress=False)
    assert not archive_path.read_bytes().startswith(project.GZIP_MAGIC)

    gz_path = tmp_path / "compressed_020_mml.mfrm"
    mml_legacy.save(gz_path)
    assert gz_path.read_bytes().startswith(project.GZIP_MAGIC)
    assert len(gz_path.read_bytes()) * 3 < len(archive_path.read_bytes())

    forbid_refit(monkeypatch)
    restored = mfrmpy.load_project(archive_path)
    restored_gz = mfrmpy.load_project(gz_path)
    assert restored_gz["content_fingerprint"] == restored["content_fingerprint"]
    assert restored["content_fingerprint"] == mml_legacy["content_fingerprint"]
    assert float(restored["diagnostics"]["measures"].loc[0, "InfitZSTD"]) == 9.0
    assert restored["qualification_at_save"]["calibration_hold_reason"] == "stat.mml_fixed_sd.numerical_qualification_pending"

    re_tables = {t: f for t, f, _ in restored.tables()}
    re_mf = re_tables["Measures and Fit"]
    assert re_mf.loc[0, "InfitZSTD"] == ""
    assert float(re_mf.loc[0, "SavedInfitZSTD"]) == 9.0
    assert re_mf.loc[0, "FitStatus"] == "zstd_unavailable_low_df"
    assert "degrees of freedom are below 1" in re_mf.loc[0, "FitReason"]
    assert re_mf["SEUse"].eq("screening_only").all()
    assert re_mf["SupportsFormalInference"].eq(False).all()
    assert "SavedReasonCode" in re_mf.columns

    csv_files = restored.export(tmp_path / "legacy_csv", format="csv")
    manifest = pd.read_csv(csv_files[0])
    assert manifest["SavedHoldReason"].eq("stat.mml_fixed_sd.numerical_qualification_pending").all()
    measures_csv = pd.read_csv(next(p for p in csv_files if "Measures_and_Fit" in p.name))
    assert pd.isna(measures_csv.loc[0, "InfitZSTD"])
    assert float(measures_csv.loc[0, "SavedInfitZSTD"]) == 9.0

    if importlib.util.find_spec("matplotlib") is not None:
        html_doc = restored.report("html")
        assert "Saved qualification at archive creation (retained)" in html_doc
        assert "SupportsFormalInference=FALSE" in html_doc
        fig = restored.plot("pathway", statistic="InfitZSTD")
        assert fig.axes


@pytest.mark.figures
def test_diagnostic_plots_coordinates_exclusions_and_qualification(monkeypatch):
    pytest.importorskip("matplotlib")
    from copy import deepcopy
    # Exercise the renderer directly for deliberately constructed diagnostic states.
    from mfrmpy._core.desktop_outputs import analysis_figure

    data = varied_ratings()
    an = mfrmpy.fit(
        data, outputs="standard",
        person_col="Person",
        facet_cols=["Rater", "Task"],
        score_col="Score",
        rating_min=0,
        rating_max=2,
        model="RSM",
        method="JMLE",
        compute_pca=True,
        bias_requests=[{"facet_a": "Rater", "facet_b": "Task", "omit_extreme": False}],
    )
    pcm_an = mfrmpy.fit(
        data, outputs="standard",
        person_col="Person",
        facet_cols=["Rater", "Task"],
        score_col="Score",
        rating_min=0,
        rating_max=2,
        model="PCM",
        step_facet="Task",
        method="MML",
        quad_points=15,
        population_prior_sd=1.0,
    )
    forbid_refit(monkeypatch)

    # 1. Expected score & Information curves match independent closed-form Rasch math
    steps = np.asarray(an["result"]["params"]["steps"], dtype=float)
    fig_exp = an.plot("expected")
    eta = fig_exp.axes[0].lines[-1].get_xdata()
    weights = np.exp(np.outer(eta, np.arange(len(steps) + 1)) - np.r_[0.0, np.cumsum(steps)])
    probs = weights / weights.sum(axis=1, keepdims=True)
    ks = np.arange(len(steps) + 1, dtype=float)
    expected_score = probs @ ks
    np.testing.assert_allclose(fig_exp.axes[0].lines[-1].get_ydata(), expected_score, rtol=1e-12)
    assert an.plot("tcc").axes

    fig_info = an.plot("information", presentation="manuscript")
    info_expected = np.maximum((probs * (ks - expected_score[:, None]) ** 2).sum(axis=1), 1e-12)
    sem_expected = 1.0 / np.sqrt(info_expected)
    np.testing.assert_allclose(fig_info.axes[0].lines[0].get_ydata(), info_expected, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(fig_info.axes[1].lines[0].get_ydata(), sem_expected, rtol=1e-11, atol=1e-12)
    assert fig_info.axes[0].get_title() == "Category information"
    assert "SupportsFormalInference=FALSE" in " ".join(fig_info._mfrm_caption["notes"])

    # PCM multi-level overlay when level=None vs single-level when level="T0"
    assert len(pcm_an.plot("step").axes[0].lines) >= 3  # zero ref + 2 Task ladders
    assert len(pcm_an.plot("thresholds", level="T0").axes[0].lines) == 2

    # Disordered steps highlight crossing without mutating archive
    disordered = deepcopy(an)
    disordered["result"]["params"]["steps"] = np.array([0.6, -0.6])
    fig_dis = analysis_figure(disordered, "step")
    assert "disordered" in fig_dis._mfrm_caption["title"].lower()

    # 2. Facet / rater_severity: screening intervals on converged, point-only on rank-deficient, withheld on non-converged
    fig_rater = an.plot("rater_severity")
    assert any(type(c).__name__ == "ErrorbarContainer" for c in fig_rater.axes[0].containers)
    assert "SupportsFormalInference=FALSE" in " ".join(fig_rater._mfrm_caption["notes"])

    rank_def = deepcopy(an)
    rank_def["result"]["identifiability"] = {"status": "eta_rank_deficient"}
    fig_rd = analysis_figure(rank_def, "facet")
    assert not any(type(c).__name__ == "ErrorbarContainer" for c in fig_rd.axes[0].containers)

    non_conv = deepcopy(an)
    non_conv["result"]["opt"].success = False
    fig_nc = analysis_figure(non_conv, "facet")
    assert any("Withheld:" in t.get_text() for t in fig_nc.axes[0].texts)

    # 3. Pathway & Bubble support Outfit / OutfitZSTD and enforce df < 1 ZSTD guard
    default = an.plot("pathway", facet="Rater")
    assert default.axes[0].get_xlabel() == "Infit MnSq"
    points, rows = default._mfrm_hover_points[0]
    np.testing.assert_allclose(points.get_offsets()[:, 0], rows.Infit)
    explicit = an.plot("fit_pathway", facet="Rater", statistic="InfitMnSq")
    np.testing.assert_allclose(points.get_offsets(), explicit._mfrm_hover_points[0][0].get_offsets())
    for stat in ("Infit", "Outfit", "InfitZSTD", "OutfitZSTD"):
        assert an.plot("pathway", statistic=stat).axes
        assert an.plot("bubble", statistic=stat).axes
    assert an.plot("fit_pathway", statistic="Outfit").axes

    low_df = deepcopy(pcm_an)
    low_df["diagnostics"]["measures"].loc[
        low_df["diagnostics"]["measures"]["Facet"].eq("Rater"), ["DF_Outfit", "DF_Outfit_FACETS"]
    ] = 0.4
    fig_bub_low = analysis_figure(low_df, "bubble", facet="Rater", statistic="OutfitZSTD")
    assert any("degrees of freedom < 1" in " ".join(t.get_text().split()) for t in fig_bub_low.axes[0].texts)

    # 4. Fair average coordinates match report_tables
    fig_fair = an.plot("fair_average", facet="Rater")
    r_tbl = an["report_tables"]["Rater"]
    pts = fig_fair._mfrm_hover_points[0][0].get_offsets()
    np.testing.assert_allclose(pts[:, 0], r_tbl["ObservedAverage"].to_numpy(dtype=float))
    np.testing.assert_allclose(pts[:, 1], r_tbl["FairM"].to_numpy(dtype=float))

    # 5. Unexpected, Residual Q-Q (excluding extreme persons), PCA loadings, Bias ranked, and HTML report
    assert an.plot("unexpected").axes
    fig_qq = an.plot("residual_qq")
    qq_df = fig_qq._mfrm_hover_points[0][1]
    ext_persons = set(
        an["result"]["facets"]["person"]
        .loc[an["result"]["facets"]["person"]["ExtremeScorePattern"].fillna(False), "Person"]
        .astype(str)
    )
    assert not (set(qq_df["Person"].astype(str)) & ext_persons)

    # The circle uses the fitted matrix diagonal, including any PD correction.
    pca = an["diagnostics"]["pca"]
    circle = an.plot("pca_loadings", top_n=3)
    ax = circle.axes[0]
    assert ax.get_xlabel().startswith("Dim 1") and ax.get_ylabel().startswith("Dim 2")
    assert circle._suptitle is None and circle._supxlabel is None
    xy = pca["loadings"][["PC1", "PC2"]].div(np.sqrt(np.diag(pca["cor_matrix"])), axis=0)
    expected = xy.loc[xy.pow(2).sum(axis=1).nlargest(3).index]
    labels = {t.get_text(): t.xy for t in ax.texts if t.get_text()}
    assert set(labels) == set(expected.index)
    for key, point in labels.items():
        np.testing.assert_allclose(point, expected.loc[key])
    assert an.plot("pca_loadings", view="circle").axes[0].patches[0].radius == 1
    legacy = deepcopy(an)
    legacy["diagnostics"]["pca"]["loadings"] = pca["loadings"][["PC1"]]
    assert "PC1" in analysis_figure(legacy, "pca_loadings").axes[0].get_xlabel()
    unavailable = analysis_figure(legacy, "pca_loadings", view="circle")
    assert "unavailable" in unavailable.axes[0].texts[0].get_text()
    with pytest.raises(ValueError):
        an.plot("pca_loadings", view="panels")
    with pytest.raises(ValueError):
        an.plot("pca_loadings", top_n=0)
    fig_load = an.plot("pca_loadings", view="pc1")
    assert len(fig_load.axes[0].get_yticklabels()) == len(an["diagnostics"]["pca"]["loadings"])
    assert an.plot("residual_pca").axes

    panels = an.plot("bias")
    assert len(panels.axes) == data.Task.nunique()
    assert len({a.get_xlim() for a in panels.axes}) == 1
    raw = an.tables("bias")[0][1]
    for ax in panels.axes:
        task = ax.get_title().split(" · ")[1]
        rows = raw.loc[(raw["Level B"] == task) & raw.Calculation.eq("Interior solution")]
        got = [line.get_xdata()[0] for line in ax.lines if line.get_marker() == "o"]
        np.testing.assert_allclose(sorted(got), sorted(rows.BiasSize), atol=1e-3)
    with pytest.raises(ValueError):
        an.plot("bias", style="halfeye")
    fig_br = an.plot("bias_ranked", index=0)
    assert fig_br.axes
    report = an.report("html")
    assert "S.E." not in report and "LR Prob." not in report


@pytest.mark.figures
def test_boundary_scenarios_all_ones_category_gaps_disconnected_mml_and_zero_df(tmp_path, monkeypatch):
    import warnings

    def table_map(analysis):
        return {title: (frame, note) for title, frame, note in analysis.tables()}

    # 1) Endpoint constant rater (all-1 on 1..4): JMLE & opposite-endpoint MML withhold unbounded rater without RuntimeWarning.
    ep_rows = [
        dict(
            Person=f"P{p:02d}",
            Rater=r,
            Task=t,
            Score=(1 if r == "R_all1" else 1 + ((p + (0 if r == "R1" else 2) + (0 if t == "T1" else 1)) % 4)),
        )
        for p in range(12) for r in ("R1", "R2", "R_all1") for t in ("T1", "T2")
    ]
    ep_df = pd.DataFrame(ep_rows)
    ep_jmle = mfrmpy.fit(
        ep_df, outputs="standard",
        person_col="Person",
        facet_cols=["Rater", "Task"],
        score_col="Score",
        rating_min=1,
        rating_max=4,
        model="RSM",
        method="JMLE",
        bias_requests=[{"facet_a": "Rater", "facet_b": "Task"}],
    )
    ep_tbls = table_map(ep_jmle)
    ep_mf = ep_tbls["Measures and Fit"][0].set_index(["Facet", "Level"])
    assert ep_mf.loc[("Rater", "R_all1"), "Estimate"] == ""
    assert ep_mf.loc[("Rater", "R_all1"), "InfitMnSq"] == ""
    assert ep_mf.loc[("Rater", "R_all1"), "FitStatus"] == "unavailable_boundary"
    assert int(ep_mf.loc[("Rater", "R_all1"), "ObservedCategories"]) == 1
    assert "SavedEstimate" not in ep_mf
    technical = ep_jmle["diagnostics"]["measures"].set_index(["Facet", "Level"])
    assert np.isfinite(technical.loc[("Rater", "R_all1"), "Estimate"])
    ep_rel = ep_tbls["Separation and Reliability by Facet"][0]
    ep_r_rel = ep_rel.loc[ep_rel["Facet"].eq("Rater")].iloc[0]
    # The centered rater origin moves with the unbounded coefficient.
    assert int(ep_r_rel["EstimateAvailable"]) == 0 and int(ep_r_rel["ExcludedLevels"]) == 3
    assert ep_mf.loc["Rater", "Estimate"].eq("").all()
    assert ep_mf.loc["Task", "Estimate"].ne("").all()

    # Case B: Fixed-SD MML with noncenter_facet="Person" (centered Rater & Task) has a genuinely finite MLE for single endpoint rater.
    ep_mml_case_b = mfrmpy.fit(
        ep_df, outputs="standard",
        person_col="Person",
        facet_cols=["Rater", "Task"],
        score_col="Score",
        rating_min=1,
        rating_max=4,
        model="RSM",
        method="MML", noncenter_facet="Person",
        quad_points=15,
    )
    mb_mf = table_map(ep_mml_case_b)["Measures and Fit"][0].set_index(["Facet", "Level"])
    assert mb_mf.loc[("Rater", "R_all1"), "Estimate"] != ""
    # Finiteness alone does not establish numerical accuracy at GH15.
    assert not ep_mml_case_b["result"]["numerical_review"]["passed"]
    assert mb_mf.loc[("Rater", "R_all1"), "SEUse"] == "withheld"

    # Opposite-endpoint free raters in centered MML (S8) diverge along a sum-preserving recession ray; must hold with zero RuntimeWarning.
    opp_rows = [
        dict(
            Person=f"P{p:02d}",
            Rater=r,
            Task=t,
            Score=(1 if r == "R_min" else 4 if r == "R_max" else 1 + ((p + (0 if t == "T1" else 1)) % 4)),
        )
        for p in range(12) for r in ("R1", "R_min", "R_max") for t in ("T1", "T2")
    ]
    with warnings.catch_warnings(record=True) as caught_warns:
        warnings.simplefilter("always")
        opp_mml = mfrmpy.fit(
            pd.DataFrame(opp_rows), outputs="standard",
            person_col="Person",
            facet_cols=["Rater", "Task"],
            score_col="Score",
            rating_min=1,
            rating_max=4,
            model="RSM",
            method="MML",
            quad_points=15,
            bias_requests=[{"facet_a": "Rater", "facet_b": "Task"}],
            interval_requests=[{"facet": "Rater"}],
            joint_settings={"facet_a": "Rater", "facet_b": "Task"},
        )
    runtime_divs = [w for w in caught_warns if issubclass(w.category, RuntimeWarning) and "divide" in str(w.message).lower()]
    assert not runtime_divs
    opp_tbls = table_map(opp_mml)
    opp_mf = opp_tbls["Measures and Fit"][0].set_index(["Facet", "Level"])
    for r_ext in ("R_min", "R_max"):
        assert opp_mf.loc[("Rater", r_ext), "Estimate"] == ""
        assert opp_mf.loc[("Rater", r_ext), "FitStatus"] == "unavailable_boundary"
    assert opp_mf["SEUse"].ne("screening_only").all()
    assert opp_tbls["Specified intervals: Rater"][0]["Use"].eq("Withheld").all()
    assert opp_tbls["Joint interaction: Rater × Task"][0]["Use"].eq("Withheld").all()
    assert opp_tbls["Bias: Rater × Task"][0]["Use"].eq("Unavailable").all()

    # 2) Interior constant rater (all-1 on 0..3): RSM agreement/G-D notes + PCM step_facet="Rater" hold & partner fit guard.
    int_rows = [
        dict(
            Person=f"P{p:02d}",
            Rater=r,
            Task=t,
            Score=(
                1
                if r == "R_all1"
                else (p // 4) + (1 if (p % 2 == 1 and t == "T2") else 0)
                if r == "R1"
                else min(3, (p // 4) + (1 if t == "T1" else 0) + (1 if p >= 8 else 0))
            ),
        )
        for p in range(12) for r in ("R1", "R2", "R_all1") for t in ("T1", "T2")
    ]
    int_df = pd.DataFrame(int_rows)
    int_rsm = mfrmpy.fit(
        int_df, outputs="standard",
        person_col="Person",
        facet_cols=["Rater", "Task"],
        score_col="Score",
        rating_min=0,
        rating_max=3,
        model="RSM",
        method="JMLE",
        gd_settings={
            "object_facet": "Person",
            "random_facets": ["Rater", "Task"],
            "score_col": "Score",
            "target_population": "Synthetic cohort",
        },
    )
    int_rsm_tbls = table_map(int_rsm)
    rsm_mf, rsm_mf_note = int_rsm_tbls["Measures and Fit"]
    assert int(rsm_mf.set_index(["Facet", "Level"]).loc[("Rater", "R_all1"), "ObservedCategories"]) == 1
    assert "ObservedCategories = 1" in rsm_mf_note
    _, agr_note = int_rsm_tbls["Inter-rater Agreement and Krippendorff's Alpha"]
    assert "zero score variance" in agr_note and "excluded from MeanCorr" in agr_note
    gd_meta = int_rsm_tbls["G/D: metadata"][0].set_index("Field")["Value"].to_dict()
    assert "R_all1" in gd_meta["zero_variance_levels"]
    assert "Zero-variance level(s) detected" in gd_meta["scope"]

    int_pcm = mfrmpy.fit(
        int_df, outputs="standard",
        person_col="Person",
        facet_cols=["Rater", "Task"],
        score_col="Score",
        rating_min=0,
        rating_max=3,
        model="PCM",
        step_facet="Rater",
        method="JMLE",
        bias_requests=[{"facet_a": "Rater", "facet_b": "Task"}],
    )
    pcm_tbls = table_map(int_pcm)
    pcm_mf = pcm_tbls["Measures and Fit"][0].set_index(["Facet", "Level"])
    assert pcm_mf.loc[("Rater", "R_all1"), "Estimate"] == ""
    assert pcm_mf.loc[("Rater", "R_all1"), "FitStatus"] == "unavailable_boundary"
    assert pcm_mf.loc[("Task", "T1"), "OutfitMnSq"] == ""  # Collapsed boundary-proxy rows do not distort Task Outfit
    assert (pcm_mf["StatusReason"] == "stat.category.unsupported_internal_step_contrast").any()
    assert pcm_tbls["Bias: Rater × Task"][0]["Use"].eq("Unavailable").all()

    # 3) Unobserved internal category (score 1 absent on 0..3) & unobserved boundary category (score 3 absent on 0..3).
    gap_df = int_df.copy()
    gap_df["Score"] = gap_df["Score"].replace({1: 2})
    gap_an = mfrmpy.fit(
        gap_df, outputs="standard",
        person_col="Person",
        facet_cols=["Rater", "Task"],
        score_col="Score",
        rating_min=0,
        rating_max=3,
        model="RSM",
        method="MML",
        quad_points=15,
        interval_requests=[{"facet": "Rater"}],
    )
    gap_tbls = table_map(gap_an)
    gap_mf = gap_tbls["Measures and Fit"][0]
    assert gap_mf["SEUse"].ne("screening_only").all()
    assert (gap_mf["StatusReason"] == "stat.category.unsupported_internal_step_contrast").any()
    assert gap_tbls["Specified intervals: Rater"][0]["Use"].eq("Withheld").all()

    b_gap_df = int_df.copy()
    b_gap_df["Score"] = b_gap_df["Score"].replace({3: 2})
    b_gap_an = mfrmpy.fit(
        b_gap_df, outputs="standard",
        person_col="Person",
        facet_cols=["Rater", "Task"],
        score_col="Score",
        rating_min=0,
        rating_max=3,
        model="RSM",
        method="JMLE",
    )
    b_gap_path = tmp_path / "boundary_gap.mfrm"
    b_gap_an.save(b_gap_path)
    forbid_refit(monkeypatch)
    b_gap_re = mfrmpy.load_project(b_gap_path)
    monkeypatch.undo()
    b_re_mf = table_map(b_gap_re)["Measures and Fit"][0]
    assert b_re_mf["SEUse"].ne("screening_only").all()
    assert (b_re_mf["StatusReason"] == "stat.category.unobserved_boundary_category").any()
    if importlib.util.find_spec("matplotlib") is not None:
        fig_step_held = b_gap_re.plot("step")
        assert any("Withheld:" in t.get_text() for t in fig_step_held.axes[0].texts)

    # 4) Disconnected MML cohorts (Cohort A vs Cohort B sharing no persons, raters, or tasks) + JMLE SavedReliability hygiene.
    disc_rows = []
    for cohort, p_off, raters, tasks in ((0, 0, ("R1", "R2"), ("T1", "T2")), (1, 6, ("R3", "R4"), ("T3", "T4"))):
        for p in range(6):
            for r_i, r in enumerate(raters):
                for t_i, t in enumerate(tasks):
                    disc_rows.append(
                        dict(Person=f"P{p_off + p:02d}", Rater=r, Task=t, Score=(p + r_i + t_i + cohort) % 3)
                    )
    disc_df = pd.DataFrame(disc_rows)
    disc_mml = mfrmpy.fit(
        disc_df, outputs="standard",
        person_col="Person",
        facet_cols=["Rater", "Task"],
        score_col="Score",
        rating_min=0,
        rating_max=2,
        model="RSM",
        method="MML",
        quad_points=15,
        bias_requests=[{"facet_a": "Rater", "facet_b": "Task"}],
        interval_requests=[{"facet": "Rater", "difference": ["R1", "R3"]}],
        joint_settings={"facet_a": "Rater", "facet_b": "Task"},
    )
    disc_tbls = table_map(disc_mml)
    disc_mf = disc_tbls["Measures and Fit"][0]
    assert disc_mf["SEUse"].ne("screening_only").all()
    assert (disc_mf["StatusReason"] == "stat.mml.population_assumption_linked").all()
    disc_iv, disc_iv_note = disc_tbls["Specified intervals: Rater"]
    assert disc_iv["Use"].eq("Withheld").all()
    assert "Do not compare unlinked groups" in str(disc_mml)
    assert ("The point estimate is also withheld." in str(disc_mml)) == pd.isna(disc_iv.Estimate.iloc[-1])
    assert "person_facet_connectivity" in disc_iv_note
    assert disc_tbls["Joint interaction: Rater × Task"][0]["Use"].eq("Withheld").all()
    assert disc_tbls["Bias: Rater × Task"][0]["Use"].eq("Unavailable").all()

    disc_jmle = mfrmpy.fit(
        disc_df, outputs="standard",
        person_col="Person",
        facet_cols=["Rater", "Task"],
        score_col="Score",
        rating_min=0,
        rating_max=2,
        model="RSM",
        method="JMLE",
    )
    disc_j_rel = table_map(disc_jmle)["Separation and Reliability by Facet"][0]
    assert disc_j_rel["Use"].eq("withheld").all()
    assert "SavedReliability" not in disc_j_rel.columns

    # 5) Single-observation free JMLE parameter (N = 1) withholds 0-df fit mean squares instead of reporting 0.000.
    one_obs_df = pd.concat(
        [
            varied_ratings(),
            pd.DataFrame([{"Person": "P00", "Rater": "R_single", "Task": "T0", "Score": 1}]),
        ],
        ignore_index=True,
    )
    one_obs_an = mfrmpy.fit(
        one_obs_df, outputs="standard",
        person_col="Person",
        facet_cols=["Rater", "Task"],
        score_col="Score",
        rating_min=0,
        rating_max=2,
        model="RSM",
        method="JMLE",
    )
    one_mf = table_map(one_obs_an)["Measures and Fit"][0].set_index(["Facet", "Level"])
    assert one_mf.loc[("Rater", "R_single"), "InfitMnSq"] == ""
    assert one_mf.loc[("Rater", "R_single"), "OutfitMnSq"] == ""
    assert one_mf.loc[("Rater", "R_single"), "FitStatus"] == "unavailable_zero_df"


@pytest.mark.figures
def test_api_consolidation_check_design_summary_table_kinds_and_aliases(monkeypatch):
    df = ratings()

    # 1) Optimization-free check_design for MFRM and G/D
    forbid_refit(monkeypatch)
    ok_chk = mfrmpy.check_design(
        df,
        person="Person",
        facets=["Rater", "Task"],
        score="Score",
        rating_min=df["Score"].min(),
        rating_max=df["Score"].max(),
    )
    assert ok_chk["ok"] is True
    assert ok_chk["connectivity_ok"] is True
    assert ok_chk["category_support_ok"] is True
    assert ok_chk["nullity"] == 0

    gap_chk = mfrmpy.check_design(
        df,
        person="Person",
        facets=["Rater", "Task"],
        score="Score",
        rating_min=0,
        rating_max=3,
    )
    assert gap_chk["ok"] is False
    assert gap_chk["connectivity_ok"] is True
    assert gap_chk["category_support_ok"] is False
    assert gap_chk["unobserved_boundary_categories"] == [3]

    gd_ok = mfrmpy.check_design(df, workflow="gd", person="Person", facets=["Rater", "Task"], score="Score")
    assert gd_ok["ok"] is True
    gd_bad = mfrmpy.check_design(df.iloc[1:], workflow="gd", person="Person", facets=["Rater", "Task"], score="Score")
    assert gd_bad["ok"] is False and gd_bad["reason_code"] == "missing_cells"
    monkeypatch.undo()

    # 2) Column role aliases + numpy.integer / numpy.bool_ scalars match canonical calls identically
    canonical = mfrmpy.fit(
        df, outputs="standard",
        person_col="Person",
        facet_cols=["Rater", "Task"],
        score_col="Score",
        rating_min=0,
        rating_max=2,
        method="MML",
        quad_points=15,
        maxit=80,
    )
    aliased = mfrmpy.fit(
        df, outputs="standard",
        person="Person",
        facets=["Rater", "Task"],
        score="Score",
        rating_min=df["Score"].min(),
        rating_max=df["Score"].max(),
        method="MML",
        quad_points=np.int64(15),
        maxit=np.int64(80),
        compute_pca=np.bool_(False),
    )
    assert aliased["analysis_id"] == canonical["analysis_id"]
    assert aliased["fit_settings"] == canonical["fit_settings"]

    with pytest.raises(ValueError, match="person or person_col"):
        mfrmpy.fit(df, outputs="standard", person="Person", person_col="Person", facets=["Rater"], score="Score", rating_min=0, rating_max=2)
    with pytest.raises(ValueError):
        mfrmpy.fit(df, outputs="standard", person="Person", facets=["Rater", "Task"], score="Score", rating_min=True, rating_max=2)

    # 3) tables(analysis, kind=...) filtering + summary(analysis) without refitting
    gd_an = mfrmpy.fit(
        df,
        workflow="gd",
        gd_settings={
            "object_facet": "Person",
            "random_facets": ["Rater", "Task"],
            "n_max_per_facet": np.int64(6),
            "selected_plan": {"Rater": np.int64(4), "Task": np.int64(2)},
        },
    )
    forbid_refit(monkeypatch)
    assert [t for t, _, _ in aliased.tables("measures")] == ["Measures and Fit"]
    assert [t for t, _, _ in aliased.tables("estimates")] == ["Measures and Fit"]
    assert [t for t, _, _ in aliased.tables("reliability")] == ["Separation and Reliability by Facet"]
    assert len(aliased.tables("agreement")) == 2
    assert len(aliased.tables("agreement_summary")) == 1
    assert len(aliased.tables("pairwise_agreement")) == 1
    assert [t for t, _, _ in aliased.tables(("design", "categories"))] == [
        "Analysis Design and Retained Ratings",
        "Observed Category Use",
    ]
    assert len(gd_an.tables("gd")) == 5
    assert [t for t, _, _ in gd_an.tables("gd_variance")] == ["G/D: variance_components"]
    with pytest.raises(ValueError, match="Unknown table kind"):
        aliased.tables("nonexistent_kind")

    s_mfrm = aliased.summary().set_index("Field")["Value"].to_dict()
    assert s_mfrm["Workflow"] == "mfrm"
    assert s_mfrm["Model"] == "RSM" and s_mfrm["Method"] == "MML"
    assert "measures" in s_mfrm["AvailableTables"]
    assert "rater_severity" in s_mfrm["AvailablePlots"]

    s_gd = gd_an.summary().set_index("Field")["Value"].to_dict()
    assert s_gd["Workflow"] == "gd" and s_gd["Available"] == "True"
    assert s_gd["AvailableTables"] == "gd" and s_gd["AvailablePlots"] == "gd"

    # 4) report_html accepts facet/statistic aliases matching plot()
    if importlib.util.find_spec("matplotlib") is not None:
        h1 = aliased.report("html", pathway_facet="Rater", pathway_statistic="Outfit")
        h2 = aliased.report("html", facet="Rater", statistic="Outfit")
        assert h1 == h2
        with pytest.raises(ValueError, match="facet or pathway_facet"):
            aliased.report("html", facet="Rater", pathway_facet="Task")


def test_cross_engine_parity_with_mfrmr_030_and_tam_4325():
    """Pin numerical agreement with mfrmr 0.3.0 and TAM 4.3.25 across JMLE, MML, intervals and G/D."""
    from mfrmpy._core import engine

    rng = np.random.default_rng(20261118)
    persons = [f"P{i:02d}" for i in range(1, 31)]
    raters = ["R1", "R2", "R3", "R4"]
    tasks = ["T1", "T2", "T3"]
    theta = np.linspace(-1.45, 1.45, len(persons))
    theta -= theta.mean()
    b_rater = {"R1": -0.65, "R2": -0.15, "R3": 0.25, "R4": 0.55}
    b_task = {"T1": -0.45, "T2": 0.05, "T3": 0.40}
    cum_steps = np.r_[0.0, np.cumsum([-1.15, 0.05, 1.10])]
    p_map = dict(zip(persons, theta))
    rows = []
    for p in persons:
        for r in raters:
            for t in tasks:
                inter = 0.55 if (r == "R1" and t == "T1") else (-0.25 if (r == "R4" and t == "T3") else 0.0)
                probs = engine.category_prob_rsm(np.array([p_map[p] - b_rater[r] - b_task[t] + inter]), cum_steps)
                cdf = np.cumsum(probs, axis=1)
                score = int((rng.random(1)[:, None] >= cdf[:, :-1]).sum(axis=1)[0])
                rows.append({"Person": p, "Rater": r, "Task": t, "Score": score})
    df = pd.DataFrame(rows)
    for p, m in df.groupby("Person")["Score"].mean().items():
        if m <= 0.0:
            df.loc[df.index[df["Person"] == p][0], "Score"] = 1
        elif m >= 3.0:
            df.loc[df.index[df["Person"] == p][0], "Score"] = 2

    jmle = mfrmpy.fit(
        df, outputs="standard", person="Person", facets=["Rater", "Task"], score="Score",
        rating_min=0, rating_max=3, model="RSM", method="JMLE", maxit=800, reltol=1e-11,
        gd_settings={"object_facet": "Person", "random_facets": ["Rater", "Task"], "selected_plan": {"Rater": 4, "Task": 3}},
    )
    assert jmle["result"]["summary"]["LogLik"].iloc[0] == pytest.approx(-379.1866896972, abs=1e-6)
    assert jmle["result"]["params"]["steps"][0] == pytest.approx(-1.30619422, abs=2e-5)
    qj = engine.qualify_measures_for_reporting(jmle["diagnostics"]["measures"], jmle["result"], obs_df=jmle["diagnostics"]["obs"])
    r1_j = qj.loc[(qj["Facet"] == "Rater") & (qj["Level"] == "R1")].iloc[0]
    assert float(r1_j["Estimate"]) == pytest.approx(-0.62556917, abs=2e-5)
    assert float(r1_j["ModelSE"]) == pytest.approx(0.14364675, abs=1e-5)
    assert float(r1_j["RealSE"]) == pytest.approx(0.14534520, abs=1e-5)
    assert float(r1_j["Infit"]) == pytest.approx(1.02378737, abs=2e-5)
    assert float(r1_j["InfitZSTD"]) == pytest.approx(0.21292925, abs=5e-5)

    gd_sel = jmle["gd_analysis"]["result"]["selected_plan"]
    assert float(gd_sel["G"]) == pytest.approx(0.855446765862, abs=1e-11)
    assert float(gd_sel["Phi"]) == pytest.approx(0.784668693869, abs=1e-11)
    assert float(gd_sel["RelativeSEM"]) == pytest.approx(0.244675091464, abs=1e-11)
    assert float(gd_sel["AbsoluteSEM"]) == pytest.approx(0.311804782231, abs=1e-11)

    mml = mfrmpy.fit(
        df, outputs="standard", person="Person", facets=["Rater", "Task"], score="Score",
        rating_min=0, rating_max=3, model="RSM", method="MML", noncenter_facet="Person", quad_points=81, maxit=1000, reltol=1e-12,
        interval_requests=[{"facet": "Rater"}],
    )
    # Matches both mfrmr 0.3.0 (-424.1575682751) and TAM 4.3.25 (-424.1575684631)
    assert mml["result"]["summary"]["LogLik"].iloc[0] == pytest.approx(-424.15756846, abs=1e-6)
    assert mml["result"]["params"]["steps"][0] == pytest.approx(-1.17827148, abs=2e-5)
    qm = engine.qualify_measures_for_reporting(mml["diagnostics"]["measures"], mml["result"], obs_df=mml["diagnostics"]["obs"])
    r1_m = qm.loc[(qm["Facet"] == "Rater") & (qm["Level"] == "R1")].iloc[0]
    assert float(r1_m["Estimate"]) == pytest.approx(-0.57767929, abs=2e-5)
    assert float(r1_m["ModelSE"]) == pytest.approx(0.12387120, abs=1e-5)
    assert float(r1_m["Infit"]) == pytest.approx(0.92304306, abs=2e-5)
    assert float(r1_m["InfitZSTD"]) == pytest.approx(-0.52573641, abs=5e-5)

    rel_tbl = mml.tables("reliability")[0][1]
    r_rel = rel_tbl.loc[(rel_tbl["Facet"] == "Rater") & (rel_tbl["SEMode"] == "model") & (rel_tbl["DistributionBasis"] == "sample")].iloc[0]
    p_rel = rel_tbl.loc[(rel_tbl["Facet"] == "Person") & (rel_tbl["SEMode"] == "model") & (rel_tbl["DistributionBasis"] == "population")].iloc[0]
    # Keep the historical mean-squared-SE check. For these four sum-zero
    # raters the covariance already lies in the centered subspace, so the
    # expected error sum of squares is the sum of the four marginal variances.
    levels = qm.loc[qm.Facet.eq("Rater")]
    assert len(levels) == 4 and abs(levels.Estimate.sum()) < 1e-10
    legacy = 1 - (levels.ModelSE**2).mean() / levels.Estimate.var()
    assert legacy == pytest.approx(0.94417929, abs=5e-4)
    centered = 1 - (levels.ModelSE**2).sum() / (levels.Estimate**2).sum()
    assert float(r_rel["Reliability"]) == pytest.approx(centered, abs=5e-4)
    assert float(p_rel["Reliability"]) == pytest.approx(0.86098196, abs=5e-4)  # TAM 4.3.25 EAP.rel = 0.86098196

    int_rec = pd.DataFrame(mml["interval_analyses"][0]["record"]["table"]).set_index("Target").loc["R1"]
    assert float(int_rec["Lower"]) == pytest.approx(-0.82046239, abs=2e-5)
    assert float(int_rec["Upper"]) == pytest.approx(-0.33489620, abs=2e-5)


def test_plan_a_quad31_default_step_thresholds_scale_orientation_and_bias_screening(tmp_path, monkeypatch):
    """Verify Plan A refinements: MML default quad_points=31, Step Thresholds, noncenter/positive_facets, and Bias screening."""
    from mfrmpy._core import engine

    rng = np.random.default_rng(20261118)
    persons = [f"P{i:02d}" for i in range(1, 31)]
    raters = ["R1", "R2", "R3", "R4"]
    tasks = ["T1", "T2", "T3"]
    theta = np.linspace(-1.45, 1.45, len(persons))
    theta -= theta.mean()
    b_rater = {"R1": -0.65, "R2": -0.15, "R3": 0.25, "R4": 0.55}
    b_task = {"T1": -0.45, "T2": 0.05, "T3": 0.40}
    cum_steps = np.r_[0.0, np.cumsum([-1.15, 0.05, 1.10])]
    p_map = dict(zip(persons, theta))
    rows = []
    for p in persons:
        for r in raters:
            for t in tasks:
                inter = 0.55 if (r == "R1" and t == "T1") else (-0.25 if (r == "R4" and t == "T3") else 0.0)
                probs = engine.category_prob_rsm(np.array([p_map[p] - b_rater[r] - b_task[t] + inter]), cum_steps)
                cdf = np.cumsum(probs, axis=1)
                score = int((rng.random(1)[:, None] >= cdf[:, :-1]).sum(axis=1)[0])
                rows.append({"Person": p, "Rater": r, "Task": t, "Score": score})
    df = pd.DataFrame(rows)
    for p, m in df.groupby("Person")["Score"].mean().items():
        if m <= 0.0:
            df.loc[df.index[df["Person"] == p][0], "Score"] = 1
        elif m >= 3.0:
            df.loc[df.index[df["Person"] == p][0], "Score"] = 2

    # A1: Default MML quad_points=31 passes Specified intervals & Joint interaction without explicit quad_points;
    #     explicit quad_points=15 surfaces Reason in the public Specified intervals DataFrame.
    mml_default = mfrmpy.fit(
        df, outputs="standard", person="Person", facets=["Rater", "Task"], score="Score",
        rating_min=0, rating_max=3, model="RSM", method="MML",
        interval_requests=[{"facet": "Rater", "difference": ["R1", "R4"]}],
        joint_settings={"facet_a": "Rater", "facet_b": "Task"},
        bias_requests=[{"facet_a": "Rater", "facet_b": "Task"}],
    )
    assert mml_default["fit_settings"]["quad_points"] == 31
    assert mml_default["result"]["config"]["quad_points"] == 31
    iv_def = mml_default.tables("intervals")[0][1]
    assert iv_def["Use"].eq("Approximate").all()
    assert iv_def["SupportsFormalInference"].eq(False).all()
    assert iv_def["Reason"].eq("").all()

    mml_q15 = mfrmpy.fit(
        df, outputs="standard", person="Person", facets=["Rater", "Task"], score="Score",
        rating_min=0, rating_max=3, model="RSM", method="MML", quad_points=15,
        interval_requests=[{"facet": "Rater"}],
    )
    iv_q15 = mml_q15.tables("intervals")[0][1]
    assert iv_q15["Use"].eq("Withheld").all()
    assert iv_q15["SupportsFormalInference"].eq(False).all()
    assert iv_q15["Reason"].str.contains("quadrature_score_shift|full_covariance_change").all()

    with pytest.raises(ValueError, match="only to MML"):
        mfrmpy.fit(df, outputs="standard", person="Person", facets=["Rater", "Task"], score="Score", rating_min=0, rating_max=3, method="JMLE", quad_points=31)

    # A2: Step Thresholds table (RSM & PCM × JMLE & MML + disordered steps + category hold)
    # GH31 passes the structural check here but posterior SDs are unstable.
    held_steps = mml_default.tables("steps")[0][1]
    assert held_steps.SEUse.eq("withheld").all()
    assert held_steps.Estimate.notna().all()
    mml_checked = mfrmpy.fit(
        df, outputs="standard", person="Person", facets=["Rater", "Task"], score="Score",
        rating_min=0, rating_max=3, method="MML", quad_points=61, reltol=1e-12,
        bias_requests=[{"facet_a": "Rater", "facet_b": "Task"}],
    )
    st_mml = mml_checked.tables("steps")[0][1]
    assert mml_default.tables("thresholds")[0][0] == "Step Thresholds"
    assert list(st_mml["Step"]) == ["Step_1", "Step_2", "Step_3"]
    assert list(st_mml["Transition"]) == ["0->1", "1->2", "2->3"]
    assert st_mml["StepFacet"].eq("Common").all()
    assert st_mml["SEUse"].eq("screening_only").all()
    assert st_mml["SupportsFormalInference"].eq(False).all()
    assert pd.to_numeric(st_mml["SE"]).gt(0).all()  # includes final sum-to-zero step SE!
    assert st_mml["Disordered"].eq(False).all()

    pcm_jmle = mfrmpy.fit(
        df, outputs="standard", person="Person", facets=["Rater", "Task"], score="Score",
        rating_min=0, rating_max=3, model="PCM", step_facet="Task", method="JMLE",
    )
    st_pcm = pcm_jmle.tables("steps")[0][1]
    assert set(st_pcm["StepFacet"]) == {"T1", "T2", "T3"}
    assert len(st_pcm) == 9
    assert st_pcm["SEUse"].eq("screening_only").all()
    assert pd.to_numeric(st_pcm["SE"]).gt(0).all()

    # Disordered intermediate category (rare score=1 produces tau_2 < tau_1 => Disordered=True)
    dis_df = df.copy()
    dis_df.loc[dis_df["Score"] == 1, "Score"] = 2
    dis_df.loc[dis_df.index[:3], "Score"] = 1
    dis_an = mfrmpy.fit(dis_df, outputs="standard", person="Person", facets=["Rater", "Task"], score="Score", rating_min=0, rating_max=3)
    st_dis = dis_an.tables("steps")[0][1].set_index("Step")
    assert bool(st_dis.loc["Step_2", "Disordered"]) is True
    assert float(st_dis.loc["Step_2", "Spacing"]) < 0.0

    # Unobserved internal category withholds step estimates and SEs
    gap_df = df.copy()
    gap_df.loc[gap_df["Score"] == 1, "Score"] = 2
    gap_an = mfrmpy.fit(gap_df, outputs="standard", person="Person", facets=["Rater", "Task"], score="Score", rating_min=0, rating_max=3)
    st_gap = gap_an.tables("steps")[0][1]
    assert st_gap["Estimate"].eq("").all()
    assert st_gap["SE"].eq("").all()
    assert st_gap["SEUse"].eq("withheld").all()
    assert st_gap["StatusReason"].eq("stat.category.unsupported_internal_step_contrast").all()

    # A3: noncenter_facet="Task" matches TAM 4.3.25 & ConQuest 5.47.5 cases-constraint logLik (-423.8544085);
    #     positive_facets=["Rater"] flips Rater orientation to +1 leniency without changing logLik or other parameters;
    #     and .mfrm round-trips with zero refit.
    chk_nc = mfrmpy.check_design(
        df, person="Person", facets=["Rater", "Task"], score="Score",
        rating_min=0, rating_max=3, noncenter_facet="Task", positive_facets=["Rater"],
    )
    assert chk_nc["ok"] is True
    assert chk_nc["noncenter_facet"] == "Task"
    assert chk_nc["positive_facets"] == ["Rater"]
    with pytest.raises(ValueError, match="noncenter_facet"):
        mfrmpy.check_design(df, person="Person", facets=["Rater", "Task"], score="Score", noncenter_facet="Unknown")

    mml_cases = mfrmpy.fit(
        df, outputs="standard", person="Person", facets=["Rater", "Task"], score="Score",
        rating_min=0, rating_max=3, model="RSM", method="MML",
        noncenter_facet="Task", positive_facets=["Rater"],
        quad_points=81, maxit=1000, reltol=1e-12,
        interval_requests=[{"facet": "Rater", "difference": ["R1", "R4"]}],
    )
    mml_cases_neg = mfrmpy.fit(
        df, outputs="standard", person="Person", facets=["Rater", "Task"], score="Score",
        rating_min=0, rating_max=3, model="RSM", method="MML",
        noncenter_facet="Task",
        quad_points=81, maxit=1000, reltol=1e-12,
    )
    assert mml_cases["result"]["summary"]["LogLik"].iloc[0] == pytest.approx(-423.8544085, abs=5e-5)
    assert mml_cases["result"]["summary"]["LogLik"].iloc[0] == pytest.approx(
        mml_cases_neg["result"]["summary"]["LogLik"].iloc[0], abs=1e-10
    )
    # Under positive_facets=["Rater"], lenient R1 has exact opposite sign (+0.5792) to subtractive severity (-0.5792)
    q_cases = engine.qualify_measures_for_reporting(mml_cases["diagnostics"]["measures"], mml_cases["result"], obs_df=mml_cases["diagnostics"]["obs"])
    q_neg = engine.qualify_measures_for_reporting(mml_cases_neg["diagnostics"]["measures"], mml_cases_neg["result"], obs_df=mml_cases_neg["diagnostics"]["obs"])
    r1_pos = float(q_cases.loc[(q_cases["Facet"] == "Rater") & (q_cases["Level"] == "R1"), "Estimate"].iloc[0])
    r1_neg = float(q_neg.loc[(q_neg["Facet"] == "Rater") & (q_neg["Level"] == "R1"), "Estimate"].iloc[0])
    assert r1_pos > 0.57 and r1_pos == pytest.approx(-r1_neg, abs=1e-8)
    # Rater remains sum-to-zero centered while non-centered Task absorbs the grand-mean offset (-0.1527 logits)
    r_mean = float(q_cases.loc[q_cases["Facet"] == "Rater", "Estimate"].mean())
    t_mean = float(q_cases.loc[q_cases["Facet"] == "Task", "Estimate"].mean())
    assert abs(r_mean) < 1e-10 and t_mean == pytest.approx(-0.152704, abs=1e-3)
    sum_cases = mml_cases.summary().set_index("Field")["Value"].to_dict()
    assert sum_cases["NoncenterFacet"] == "Task"
    assert sum_cases["PositiveFacets"] == "Rater"
    assert "steps" in sum_cases["AvailableTables"]

    # A4: Conditional Bias screening table + withholding under calibration block + .mfrm zero-refit reload
    assert mml_default.tables("bias")[0][1]["Use"].isin(["withheld", "Unavailable"]).all()
    bias_tbl = mml_checked.tables("bias")[0][1]
    assert bias_tbl["Use"].eq("screening_only").all()
    assert bias_tbl["SupportsFormalInference"].eq(False).all()
    raw_b = mml_checked["bias_analyses"][0]["result"]["table"]
    np.testing.assert_allclose(pd.to_numeric(bias_tbl["BiasSize"]), raw_b["Bias Size"].round(3))
    np.testing.assert_allclose(pd.to_numeric(bias_tbl["SE"]), raw_b["S.E."].round(3))
    np.testing.assert_allclose(pd.to_numeric(bias_tbl["Z"]), raw_b["Standardized Bias"].round(3))
    np.testing.assert_allclose(pd.to_numeric(bias_tbl["LR_ChiSq"]), raw_b["LR ChiSq"].round(3))
    np.testing.assert_allclose(pd.to_numeric(bias_tbl["LR_Prob"]), raw_b["LR Prob."].round(4))

    nonconv_bias = mfrmpy.fit(
        df, outputs="standard", person="Person", facets=["Rater", "Task"], score="Score",
        rating_min=0, rating_max=3, maxit=1, bias_requests=[{"facet_a": "Rater", "facet_b": "Task"}],
    )
    b_held = nonconv_bias.tables("bias")[0][1]
    assert b_held["Use"].eq("withheld").all()
    assert b_held[["SE", "Z", "LR_ChiSq", "LR_Prob"]].eq("").all().all()
    assert b_held["StatusReason"].eq("stat.estimation.optimizer_termination_unverified").all()

    nc_path = tmp_path / "cases_pos.mfrm"
    mml_cases.save(nc_path)
    forbid_refit(monkeypatch)
    nc_re = mfrmpy.load_project(nc_path)
    assert nc_re["fit_settings"]["noncenter_facet"] == "Task"
    assert nc_re["fit_settings"]["positive_facets"] == ["Rater"]
    pd.testing.assert_frame_equal(nc_re.tables("steps")[0][1], mml_cases.tables("steps")[0][1])
    pd.testing.assert_frame_equal(nc_re.tables("intervals")[0][1], mml_cases.tables("intervals")[0][1])


def test_public_score_preparation_and_preflight():
    data = ratings().astype({"Score": float})
    original = data.Score.copy()
    data.loc[data.Score.eq(1), "Score"] -= 1e-10
    data = data.rename(columns={"Rater": "score_k"})
    cols = dict(person="Person", facets=["score_k", "Task"], score="Score", rating_min=0, rating_max=2)
    fit = mfrmpy.fit(data, outputs="standard", **cols)
    prepared = fit["result"]["prep"]["data"]
    assert prepared.score_k.astype(str).tolist() == data.score_k.tolist()
    np.testing.assert_array_equal(prepared.Score, original)
    assert mfrmpy.check_design(pd.concat([data, data]), **cols)["density_pct"] == 100
    for invalid in [1.5, np.inf]:
        bad = data.copy()
        bad.iloc[0, bad.columns.get_loc("Score")] = invalid
        assert not mfrmpy.check_design(bad, **cols)["ok"]
        with pytest.raises(ValueError, match="row"):
            mfrmpy.fit(bad, outputs="standard", **cols)


def test_anchor_labels_and_unknown_rank():
    data = ratings()
    data.loc[data.Rater.eq("R1"), "Rater"] = " R1 "
    cols = dict(person="Person", facets=["Rater", "Task"], score="Score", rating_min=0, rating_max=2)
    anchor = [dict(Facet="Rater", Level="R1", Anchor=-0.6)]
    assert mfrmpy.check_design(data, **cols, anchors=anchor)["ok"]
    fit = mfrmpy.fit(data, outputs="standard", **cols, anchors=anchor)
    assert "R1" in fit["result"]["prep"]["levels"]["Rater"]
    data.loc[2, "Rater"] = "R1"
    assert not mfrmpy.check_design(data, **cols, anchors=anchor)["ok"]
    with pytest.raises(ValueError, match="R1"):
        mfrmpy.fit(data, outputs="standard", **cols, anchors=anchor)
    large = pd.DataFrame([(p,r,r,(p+r)%3) for p in range(1600) for r in range(2)], columns=["Person","Rater","Task","Score"])
    pre = mfrmpy.check_design(large, **cols)
    assert not pre["ok"] and pre["nullity"] == 1
    assert pre["status"] == "rank_deficient"


def test_rater_contrast_paths_and_confounded_tasks():
    data = pd.DataFrame([
        ("w1", "A", "t1", 1), ("w1", "B", "t1", 2),
        ("w2", "B", "t1", 1), ("w2", "C", "t1", 2),
        ("w3", "A", "t1", 1), ("w3", "C", "t1", None),
        ("w4", "D", "t2", 2),
    ], columns=["Work", "Rater", "Task", "Score"])
    args = dict(person="Work", facets=["Rater", "Task"], score="Score", rater="Rater")
    check = mfrmpy.check_rater_contrast
    indirect = check(data, **args, difference=["A", "C"])
    assert indirect["status"] == "observed" and indirect["excluded_rows"] == 1
    assert indirect["overlap"] == [dict(group_level=None, kind="indirect", path=[
        dict(from_rater="A", to_rater="B", persons=["w1"]),
        dict(from_rater="B", to_rater="C", persons=["w2"]),
    ])]
    # The isolated fourth rater does not destroy a comparison within the linked component.
    direct = check(data, **args, difference=["A", "B"], positive_facets=["Rater"])
    assert direct["status"] == "observed" and direct["overlap"][0]["kind"] == "direct"
    assert [term["weight"] for term in direct["contrast_weights"]] == [-1, 1]
    confounded = data.assign(Task=data.Rater)
    alias = check(confounded, **args, difference=["A", "B"])
    assert alias["overlap"][0]["kind"] == "direct" and alias["status"] == "unsupported"
    assert not alias["observation_estimable"]
    unlinked = check(data.assign(Task="t"), **args, difference=["A", "D"])
    assert unlinked["overlap"][0]["kind"] == "none" and unlinked["status"] == "common_location_only"


def test_rater_contrast_checks_score_use_and_support_after_endpoint_works():
    data = pd.DataFrame([
        ("top", "R1", 5), ("top", "R2", 5), ("top", "R2", 5),
        ("bottom", "R1", 1), ("bottom", "R3", 1),
        ("mid1", "R1", 3), ("mid1", "R3", 4), ("mid1", "R4", 4),
        ("mid2", "R3", 3), ("mid2", "R2", None), ("mid2", "R4", 4),
        ("single", "R2", 4), ("near", "R1", 5), ("near", "R3", 4),
    ], columns=["Work", "Rater", "Score"])
    data.index = [0] * len(data)
    args = dict(person="Work", facets=["Rater"], score="Score", rater="Rater", difference=("R1", "R2"))
    assert "score_support" not in mfrmpy.check_rater_contrast(data, **args)
    bounds = dict(rating_min=1, rating_max=5)
    result = mfrmpy.check_rater_contrast(data, **args, **bounds)
    support = result["score_support"]
    assert result["observation_estimable"] and result["overlap"][0]["kind"] == "direct"
    assert support["works_at_minimum"] == ["bottom"] and support["works_at_maximum"] == ["top"]
    assert support["observation_estimable_without_endpoint_works"] is False
    assert support["category_counts"] == [dict(score=k, count=n) for k, n in [(1, 2), (3, 2), (4, 5), (5, 4)]]
    assert [x for x in support["by_rater"] if x["rater_level"] == "R4"] == [
        dict(group_level=None, rater_level="R4", score=4, count=2)]

    recovered = data.assign(Score=data.Score.fillna(4))
    restored = mfrmpy.check_rater_contrast(recovered.iloc[::-1], **args, **bounds)
    assert restored["score_support"]["observation_estimable_without_endpoint_works"] is True
    assert restored["overlap"][0]["path"] == result["overlap"][0]["path"]
    initial = mfrmpy.check_rater_contrast(data.iloc[:0], **args, **bounds, planned_assignments=data)
    assert initial["score_support"]["category_counts"] == []
    assert initial["score_support"]["observation_estimable_without_endpoint_works"] is False


@pytest.mark.parametrize("balanced_bridge", [True, False])
def test_rater_contrast_eight_ratings_against_work_cell_null_space(balanced_bridge):
    works = [0, 0, 1, 2, 3, 3, 4, 5] if balanced_bridge else [0, 0, 1, 1, 2, 3, 4, 5]
    raters = [0, 1, 0, 1, 0, 1, 0, 1] if balanced_bridge else [0, 1, 0, 1, 0, 0, 1, 1]
    schools = np.array(works) // 3
    cells = 2 * schools + raters
    raw = np.column_stack([np.eye(6)[works], -np.eye(4)[cells]])
    target = np.r_[np.zeros(6), 1, -1, -1, 1]
    # Each component of this work-by-cell design admits its own common shift.
    component = ([0, 0, 0, 1, 1, 1, 0, 0, 1, 1] if balanced_bridge else
                 [0, 0, 0, 1, 2, 2, 0, 0, 1, 2])
    null = np.eye(max(component) + 1, dtype=int)[component]
    assert not (raw @ null).any()
    assert np.linalg.matrix_rank(raw) + null.shape[1] == 10
    supported = not (target @ null).any()
    assert supported == balanced_bridge
    for free_cells in [[6, 8], [7, 9]]:
        # Set the other rater to zero within each school. Each nested work
        # absorbs its school's origin; the severity difference keeps its sign.
        cols = [*range(6), *free_cells]
        design = raw[:, cols]
        assert (np.linalg.matrix_rank(np.vstack([design, target[cols]])) ==
                np.linalg.matrix_rank(design)) == supported

    data = pd.DataFrame(dict(Work=works, Rater=np.array(["R1", "R2"])[raters],
                             School=np.array(["A", "B"])[schools], Score=[0, 1] * 4))
    recoded = data.iloc[::-1].replace({"Rater": {"R1": "Z", "R2": "A"}, "School": {"A": "Y", "B": "X"}})
    for frame, order, group_order, origin in [(data, ["R1", "R2"], ["A", "B"], "Person"),
                                              (recoded, ["Z", "A"], ["Y", "X"], "Rater")]:
        out = mfrmpy.check_rater_contrast(frame, person="Work", facets=["School", "Rater"],
            score="Score", rater="Rater", difference=order, group="School",
            group_difference=group_order, noncenter_facet=origin)
        assert out["observation_estimable"] == supported
        assert [g["kind"] for g in out["overlap"]] == ["direct", "direct" if balanced_bridge else "none"]
        # Interaction coefficients raise scores, so their signs reverse for severity.
        weights = {(t["rater_level"], t["group_level"]): t["weight"] for t in out["contrast_weights"]}
        assert [weights[r, g] for g in group_order for r in order] == [-1, 1, 1, -1]
    if not balanced_bridge:
        # Fixing both main rater coefficients fixes their average difference
        # over schools. With zero interaction margins the A contrast then links B.
        args = dict(person="Work", facets=["Rater", "School"], score="Score", rater="Rater",
                    difference=["R1", "R2"], group="School", group_difference=["A", "B"])
        fixed = [dict(Facet="Rater", Level=r, Anchor=0) for r in ("R1", "R2")]
        assert mfrmpy.check_rater_contrast(data, **args, anchors=fixed[:1])["status"] == "common_location_only"
        conditional = mfrmpy.check_rater_contrast(data, **args, anchors=fixed)
        assert conditional["status"] == "anchor_dependent" and not conditional["observation_estimable"]


def test_rater_contrast_distinguishes_fixed_values_and_anchor_dependent_links():
    data = pd.DataFrame({"Work": ["1", "1", "2", "2"], "Rater": ["A", "B", "C", "D"],
                         "Score": [0, 1, 0, 1]})
    args = dict(person="Work", facets=["Rater"], score="Score", rater="Rater", difference=("A", "D"))
    def anchored(*names):
        return [dict(Facet="Rater", Level=r, Anchor=.2) for r in names]
    check = mfrmpy.check_rater_contrast
    assert check(data, **args, anchors=anchored("B"))["status"] == "common_location_only"
    link = check(data, **args, anchors=anchored("B", "C"))
    assert link["status"] == "anchor_dependent" and link["estimable_with_anchors"]
    assert not link["observation_estimable"] and not link["fixed_by_anchors"]
    assert link["overlap"][0]["kind"] == "none"
    assert check(data, **args, anchors=anchored("A", "D"))["status"] == "fixed_by_anchors"
    assert check(data.assign(Score=0), **args, anchors=anchored("A", "D"))["status"] == "fixed_by_anchors"
    means = [dict(Facet="Rater", Level=r, Group=g, GroupValue=0)
             for r, g in zip("ABCD", ["left", "left", "right", "right"])]
    assert check(data, **args, group_anchors=means)["status"] == "anchor_dependent"
    # The single grand mean fixes an origin; it cannot bridge these two panels.
    assert not check(data, **args, group_anchors=[dict(row, Group="all") for row in means])["estimable_with_anchors"]


def test_rater_contrast_all_eight_rating_allocations():
    from itertools import combinations
    from collections import Counter

    works = set(range(6))
    counts = Counter()
    for shared in combinations(sorted(works), 2):
        single = works.difference(shared)
        for r1_only in combinations(sorted(single), 2):
            rows = [(w, "A" if w < 3 else "B", r) for r, assigned in
                    [("R1", set(shared).union(r1_only)), ("R2", works.difference(r1_only))]
                    for w in sorted(assigned)]
            df = pd.DataFrame(rows, columns=["Work", "School", "Rater"]).assign(Score=1)
            out = mfrmpy.check_rater_contrast(df, person="Work", facets=["School", "Rater"],
                score="Score", rater="Rater", difference=("R1", "R2"),
                group="School", group_difference=("A", "B"))
            # With two raters and unrestricted nested works, a within-work
            # rater difference in each school is necessary and sufficient.
            both_schools = shared[0] < 3 <= shared[1]
            assert out["observation_estimable"] == both_schools
            counts[out["status"]] += 1
    assert counts == {"observed": 54, "common_location_only": 36}


def test_rater_contrast_labels_missing_cells_and_size_limit():
    data = pd.DataFrame(dict(Work=[" R1 ", "P"], Rater=[" R1 ", "R2"], School=["A", "B"], Score=[0, 2]))
    args = dict(person="Work", facets=["Rater", "School"], score="Score", rater="Rater", difference=["R1", "R2"])
    assert mfrmpy.check_rater_contrast(data, **args, group="School", group_difference=["A", "B"])["status"] == "unsupported"
    for kwargs in [dict(group="School"), dict(difference=["R1", "R1"]), dict(difference=["R1", "missing"]),
                   dict(rater="Work"), dict(group="Rater", group_difference=["R1", "R2"]),
                   dict(rating_min=0), dict(rating_min=0, rating_max=1)]:
        with pytest.raises(ValueError):
            mfrmpy.check_rater_contrast(data, **(args | kwargs))
    large = pd.DataFrame(dict(Work=np.arange(2500), Rater=["A", "B"] * 1250, Score=[0, 1] * 1250))
    out = mfrmpy.check_rater_contrast(large, person="Work", facets=["Rater"], score="Score",
                                      rater="Rater", difference=("A", "B"))
    assert out["status"] == "common_location_only" and out["observation_estimable"] is False


def test_rater_contrast_planned_assignments_and_structural_restoration():
    columns = ["Work", "School", "Rater"]
    planned = pd.DataFrame([("a", "A", "R1"), ("a", "A", "R2"), ("b", "B", "R1"), ("b", "B", "R2"),
                            ("c", "B", "R2"), ("d", "B", "R1")], columns=columns)
    actual = pd.concat([planned.iloc[[0, 0, 1, 2, 3, 4]].assign(Score=[1, 3, 2, 1, np.nan, 1]),
                        pd.DataFrame([("x", "B", "R2", 4)], columns=[*columns, "Score"])], ignore_index=True)
    args = dict(person="Work", facets=["School", "Rater"], score="Score", rater="Rater",
                difference=("R1", "R2"), group="School", group_difference=("B", "A"), rating_min=1, rating_max=5)
    check = mfrmpy.check_rater_contrast
    review = check(actual, **args, planned_assignments=planned.assign(Score=99))
    plan = review["plan"]
    assert review["status"] == "common_location_only" and not review["observation_estimable"]
    assert {k: v for k, v in review.items() if k != "plan"} == check(actual, **args)
    assert plan["planned_cells"] == 6 and plan["observed_planned_cells"] == 4
    assert plan["planned_observation_estimable"] and plan["completed_observation_estimable"]
    assert plan["by_group"][0]["missing_shared_works"] == ["b"]
    assert plan["unplanned"] == [dict(Work="x", School="B", Rater="R2")]
    assert [case["restores_contrast"] for case in plan["missing"]] == [True, False]
    for cell in plan["missing"]:
        appended = pd.concat([actual, pd.DataFrame([dict(cell["assignment"], Score=3)])], ignore_index=True)
        assert check(appended, **args)["observation_estimable"] == cell["restores_contrast"]

    all_missing = check(actual.iloc[:0], **args, planned_assignments=planned)
    assert all_missing["status"] == "unsupported" and all_missing["plan"]["planned_observation_estimable"]
    assert all(case["restores_contrast"] is False for case in all_missing["plan"]["missing"])
    only_a = check(actual.loc[actual.School.eq("A")], **args, planned_assignments=planned)
    assert only_a["status"] == "unsupported" and not any(case["restores_contrast"] for case in only_a["plan"]["missing"])
    with pytest.raises(ValueError, match="complete"):
        check(actual, **args, planned_assignments=planned.assign(School=" "))


@pytest.mark.parametrize("collision_source", ["ratings", "roster", "combined"])
def test_rater_contrast_requires_explicit_shared_work_locations(collision_source):
    data = pd.DataFrame([("1", "A", "R1", 2), ("2", "A", "R2", 3),
                         ("1", "B", "R1", 3), ("2", "B", "R2", 2)],
                        columns=["Work", "School", "Rater", "Score"])
    args = dict(person="Work", facets=["School", "Rater"], score="Score", rater="Rater",
                difference=("R1", "R2"), group="School", group_difference=("B", "A"))
    roster = data.drop(columns="Score")
    if collision_source == "ratings":
        actual, planned = data, None
    elif collision_source == "roster":
        actual, planned = data.iloc[:0], roster
    else:
        actual = data.iloc[:2]
        planned = roster.iloc[2:].assign(Work=lambda rows: " " + rows.Work)

    with pytest.raises(ValueError, match="Work IDs appear in multiple groups"):
        mfrmpy.check_rater_contrast(actual, **args, planned_assignments=planned)
    shared = mfrmpy.check_rater_contrast(actual, **args, planned_assignments=planned, shared_work_locations=True)
    assert shared["shared_work_locations"] is True
    if planned is None:
        assert shared["status"] == "observed"
        assert [link["kind"] for link in shared["overlap"]] == ["none", "none"]
    else:
        assert not shared["observation_estimable"]
        assert shared["plan"]["completed_observation_estimable"] is True
        assert shared["plan"]["planned_observation_estimable"] == (collision_source == "roster")


def test_rater_contrast_distinguishes_different_works_with_the_same_local_number():
    data = pd.DataFrame([("1", "A", "R1", 2), ("2", "A", "R2", 3),
                         ("1", "B", "R1", 3), ("2", "B", "R2", 2)],
                        columns=["Work", "School", "Rater", "Score"])
    data["Work"] = data.School + ":" + data.Work
    args = dict(person="Work", facets=["School", "Rater"], score="Score", rater="Rater",
                difference=("R1", "R2"), group="School", group_difference=("B", "A"))
    result = mfrmpy.check_rater_contrast(data, **args, planned_assignments=data.drop(columns="Score"))
    assert result["status"] == "common_location_only"
    assert result["shared_work_locations"] is False
    assert not result["plan"]["completed_observation_estimable"]
    with pytest.raises(ValueError, match="True or False"):
        mfrmpy.check_rater_contrast(data, **args, shared_work_locations="False")


def test_prepare_rater_dff_data_preserves_labels_and_missing_ids():
    data = pd.DataFrame(dict(Rater=[" R1 ", "R2", None, 'R"4'], School=["A", "", "B", "B"]),
                        index=[1, 1, 2, 3])
    args = dict(rater="Rater", group="School", cell_facet="Composite")
    result = mfrmpy.prepare_rater_dff_data(data, **args)
    pd.testing.assert_frame_equal(result[data.columns], data)
    assert result.Composite.tolist() == ['["R1", "A"]', pd.NA, pd.NA, '["R\\"4", "B"]']
    with pytest.raises(ValueError, match="new composite"):
        mfrmpy.prepare_rater_dff_data(result, **args)
    with pytest.raises(ValueError, match="Ambiguous IDs"):
        mfrmpy.prepare_rater_dff_data(data.assign(Rater=[" R1 ", "R2", "R3", "R1"]), **args)


@pytest.mark.parametrize("scores,expected", [([0,2,2,2], (0,0)), ([0,2,0,2], (np.nan,0))])
def test_zero_object_variance_by_coefficient(scores, expected):
    data = pd.DataFrame(dict(Person=["A","A","B","B"], Rater=["X","Y","X","Y"], Score=scores))
    cfg = dict(object_facet="Person", random_facets=["Rater"])
    fit = mfrmpy.fit(data, workflow="gd", gd_settings=cfg)
    result = fit["gd_analysis"]["result"]
    assert result["available"]
    for _, frame, _ in fit.tables(("gd_observed", "gd_selected")):
        np.testing.assert_allclose(frame[["G", "Phi"]].iloc[0], expected, equal_nan=True)
    for coeff in (result["observed_coefficients"], result["selected_plan"]):
        np.testing.assert_allclose([coeff["G"],coeff["Phi"]], expected, equal_nan=True)


@pytest.mark.parametrize("model,method", [("RSM", "JMLE"), ("PCM", "JMLE"), ("RSM", "MML")])
def test_fit_saved_before_selected_diagnostics(model, method, tmp_path, monkeypatch):
    from mfrmpy._core import engine, project, desktop_analysis
    kwargs = settings(model, method)
    full = mfrmpy.fit(ratings(), outputs="standard", **kwargs)
    original = engine.mfrm_diagnostics
    def fail(*args, **kwargs):
        raise AssertionError("Unrequested computation")
    monkeypatch.setattr(engine, "mfrm_diagnostics", fail)
    fit = mfrmpy.fit(ratings(), **kwargs)
    assert fit["computed_outputs"] == [] and "scorefile" not in fit
    path = tmp_path / "fit.mfrm"
    fit.save(path)
    restored = mfrmpy.load_project(path)
    monkeypatch.setattr(engine, "mfrm_estimate", fail)
    with pytest.raises(AssertionError, match="Unrequested"):
        restored.diagnose(outputs="measures")
    project.validate_analysis(restored)
    monkeypatch.setattr(engine, "mfrm_diagnostics", original)
    measures = restored.diagnose(outputs="measures")
    assert restored["computed_outputs"] == []
    assert measures["computed_outputs"] == ["measures"]
    assert measures["analysis_id"] == full["analysis_id"]
    pd.testing.assert_frame_equal(measures.tables("measures")[0][1], full.tables("measures")[0][1])
    completed = measures.diagnose(outputs=["agreement", "scorefile"])
    for expected, actual in zip(full.tables(), completed.tables(), strict=True):
        assert expected[0] == actual[0] and expected[2] == actual[2]
        pd.testing.assert_frame_equal(expected[1], actual[1])
    pd.testing.assert_frame_equal(full["scorefile"], completed["scorefile"])
    completed.save(path)
    completed = mfrmpy.load_project(path)
    monkeypatch.setattr(engine, "mfrm_diagnostics", fail)
    assert completed.diagnose() is completed
    monkeypatch.setattr(desktop_analysis, "_step_thresholds_table", fail)
    monkeypatch.setattr(desktop_analysis, "_agreement_and_alpha_tables", fail)
    assert len(completed.tables("measures")) == 1


def test_selected_outputs_reuse_observations_and_probabilities(monkeypatch):
    from unittest.mock import Mock
    from mfrmpy._core import engine, project
    obs = Mock(wraps=engine.compute_obs_table)
    probs = Mock(wraps=engine.compute_prob_matrix)
    monkeypatch.setattr(engine, "compute_obs_table", obs)
    monkeypatch.setattr(engine, "compute_prob_matrix", probs)
    analysis = mfrmpy.fit(ratings(), outputs="standard", **settings())
    assert obs.call_count == probs.call_count == 1
    assert not analysis.get("computed_outputs")
    validation = Mock(wraps=project.validate_analysis)
    monkeypatch.setattr(project, "validate_analysis", validation)
    assert len(analysis.tables("measures")) == 1
    assert validation.call_count == 1


def test_reduced_row_space_matches_dense_constraints():
    from mfrmpy._core.design_rank import RowSpace
    rng = np.random.default_rng(492)
    for _ in range(30):
        n_person, n_facet = 8, 5
        p = rng.integers(0, n_person, 24)
        f = rng.integers(0, n_facet, 24)
        matrix = np.column_stack([np.eye(n_person)[p], -np.eye(n_facet)[f]])
        constraints = np.zeros((3, n_person + n_facet))
        constraints[0, n_person:] = 1
        constraints[1, :4] = 1
        constraints[2, 0] = 1
        matrix = np.vstack([matrix, constraints])
        reduced = RowSpace(matrix, n_person)
        assert reduced.rank == np.linalg.matrix_rank(matrix)
        _, singular, vh = np.linalg.svd(matrix, full_matrices=False)
        basis = vh[singular > 1e-10]
        for target in [*np.eye(matrix.shape[1]), *matrix[:3]]:
            expected = np.linalg.norm(target - (target @ basis.T) @ basis) < 1e-9
            assert reduced.contains(target) == expected
    limited = RowSpace(np.eye(4), max_dense_cells=1)
    assert not limited.available and limited.contains(np.ones(4)) is None


@pytest.mark.parametrize("anchoring", ["none", "person_fixed", "person_mean", "facet_mean", "centered_person"])
def test_large_audit_matches_dense_with_anchors(anchoring):
    from mfrmpy._core import engine
    kwargs = settings()
    if anchoring == "person_fixed":
        kwargs["anchors"] = [dict(Facet="Person", Level="000", Anchor=.2)]
    elif anchoring == "person_mean":
        kwargs["group_anchors"] = [dict(Facet="Person", Level=f"{p:03d}", Group="a", GroupValue=.2) for p in range(4)]
    elif anchoring == "facet_mean":
        kwargs["group_anchors"] = [dict(Facet="Rater", Level=f"R{r}", Group="a", GroupValue=.2) for r in range(2)]
    elif anchoring == "centered_person":
        kwargs["noncenter_facet"] = "Rater"
    for data in [ratings(), ratings().loc[lambda x: x.Task.eq(x.Rater.map({"R0": "T0", "R1": "T0", "R2": "T1"}))]]:
        result = mfrmpy.fit(data, **kwargs)["result"]
        reduced = engine.build_jmle_eta_identifiability_audit(result["prep"], result["config"], max_dense_cells=500)
        expected = result["identifiability"]
        assert reduced["status"] == expected["status"]
        for key in ["EtaDesignRank", "EtaStructuralNullity", "EtaDesignColumns"]:
            assert reduced["summary"].iloc[0][key] == expected["summary"].iloc[0][key]
        assert reduced["summary"].iloc[0]["AuditMethod"] == "person_elimination_svd"


def test_large_connected_design_audits_without_person_dense_matrix():
    data = pd.DataFrame([dict(Person=str(p), Rater=str(r), Score=(p+r) % 2)
                         for p in range(1600) for r in range(2)])
    result = mfrmpy.fit(data, person="Person", facets=["Rater"], score="Score", rating_min=0, rating_max=1)["result"]
    assert result["identifiability"]["status"] == "eta_identified"
    row = result["identifiability"]["summary"].iloc[0]
    assert row.EtaDesignRows * row.EtaDesignColumns > 5_000_000
    assert row.ReducedRows * row.ReducedColumns == 4
    assert mfrmpy.check_rater_contrast(data, person="Person", facets=["Rater"], score="Score",
                                     rater="Rater", difference=["0", "1"])["status"] == "observed"


def test_streamed_project_keeps_encoding_fingerprint_and_limits(monkeypatch):
    import hashlib
    from mfrmpy._core import project
    fit = mfrmpy.fit(ratings(), **settings())
    full_encoding = project._json_bytes(project._encode(fit))
    assert b"".join(project._encoded_chunks(fit)) == full_encoding
    without_fp = {k: v for k, v in fit.items() if k != "content_fingerprint"}
    assert fit["content_fingerprint"] == hashlib.sha256(project._json_bytes(project._encode(without_fp))).hexdigest()
    assert project.serialize_project(fit, compress=False).endswith(full_encoding + b"}")
    payload = project.serialize_project(fit)
    assert project.loads_project(payload)["content_fingerprint"] == fit["content_fingerprint"]
    monkeypatch.setattr(project, "MAX_UNCOMPRESSED_PROJECT_BYTES", 1000)
    with pytest.raises(project.ProjectError, match="uncompressed"):
        project.loads_project(payload)
    with pytest.raises(project.ProjectError, match="uncompressed"):
        project.serialize_project(fit)


@pytest.mark.figures
def test_partial_outputs_summary_exports_and_pca(tmp_path, monkeypatch):
    from mfrmpy._core import engine, desktop_analysis
    fit = mfrmpy.fit(ratings(), **settings())
    with monkeypatch.context() as patch:
        def fail(*args, **kwargs):
            raise AssertionError("Summary must not construct step tables")
        patch.setattr(desktop_analysis, "_step_thresholds_table", fail)
        summary = fit.summary().set_index("Field")["Value"]
        assert summary["ComputedOutputs"] == "none"
        assert "measures" in summary["PendingOutputs"]
        assert "rater_severity" not in summary["AvailablePlots"]
    with pytest.raises(ValueError, match="diagnose"):
        fit.plot("pathway")
    report = fit.report("html")
    assert "Computed outputs: none" in report
    assert "Measures and Fit" not in report
    outputs = fit.diagnose(outputs="agreement")
    with pytest.warns(UserWarning, match="outputs='measures'"):
        assert outputs.tables("measures") == []
    assert outputs.tables("agreement")
    outputs = outputs.diagnose(outputs="pca")
    assert outputs["computed_outputs"] == ["agreement", "pca"]
    assert outputs.tables("Residual PCA: First-Contrast Loadings")
    manifest = outputs.export(tmp_path / "csv", format="csv")[0]
    assert "Measures and Fit" not in pd.read_csv(manifest).Title.tolist()
    outputs.save(tmp_path / "partial.mfrm")
    monkeypatch.setattr(engine, "mfrm_estimate", lambda *a, **k: pytest.fail("refit"))
    restored = mfrmpy.load_project(tmp_path / "partial.mfrm")
    assert restored["computed_outputs"] == ["agreement", "pca"]
    assert "agreement, pca" in restored.report("html")


def test_partial_anchor_links_only_estimable_levels(tmp_path):
    cols = dict(person="Person", facets=["Rater", "Task"], score="Score", rating_min=0, rating_max=2)
    data = ratings()
    data = data.loc[(data.Person.astype(int) % 3 == 0) == data.Rater.eq("R2")]
    anchor = dict(Facet="Rater", Level="R0", Anchor=-0.6)
    fit = mfrmpy.fit(data, outputs="standard", **cols, method="MML", anchors=[anchor])
    path = tmp_path / "partial.mfrm"
    fit.save(path, include_extra_data=True)
    for record in [fit, mfrmpy.load_project(path)]:
        table = record.tables("measures")[0][1].set_index(["Facet", "Level"])
        assert table.loc[("Rater", "R2"), "SEUse"] == "withheld"
        # Assignment support does not supply a numerical covariance review for
        # the anchored population-mean model. Keep its point, withhold its SE.
        assert table.loc[("Rater", "R1"), "SEUse"] == "withheld"
        assert pd.notna(table.loc[("Rater", "R1"), "Estimate"])
    # A mean across both cohorts supplies a single equation for two independent shifts.
    group = [dict(Facet="Rater", Level=level, Group="reference", GroupValue=0)
             for level in ("R0", "R2")]
    record = mfrmpy.fit(data, outputs="standard", **cols, method="MML", group_anchors=group)
    table = record.tables("measures")[0][1]
    assert table.loc[table.Facet.eq("Rater"), "SEUse"].eq("withheld").all()


def test_empty_csv_selection_preserves_last_export_and_allows_retry(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    analysis = mfrmpy.fit(ratings(), **settings())
    dest = Path("results_csv")
    assert analysis.export(dest, format="csv", kind="bias") == []
    assert not dest.exists()
    paths = analysis.export(dest, format="csv", kind="steps")
    assert paths == [dest / "00_manifest.csv", dest / pd.read_csv(paths[0]).File.item()]
    original = {path: path.read_bytes() for path in paths}
    assert analysis.export(dest, format="csv", kind="bias") == []
    assert {path: path.read_bytes() for path in paths} == original
    assert all(path.exists() for path in analysis.export(dest, format="csv", kind="steps"))
    # A directory last written by an older empty export can be reused.
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "00_manifest.csv").write_bytes(b"\r\n")
    user_file = legacy / "notes.csv"
    user_file.write_bytes(b"notes")
    manifest, table = analysis.export(legacy, format="csv", kind="steps")
    assert (legacy / pd.read_csv(manifest).File.item()) == table
    assert user_file.read_bytes() == b"notes"


def test_export_switches_complete_sets_and_preserves_user_files(tmp_path, monkeypatch):
    from mfrmpy._core import project
    opts = dict(facet_a="Rater", facet_b="Task", omit_extreme=False)
    a = mfrmpy.fit(ratings(), outputs="standard", **settings(), bias_requests=[opts])
    b = mfrmpy.fit(ratings(), outputs="standard", **settings())
    old = a.export(tmp_path, format="csv")
    manifest = old[0].read_bytes()
    mine = tmp_path / "user.csv"
    mine.write_text("my work")
    write = project.write_bytes_atomic

    def fail_manifest(path, data):
        if path == old[0]:
            raise OSError("simulated interrupted write")
        write(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(project, "write_bytes_atomic", fail_manifest)
        with pytest.raises(OSError, match="interrupted"):
            b.export(tmp_path, format="csv")
    assert old[0].read_bytes() == manifest and all(p.exists() for p in old)
    latest = b.export(tmp_path, format="csv")
    current = pd.read_csv(latest[0])
    assert all((tmp_path / name).is_file() for name in current.File)
    assert current.ContentFingerprint.eq(b["content_fingerprint"]).all()
    assert all(not p.exists() for p in old[1:]) and mine.read_text() == "my work"


@pytest.mark.figures
def test_rater_profile_respects_positive_direction_and_facet_role():
    pytest.importorskip("matplotlib")
    an = mfrmpy.fit(ratings(), outputs="standard", **settings(), positive_facets=["Rater"])
    fig = an.plot("rater_severity")
    assert "leniency" in fig._mfrm_caption["title"]
    assert "raise" in fig.axes[0].get_xlabel()
    assert "Rater" not in an.plot("rater_severity", facet="Task")._mfrm_caption["title"]


@pytest.mark.figures
def test_profile_preserves_long_labels_and_identifies_constraints(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    prefix = "CommonPrefixInLongReviewerNames_$x$"
    data = ratings()
    data.Rater = prefix + data.Rater
    a = mfrmpy.fit(data, outputs="standard", **settings(method="MML"), mml_engine="Direct",
                   anchors=[dict(Facet="Rater", Level=prefix+"R0", Anchor=-.6)])
    a.save(tmp_path / "profile.mfrm")
    forbid_refit(monkeypatch)
    restored = mfrmpy.load_project(tmp_path / "profile.mfrm")
    for kind in ("rater_severity", "facet"):
        fig = restored.plot(kind, facet="Rater")
        ax = fig.axes[0]
        _, rows = fig._mfrm_hover_points[0]
        ticks = ax.get_yticklabels()
        assert len(ticks) == len(rows) == 3
        for tick, row in zip(ticks, rows.itertuples(), strict=True):
            assert tick.get_text().replace("\n", "").startswith(row.Level)
            assert not tick.get_parse_math()
            assert ("(fixed)" in tick.get_text()) == row.Fixed
            assert ("(point only)" in tick.get_text()) == (row.CIUse == "withheld")


@pytest.mark.figures
def test_default_plot_keeps_caption_outside_and_accepts_a_custom_title(monkeypatch, tmp_path):
    from mfrmpy._core import desktop_outputs, project

    an = mfrmpy.fit(ratings(), outputs="standard", **settings())
    bare = an.plot("wright")
    explained = an.plot("wright", presentation="explained")
    assert not bare.texts
    assert bare._mfrm_caption == explained._mfrm_caption
    assert explained._suptitle.get_text() == bare._mfrm_caption["title"] == "Wright map"
    assert [ax.get_title() for ax in bare.axes] == [ax.get_title() for ax in explained.axes]
    custom = bare.suptitle("Three tasks")
    assert custom in bare.texts and custom.get_visible()

    monkeypatch.setattr(desktop_outputs, "figure_choices", lambda _: [("Map of the fitted data", {"kind": "wright"})])
    assert "<em>Wright map</em>" in an.report("html")
    an["view_settings"] = dict(figure="wright", facet="", statistic="Infit", presentation="explained")
    an["content_fingerprint"] = project.content_fingerprint(an)
    path = tmp_path / "explained.mfrm"
    an.save(path)
    an = mfrmpy.load_project(path)
    assert "<em>Wright map</em>" not in an.report("html")
    assert "<em>Wright map</em>" in an.report("html", presentation="manuscript")
    monkeypatch.setattr(desktop_outputs, "figure_choices", lambda _: [("Wright map", {"kind": "wright"})])
    html = an.report("html", presentation="manuscript")
    assert "<h2>Wright map</h2>" in html and "<em>Wright map</em>" not in html
