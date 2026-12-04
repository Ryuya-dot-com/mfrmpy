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


def test_agreement_distinguishes_context_ids_containing_separator():
    ordinary = ratings()
    renamed = ordinary.assign(
        Person=ordinary.Person.replace({"000": "P|X", "001": "P"}),
        Task=ordinary.Task.replace({"T0": "Y", "T1": "X|Y"}),
    )
    # (P|X, Y) and (P, X|Y) have the same delimiter-joined label.
    outputs = []
    for data in (ordinary, renamed):
        analysis = mfrmpy.analyze(data, **settings())
        (_, summary, _), (_, pairs, _) = mfrmpy.tables(analysis, "agreement")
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
analysis = mfrmpy.analyze(data, person='Person', facets=['Rater', 'Task', 'Criterion'],
                         score='Score', rating_min=data['Score'].min(), rating_max=data['Score'].max())
assert mfrmpy.tables(analysis)
assert len(mfrmpy.tables(analysis, 'measures')) == 1
assert not mfrmpy.summary(analysis).empty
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
    return mfrmpy.analyze(ratings(), **settings(model, method),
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
    fit = mfrmpy.analyze(data, **opts)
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
    analysis = mfrmpy.with_anchor_sensitivity(fit, **args, scenarios=scenarios)
    assert mfrmpy.tables(fit, "anchor_sensitivity") == []
    before = mfrmpy.tables(analysis, "anchor_sensitivity")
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
    compare = mfrmpy.analyze(confounded, **opts)
    forbid_refit(monkeypatch)
    held = mfrmpy.with_anchor_sensitivity(compare, **args, scenarios={"Partial": dict(anchors=fixed[:1])})
    status = mfrmpy.tables(held, "anchor_sensitivity")[0][1]
    assert status.AssignmentSupport.eq("unsupported").all()
    assert status.Estimate.isna().all() and status.Reason.str.contains("unidentified").all()

    path = tmp_path / "anchor-sensitivity.mfrm"
    mfrmpy.save_project(path, analysis)
    restored = mfrmpy.load_project(path)
    for (title, frame, note), (saved_title, saved_frame, saved_note) in zip(
        before, mfrmpy.tables(restored, "anchor_sensitivity"), strict=True
    ):
        assert (title, note) == (saved_title, saved_note)
        pd.testing.assert_frame_equal(frame, saved_frame)
    manifest = mfrmpy.export_csv(restored, tmp_path / "csv")[0]
    entries = pd.read_csv(manifest).set_index("Title")
    assert entries.loc["Anchor sensitivity", "Rows"] == len(points)
    csv = pd.read_csv(manifest.parent / entries.loc["Anchor sensitivity constraints", "File"])
    assert csv.loc[csv.Kind.eq("group_mean"), "Source"].item() == mean.Source
    record = restored["anchor_sensitivity"]
    changed = dict(restored, anchor_sensitivity=dict(record, analysis_id="another fit"))
    changed["content_fingerprint"] = project.content_fingerprint(changed)
    with pytest.raises(mfrmpy.ProjectError, match="reference calibration"):
        mfrmpy.tables(changed, "anchor_sensitivity")


def test_anchor_interval_bases_and_sd_persist(tmp_path, monkeypatch):
    reference = mfrmpy.analyze(ratings(), **(settings(method="MML") | dict(quad_points=121, reltol=1e-11)))
    fixed = [dict(Facet="Rater", Level=rater, Anchor=value, Source="Prior calibration")
             for rater, value in (("R0", -.2), ("R1", .1))]
    labels = ["R1", "R0"]  # Caller order can differ from fitted levels.
    covariance = pd.DataFrame([[.02, -.01], [-.01, .03]], index=labels, columns=labels)
    calibration = dict(kind="independent", covariance=covariance, work_ids=["cal1", "cal2"])
    independent = dict(anchors=fixed, calibration=calibration)
    scenarios = {
        "Independent": independent,
        "Zero covariance": dict(independent, calibration=dict(calibration, covariance=0*covariance)),
        "SD 1.5": dict(independent, population_prior_sd=1.5),
        "Unanchored SD 1.5": dict(population_prior_sd=1.5),
        "Known": dict(anchors=fixed, calibration=dict(kind="known")),
        "Overlapping": dict(independent, calibration=dict(calibration, work_ids=["000", "cal2"])),
    }
    kwargs = dict(rater="Rater", difference=("R2", "R0"), intervals=True, important_difference=.5)
    result = mfrmpy.with_anchor_sensitivity(reference, **kwargs, scenarios=scenarios)
    title, frame, note = mfrmpy.tables(result, "Anchor sensitivity intervals")[0]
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
    levels = mfrmpy.tables(result, "Anchor sensitivity levels")[0][1].set_index(["Scenario", "Basis", "Level"])
    assert levels.loc[("Known", "conditional", "R0"), "SE"] == 0
    assert levels.loc[("Known", "conditional", "R0"), "Status"] == "fixed"
    assert levels.loc[("Independent", "calibration_propagated", "R0"), "SE"]**2 == pytest.approx(.03)
    assert levels.loc[("Independent", "calibration_propagated", "R1"), "SE"]**2 == pytest.approx(.02)
    assert frame.loc[frame.SE.notna(), "IncludesImportantDifference"].to_list() == [
        low <= .5 <= high for low, high in frame.loc[frame.SE.notna(), ["Lower", "Upper"]].itertuples(index=False)
    ]

    forbid_refit(monkeypatch)
    bad = pd.DataFrame([[1., 2.], [2., 1.]], index=labels, columns=labels)
    with pytest.raises(ValueError, match="positive semidefinite"):
        mfrmpy.with_anchor_sensitivity(reference, **kwargs, scenarios={
            "Invalid": dict(independent, calibration=dict(calibration, covariance=bad))
        })
    path = tmp_path / "independent.mfrm"
    mfrmpy.save_project(path, result)
    restored = mfrmpy.load_project(path)
    other, replayed, other_note = mfrmpy.tables(restored, title)[0]
    assert title == other and note == other_note
    pd.testing.assert_frame_equal(frame, replayed)
    manifest = mfrmpy.export_csv(restored, tmp_path / "csv")[0]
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
    target = mfrmpy.analyze(data, **options)
    source_data = data.copy()
    source_data["Conflict"] = list(reversed(data.Event.iloc[:-1])) + [None]
    source_data["Event"] = np.where(source_data.Rater == "R0", source_data.Event, "new-" + source_data.Event)
    source = mfrmpy.analyze(source_data.iloc[::-1], **options)
    result = source["result"]
    values = dict(zip(result["config"]["facet_levels"]["Rater"], result["params"]["facets"]["Rater"], strict=True))
    fixed = [dict(Facet="Rater", Level=k, Anchor=float(values[k]), Source="calibration") for k in ("R1", "R2")]
    kwargs = dict(rater="Rater", difference=("R2", "R0"), intervals=True)
    calibration = dict(kind="shared", analysis=source, rating_id="Event")
    scenario = dict(anchors=fixed, calibration=calibration)
    for field, pattern in (("Duplicate", "uniquely"), ("Conflict", "different work")):
        with pytest.raises(ValueError, match=pattern):
            mfrmpy.with_anchor_sensitivity(target, **kwargs, scenarios={
                "shared": dict(scenario, calibration=dict(calibration, rating_id=field))})
    with pytest.raises(ValueError, match="native logit"):
        mfrmpy.with_anchor_sensitivity(target, **kwargs, scenarios={
            "shared": dict(scenario, anchors=[dict(fixed[0], Anchor=100.)])})

    other = mfrmpy.analyze(source_data.assign(Person="source-" + source_data.Person), **options)
    coarse = mfrmpy.analyze(source_data, **(options | dict(quad_points=3)))
    coarse_values = dict(zip(coarse["result"]["config"]["facet_levels"]["Rater"],
                             coarse["result"]["params"]["facets"]["Rater"], strict=True))
    covariance = pd.DataFrame(np.eye(2), index=["R1", "R2"], columns=["R1", "R2"])
    analysis = mfrmpy.with_anchor_sensitivity(target, **kwargs, scenarios={
        "linked": scenario,
        "disjoint IDs": dict(scenario, calibration=dict(kind="shared", analysis=other)),
        "IDs only": dict(scenario, calibration=dict(kind="shared", work_ids=["000"])),
        "Covariance only": dict(scenario, calibration=dict(kind="shared", work_ids=["000"], covariance=covariance)),
        "Source numerical hold": dict(anchors=[dict(row, Anchor=float(coarse_values[row["Level"]])) for row in fixed],
                                      calibration=dict(kind="shared", analysis=coarse)),
    })
    table = mfrmpy.tables(analysis, "Anchor sensitivity intervals")[0][1]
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
    mfrmpy.save_project(path, analysis)
    replay = mfrmpy.load_project(path)
    pd.testing.assert_frame_equal(mfrmpy.tables(replay, "Anchor sensitivity intervals")[0][1], table)
    manifest = mfrmpy.export_csv(replay, tmp_path / "csv")[0]
    files = pd.read_csv(manifest).set_index("Title")
    exported = pd.read_csv(manifest.parent / files.loc["Anchor sensitivity intervals", "File"])
    assert exported.loc[exported.Scenario.eq("linked") & exported.Basis.eq("shared_calibration"), "SE"].item() == pytest.approx(linked.SE)
    broken = deepcopy(replay)
    broken["anchor_sensitivity"]["scenarios"][1]["interval"]["shared"]["cross_term"] += 1
    broken["content_fingerprint"] = project.content_fingerprint(broken)
    with pytest.raises(mfrmpy.ProjectError, match="variance terms"):
        project.validate_analysis(broken)


def test_model_routes_tables_and_zero_refit_roundtrip(fitted, tmp_path, monkeypatch):
    before = mfrmpy.tables(fitted)
    forbid_refit(monkeypatch)
    path = tmp_path / "保存.mfrm"
    mfrmpy.save_project(path, fitted)
    restored = mfrmpy.load_project(path)
    assert restored["analysis_id"] == fitted["analysis_id"]
    assert restored["content_fingerprint"] == fitted["content_fingerprint"]
    pd.testing.assert_frame_equal(restored["input_data"], ratings())
    assert restored["input_data"].Person.iloc[0] == "000"
    after = mfrmpy.tables(restored)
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
            manifest, exported = mfrmpy.export_csv(restored, tmp_path / "csv", kind="intervals")
            assert pd.read_csv(exported).Interval.notna().all()
            record = pd.read_csv(manifest).iloc[0]
            assert record.CIEligible and not record.CoverageQualified
    assert {"Step Thresholds", "Separation and Reliability by Facet"}.issubset({title for title, _, _ in after})


@pytest.mark.parametrize("missing_cell", [False, True])
def test_joint_interaction_and_its_qualified_table(tmp_path, monkeypatch, missing_cell):
    data = ratings()
    if missing_cell:
        data = data.loc[~(data.Rater.eq("R2") & data.Task.eq("T0"))].reset_index(drop=True)
    analysis = mfrmpy.analyze(data, **settings(method="MML"),
        joint_settings=dict(facet_a="Rater", facet_b="Task", difference=(("R2", "T0"), ("R0", "T0"))))
    assert analysis["joint_analysis"]["status"] == "computed"
    forbid_refit(monkeypatch)
    path = tmp_path / "joint.mfrm"
    mfrmpy.save_project(path, analysis)
    entries = mfrmpy.tables(mfrmpy.load_project(path))
    title, frame, note = next(entry for entry in entries if entry[0].startswith("Joint interaction:"))
    assert not frame.empty and note
    assert "CIEligible" in frame
    assert frame.loc[frame.Target.eq('["R2", "T0"]'), "Ratings"].item() == (0 if missing_cell else 30)
    assert frame.loc[frame.Kind.eq("difference"), "Ratings"].isna().all()
    assert "zero-count cell" in note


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
    analysis = mfrmpy.analyze(
        data, person="Person", facets=["Task", "SchoolRater"], score="Score",
        rating_min=1, rating_max=5, method="MML", noncenter_facet="SchoolRater", quad_points=61, reltol=1e-12,
        interval_requests=[dict(facet="SchoolRater")],
        bias_requests=[dict(facet_a="SchoolRater", facet_b="Task")],
    )
    args = dict(rater="Rater", group="School", difference=("R1", "R0"), group_difference=("B", "A"),
                cell_facet="SchoolRater")
    return analysis, args, request.param


def test_group_dff_saved_request_tables_and_csv(group_dff_fit, monkeypatch, tmp_path):
    from mfrmpy._core import project

    fit, args, held = group_dff_fit
    forbid_refit(monkeypatch)
    analysis = mfrmpy.with_rater_dff(fit, **args)
    assert "rater_dff" not in fit
    before, overlap, categories = [frame for _, frame, _ in mfrmpy.tables(analysis, "rater_dff")]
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
    pd.testing.assert_series_equal(categories.set_index(["Group", "Rater", "Score"]).Ratings.sort_index(),
                                   observed, check_names=False)
    assert (before.RaterFacet.item(), before.GroupFacet.item(), before.WorkColumn.item()) == ("Rater", "School", "Person")
    assert not before.SupportsFormalInference.item() and not before.CoverageQualified.item()
    if held:
        assert before.AssignmentSupport.item() == "common_location_only"
        assert before.Status.item() == "withheld"
        assert before[["Estimate", "SE", "WaldP"]].isna().all().all()
    else:
        assert before.Status.item() == "model_approximation" and before.SE.item() > 0
        inverted = mfrmpy.with_rater_dff(analysis, **(args | dict(group_difference=("A", "B"))))
        after = mfrmpy.tables(inverted, "rater_dff")[0][1].iloc[0]
        np.testing.assert_allclose([after.Estimate, after.SE, after.Lower, after.Upper, after.WaldP],
            [-before.Estimate.item(), before.SE.item(), -before.Upper.item(), -before.Lower.item(), before.WaldP.item()])
        old = dict(fit, interval_analyses=[])
        old["content_fingerprint"] = project.content_fingerprint(old)
        point = mfrmpy.tables(mfrmpy.with_rater_dff(old, **args), "rater_dff")[0][1].iloc[0]
        assert point.Status == "point_only" and pd.isna(point.SE)
        assert "No retained information" in point.Reason
        mislabelled = dict(fit, input_data=fit["input_data"].assign(School=fit["input_data"].School.map({"A": "B", "B": "A"})))
        mislabelled["content_fingerprint"] = project.content_fingerprint(mislabelled)
        invalid = mfrmpy.tables(mfrmpy.with_rater_dff(mislabelled, **args), "rater_dff")[0][1].iloc[0]
        assert invalid.Status == "withheld" and "Composite levels disagree" in invalid.Reason
    path = tmp_path / "group-dff.mfrm"
    mfrmpy.save_project(path, analysis)
    loaded = mfrmpy.load_project(path)
    for expected, actual in zip((before, overlap, categories), mfrmpy.tables(loaded, "rater_dff"), strict=True):
        pd.testing.assert_frame_equal(expected, actual[1])
    manifest = mfrmpy.export_csv(loaded, tmp_path / "csv")[0]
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
    text = mfrmpy.report_text(loaded, kind="rater_dff")
    assert "Status: " + before.Status.item() in text
    assert "Reason: " + before.Reason.item() in text
    assert "CoverageQualified: False" in text and "SupportsFormalInference: False" in text
    assert mfrmpy.export_bundle(loaded, tmp_path / "dff.zip", kind="rater_dff", plots=[]).is_file()
    _, bias, note = mfrmpy.tables(loaded, "bias")[0]
    assert not bias.SupportsFormalInference.any() and "screening" in note.lower()


@pytest.mark.figures
def test_group_dff_figures_and_html_from_archive(group_dff_fit, monkeypatch, tmp_path):
    pytest.importorskip("matplotlib")
    fit, args, held = group_dff_fit
    data = fit["input_data"]
    planned = data[["Person", "School", "Rater", "Task"]].copy()
    if held:
        planned = pd.concat([planned, pd.DataFrame([dict(Person="B0", School="B", Rater="R1", Task="T0")])],
                            ignore_index=True)
    analysis = mfrmpy.with_rater_dff(fit, **args, planned_assignments=planned)
    path = tmp_path / "plot.mfrm"
    mfrmpy.save_project(path, analysis)
    forbid_refit(monkeypatch)
    restored = mfrmpy.load_project(path)
    _, contrast, note = mfrmpy.tables(restored, "rater_dff")[0]
    row = contrast.iloc[0]
    figure = mfrmpy.plot(restored, "rater_dff")
    assert len(figure.axes) == 2
    if held:
        assert "Observed assignments" in figure.axes[0].texts[0].get_text()
        assert not figure.axes[0].containers
    else:
        assert figure.axes[0].containers[0].has_xerr
        assert "95% model-based interval" in figure.axes[0].get_title()
    assert "An interval spanning zero" in note
    assert any(" ".join(text.split()) == note for text in figure._mfrm_caption["notes"])
    report = mfrmpy.report_html(restored)
    assert "Prespecified group DFF contrast" in report and "Group DFF shared works" in report
    assert "Group DFF category use" in report and "EndpointWorks" in report
    assert any("at an endpoint" in label.get_text() for label in figure.axes[1].texts)
    assert row.Status in report and row.Reason in report and note in report
    dff = {title: frame for title, frame, _ in mfrmpy.tables(restored, "rater_dff")}
    assert "Group DFF assignment coverage" in report
    assert dff["Group DFF assignment coverage"].PlannedSupport.all()
    gaps = dff["Group DFF assignment discrepancies"]
    if held:
        assert gaps.RestoresContrastOnItsOwn.item()
        assert "RestoresContrastOnItsOwn" in report
    else:
        assert gaps.empty
    manifest = mfrmpy.export_csv(restored, tmp_path / "planned-csv")[0]
    entries = pd.read_csv(manifest).set_index("Title")
    assert entries.loc["Group DFF assignment discrepancies", "Rows"] == len(gaps)
    assert entries.loc["Prespecified group DFF contrast", "Note"] == note
    contrast_csv = manifest.parent / entries.loc["Prespecified group DFF contrast", "File"]
    assert pd.read_csv(contrast_csv).Note.item() == note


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
                                         positive_facets=["Rater"])
    fit = mfrmpy.analyze(data, **args, joint_settings=dict(facet_a="Rater", facet_b="Task"))
    path = tmp_path / "category-design.mfrm"
    mfrmpy.save_project(path, fit)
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
                out = mfrmpy.category_design(fit, levels=profile, theta=theta, joint=joint)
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
    fit = mfrmpy.analyze(ratings(), **settings(), anchors=anchor, group_anchors=group)
    profile = dict(Rater="R0", Task="T1")
    out = mfrmpy.category_design(fit, levels=profile)
    assert out["population"] is None and out["origins"]["Person"] == "free"
    assert out["origins"]["Rater"] == "absolute_anchor" and out["origins"]["Task"] == "absolute_group_anchor"
    assert out["anchors"] == anchor and out["group_anchors"] == group
    assert out["terms"].Estimate.iloc[0] == pytest.approx(.7)
    for args in (dict(levels={"Task": "T0"}), dict(levels=dict(profile, Task="missing")),
                 dict(levels=profile, theta=np.nan), dict(levels=profile, joint=True)):
        with pytest.raises(ValueError):
            mfrmpy.category_design(fit, **args)
    sparse = ratings().assign(Task=lambda d: d.Rater)
    held = mfrmpy.category_design(mfrmpy.analyze(sparse, **settings()), levels=dict(Rater="R0", Task="R0"))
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
    analysis = mfrmpy.analyze(data, workflow="gd", gd_settings=gd_settings)
    missing = mfrmpy.analyze(data.iloc[1:], workflow="gd", gd_settings=gd_settings)
    assert analysis["gd_analysis"]["result"]["available"]
    assert missing["gd_analysis"]["result"]["reason_code"] == "missing_cells"
    forbid_refit(monkeypatch)
    for index, value in enumerate((analysis, missing)):
        path = tmp_path / f"gd-{index}.mfrm"
        mfrmpy.save_project(path, value)
        restored = mfrmpy.load_project(path)
        assert restored["content_fingerprint"] == value["content_fingerprint"]
        assert mfrmpy.tables(restored)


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
    analysis = mfrmpy.analyze(data, workflow="gd", gd_settings=settings)
    result = analysis["gd_analysis"]["result"]
    transformed = mfrmpy.analyze(data.assign(Score=3*data.Score+17).sample(frac=1, random_state=9),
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
    mfrmpy.save_project(path, analysis)
    restored = mfrmpy.load_project(path)
    pd.testing.assert_frame_equal(restored["gd_analysis"]["result"]["d_study"], result["d_study"])
    observed = mfrmpy.tables(restored, "gd_observed")[0]
    assert "normal random effects" in observed[2]
    assert "G_lower" in observed[1]
    paths = mfrmpy.export_csv(restored, tmp_path / "csv")
    assert any("G_lower" in p.read_text() for p in paths[1:])
    assert "normal_delta" in mfrmpy.report_html(restored)
    fig = mfrmpy.plot(restored, "gd")
    assert "pointwise" in " ".join(fig._mfrm_caption["notes"])
    import matplotlib.pyplot as plt
    plt.close(fig)


@pytest.mark.parametrize("shape", [(5, 4), (5, 4, 3)])
def test_gd_covariance_matches_gaussian_quadratic_forms(shape):
    from functools import reduce
    from mfrmpy._core import gd_intervals
    data = gd_normal_ratings(shape)
    analysis = mfrmpy.analyze(data, workflow="gd", gd_settings=dict(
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
    missing = mfrmpy.analyze(data.iloc[1:], workflow="gd", gd_settings=settings)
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
    conditional = mfrmpy.analyze(data, workflow="gd", gd_settings=dict(settings,
        fixed_condition=dict(facet="Task", mode="mean", level=None)))
    averaged = data.groupby(["Person", "Rater"], as_index=False).Score.mean()
    direct = mfrmpy.analyze(averaged, workflow="gd", gd_settings=settings)
    left = conditional["gd_analysis"]["result"]["coefficient_intervals"]["observed"]
    right = direct["gd_analysis"]["result"]["coefficient_intervals"]["observed"]
    assert left == right
    forbid_refit(monkeypatch)
    path = tmp_path / "fixed-composite.mfrm"
    mfrmpy.save_project(path, conditional)
    restored = mfrmpy.load_project(path)
    assert "Fixed-facet conditioning remains conditional" in mfrmpy.tables(restored, "gd_observed")[0][2]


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
    a = mfrmpy.analyze(data, workflow="gd", gd_settings=cfg)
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
    b = mfrmpy.analyze(data, workflow="gd", gd_settings=doubled)["gd_analysis"]["result"]
    np.testing.assert_allclose(b["variance_components"].RawVariance, 4*result["variance_components"].RawVariance)
    assert b["observed_coefficients"]["G"] == result["observed_coefficients"]["G"]
    np.testing.assert_allclose(b["selected_plan"]["AbsoluteSEM"], 2*result["selected_plan"]["AbsoluteSEM"])


@pytest.mark.parametrize("shape", [(5, 4), (5, 4, 3)])
def test_multivariate_covariance_full_projection_and_units(shape):
    from functools import reduce
    import itertools
    data = multivariate_ratings(shape)
    cfg = multivariate_settings(data)
    a = mfrmpy.analyze(data, workflow="gd", gd_settings=cfg)["gd_analysis"]["result"]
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
    b = mfrmpy.analyze(changed, workflow="gd", gd_settings=cfg2)["gd_analysis"]["result"]
    np.testing.assert_allclose(b["variance_components"].RawVariance, a["variance_components"].RawVariance, atol=1e-11, rtol=1e-11)


@pytest.mark.figures
def test_multivariate_outputs_roundtrip_and_boundary_components(tmp_path, monkeypatch):
    data = multivariate_ratings()
    cfg = multivariate_settings(data)
    a = mfrmpy.analyze(data, workflow="gd", gd_settings=cfg)
    # Perfect opposite scores cancel in the composite, but signed covariance must survive.
    inverse = data.assign(Language=-data.Content, Style=0.)
    cancel_cfg = dict(cfg, composite_weights={"Content": 1., "Language": 1., "Style": 0.})
    canceled = mfrmpy.analyze(inverse, workflow="gd", gd_settings=cancel_cfg)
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
        mfrmpy.save_project(path, original)
        restored = mfrmpy.load_project(path)
        assert restored["content_fingerprint"] == original["content_fingerprint"]
        assert len(mfrmpy.tables(restored, "gd")) == 7
        covariance = mfrmpy.tables(restored, "gd_covariance")[0][1]
        assert len(covariance) == 63
        assert "ComponentPSD" in mfrmpy.tables(restored, "gd_observed")[0][1]
        paths = mfrmpy.export_csv(restored, tmp_path / label)
        assert any("Covariance" in p.read_text() for p in paths[1:])
        assert "covariance_components" in mfrmpy.report_html(restored)
    import matplotlib.pyplot as plt
    for level in (None, "Content"):
        fig = mfrmpy.plot(a, "gd", level=level, presentation="explained")
        assert ("Composite" if level is None else "Content") in fig._suptitle.get_text()
        if level is None:
            assert "Content=0.2" in fig._supxlabel.get_text()
            assert "not normalized" in fig._supxlabel.get_text()
        plt.close(fig)
    with pytest.raises(ValueError):
        mfrmpy.plot(a, "gd", level="not-a-score")
    fig = mfrmpy.plot(canceled, "gd")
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
            mfrmpy.analyze(data, workflow="gd", gd_settings=dict(cfg, composite_weights=weights))
    for change in (dict(score_col="Content"), dict(score_cols=["Content", "Content"]),
                   dict(coefficient_intervals=dict(method="normal_delta", assumption="normal"))):
        with pytest.raises(ValueError):
            mfrmpy.analyze(data, workflow="gd", gd_settings=dict(cfg, **change))
    bad = data.copy(); bad.loc[0, "Style"] = np.nan
    for frame, reason in ((bad, "invalid_scores"), (data.iloc[:0], "missing_data"), (data.iloc[1:], "missing_cells"),
                          (pd.concat([data,data.iloc[:1]]), "duplicate_cells")):
        assert mfrmpy.check_design(frame, workflow="gd", gd_settings=cfg)["reason_code"] == reason
        unavailable = mfrmpy.analyze(frame, workflow="gd", gd_settings=cfg)
        assert unavailable["gd_analysis"]["result"]["reason_code"] == reason
        path = tmp_path / (reason+".mfrm")
        mfrmpy.save_project(path, unavailable)
        assert mfrmpy.tables(mfrmpy.load_project(path), "gd_metadata")
    fixed_cfg = dict(cfg, random_facets=["Rater"], fixed_condition=dict(facet="Task", mode="mean", level=None))
    conditional = mfrmpy.analyze(data, workflow="gd", gd_settings=fixed_cfg)
    averaged = data.groupby(["Person", "Rater"], as_index=False)[cfg["score_cols"]].mean()
    direct = mfrmpy.analyze(averaged, workflow="gd", gd_settings=dict(cfg, random_facets=["Rater"]))
    np.testing.assert_allclose(conditional["gd_analysis"]["result"]["variance_components"].RawVariance,
                               direct["gd_analysis"]["result"]["variance_components"].RawVariance)
    path = tmp_path / "fixed.mfrm"; mfrmpy.save_project(path, conditional)
    assert mfrmpy.load_project(path)["gd_analysis"]["settings"]["fixed_condition"]["mode"] == "mean"


def test_multivariate_numeric_range_and_archive_identity():
    from copy import deepcopy
    from mfrmpy._core import project
    data = multivariate_ratings((5,4))
    cfg = multivariate_settings(data)
    huge = dict(cfg, composite_weights={s: 1e308 for s in cfg["score_cols"]})
    unavailable = mfrmpy.analyze(data, workflow="gd", gd_settings=huge)
    assert unavailable["gd_analysis"]["result"]["reason_code"] == "invalid_components"
    a = mfrmpy.analyze(data, workflow="gd", gd_settings=cfg)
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
        mfrmpy.analyze(ratings(), **(settings() | changed))


def test_corrupt_project_is_not_accepted(tmp_path):
    path = tmp_path / "bad.mfrm"
    path.write_text("not a project", encoding="utf-8")
    with pytest.raises(mfrmpy.ProjectError):
        mfrmpy.load_project(path)


def test_arrow_backend_fit_and_project_roundtrip(tmp_path, monkeypatch):
    import pyarrow as pa

    data = ratings()
    data.loc[0, "Score"] = np.nan
    expected = mfrmpy.analyze(data, **settings())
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
    analysis = mfrmpy.analyze(arrow, **settings())
    forbid_refit(monkeypatch)
    path = tmp_path / "arrow.mfrm"
    mfrmpy.save_project(path, analysis)
    restored = mfrmpy.load_project(path)
    pd.testing.assert_frame_equal(restored["input_data"], arrow)
    values = restored["input_data"]["Quality"].array.__arrow_array__()
    assert values[0].is_valid and np.isnan(values[0].as_py())
    assert not values[1].is_valid
    assert restored["content_fingerprint"] == analysis["content_fingerprint"]
    pd.testing.assert_frame_equal(mfrmpy.tables(restored, "measures")[0][1],
                                  mfrmpy.tables(expected, "measures")[0][1])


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
    analysis = mfrmpy.analyze(data, **settings())
    forbid_refit(monkeypatch)
    path = tmp_path / "typed-strings.mfrm"
    mfrmpy.save_project(path, analysis)
    restored = mfrmpy.load_project(path)
    assert restored["content_fingerprint"] == analysis["content_fingerprint"]
    assert restored["analysis_id"] == analysis["analysis_id"]
    pd.testing.assert_frame_equal(restored["input_data"], data)
    assert restored["input_data"].Label.dtype.storage == storage
    assert restored["input_data"].Label.iloc[0] == "001"
    assert restored["input_data"].Label.iloc[2] == "nan"
    assert mfrmpy.tables(restored)


@pytest.mark.skipif(importlib.util.find_spec("matplotlib") is None, reason="Optional figures extra")
@pytest.mark.figures
def test_optional_figures_and_report_reuse_retained_results(fitted, monkeypatch):
    forbid_refit(monkeypatch)
    for kind in ("wright", "pathway", "category"):
        level = "T0" if fitted["fit_settings"]["model"] == "PCM" else None
        figure = mfrmpy.plot(fitted, kind, level=level)
        assert figure.axes
        import io
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", dpi=72)
        assert buffer.getvalue().startswith(b"\x89PNG")
    report = mfrmpy.report_html(fitted)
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
    entries = {title: (frame, note) for title, frame, note in mfrmpy.tables(fitted)}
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
    varied_fit = mfrmpy.analyze(varied_ratings(), **settings(model_name, method_name))
    rel, r_note = dict((t, (f, n)) for t, f, n in mfrmpy.tables(varied_fit))["Separation and Reliability by Facet"]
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
    written = mfrmpy.export_csv(varied_fit, tmp_path / "csv_out")
    assert written[0].name == "00_manifest.csv"
    manifest = pd.read_csv(written[0])
    assert manifest["SupportsFormalInference"].eq(False).all()
    assert len(written) == 1 + len(mfrmpy.tables(varied_fit))


def test_audit_size_limit_rank_deficiency_and_non_convergence_are_separated(tmp_path, monkeypatch):
    from copy import deepcopy
    from mfrmpy._core import basic_analysis, engine, output_qualification, project

    # 1) Connected JMLE where dense SVD hit audit_size_limit: unverified dense rank,
    #    yet screening_only conditional SEs remain visible with SupportsFormalInference=False.
    base = mfrmpy.analyze(ratings(), **settings("RSM", "JMLE"))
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
    rank_def = mfrmpy.analyze(disc_data, **settings("RSM", "JMLE"))

    # 3) Non-converged (maxit=1): SEs/intervals withheld and reason is non-convergence,
    #    even when audit_size_limit or fixed-SD MML is also active.
    non_conv_jmle = mfrmpy.analyze(ratings(), **(settings("RSM", "JMLE") | {"maxit": 1}))
    non_conv_mml = mfrmpy.analyze(ratings(), **(settings("RSM", "MML") | {"maxit": 1}))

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
    m_limit = dict((t, f) for t, f, _ in mfrmpy.tables(size_limited))["Measures and Fit"]
    assert m_limit["Basis"].eq("Conditional (audit size limit)").all()
    assert m_limit["SEUse"].eq("screening_only").all()
    assert m_limit["SupportsFormalInference"].eq(False).all()
    assert m_limit["StatusReason"].eq("stat.jmle.identifiability_audit_size_limit").all()
    assert pd.to_numeric(m_limit["SE / SD"], errors="coerce").gt(0).all()

    for label, blocked, expected_reason in (
        ("rank_def", rank_def, "stat.jmle.eta_rank_deficient"),
        ("non_conv_jmle", non_conv_jmle, "stat.estimation.optimizer_termination_unverified"),
        ("non_conv_mml", non_conv_mml, "stat.estimation.optimizer_termination_unverified"),
    ):
        tbls = dict((t, f) for t, f, _ in mfrmpy.tables(blocked))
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
    analysis = mfrmpy.analyze(data, **settings("RSM", "JMLE"))

    tbls = {t: f for t, f, _ in mfrmpy.tables(analysis)}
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
    mml_legacy = deepcopy(mfrmpy.analyze(ratings(), **settings("RSM", "MML")))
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
    mfrmpy.save_project(gz_path, mml_legacy)
    assert gz_path.read_bytes().startswith(project.GZIP_MAGIC)
    assert len(gz_path.read_bytes()) * 3 < len(archive_path.read_bytes())

    forbid_refit(monkeypatch)
    restored = mfrmpy.load_project(archive_path)
    restored_gz = mfrmpy.load_project(gz_path)
    assert restored_gz["content_fingerprint"] == restored["content_fingerprint"]
    assert restored["content_fingerprint"] == mml_legacy["content_fingerprint"]
    assert float(restored["diagnostics"]["measures"].loc[0, "InfitZSTD"]) == 9.0
    assert restored["qualification_at_save"]["calibration_hold_reason"] == "stat.mml_fixed_sd.numerical_qualification_pending"

    re_tables = {t: f for t, f, _ in mfrmpy.tables(restored)}
    re_mf = re_tables["Measures and Fit"]
    assert re_mf.loc[0, "InfitZSTD"] == ""
    assert float(re_mf.loc[0, "SavedInfitZSTD"]) == 9.0
    assert re_mf.loc[0, "FitStatus"] == "zstd_unavailable_low_df"
    assert "degrees of freedom are below 1" in re_mf.loc[0, "FitReason"]
    assert re_mf["SEUse"].eq("screening_only").all()
    assert re_mf["SupportsFormalInference"].eq(False).all()
    assert "SavedReasonCode" in re_mf.columns

    csv_files = mfrmpy.export_csv(restored, tmp_path / "legacy_csv")
    manifest = pd.read_csv(csv_files[0])
    assert manifest["SavedHoldReason"].eq("stat.mml_fixed_sd.numerical_qualification_pending").all()
    measures_csv = pd.read_csv(next(p for p in csv_files if "Measures_and_Fit" in p.name))
    assert pd.isna(measures_csv.loc[0, "InfitZSTD"])
    assert float(measures_csv.loc[0, "SavedInfitZSTD"]) == 9.0

    if importlib.util.find_spec("matplotlib") is not None:
        html_doc = mfrmpy.report_html(restored)
        assert "Saved qualification at archive creation (retained)" in html_doc
        assert "SupportsFormalInference=FALSE" in html_doc
        fig = mfrmpy.plot(restored, "pathway", statistic="InfitZSTD")
        assert fig.axes


@pytest.mark.figures
def test_diagnostic_plots_coordinates_exclusions_and_qualification(monkeypatch):
    pytest.importorskip("matplotlib")
    from copy import deepcopy
    # Exercise the renderer directly for deliberately constructed diagnostic states.
    from mfrmpy._core.desktop_outputs import analysis_figure

    data = varied_ratings()
    an = mfrmpy.analyze(
        data,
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
    pcm_an = mfrmpy.analyze(
        data,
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
    fig_exp = mfrmpy.plot(an, "expected")
    eta = fig_exp.axes[0].lines[-1].get_xdata()
    weights = np.exp(np.outer(eta, np.arange(len(steps) + 1)) - np.r_[0.0, np.cumsum(steps)])
    probs = weights / weights.sum(axis=1, keepdims=True)
    ks = np.arange(len(steps) + 1, dtype=float)
    expected_score = probs @ ks
    np.testing.assert_allclose(fig_exp.axes[0].lines[-1].get_ydata(), expected_score, rtol=1e-12)
    assert mfrmpy.plot(an, "tcc").axes

    fig_info = mfrmpy.plot(an, "information", presentation="manuscript")
    info_expected = np.maximum((probs * (ks - expected_score[:, None]) ** 2).sum(axis=1), 1e-12)
    sem_expected = 1.0 / np.sqrt(info_expected)
    np.testing.assert_allclose(fig_info.axes[0].lines[0].get_ydata(), info_expected, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(fig_info.axes[1].lines[0].get_ydata(), sem_expected, rtol=1e-11, atol=1e-12)
    assert fig_info.axes[0].get_title() == "Category information"
    assert "SupportsFormalInference=FALSE" in " ".join(fig_info._mfrm_caption["notes"])

    # PCM multi-level overlay when level=None vs single-level when level="T0"
    assert len(mfrmpy.plot(pcm_an, "step").axes[0].lines) >= 3  # zero ref + 2 Task ladders
    assert len(mfrmpy.plot(pcm_an, "thresholds", level="T0").axes[0].lines) == 2

    # Disordered steps highlight crossing without mutating archive
    disordered = deepcopy(an)
    disordered["result"]["params"]["steps"] = np.array([0.6, -0.6])
    fig_dis = analysis_figure(disordered, "step")
    assert "disordered" in fig_dis._mfrm_caption["title"].lower()

    # 2. Facet / rater_severity: screening intervals on converged, point-only on rank-deficient, withheld on non-converged
    fig_rater = mfrmpy.plot(an, "rater_severity")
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
    for stat in ("Infit", "Outfit", "InfitZSTD", "OutfitZSTD"):
        assert mfrmpy.plot(an, "pathway", statistic=stat).axes
        assert mfrmpy.plot(an, "bubble", statistic=stat).axes
    assert mfrmpy.plot(an, "fit_pathway", statistic="Outfit").axes

    low_df = deepcopy(pcm_an)
    low_df["diagnostics"]["measures"].loc[
        low_df["diagnostics"]["measures"]["Facet"].eq("Rater"), ["DF_Outfit", "DF_Outfit_FACETS"]
    ] = 0.4
    fig_bub_low = analysis_figure(low_df, "bubble", facet="Rater", statistic="OutfitZSTD")
    assert any("degrees of freedom < 1" in " ".join(t.get_text().split()) for t in fig_bub_low.axes[0].texts)

    # 4. Fair average coordinates match report_tables
    fig_fair = mfrmpy.plot(an, "fair_average", facet="Rater")
    r_tbl = an["report_tables"]["Rater"]
    pts = fig_fair._mfrm_hover_points[0][0].get_offsets()
    np.testing.assert_allclose(pts[:, 0], r_tbl["ObservedAverage"].to_numpy(dtype=float))
    np.testing.assert_allclose(pts[:, 1], r_tbl["FairM"].to_numpy(dtype=float))

    # 5. Unexpected, Residual Q-Q (excluding extreme persons), PCA loadings, Bias ranked, and HTML report
    assert mfrmpy.plot(an, "unexpected").axes
    fig_qq = mfrmpy.plot(an, "residual_qq")
    qq_df = fig_qq._mfrm_hover_points[0][1]
    ext_persons = set(
        an["result"]["facets"]["person"]
        .loc[an["result"]["facets"]["person"]["ExtremeScorePattern"].fillna(False), "Person"]
        .astype(str)
    )
    assert not (set(qq_df["Person"].astype(str)) & ext_persons)

    fig_load = mfrmpy.plot(an, "pca_loadings")
    assert len(fig_load.axes[0].get_yticklabels()) == len(an["diagnostics"]["pca"]["loadings"])
    assert mfrmpy.plot(an, "residual_pca").axes

    fig_br = mfrmpy.plot(an, "bias_ranked", index=0)
    assert fig_br.axes
    report = mfrmpy.report_html(an)
    assert "S.E." not in report and "LR Prob." not in report


@pytest.mark.figures
def test_boundary_scenarios_all_ones_category_gaps_disconnected_mml_and_zero_df(tmp_path, monkeypatch):
    import warnings

    def table_map(analysis):
        return {title: (frame, note) for title, frame, note in mfrmpy.tables(analysis)}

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
    ep_jmle = mfrmpy.analyze(
        ep_df,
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
    assert pd.notna(pd.to_numeric(ep_mf.loc[("Rater", "R_all1"), "SavedEstimate"], errors="coerce"))
    ep_rel = ep_tbls["Separation and Reliability by Facet"][0]
    ep_r_rel = ep_rel.loc[ep_rel["Facet"].eq("Rater")].iloc[0]
    assert int(ep_r_rel["EstimateAvailable"]) == 2 and int(ep_r_rel["ExcludedLevels"]) == 1

    # Case B: Fixed-SD MML with noncenter_facet="Person" (centered Rater & Task) has a genuinely finite MLE for single endpoint rater.
    ep_mml_case_b = mfrmpy.analyze(
        ep_df,
        person_col="Person",
        facet_cols=["Rater", "Task"],
        score_col="Score",
        rating_min=1,
        rating_max=4,
        model="RSM",
        method="MML",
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
        opp_mml = mfrmpy.analyze(
            pd.DataFrame(opp_rows),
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
    int_rsm = mfrmpy.analyze(
        int_df,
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

    int_pcm = mfrmpy.analyze(
        int_df,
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
    gap_an = mfrmpy.analyze(
        gap_df,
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
    b_gap_an = mfrmpy.analyze(
        b_gap_df,
        person_col="Person",
        facet_cols=["Rater", "Task"],
        score_col="Score",
        rating_min=0,
        rating_max=3,
        model="RSM",
        method="JMLE",
    )
    b_gap_path = tmp_path / "boundary_gap.mfrm"
    mfrmpy.save_project(b_gap_path, b_gap_an)
    forbid_refit(monkeypatch)
    b_gap_re = mfrmpy.load_project(b_gap_path)
    monkeypatch.undo()
    b_re_mf = table_map(b_gap_re)["Measures and Fit"][0]
    assert b_re_mf["SEUse"].ne("screening_only").all()
    assert (b_re_mf["StatusReason"] == "stat.category.unobserved_boundary_category").any()
    if importlib.util.find_spec("matplotlib") is not None:
        fig_step_held = mfrmpy.plot(b_gap_re, "step")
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
    disc_mml = mfrmpy.analyze(
        disc_df,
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
    assert "person_facet_connectivity" in disc_iv_note
    assert disc_tbls["Joint interaction: Rater × Task"][0]["Use"].eq("Withheld").all()
    assert disc_tbls["Bias: Rater × Task"][0]["Use"].eq("Unavailable").all()

    disc_jmle = mfrmpy.analyze(
        disc_df,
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
    one_obs_an = mfrmpy.analyze(
        one_obs_df,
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
    canonical = mfrmpy.analyze(
        df,
        person_col="Person",
        facet_cols=["Rater", "Task"],
        score_col="Score",
        rating_min=0,
        rating_max=2,
        method="MML",
        quad_points=15,
        maxit=80,
    )
    aliased = mfrmpy.analyze(
        df,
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
        mfrmpy.analyze(df, person="Person", person_col="Person", facets=["Rater"], score="Score", rating_min=0, rating_max=2)
    with pytest.raises(ValueError):
        mfrmpy.analyze(df, person="Person", facets=["Rater", "Task"], score="Score", rating_min=True, rating_max=2)

    # 3) tables(analysis, kind=...) filtering + summary(analysis) without refitting
    gd_an = mfrmpy.analyze(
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
    assert [t for t, _, _ in mfrmpy.tables(aliased, "measures")] == ["Measures and Fit"]
    assert [t for t, _, _ in mfrmpy.tables(aliased, "estimates")] == ["Measures and Fit"]
    assert [t for t, _, _ in mfrmpy.tables(aliased, "reliability")] == ["Separation and Reliability by Facet"]
    assert len(mfrmpy.tables(aliased, "agreement")) == 2
    assert len(mfrmpy.tables(aliased, "agreement_summary")) == 1
    assert len(mfrmpy.tables(aliased, "pairwise_agreement")) == 1
    assert [t for t, _, _ in mfrmpy.tables(aliased, ("design", "categories"))] == [
        "Analysis Design and Retained Ratings",
        "Observed Category Use",
    ]
    assert len(mfrmpy.tables(gd_an, "gd")) == 5
    assert [t for t, _, _ in mfrmpy.tables(gd_an, "gd_variance")] == ["G/D: variance_components"]
    with pytest.raises(ValueError, match="Unknown table kind"):
        mfrmpy.tables(aliased, "nonexistent_kind")

    s_mfrm = mfrmpy.summary(aliased).set_index("Field")["Value"].to_dict()
    assert s_mfrm["Workflow"] == "mfrm"
    assert s_mfrm["Model"] == "RSM" and s_mfrm["Method"] == "MML"
    assert "measures" in s_mfrm["AvailableTables"]
    assert "rater_severity" in s_mfrm["AvailablePlots"]

    s_gd = mfrmpy.summary(gd_an).set_index("Field")["Value"].to_dict()
    assert s_gd["Workflow"] == "gd" and s_gd["Available"] == "True"
    assert s_gd["AvailableTables"] == "gd" and s_gd["AvailablePlots"] == "gd"

    # 4) report_html accepts facet/statistic aliases matching plot()
    if importlib.util.find_spec("matplotlib") is not None:
        h1 = mfrmpy.report_html(aliased, pathway_facet="Rater", pathway_statistic="Outfit")
        h2 = mfrmpy.report_html(aliased, facet="Rater", statistic="Outfit")
        assert h1 == h2
        with pytest.raises(ValueError, match="facet or pathway_facet"):
            mfrmpy.report_html(aliased, facet="Rater", pathway_facet="Task")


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

    jmle = mfrmpy.analyze(
        df, person="Person", facets=["Rater", "Task"], score="Score",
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

    mml = mfrmpy.analyze(
        df, person="Person", facets=["Rater", "Task"], score="Score",
        rating_min=0, rating_max=3, model="RSM", method="MML", quad_points=81, maxit=1000, reltol=1e-12,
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

    rel_tbl = mfrmpy.tables(mml, "reliability")[0][1]
    r_rel = rel_tbl.loc[(rel_tbl["Facet"] == "Rater") & (rel_tbl["SEMode"] == "model") & (rel_tbl["DistributionBasis"] == "sample")].iloc[0]
    p_rel = rel_tbl.loc[(rel_tbl["Facet"] == "Person") & (rel_tbl["SEMode"] == "model") & (rel_tbl["DistributionBasis"] == "population")].iloc[0]
    assert float(r_rel["Reliability"]) == pytest.approx(0.94417929, abs=5e-4)  # public table rounded to 3 dp: 0.944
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
    mml_default = mfrmpy.analyze(
        df, person="Person", facets=["Rater", "Task"], score="Score",
        rating_min=0, rating_max=3, model="RSM", method="MML",
        interval_requests=[{"facet": "Rater", "difference": ["R1", "R4"]}],
        joint_settings={"facet_a": "Rater", "facet_b": "Task"},
        bias_requests=[{"facet_a": "Rater", "facet_b": "Task"}],
    )
    assert mml_default["fit_settings"]["quad_points"] == 31
    assert mml_default["result"]["config"]["quad_points"] == 31
    iv_def = mfrmpy.tables(mml_default, "intervals")[0][1]
    assert iv_def["Use"].eq("Approximate").all()
    assert iv_def["SupportsFormalInference"].eq(False).all()
    assert iv_def["Reason"].eq("").all()

    mml_q15 = mfrmpy.analyze(
        df, person="Person", facets=["Rater", "Task"], score="Score",
        rating_min=0, rating_max=3, model="RSM", method="MML", quad_points=15,
        interval_requests=[{"facet": "Rater"}],
    )
    iv_q15 = mfrmpy.tables(mml_q15, "intervals")[0][1]
    assert iv_q15["Use"].eq("Withheld").all()
    assert iv_q15["SupportsFormalInference"].eq(False).all()
    assert iv_q15["Reason"].str.contains("quadrature_score_shift|full_covariance_change").all()

    with pytest.raises(ValueError, match="only to MML"):
        mfrmpy.analyze(df, person="Person", facets=["Rater", "Task"], score="Score", rating_min=0, rating_max=3, method="JMLE", quad_points=31)

    # A2: Step Thresholds table (RSM & PCM × JMLE & MML + disordered steps + category hold)
    # GH31 passes the structural check here but posterior SDs are unstable.
    held_steps = mfrmpy.tables(mml_default, "steps")[0][1]
    assert held_steps.SEUse.eq("withheld").all()
    assert held_steps.Estimate.notna().all()
    mml_checked = mfrmpy.analyze(
        df, person="Person", facets=["Rater", "Task"], score="Score",
        rating_min=0, rating_max=3, method="MML", quad_points=61, reltol=1e-12,
        bias_requests=[{"facet_a": "Rater", "facet_b": "Task"}],
    )
    st_mml = mfrmpy.tables(mml_checked, "steps")[0][1]
    assert mfrmpy.tables(mml_default, "thresholds")[0][0] == "Step Thresholds"
    assert list(st_mml["Step"]) == ["Step_1", "Step_2", "Step_3"]
    assert list(st_mml["Transition"]) == ["0->1", "1->2", "2->3"]
    assert st_mml["StepFacet"].eq("Common").all()
    assert st_mml["SEUse"].eq("screening_only").all()
    assert st_mml["SupportsFormalInference"].eq(False).all()
    assert pd.to_numeric(st_mml["SE"]).gt(0).all()  # includes final sum-to-zero step SE!
    assert st_mml["Disordered"].eq(False).all()

    pcm_jmle = mfrmpy.analyze(
        df, person="Person", facets=["Rater", "Task"], score="Score",
        rating_min=0, rating_max=3, model="PCM", step_facet="Task", method="JMLE",
    )
    st_pcm = mfrmpy.tables(pcm_jmle, "steps")[0][1]
    assert set(st_pcm["StepFacet"]) == {"T1", "T2", "T3"}
    assert len(st_pcm) == 9
    assert st_pcm["SEUse"].eq("screening_only").all()
    assert pd.to_numeric(st_pcm["SE"]).gt(0).all()

    # Disordered intermediate category (rare score=1 produces tau_2 < tau_1 => Disordered=True)
    dis_df = df.copy()
    dis_df.loc[dis_df["Score"] == 1, "Score"] = 2
    dis_df.loc[dis_df.index[:3], "Score"] = 1
    dis_an = mfrmpy.analyze(dis_df, person="Person", facets=["Rater", "Task"], score="Score", rating_min=0, rating_max=3)
    st_dis = mfrmpy.tables(dis_an, "steps")[0][1].set_index("Step")
    assert bool(st_dis.loc["Step_2", "Disordered"]) is True
    assert float(st_dis.loc["Step_2", "Spacing"]) < 0.0

    # Unobserved internal category withholds step estimates and SEs
    gap_df = df.copy()
    gap_df.loc[gap_df["Score"] == 1, "Score"] = 2
    gap_an = mfrmpy.analyze(gap_df, person="Person", facets=["Rater", "Task"], score="Score", rating_min=0, rating_max=3)
    st_gap = mfrmpy.tables(gap_an, "steps")[0][1]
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

    mml_cases = mfrmpy.analyze(
        df, person="Person", facets=["Rater", "Task"], score="Score",
        rating_min=0, rating_max=3, model="RSM", method="MML",
        noncenter_facet="Task", positive_facets=["Rater"],
        quad_points=81, maxit=1000, reltol=1e-12,
        interval_requests=[{"facet": "Rater", "difference": ["R1", "R4"]}],
    )
    mml_cases_neg = mfrmpy.analyze(
        df, person="Person", facets=["Rater", "Task"], score="Score",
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
    sum_cases = mfrmpy.summary(mml_cases).set_index("Field")["Value"].to_dict()
    assert sum_cases["NoncenterFacet"] == "Task"
    assert sum_cases["PositiveFacets"] == "Rater"
    assert "steps" in sum_cases["AvailableTables"]

    # A4: Conditional Bias screening table + withholding under calibration block + .mfrm zero-refit reload
    assert mfrmpy.tables(mml_default, "bias")[0][1]["Use"].isin(["withheld", "Unavailable"]).all()
    bias_tbl = mfrmpy.tables(mml_checked, "bias")[0][1]
    assert bias_tbl["Use"].eq("screening_only").all()
    assert bias_tbl["SupportsFormalInference"].eq(False).all()
    raw_b = mml_checked["bias_analyses"][0]["result"]["table"]
    np.testing.assert_allclose(pd.to_numeric(bias_tbl["BiasSize"]), raw_b["Bias Size"].round(3))
    np.testing.assert_allclose(pd.to_numeric(bias_tbl["SE"]), raw_b["S.E."].round(3))
    np.testing.assert_allclose(pd.to_numeric(bias_tbl["Z"]), raw_b["Standardized Bias"].round(3))
    np.testing.assert_allclose(pd.to_numeric(bias_tbl["LR_ChiSq"]), raw_b["LR ChiSq"].round(3))
    np.testing.assert_allclose(pd.to_numeric(bias_tbl["LR_Prob"]), raw_b["LR Prob."].round(4))

    nonconv_bias = mfrmpy.analyze(
        df, person="Person", facets=["Rater", "Task"], score="Score",
        rating_min=0, rating_max=3, maxit=1, bias_requests=[{"facet_a": "Rater", "facet_b": "Task"}],
    )
    b_held = mfrmpy.tables(nonconv_bias, "bias")[0][1]
    assert b_held["Use"].eq("withheld").all()
    assert b_held[["SE", "Z", "LR_ChiSq", "LR_Prob"]].eq("").all().all()
    assert b_held["StatusReason"].eq("stat.estimation.optimizer_termination_unverified").all()

    nc_path = tmp_path / "cases_pos.mfrm"
    mfrmpy.save_project(nc_path, mml_cases)
    forbid_refit(monkeypatch)
    nc_re = mfrmpy.load_project(nc_path)
    assert nc_re["fit_settings"]["noncenter_facet"] == "Task"
    assert nc_re["fit_settings"]["positive_facets"] == ["Rater"]
    pd.testing.assert_frame_equal(mfrmpy.tables(nc_re, "steps")[0][1], mfrmpy.tables(mml_cases, "steps")[0][1])
    pd.testing.assert_frame_equal(mfrmpy.tables(nc_re, "intervals")[0][1], mfrmpy.tables(mml_cases, "intervals")[0][1])


def test_public_score_preparation_and_preflight():
    data = ratings().astype({"Score": float})
    original = data.Score.copy()
    data.loc[data.Score.eq(1), "Score"] -= 1e-10
    data = data.rename(columns={"Rater": "score_k"})
    cols = dict(person="Person", facets=["score_k", "Task"], score="Score", rating_min=0, rating_max=2)
    fit = mfrmpy.analyze(data, **cols)
    prepared = fit["result"]["prep"]["data"]
    assert prepared.score_k.astype(str).tolist() == data.score_k.tolist()
    np.testing.assert_array_equal(prepared.Score, original)
    assert mfrmpy.check_design(pd.concat([data, data]), **cols)["density_pct"] == 100
    for invalid in [1.5, np.inf]:
        bad = data.copy()
        bad.iloc[0, bad.columns.get_loc("Score")] = invalid
        assert not mfrmpy.check_design(bad, **cols)["ok"]
        with pytest.raises(ValueError, match="row"):
            mfrmpy.analyze(bad, **cols)


def test_anchor_labels_and_unknown_rank():
    data = ratings()
    data.loc[data.Rater.eq("R1"), "Rater"] = " R1 "
    cols = dict(person="Person", facets=["Rater", "Task"], score="Score", rating_min=0, rating_max=2)
    anchor = [dict(Facet="Rater", Level="R1", Anchor=-0.6)]
    assert mfrmpy.check_design(data, **cols, anchors=anchor)["ok"]
    fit = mfrmpy.analyze(data, **cols, anchors=anchor)
    assert "R1" in fit["result"]["prep"]["levels"]["Rater"]
    data.loc[2, "Rater"] = "R1"
    assert not mfrmpy.check_design(data, **cols, anchors=anchor)["ok"]
    with pytest.raises(ValueError, match="R1"):
        mfrmpy.analyze(data, **cols, anchors=anchor)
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
    fit = mfrmpy.analyze(data, workflow="gd", gd_settings=cfg)
    result = fit["gd_analysis"]["result"]
    assert result["available"]
    for _, frame, _ in mfrmpy.tables(fit, ("gd_observed", "gd_selected")):
        np.testing.assert_allclose(frame[["G", "Phi"]].iloc[0], expected, equal_nan=True)
    for coeff in (result["observed_coefficients"], result["selected_plan"]):
        np.testing.assert_allclose([coeff["G"],coeff["Phi"]], expected, equal_nan=True)


@pytest.mark.parametrize("model,method", [("RSM", "JMLE"), ("PCM", "JMLE"), ("RSM", "MML")])
def test_fit_saved_before_selected_diagnostics(model, method, tmp_path, monkeypatch):
    from mfrmpy._core import engine, project, desktop_analysis
    kwargs = settings(model, method)
    full = mfrmpy.analyze(ratings(), **kwargs)
    original = engine.mfrm_diagnostics
    def fail(*args, **kwargs):
        raise AssertionError("Unrequested computation")
    monkeypatch.setattr(engine, "mfrm_diagnostics", fail)
    fit = mfrmpy.fit(ratings(), **kwargs)
    assert fit["computed_outputs"] == [] and "scorefile" not in fit
    path = tmp_path / "fit.mfrm"
    mfrmpy.save_project(path, fit)
    restored = mfrmpy.load_project(path)
    monkeypatch.setattr(engine, "mfrm_estimate", fail)
    with pytest.raises(AssertionError, match="Unrequested"):
        mfrmpy.diagnose(restored, outputs="measures")
    project.validate_analysis(restored)
    monkeypatch.setattr(engine, "mfrm_diagnostics", original)
    measures = mfrmpy.diagnose(restored, outputs="measures")
    assert restored["computed_outputs"] == []
    assert measures["computed_outputs"] == ["measures"]
    assert measures["analysis_id"] == full["analysis_id"]
    pd.testing.assert_frame_equal(mfrmpy.tables(measures, "measures")[0][1], mfrmpy.tables(full, "measures")[0][1])
    completed = mfrmpy.diagnose(measures, outputs=["agreement", "scorefile"])
    for expected, actual in zip(mfrmpy.tables(full), mfrmpy.tables(completed), strict=True):
        assert expected[0] == actual[0] and expected[2] == actual[2]
        pd.testing.assert_frame_equal(expected[1], actual[1])
    pd.testing.assert_frame_equal(full["scorefile"], completed["scorefile"])
    mfrmpy.save_project(path, completed)
    completed = mfrmpy.load_project(path)
    monkeypatch.setattr(engine, "mfrm_diagnostics", fail)
    assert mfrmpy.diagnose(completed) is completed
    monkeypatch.setattr(desktop_analysis, "_step_thresholds_table", fail)
    monkeypatch.setattr(desktop_analysis, "_agreement_and_alpha_tables", fail)
    assert len(mfrmpy.tables(completed, "measures")) == 1


def test_selected_outputs_reuse_observations_and_probabilities(monkeypatch):
    from unittest.mock import Mock
    from mfrmpy._core import engine, project
    obs = Mock(wraps=engine.compute_obs_table)
    probs = Mock(wraps=engine.compute_prob_matrix)
    monkeypatch.setattr(engine, "compute_obs_table", obs)
    monkeypatch.setattr(engine, "compute_prob_matrix", probs)
    analysis = mfrmpy.analyze(ratings(), **settings())
    assert obs.call_count == probs.call_count == 1
    assert not analysis.get("computed_outputs")
    validation = Mock(wraps=project.validate_analysis)
    monkeypatch.setattr(project, "validate_analysis", validation)
    assert len(mfrmpy.tables(analysis, "measures")) == 1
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
        summary = mfrmpy.summary(fit).set_index("Field")["Value"]
        assert summary["ComputedOutputs"] == "none"
        assert "measures" in summary["PendingOutputs"]
        assert "rater_severity" not in summary["AvailablePlots"]
    with pytest.raises(ValueError, match="diagnose"):
        mfrmpy.plot(fit, "pathway")
    report = mfrmpy.report_html(fit)
    assert "Computed outputs: none" in report
    assert "Measures and Fit" not in report
    outputs = mfrmpy.diagnose(fit, outputs="agreement")
    assert mfrmpy.tables(outputs, "measures") == []
    assert mfrmpy.tables(outputs, "agreement")
    outputs = mfrmpy.diagnose(outputs, outputs="pca")
    assert outputs["computed_outputs"] == ["agreement", "pca"]
    assert mfrmpy.tables(outputs, "Residual PCA: First-Contrast Loadings")
    manifest = mfrmpy.export_csv(outputs, tmp_path / "csv")[0]
    assert "Measures and Fit" not in pd.read_csv(manifest).Title.tolist()
    mfrmpy.save_project(tmp_path / "partial.mfrm", outputs)
    monkeypatch.setattr(engine, "mfrm_estimate", lambda *a, **k: pytest.fail("refit"))
    restored = mfrmpy.load_project(tmp_path / "partial.mfrm")
    assert restored["computed_outputs"] == ["agreement", "pca"]
    assert "agreement, pca" in mfrmpy.report_html(restored)


def test_partial_anchor_links_only_estimable_levels(tmp_path):
    cols = dict(person="Person", facets=["Rater", "Task"], score="Score", rating_min=0, rating_max=2)
    data = ratings()
    data = data.loc[(data.Person.astype(int) % 3 == 0) == data.Rater.eq("R2")]
    anchor = dict(Facet="Rater", Level="R0", Anchor=-0.6)
    fit = mfrmpy.analyze(data, **cols, method="MML", anchors=[anchor])
    path = tmp_path / "partial.mfrm"
    mfrmpy.save_project(path, fit)
    for record in [fit, mfrmpy.load_project(path)]:
        table = mfrmpy.tables(record, "measures")[0][1].set_index(["Facet", "Level"])
        assert table.loc[("Rater", "R2"), "SEUse"] == "withheld"
        # Assignment support does not supply a numerical covariance review for
        # the anchored population-mean model. Keep its point, withhold its SE.
        assert table.loc[("Rater", "R1"), "SEUse"] == "withheld"
        assert pd.notna(table.loc[("Rater", "R1"), "Estimate"])
    # A mean across both cohorts supplies a single equation for two independent shifts.
    group = [dict(Facet="Rater", Level=level, Group="reference", GroupValue=0)
             for level in ("R0", "R2")]
    record = mfrmpy.analyze(data, **cols, method="MML", group_anchors=group)
    table = mfrmpy.tables(record, "measures")[0][1]
    assert table.loc[table.Facet.eq("Rater"), "SEUse"].eq("withheld").all()


def test_empty_csv_selection_preserves_last_export_and_allows_retry(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    analysis = mfrmpy.fit(ratings(), **settings())
    dest = Path("results_csv")
    assert mfrmpy.export_csv(analysis, dest, kind="bias") == []
    assert not dest.exists()
    paths = mfrmpy.export_csv(analysis, dest, kind="steps")
    assert paths == [dest / "00_manifest.csv", dest / pd.read_csv(paths[0]).File.item()]
    original = {path: path.read_bytes() for path in paths}
    assert mfrmpy.export_csv(analysis, dest, kind="bias") == []
    assert {path: path.read_bytes() for path in paths} == original
    assert all(path.exists() for path in mfrmpy.export_csv(analysis, dest, kind="steps"))
    # A directory last written by an older empty export can be reused.
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "00_manifest.csv").write_bytes(b"\r\n")
    user_file = legacy / "notes.csv"
    user_file.write_bytes(b"notes")
    manifest, table = mfrmpy.export_csv(analysis, legacy, kind="steps")
    assert (legacy / pd.read_csv(manifest).File.item()) == table
    assert user_file.read_bytes() == b"notes"


def test_export_switches_complete_sets_and_preserves_user_files(tmp_path, monkeypatch):
    from mfrmpy._core import project
    opts = dict(facet_a="Rater", facet_b="Task", omit_extreme=False)
    a = mfrmpy.analyze(ratings(), **settings(), bias_requests=[opts])
    b = mfrmpy.analyze(ratings(), **settings())
    old = mfrmpy.export_csv(a, tmp_path)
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
            mfrmpy.export_csv(b, tmp_path)
    assert old[0].read_bytes() == manifest and all(p.exists() for p in old)
    latest = mfrmpy.export_csv(b, tmp_path)
    current = pd.read_csv(latest[0])
    assert all((tmp_path / name).is_file() for name in current.File)
    assert current.ContentFingerprint.eq(b["content_fingerprint"]).all()
    assert all(not p.exists() for p in old[1:]) and mine.read_text() == "my work"


@pytest.mark.figures
def test_rater_profile_respects_positive_direction_and_facet_role():
    pytest.importorskip("matplotlib")
    an = mfrmpy.analyze(ratings(), **settings(), positive_facets=["Rater"])
    fig = mfrmpy.plot(an, "rater_severity")
    assert "leniency" in fig._mfrm_caption["title"]
    assert "raise" in fig.axes[0].get_xlabel()
    assert "Rater" not in mfrmpy.plot(an, "rater_severity", facet="Task")._mfrm_caption["title"]


@pytest.mark.figures
def test_default_plot_keeps_caption_outside_and_accepts_a_custom_title(monkeypatch, tmp_path):
    from mfrmpy._core import desktop_outputs, project

    an = mfrmpy.analyze(ratings(), **settings())
    bare = mfrmpy.plot(an, "wright")
    explained = mfrmpy.plot(an, "wright", presentation="explained")
    assert not bare.texts
    assert bare._mfrm_caption == explained._mfrm_caption
    assert explained._suptitle.get_text() == bare._mfrm_caption["title"] == "Wright map"
    assert [ax.get_title() for ax in bare.axes] == [ax.get_title() for ax in explained.axes]
    custom = bare.suptitle("Three tasks")
    assert custom in bare.texts and custom.get_visible()

    monkeypatch.setattr(desktop_outputs, "figure_choices", lambda _: [("Map of the fitted data", {"kind": "wright"})])
    assert "<em>Wright map</em>" in mfrmpy.report_html(an)
    an["view_settings"] = dict(figure="wright", facet="", statistic="Infit", presentation="explained")
    an["content_fingerprint"] = project.content_fingerprint(an)
    path = tmp_path / "explained.mfrm"
    mfrmpy.save_project(path, an)
    an = mfrmpy.load_project(path)
    assert "<em>Wright map</em>" not in mfrmpy.report_html(an)
    assert "<em>Wright map</em>" in mfrmpy.report_html(an, presentation="manuscript")
    monkeypatch.setattr(desktop_outputs, "figure_choices", lambda _: [("Wright map", {"kind": "wright"})])
    html = mfrmpy.report_html(an, presentation="manuscript")
    assert "<h2>Wright map</h2>" in html and "<em>Wright map</em>" not in html
