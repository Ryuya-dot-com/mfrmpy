"""Public result API and its boundary with the portable dictionary format."""
import inspect

import pandas as pd
import pytest

import mfrmpy as mf
from mfrmpy._core import desktop_analysis, engine, project
from mfrmpy.types import AnalysisSettings, DesignSettings, FitSettings


def ratings():
    return pd.DataFrame([(f"private-{p}", f"R{r}", (p+r) % 3)
                         for p in range(12) for r in range(3)],
                        columns=["Work", "Rater", "Score"])


SETTINGS = dict(person="Work", facets=["Rater"], score="Score", rating_min=0, rating_max=2)
GD = dict(object_facet="Work", random_facets=["Rater"])


def test_public_result_methods_have_no_module_aliases():
    methods = {"with_fair_average", "with_selection_ledger", "jmle_bias_check", "diagnose", "category_design", "with_rater_dff", "with_anchor_sensitivity",
               "summary", "tables", "plot", "save", "report", "export"}
    assert {k for k, v in vars(mf.Analysis).items() if not k.startswith("_") and callable(v)} == methods
    removed = {"analyze", "check_presentation_order", "report_text", "report_html", "export_csv", "export_out",
               "export_bundle", "save_project"} | methods
    assert not removed.intersection(vars(mf))
    functions = {k for k in mf.__all__ if inspect.isfunction(getattr(mf, k))}
    assert functions == {"fit", "read_ratings", "load_project", "load_example", "check_design", "check_rater_contrast", "compare_raters", "compare_criterion_ties", "check_reader_step_ties", "prepare_second_criterion", "compare_reader_experiment", "check_within_reader_ties", "plan_scoring_experiment", "compare_scoring_experiment", "plan_overlap", "review_rubric", "plan_workshop",
                         "prepare_rater_dff_data", "generate_rating_schedule", "check_rating_schedule",
                         "compare_rating_schedules", "compare_assumptions", "paired_rater_interval",
                         "allocate_double_ratings", "audit_double_ratings", "paired_task_contrast",
                         "calibrated_group_contrast", "plan_calibrated_contrast",
                         "parallel_group_contrast", "plan_group_contrast", "conditional_rater_contrast", "plan_replay", "bootstrap_residual_pca"}
    assert set(mf.__all__) - functions == {"Analysis", "ProjectError", "RatingDesign", "__version__"}


def test_public_signatures_match_shipped_type_stubs():
    """Check names, required parameters and calling conventions without importing stub code."""
    import ast
    from pathlib import Path

    module = ast.parse(Path(mf.__file__).with_suffix(".pyi").read_text(encoding="utf-8"))
    cls, = [n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "Analysis"]
    reexports = {alias.asname for n in module.body if isinstance(n, ast.ImportFrom)
                 for alias in n.names if alias.asname == alias.name}
    functions = {name for name in mf.__all__ if inspect.isfunction(getattr(mf, name))}
    methods = {k for k, v in vars(mf.Analysis).items() if not k.startswith("_") and callable(v)}
    assert {n.name for n in module.body if isinstance(n, ast.FunctionDef)} | reexports == (
        functions | {"RatingDesign", "ProjectError"})
    assert {n.name for n in cls.body if isinstance(n, ast.FunctionDef)} == methods

    for owner, nodes in [(mf, module.body), (mf.Analysis, cls.body)]:
        for node in nodes:
            if not isinstance(node, ast.FunctionDef):
                continue
            args = node.args
            params = list(inspect.signature(getattr(owner, node.name)).parameters.values())
            # The first argument of a bound method is supplied by Python.
            start = int(owner is mf.Analysis)
            positional = [p for p in params[start:] if p.kind == p.POSITIONAL_OR_KEYWORD]
            assert [p.name for p in positional] == [a.arg for a in args.args[start:]], node.name
            expected = {p.name for p in params if p.kind == p.KEYWORD_ONLY}
            given = {a.arg for a in args.kwonlyargs}
            if node.name == "check_design":
                assert args.kwarg and ast.unparse(args.kwarg.annotation) == "Unpack[DesignSettings]"
                assert not given and not DesignSettings.__required_keys__
                given = DesignSettings.__optional_keys__
            elif node.name == "fit":
                assert args.kwarg and ast.unparse(args.kwarg.annotation) == "Unpack[AnalysisSettings]"
                assert not AnalysisSettings.__required_keys__
                assert given.isdisjoint(AnalysisSettings.__optional_keys__)
            if node.name == "report":
                assert given & {"kind", "plots"}
            elif node.name == "export":
                assert "format" in given <= expected
            else:
                assert given == expected, node.name
            required = {p.name for p in params[start:] if p.default is p.empty
                        and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
            declared = {a.arg for a in args.args[start:len(args.args) - len(args.defaults)]}
            declared.update(a.arg for a, d in zip(args.kwonlyargs, args.kw_defaults) if d is None)
            # The HTML overload needs the explicit format argument.
            if node.name == "report" and "plots" in given:
                required.add("format")
            assert declared == required, node.name


def test_fit_keywords_match_the_workflow_and_calibration_layers(monkeypatch):
    """Every typed option must reach a known layer, without leaking private flags."""
    def keywords(func):
        return {p.name for p in inspect.signature(func).parameters.values() if p.kind == p.KEYWORD_ONLY}

    workflow = keywords(desktop_analysis.run_analysis) - {"outputs"}
    calibration = keywords(desktop_analysis.basic.run_basic_analysis) - {
        "outputs", "progress", "_joint_requested", "_rating_scale", "_selection",
        "estimate_population_sd", "mml_engine_defaulted", "quad_points_defaulted",
    }
    aliases = {"person", "facets", "score"}
    assert FitSettings.__optional_keys__ == calibration | aliases
    assert AnalysisSettings.__optional_keys__ == workflow | calibration | aliases
    assert DesignSettings.__optional_keys__ <= AnalysisSettings.__optional_keys__

    # Isolate argument routing from the validation of individual option values.
    received = {}

    def capture(data, **kwargs):
        received.update(kwargs)
        return {}

    monkeypatch.setattr(desktop_analysis, "run_analysis", capture)
    for name in AnalysisSettings.__optional_keys__:
        value = object()
        received.clear()
        mf.fit(ratings(), **{name: value})
        assert received == {"outputs": (), name: value}
    received.clear()
    with pytest.raises(TypeError, match="_joint_requested"):
        mf.fit(ratings(), **{"_joint_requested": True})
    assert not received


def test_check_design_accepts_both_naming_styles_and_rejects_misspellings():
    data = ratings()
    columns: DesignSettings = {"person": "Work", "facets": ["Rater"], "score": "Score"}
    short = mf.check_design(data, **columns)
    long = mf.check_design(data, person_col="Work", facet_cols=["Rater"], score_col="Score")
    formula = mf.check_design(data, person="Work", design="~ Rater", score="Score")
    assert short["ok"] and long["ok"] and formula["ok"]
    assert short["summary"] == long["summary"] == formula["summary"]
    with pytest.raises(TypeError, match="scroe"):
        mf.check_design(data, **{"scroe": "Score"})
    with pytest.raises(ValueError, match="either score or score_col"):
        mf.check_design(data, **columns, score_col="Score")


@pytest.mark.parametrize("columns, nested, key", [
    ({"person": "Missing"}, {}, "object_facet"),
    ({"facet_cols": ["Missing"]}, {}, "random_facets"),
    ({"score": "Missing"}, {"score_col": "Score"}, "score_col"),
    ({"score_col": "Score"}, {"score_cols": ["Score", "Second"],
                              "composite_weights": {"Score": .5, "Second": .5}}, "score_cols"),
])
def test_gd_check_warns_when_nested_columns_take_precedence(columns, nested, key):
    data = ratings().assign(Second=lambda frame: 2 - frame.Score)
    cfg = {**GD, **nested}
    expected = mf.check_design(data, workflow="gd", gd_settings=cfg)
    with pytest.warns(UserWarning, match=rf"{key}.*ignores {next(iter(columns))}="):
        check = mf.check_design(data, workflow="gd", gd_settings=cfg, **columns)
    assert check["ok"] == expected["ok"] and check["summary"] == expected["summary"]


def test_gd_check_accepts_matching_columns_and_fills_missing_roles(recwarn):
    data = ratings().rename(columns={"Score": "Mark"})
    cfg = dict(GD, score_col="Mark")
    expected = mf.check_design(data, workflow="gd", gd_settings=cfg)
    assert expected["ok"]
    for settings in (cfg, GD, {}):
        check = mf.check_design(data, workflow="gd", person_col="Work", facets=("Rater",),
                                score="Mark", gd_settings=settings)
        assert check["ok"] and check["observed_n"] == expected["observed_n"]
    assert not recwarn and "score_col" not in GD


@pytest.mark.parametrize("method", ["JMLE", "MML"])
def test_repeated_intervals_run_once_per_call_in_last_occurrence_order(method, tmp_path, monkeypatch):
    pair = dict(facet="Rater", difference=("R1", "R2"))
    repeated = dict(pair, difference=["R1", "R2"], level=.95)
    requests = [pair, dict(pair, level=.90), repeated]
    calls = []
    compute = desktop_analysis.intervals.compute_structural_intervals

    def record(*args, **kwargs):
        calls.append(kwargs["level"])
        return compute(*args, **kwargs)

    monkeypatch.setattr(desktop_analysis.intervals, "compute_structural_intervals", record)
    phases = []
    fitted = mf.fit(ratings(), **SETTINGS, method=method, interval_requests=requests, progress=phases.append)
    assert phases.count("intervals") == 2
    assert calls == ([.90, .95] if method == "MML" else [])
    path = tmp_path / "intervals.mfrm"
    fitted.save(path)
    restored = mf.load_project(path)
    monkeypatch.setattr(engine, "mfrm_estimate", lambda *a, **kw: pytest.fail("unexpected refit"))
    phases.clear()
    calls.clear()
    checked = restored.diagnose(outputs=[], interval_requests=requests, progress=phases.append)
    assert phases.count("intervals") == 2
    assert calls == ([.90, .95] if method == "MML" else [])
    for result in (fitted, restored, checked):
        assert [entry["settings"]["level"] for entry in result["interval_analyses"]] == [.90, .95]
    for a, b in zip(restored.tables("intervals"), checked.tables("intervals"), strict=True):
        pd.testing.assert_frame_equal(a[1], b[1], check_exact=True)


def test_interval_identity_uses_weights_and_keeps_the_last_label_order():
    first = {"R1": 1, "R2": -1}
    second = {"R0": 1, "R2": -1}
    phases = []
    a = mf.fit(ratings(), **SETTINGS, progress=phases.append, interval_requests=[
        dict(facet="Rater", contrasts={"A": first, "B": second}),
        dict(facet="Rater", contrasts={"A": second, "B": first}),
        dict(facet="Rater", contrasts={"B": second, "A": first}),
    ])
    assert phases.count("intervals") == 2
    left, right = a.tables("intervals")
    assert left[1].Target.tolist() == ["A", "B"]
    assert right[1].Target.tolist() == ["B", "A"]
    assert a["interval_analyses"][0]["settings"]["contrasts"]["A"] == second
    shown = str(a)
    assert "A (R0 − R2)" in shown and "B (R1 − R2)" in shown and "B (R0 − R2)" in shown


def test_repeated_name_shows_weights_only_for_distinct_comparisons():
    terms = {"R0": 1, "R1": -.5, "R2": -.5}
    req = dict(facet="Rater", contrasts={"Gap": terms})
    a = mf.fit(ratings(), **SETTINGS, interval_requests=[
        req, dict(facet="Rater", level=.9, contrasts={"Gap": dict(reversed(terms.items()))})])
    assert "Gap (" not in str(a)
    b = a.diagnose(outputs=[], interval_requests=[
        dict(facet="Rater", contrasts={"Gap": {"R2": 1, "R0": -1}})])
    assert "Gap (R0=1.0, R1=-0.5, R2=-0.5)" in str(b)
    assert "Gap (R2 − R0)" in str(b)
    assert all(frame.Target.tolist() == ["Gap"] for _, frame, _ in b.tables("intervals"))


def test_table_aliases_and_group_members_select_each_table_once():
    a = mf.fit(ratings(), **SETTINGS, outputs="standard", gd_settings=GD)
    for name, group in [
        ("measures", ["estimates", "fit", "Measures and Fit"]),
        ("steps", ["step", "thresholds"]),
        ("agreement", ["agreement_summary", "pairwise_agreement"]),
        ("gd", ["gd_observed", "gd_selected", "gd_variance", "gd_metadata", "gd_d_study"]),
    ]:
        titles = [t for t, _, _ in a.tables(name)]
        assert titles
        for selection in (group, [name, *group, name]):
            assert [t for t, _, _ in a.tables(selection)] == titles
    with pytest.raises(ValueError, match="typo"):
        a.tables(["fit", "typo"])


def test_local_fit_defaults_and_one_call_override(tmp_path, monkeypatch):
    from functools import partial

    data = ratings()
    design = dict(person="Work", design="~ Rater", score="Score", rating_min=0, rating_max=2)
    assert data.pipe(mf.check_design, **design)["ok"]
    local_fit = partial(mf.fit, **design, maxit=200, reltol=1e-9)
    override = data.pipe(local_fit, maxit=300, reltol=1e-10)
    local = local_fit(data)
    ordinary = mf.fit(data, **SETTINGS)
    monkeypatch.setattr(engine, "mfrm_estimate", lambda *a, **kw: pytest.fail("unexpected refit"))
    for a, limit, tol in ((override, 300, 1e-10), (local, 200, 1e-9), (ordinary, 400, 1e-6)):
        path = tmp_path / f"{limit}.mfrm"
        a.save(path)
        for obj in (a, mf.load_project(path).diagnose(outputs="measures")):
            summary = obj.summary().set_index("Field").Value
            assert summary.index.is_unique
            assert int(summary["IterationLimit"]) == limit
            assert float(summary["RelativeTolerance"]) == tol
            assert "MMLEngine" not in summary and "QuadraturePoints" not in summary


@pytest.mark.parametrize("options, solver, points, tol, mode", [
    ({}, "EM", 31, 1e-11, "fixed"),
    (dict(population_sd="estimate"), "Hybrid", 61, 1e-11, "estimated"),
    (dict(noncenter_facet="Person"), "EM", 31, 1e-6, "fixed"),
    (dict(mml_engine="Direct", quad_points=21, reltol=1e-8), "Direct", 21, 1e-8, "fixed"),
    (dict(quad_points="adaptive"), "Direct", None, 1e-11, "fixed"),
])
def test_mml_summary_uses_retained_settings(options, solver, points, tol, mode, tmp_path):
    a = mf.fit(ratings(), **SETTINGS, method="MML", **options)
    path = tmp_path / "mml.mfrm"
    a.save(path)
    summary = mf.load_project(path).summary().set_index("Field").Value
    assert summary.MMLEngine == solver
    assert float(summary.RelativeTolerance) == tol
    assert summary.PopulationSDMode == mode
    assert int(summary.QuadraturePoints) == a["result"]["config"]["quad_points"]
    if points is None:
        assert summary.QuadratureRule == "adaptive"
        assert int(summary.QuadraturePoints) == a.tables("quadrature")[0][1].iloc[-1]["Points"]
    else:
        assert summary.QuadratureRule == "fixed" and int(summary.QuadraturePoints) == points


def test_fit_diagnose_save_and_reopen_preserve_the_result_api(tmp_path, monkeypatch, capsys):
    fitted = mf.fit(ratings(), **SETTINGS)
    standard = mf.fit(ratings(), outputs="standard", **SETTINGS)
    assert isinstance(fitted, mf.Analysis) and isinstance(fitted, dict)
    assert fitted["computed_outputs"] == []
    monkeypatch.setattr(engine, "mfrm_estimate", lambda *a, **kw: pytest.fail("unexpected refit"))
    print(fitted)
    text = capsys.readouterr().out.strip()
    assert text == repr(fitted) and "12 Work IDs" in text and "36 ratings" in text
    assert "private-" not in text and "input_data" not in text and "Exploratory" in text
    assert fitted["computed_outputs"] == []
    assert project.serialize_project(fitted) == project.serialize_project(dict(fitted))
    path = tmp_path / "partial.mfrm"
    fitted.save(path, compress=False)
    restored = mf.load_project(path)
    assert isinstance(restored, mf.Analysis) and restored["content_fingerprint"] == fitted["content_fingerprint"]
    complete = restored.diagnose()
    assert isinstance(complete, mf.Analysis) and complete.diagnose() is complete
    assert restored["computed_outputs"] == []
    assert complete["analysis_id"] == standard["analysis_id"]
    for kind in ("measures", "agreement", "steps"):
        for first, second in zip(complete.tables(kind), standard.tables(kind), strict=True):
            pd.testing.assert_frame_equal(first[1], second[1])
    assert complete.report() == complete.report("text")
    complete["input_data"].loc[0, "Score"] = 99
    assert "withheld" in repr(complete)
    with pytest.raises(mf.ProjectError, match="content changed"):
        str(complete)


def test_formats_reject_mismatched_options_before_writing(tmp_path):
    a = mf.fit(ratings(), **SETTINGS)
    target = tmp_path / "keep.txt"
    target.write_text("original")
    for kwargs in (dict(format="unknown"), dict(format="out", plots=[]), dict(format="csv", plots=[])):
        with pytest.raises(ValueError):
            a.export(target, **kwargs)
    assert target.read_text() == "original"
    with pytest.raises(ValueError, match="format"):
        a.report("csv")
    with pytest.raises(ValueError, match="kind"):
        a.report("html", kind="steps")
    with pytest.raises(TypeError):
        a.report("text", facet="Rater")


@pytest.mark.figures
def test_default_plot_dispatch_and_gd_display(tmp_path):
    mfrm = mf.fit(ratings(), **SETTINGS)
    assert mfrm.plot().axes
    for data in (ratings(), ratings().iloc[1:]):
        gd = mf.fit(data, workflow="gd", gd_settings=GD)
        gd.save(tmp_path / "gd.mfrm", include_extra_data=True)
        saved = mf.load_project(tmp_path / "gd.mfrm")
        assert str(saved) == str(gd) and "G/D" in repr(gd)
        assert "<h1>Generalizability and decision studies of observed scores</h1>" in saved.report("html", plots=[])
        if len(data) == 36:
            assert "G =" in str(gd) and "Phi =" in str(gd)
        else:
            assert "missing_cells" in str(gd) and "G =" not in str(gd)
        assert saved.plot().axes and gd.plot("gd").axes


def test_pending_measure_tables_explain_how_to_read_them(tmp_path, monkeypatch):
    fit = mf.fit(ratings(), **SETTINGS)
    fit.save(tmp_path / "pending.mfrm")
    monkeypatch.setattr(engine, "mfrm_estimate", lambda *a, **kw: pytest.fail("unexpected refit"))
    saved = mf.load_project(tmp_path / "pending.mfrm")
    hint = saved.summary().set_index("Field").Value.MeasuresHint
    assert "details = analysis.diagnose(outputs='measures')" in hint
    for kind in ("fair_average", "reliability"):
        with pytest.warns(UserWarning, match=rf"outputs='measures'.*details.tables\('{kind}'\)"):
            assert kind in hint and saved.tables(kind) == []
        requested = saved.diagnose(outputs=kind)
        assert requested.tables(kind) and requested["computed_outputs"] == ["measures"]
        assert requested.diagnose(outputs=kind) is requested
    details = saved.diagnose(outputs="measures")
    assert details.tables("fair_average") and details.tables("reliability")
    assert "MeasuresHint" not in details.summary().Field.values
    with pytest.warns(UserWarning, match=r"outputs=\['measures', 'agreement'\]"):
        tables = saved.tables(["design", "fit", "fair_average", "agreement"])
    assert [title for title, _, _ in tables] == ["Analysis Design and Retained Ratings"]
    with pytest.warns(UserWarning, match="outputs='measures'"):
        assert saved.tables("fair_average") == []


@pytest.mark.parametrize("call", [mf.fit, mf.check_design])
def test_unknown_gd_keys_identify_input_and_choices(call):
    with pytest.raises(ValueError, match=r"Unknown G/D settings.*'scor'.*'typo'.*Valid keys:.*object_facet.*score_col"):
        call(ratings(), workflow="gd", gd_settings=dict(GD, typo=True, scor="Score"))


@pytest.mark.parametrize("positive,direction", [([], "lower"), (["Rater"], "higher")])
def test_summary_uses_the_fitted_direction(positive, direction):
    fit = mf.fit(ratings(), **SETTINGS, positive_facets=positive, outputs="measures")
    summary = fit.summary().set_index("Field").Value
    assert summary.FitStatus == "Fit completed" and "Exploratory" in summary.Use
    assert summary.HigherCoefficients == f"{direction} scores for Rater"
    assert "higher predicted scores" in summary.FairAverageDirection
    assert summary.HigherCoefficients in fit.tables("fair_average")[0][2]
    assert summary.index.get_loc("Use") < summary.index.get_loc("FormalHoldReason")


def test_missing_settings_use_public_names(monkeypatch):
    monkeypatch.setattr(engine, "mfrm_estimate", lambda *a, **kw: pytest.fail("unexpected fit"))
    with pytest.raises(TypeError, match="fit.*unexpected keyword argument 'methd'"):
        mf.fit(ratings(), **SETTINGS, methd="MML")
    with pytest.raises(ValueError, match="Unknown output 'table'.*measures"):
        mf.fit(ratings(), **SETTINGS, outputs="table")
    with pytest.raises(TypeError) as error:
        mf.fit(ratings())
    message = str(error.value)
    assert "fit()" in message and "run_basic_analysis" not in message and "_col" not in message
    for name in ("person", "facets", "design", "score", "rating_min", "rating_max"):
        assert name in message
    with pytest.raises(TypeError, match=r"^fit\(\) requires rating_max\.$"):
        mf.fit(ratings(), person_col="Work", design="~ Rater", score_col="Score", rating_min=0)
    with pytest.raises(ValueError, match="Unknown method 'Mml'.*JMLE.*MML.*FACETS"):
        mf.fit(ratings(), method="Mml", **SETTINGS)


@pytest.mark.parametrize("change, fragment", [
    (dict(facets=["rater"]), "Unknown column 'rater'"),
    (dict(score="Score "), "Unknown column 'Score '"),
    (dict(person="ID", score="Points"), "Unknown columns 'ID', 'Points'"),
    (dict(facets="Rater"), "facets=['Rater']"),
])
def test_selection_errors_match_before_any_fit(change, fragment, monkeypatch):
    monkeypatch.setattr(engine, "mfrm_estimate", lambda *a, **kw: pytest.fail("unexpected fit"))
    # A bare string must not silently select the five single-letter columns.
    data = ratings().assign(**{c: 1 for c in "Rater"})
    args = SETTINGS | change
    check = mf.check_design(data, **args)
    assert not check["ok"] and check["status"] == "incomplete_selection"
    with pytest.raises(ValueError) as error:
        mf.fit(data, **args, interval_requests=[dict(facet="Rater", difference=("R1", "R0"))])
    message = str(error.value)
    assert message == check["summary"] and fragment in message and "private-" not in message
    if "Unknown" in message:
        assert "'Work', 'Rater', 'Score'" in message and "…" in message


def test_check_design_distinguishes_missing_scores_from_disconnected_groups():
    data = ratings()
    connected = mf.check_design(data, **SETTINGS)
    assert connected["ok"] and "✓" not in connected["summary"]
    gap = data.loc[~(data.Rater.eq("R2") & data.Score.eq(2))]
    local = mf.check_design(gap, **SETTINGS, step_facet="Rater")
    assert local["unused_categories"] == [] and local["step_owner_gaps"] == {"R2": [2]}
    assert "Score 2 was never observed for Rater R2." in local["summary"]
    assert "[]" not in local["summary"] and "R2" in local["summary_ja"]
    both = mf.check_design(gap, **(SETTINGS | dict(rating_max=3)), step_facet="Rater")
    assert both["unused_categories"] == [3] and both["step_owner_gaps"]["R2"] == [2, 3]
    assert both["summary"].count("Score 3 was never observed.") == 1
    assert "Score 2 was never observed for Rater R2." in both["summary"]
    split = data.loc[data.Work.isin(data.Work.unique()[:6]) == data.Rater.eq("R2")]
    check = mf.check_design(split, **SETTINGS)
    assert check["status"] == "disconnected" and check["nullity"] > 0
    assert "across groups" in check["summary"] and " tab" not in check["summary"]
    assert "タブ" not in check["summary_ja"]


def test_interval_selection_names_only_fitted_levels(tmp_path):
    data = ratings()
    data.loc[len(data)] = ["private-0", "unscored", None]
    fitted = mf.fit(data, **SETTINGS)
    with pytest.raises(ValueError, match="Unknown facet 'rater'.*'Rater'"):
        fitted.diagnose(outputs=[], interval_requests=[dict(facet="rater", difference=("R0", "R1"))])
    pair = dict(facet="Rater", difference=("R1", "R9"))
    for request in (pair, dict(facet="Rater", contrasts={"A": {"R1": 1, "R9": -1}})):
        with pytest.raises(ValueError) as error:
            fitted.diagnose(outputs=[], interval_requests=[request])
        assert str(error.value) == "Unknown Rater level 'R9'. Fitted levels are 'R0', 'R1', 'R2'."
    with pytest.raises(ValueError, match="AvailableTables"):
        fitted.tables("measure")
    fixed = mf.fit(data, method="MML", **SETTINGS, interval_requests=[pair])
    fixed.save(tmp_path / "missing.mfrm")
    reopened = mf.load_project(tmp_path / "missing.mfrm")
    assert reopened["interval_analyses"][0]["status"] == "unavailable"
    assert "Interval withheld. Unknown Rater level 'R9'." in str(reopened)


@pytest.mark.figures
def test_plot_selection_explains_available_names():
    pytest.importorskip("matplotlib")
    fitted = mf.fit(ratings(), **SETTINGS)
    with pytest.raises(ValueError, match="AvailablePlots"):
        fitted.plot("unknown")
    with pytest.raises(ValueError, match="No intervals requested"):
        fitted.plot("intervals")
    requested = mf.fit(ratings(), **SETTINGS, interval_requests=[
        dict(facet="Rater", difference=["R1", "R0"])])
    singular, plural = requested.plot("interval"), requested.plot("intervals")
    assert singular._mfrm_caption == plural._mfrm_caption
    assert singular.axes[0].get_xlim() == plural.axes[0].get_xlim()
    with pytest.raises(ValueError, match=r"details = analysis.diagnose.*plot from details"):
        fitted.plot("fair_average")


def test_measure_qualification_is_shared_only_within_a_request(monkeypatch, tmp_path):
    from mfrmpy._core import measure_reporting

    frame = ratings()
    frame.loc[0, "Score"] = 1
    fit = mf.fit(frame, **SETTINGS, method="MML", outputs="measures", umean=50, uscale=10)
    fit.save(tmp_path / "scaled.mfrm")
    saved = mf.load_project(tmp_path / "scaled.mfrm")
    raw = saved["diagnostics"]["measures"].copy(deep=True)
    calls = []

    def counted(function):
        def record(*args, **kwargs):
            calls.append(function.__name__)
            return function(*args, **kwargs)
        return record

    monkeypatch.setattr(engine, "qualify_measures_for_reporting", counted(engine.qualify_measures_for_reporting))
    monkeypatch.setattr(measure_reporting, "fair_scores", counted(measure_reporting.fair_scores))
    assert saved.tables("categories") and not calls
    for _ in range(2):
        calls.clear()
        (_, main, _), (_, scaled, _), (_, fair, _) = saved.tables(["fit", "rescaled", "fair_average"])
        assert sorted(calls) == ["fair_scores", "qualify_measures_for_reporting"]
        pd.testing.assert_series_equal(scaled.ScaledMeasure, (raw.Estimate * 10 + 50).round(3), check_names=False)
        assert (scaled.ScaledMeasure != (main.Estimate * 10 + 50).round(3)).any()
        assert scaled.StatusReason.equals(main.StatusReason)
        assert scaled.CIUse.equals(main.CIUse)
        keys = ["Facet", "Level"]
        pd.testing.assert_series_equal(scaled.set_index(keys).FairM.sort_index(),
                                       fair.set_index(keys).FairM.sort_index().round(3))
        main.loc[0, "Estimate"] = 100
        fair.loc[0, "FairM"] = 100
    pd.testing.assert_frame_equal(saved["diagnostics"]["measures"], raw)


def test_plot_inventory_and_report_defaults_share_diagnostic_requirements():
    from mfrmpy._core.plot_selection import figure_choices

    fit = mf.fit(ratings(), **SETTINGS)
    for obj, ready in ((fit, False), (fit.diagnose(outputs="measures"), True)):
        summary = obj.summary().set_index("Field").Value
        options = set(summary.AvailablePlots.split(", "))
        defaults = {opts["kind"] for _, opts in figure_choices(obj)}
        assert options == defaults | {"rater_network"}
        assert "rater_network" not in defaults
        assert "wright" in defaults and ("fair_average" in defaults) == ready
        assert ("rater_severity" in defaults) == ready
        assert ("unexpected" in defaults) == ready


@pytest.mark.figures
def test_pair_label_can_also_be_a_level_after_reload(tmp_path):
    pytest.importorskip("matplotlib")
    frame = ratings().replace({"Rater": {"R2": "R1 − R0"}})
    frame.loc[0, "Score"] = 1
    fit = mf.fit(frame, **SETTINGS, method="MML", quad_points=61,
                 interval_requests=[dict(facet="Rater", difference=["R1", "R0"])])
    fit.save(tmp_path / "pair.mfrm")
    saved = mf.load_project(tmp_path / "pair.mfrm")
    table = saved.tables("intervals")[0][1]
    level, pair = table.loc[table.Target.eq("R1 − R0")].itertuples()
    assert level.Estimate != pytest.approx(pair.Estimate)
    assert level.AssignmentSupport == "" and pair.AssignmentSupport == "observed"
    assert saved.summary().set_index("Field").Value.RequestedIntervals == "1 exploratory"
    ax = saved.plot("interval").axes[0]
    bar, = ax.containers
    assert list(bar.lines[0].get_xdata()) == pytest.approx([pair.Estimate])
    assert len(saved.plot("interval", view="levels").axes[0].get_yticklabels()) == len(table)
