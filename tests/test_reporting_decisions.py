"""User decisions on input retention, assignment and individual scores."""
import pandas as pd
import pytest

import mfrmpy as mf
from mfrmpy._core import engine, measure_reporting

COLUMNS = dict(person="Person", facets=["Rater", "Task", "Criterion"],
               score="Score", rating_min=0, rating_max=5)
MML = dict(method="MML", population_sd="estimate", quad_points="adaptive")


@pytest.mark.parametrize("source", ["column", "index", "attrs"])
def test_archive_requires_consent_before_writing_extra_data(source, tmp_path):
    data = mf.load_example()
    marker = "unrelated-private-value"
    if source == "column":
        data["Contact"] = marker
    elif source == "index":
        data.index = [f"{marker}-{i}" for i in range(len(data))]
    else:
        data.attrs["contact"] = marker
    fit = mf.fit(data, **COLUMNS)
    path = tmp_path / "project.mfrm"
    path.write_bytes(b"prior")
    with pytest.raises(mf.ProjectError, match="include_extra_data") as error:
        fit.save(path)
    assert marker not in str(error.value)
    assert path.read_bytes() == b"prior"
    with pytest.raises(TypeError):
        fit.save(path, include_extra_data="False")
    fit.save(path, include_extra_data=True)
    original = path.read_bytes()
    reopened = mf.load_project(path)
    pd.testing.assert_frame_equal(reopened["input_data"], data)
    assert reopened["input_data"].attrs == data.attrs
    with pytest.raises(mf.ProjectError):
        reopened.save(path)
    assert path.read_bytes() == original

    selected = data.loc[:, ["Person", "Rater", "Task", "Criterion", "Score"]].reset_index(drop=True)
    selected.attrs.clear()
    mf.fit(selected, **COLUMNS).save(path, compress=False)
    assert marker.encode() not in path.read_bytes()
    pd.testing.assert_frame_equal(mf.load_project(path)["input_data"], selected)


def test_gd_extra_column_requires_consent(tmp_path):
    data = mf.load_example()
    settings = dict(object_facet="Person", random_facets=["Rater", "Task", "Criterion"])
    fit = mf.fit(data.assign(Contact="private"), workflow="gd", gd_settings=settings)
    with pytest.raises(mf.ProjectError, match="extra input"):
        fit.save(tmp_path / "private.mfrm")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("positive, direction", [(False, "higher"), (True, "higher")])
def test_print_follows_fitted_sign(positive, direction):
    fit = mf.fit(mf.load_example(), **COLUMNS, positive_facets=["Rater"] if positive else [],
                 interval_requests=[dict(facet="Rater", difference=("R1", "R2"))])
    assert f"predicts {direction} ratings for the first level" in str(fit)
    assert "Exploratory use only" in str(fit)


def test_partial_overlap_travels_with_the_interval(tmp_path):
    data = mf.load_example()
    data = data.loc[~(data.Person.eq("E01") & data.Rater.eq("R1"))].reset_index(drop=True)
    fit = mf.fit(data, **COLUMNS, **MML,
                 interval_requests=[dict(facet="Rater", difference=("R1", "R2"))])
    table = fit.tables("interval")[0][1]
    row = table.iloc[-1]
    assert row.PersonOverlap.startswith("29 shared people")
    assert "Do not use this interval as a test" in row.AssignmentAdvice
    assert row.PersonOverlap in str(fit) and row.AssignmentAdvice in str(fit)
    assert "Sign convention: positive values mean lower predicted scores for the first level." in str(fit)
    assert "predicts higher" not in str(fit)
    assert "predicts lower" not in str(fit)
    assert fit.summary().set_index("Field").Value.PersonOverlap == row.PersonOverlap
    path = fit.export(tmp_path / "csv", format="csv", kind="interval")[1]
    assert pd.read_csv(path).AssignmentAdvice.iloc[-1] == row.AssignmentAdvice


@pytest.mark.parametrize("rule, available", [("adaptive", True), (3, False)])
def test_individual_report_csv_and_archive(tmp_path, monkeypatch, rule, available):
    fit = mf.fit(mf.load_example(), **COLUMNS, **dict(MML, quad_points=rule))
    with pytest.warns(UserWarning, match="diagnose"):
        assert not fit.tables("person_scores")
    def forbidden(*args, **kwargs):
        pytest.fail("Reopening and reading must not recalibrate")
    monkeypatch.setattr(engine, "mfrm_estimate", forbidden)
    details = fit.diagnose(outputs="measures")
    details.save(tmp_path / "fit.mfrm")
    reopened = mf.load_project(tmp_path / "fit.mfrm")
    assert "person_scores" in reopened.summary().set_index("Field").Value.AvailableTables
    _, rows, note = reopened.tables("person_scores")[0]
    pd.testing.assert_frame_equal(rows, details.tables("person_scores")[0][1])
    assert len(rows) == 30 and rows.Ratings.eq(32).all()
    assert rows.EAP.notna().eq(available).all() and not rows.SupportsFormalInference.any()
    if not available:
        assert rows.Use.eq("Estimate withheld").all()
        assert rows.HoldReason.str.contains("Posterior mean").all()
    assert "not a grade" in note
    assert rows.ReviewPassed.eq(available).all()
    assert rows.PosteriorSD.notna().eq(available).all()
    assert rows.FairM.notna().eq(available).all()
    assert rows.HoldReason.eq("").eq(available).all()
    path = reopened.export(tmp_path / "csv", kind="person_scores", format="csv")[1]
    read = pd.read_csv(path)
    assert read.Person.to_list() == rows.Person.to_list()
    assert read.EAP.isna().tolist() == rows.EAP.isna().tolist()
    assert read.PosteriorSD.isna().tolist() == rows.PosteriorSD.isna().tolist()
    assert read.FairM.isna().tolist() == rows.FairM.isna().tolist()
    if available:
        report = measure_reporting.MeasureReport(details["result"], details["diagnostics"])
        q = report.qualified.copy()
        target = q.Facet.eq("Person") & q.Level.eq("E01")
        q.loc[target, "SEUse"] = "withheld"
        report.qualified = q
        fair = measure_reporting.fair_scores(details).iloc[::-1]
        mixed = measure_reporting.person_score_table(report, fair)[1].set_index("Person")
        assert mixed.FairM.notna().sum() == 29 and pd.isna(mixed.at["E01", "FairM"])
        assert mixed.at["E01", "Use"] == "EAP only"
        assert mixed.at["E02", "FairM"] == rows.set_index("Person").at["E02", "FairM"]


def test_unlinked_groups_have_no_common_person_reference():
    data = mf.load_example()
    split = data.loc[data.Person.isin(data.Person.unique()[:15]) == data.Rater.isin(["R1", "R3"])]
    fit = mf.fit(split, **COLUMNS, **MML, outputs="measures")
    _, scores, _ = fit.tables("person_scores")[0]
    assert scores.EAP.notna().all() and scores.FairM.isna().all()
    assert scores.ComparisonCaution.str.contains("Do not compare").all()
    assert scores.HoldReason.str.contains("Unlinked rating groups").all()
    _, fair, note = fit.tables("fair_average")[0]
    assert fair.FairM.notna().any() and "Unlinked groups" in note


def test_person_scores_unavailable_models_warn_without_misleading_hint():
    data = mf.load_example()
    jmle = mf.fit(data, **COLUMNS)
    assert "person_scores" not in jmle.summary().set_index("Field").Value.MeasuresHint
    with pytest.warns(UserWarning, match="unanchored additive MML") as caught:
        assert jmle.tables("person_scores") == []
    assert all("diagnose(outputs=" not in str(w.message) for w in caught)

    anchored = mf.fit(
        data, **COLUMNS, method="MML", outputs="measures",
        anchors=[dict(Facet="Rater", Level="R1", Anchor=0.0)],
    )
    assert "person_scores" in anchored.summary().set_index("Field").Value.AvailableTables
    scores = anchored.tables("person_scores")[0][1]
    assert scores.FairM.notna().all() and scores.PosteriorSD.isna().all()
    assert not scores.SupportsFormalInference.any()

    dummy = mf.fit(data, **COLUMNS, method="MML", dummy_facets=["Task"], outputs="measures")
    assert "person_scores" not in dummy.summary().set_index("Field").Value.AvailableTables
    with pytest.warns(UserWarning, match="unanchored additive MML"):
        assert dummy.tables("person_scores") == []


def test_person_scores_ordering_hint_and_text_report():
    fit = mf.fit(mf.load_example(), **COLUMNS, **MML)
    hint = fit.summary().set_index("Field").Value.MeasuresHint
    assert "person_scores" in hint
    details = fit.diagnose(outputs="measures")
    avail = details.summary().set_index("Field").Value.AvailableTables.split(", ")
    assert avail.index("person_scores") == avail.index("fair_average") + 1
    assert avail.index("quadrature") == avail.index("steps") + 1
    text = details.report(format="text", kind="person_scores")
    assert "Table 7   Facet Measurement Report" in text


def test_person_scores_latex_panel_and_no_mid_number_breaks(tmp_path):
    fit = mf.fit(mf.load_example(), **COLUMNS, **MML, outputs="measures")
    tex = fit.export(tmp_path / "people.tex", format="latex", kind="person_scores",
                     presentation="explained").read_text(encoding="utf-8")
    assert "Panel " not in tex
    assert "Posterior SD" in tex
    assert r"\allowbreak{}" not in "\n".join(line for line in tex.splitlines() if "{E01}" in line)


def test_person_overlap_singular_and_two_level_named_contrasts():
    small = pd.DataFrame(dict(
        Person=["P1", "P1", "P2", "P2", "P3", "P3", "P4", "P4", "P5", "P5"],
        Rater=["R1", "R2", "R1", "R3", "R1", "R3", "R2", "R3", "R2", "R3"],
        Score=[0, 2, 1, 3, 3, 2, 2, 0, 4, 1],
    ))
    fs = mf.fit(small, person="Person", facets=["Rater"], score="Score", rating_min=0, rating_max=4,
                method="MML", interval_requests=[dict(facet="Rater", difference=("R1", "R2"))])
    overlap = fs.tables("interval")[0][1]["PersonOverlap"].iloc[-1]
    assert overlap == "1 shared person (3 in the first level, 3 in the second)."

    partial = mf.load_example()
    partial = partial.loc[~(partial.Person.eq("E01") & partial.Rater.eq("R1"))].reset_index(drop=True)
    fn = mf.fit(partial, **COLUMNS, **MML,
                interval_requests=[dict(facet="Rater", contrasts={"R1 vs R2": {"R1": 1, "R2": -1}})])
    nt = fn.tables("interval")[0][1]
    assert nt["PersonOverlap"].iloc[-1].startswith("29 shared people")
    assert nt["PersonOverlap"].iloc[-1] in str(fn)


def test_check_design_reports_save_input_issues_without_blocking():
    data = mf.load_example().assign(ExtraNote="x")
    data.index = pd.RangeIndex(1, len(data) + 1, name="row_id")
    data.attrs["meta"] = "private"
    chk = mf.check_design(data, **COLUMNS)
    assert chk["ok"] is True
    assert "1 extra input column(s)" in chk["save_input_issues"]
    assert "a custom row index" in chk["save_input_issues"]
    assert "input metadata" in chk["save_input_issues"]


def test_save_allows_anchor_sensitivity_rating_id_without_extra_flag(tmp_path):
    from pathlib import Path

    raw = pd.read_csv(Path(__file__).with_name("annual_drift.csv"))
    settings = dict(person="Recording", score="Score", rating_min=1, rating_max=5,
                    method="MML", quad_points=61, reltol=1e-12)
    base_data = raw[["Recording", "WorkYear", "RaterYear", "Score", "RatingYear", "Event"]].copy()
    base = mf.fit(base_data, outputs="standard", **settings, facets=["WorkYear", "RaterYear"],
                  noncenter_facet="RaterYear", positive_facets=["WorkYear"])
    source = mf.fit(raw.loc[raw.RatingYear.eq("A")], outputs="standard", **settings,
                    facets=["Rater"], noncenter_facet="Rater")
    values = dict(zip(source["result"]["config"]["facet_levels"]["Rater"],
                      source["result"]["params"]["facets"]["Rater"]))
    fixed = [dict(Facet="RaterYear", Level=f"{year}-{rater}", Anchor=float(values[rater]), Source="Previous year")
             for year in ("A", "B") for rater in ("R1", "R2")]
    calibration = dict(kind="shared", analysis=source, facet="Rater", rating_id="Event",
                       level_map={f"{year}-{rater}": rater for year in ("A", "B") for rater in ("R1", "R2", "R3")})
    linked = base.with_anchor_sensitivity(
        rater="RaterYear", difference=("B-R3", "A-R3"), intervals=True, occasion="RatingYear",
        scenarios={"Previous values": dict(anchors=fixed, calibration=calibration)},
    )
    target = tmp_path / "linked.mfrm"
    linked.save(target)
    assert target.is_file()


def test_overlap_names_the_supplied_unit():
    data = mf.load_example()
    subset = data.loc[~(data.Person.eq("E01") & data.Rater.eq("R1"))].rename(columns={"Person": "Essay"})
    fit = mf.fit(subset.reset_index(drop=True), **dict(COLUMNS, person="Essay"), **MML,
                 interval_requests=[dict(facet="Rater", difference=("R1", "R2"))])
    row = fit.tables("interval")[0][1].iloc[-1]
    assert row.PersonOverlap.startswith("29 shared IDs in Essay")
    assert row.PersonOverlap in str(fit) and "different people" not in str(fit)
