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
    assert "predicts higher" not in str(fit)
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
    assert rows.EAP.notna().all() and not rows.SupportsFormalInference.any()
    assert "not a grade" in note
    assert rows.ReviewPassed.eq(available).all()
    assert rows.PosteriorSD.notna().eq(available).all()
    assert rows.FairM.notna().eq(available).all()
    assert rows.HoldReason.eq("").eq(available).all()
    path = reopened.export(tmp_path / "csv", kind="person_scores", format="csv")[1]
    read = pd.read_csv(path)
    assert read.Person.to_list() == rows.Person.to_list()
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
    _, fair, note = fit.tables("fair_average")[0]
    assert fair.FairM.notna().any() and "Unlinked groups" in note
