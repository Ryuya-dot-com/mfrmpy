"""Supplementary results must never certify a progress callback's edits."""

from copy import deepcopy

import pandas as pd
import pytest

import mfrmpy as mf
from mfrmpy._core import desktop_analysis, engine, project

PAIR = [dict(facet="Rater", difference=["C", "B"])]


def fitted(method):
    data = pd.DataFrame(dict(Work=list("aabbccddeeff"), Rater=list("ABABCDCDBCBC"),
                             Score=[1, 0, 0, 1] * 3))
    return mf.fit(data, person="Work", score="Score", facets=["Rater"],
                  method=method, rating_min=0, rating_max=1)


@pytest.mark.parametrize("method,phase,index", [
    ("MML", "numerical_review", None), ("JMLE", "estimating", "row"), ("JMLE", "estimating", None),
])
def test_first_fit_uses_same_ratings_for_estimation_and_storage(method, phase, index, tmp_path):
    data = mf.load_example().rename_axis(index)
    original = data.copy()
    options = dict(person="Person", facets=["Rater", "Task", "Criterion"], score="Score",
                   rating_min=0, rating_max=5, method=method, reltol=1e-11,
                   interval_requests=[dict(facet="Rater", difference=("R4", "R1"))])
    if method == "MML":
        options.update(quad_points="adaptive", population_sd="estimate")

    def notify(stage):
        if stage == phase and data.equals(original):
            data["Rater"] = data.Rater.replace({"R1": "R4", "R4": "R1"})

    path = tmp_path / "first.mfrm"
    mf.fit(data, progress=notify, **options).save(path, include_extra_data=True)
    assert not data.equals(original)
    saved = mf.load_project(path)
    pd.testing.assert_frame_equal(saved["input_data"], original)
    expected = mf.fit(original, **options).tables("intervals")[-1][1]
    pd.testing.assert_frame_equal(saved.tables("intervals")[-1][1], expected, check_exact=True)

    # Older callbacks could change the stored labels after estimation.
    saved["input_data"] = data
    saved["content_fingerprint"] = project.content_fingerprint(saved)
    saved.save(tmp_path / "previous.mfrm", include_extra_data=True)
    with pytest.warns(UserWarning, match="Rater.*refit"):
        stale = mf.load_project(tmp_path / "previous.mfrm")
    with pytest.raises(mf.ProjectError, match="refit"):
        stale.tables("intervals")


@pytest.mark.parametrize("method", ["JMLE", "MML"])
@pytest.mark.parametrize("edit", ["score", "source", "rehash"])
def test_mutation_inside_interval_callback_cannot_be_resealed(method, edit):
    source = fitted(method)

    def change(phase):
        if phase == "intervals":
            if edit == "source":
                source["source"]["mfrmpy_version"] = "changed"
            else:
                source["input_data"].iloc[0, 2] = 0
            if edit == "rehash":
                source["content_fingerprint"] = project.content_fingerprint(source)

    with pytest.raises(mf.ProjectError, match="during a progress callback"):
        source.diagnose(outputs=[], interval_requests=PAIR, progress=change)


def test_callback_on_ordinary_diagnostics_is_checked_too():
    source = fitted("JMLE")

    def change(phase):
        if phase == "tables":
            source["input_data"].iloc[0, 2] = 0

    with pytest.raises(mf.ProjectError, match="during a progress callback"):
        source.diagnose(outputs=["measures"], progress=change)


@pytest.mark.parametrize("method", ["JMLE", "MML"])
def test_read_only_notification_keeps_both_fingerprints(method, tmp_path):
    source = fitted(method)
    original = source["content_fingerprint"]
    direct = source.diagnose(outputs=(), interval_requests=PAIR)
    phases = []
    notified = source.diagnose(outputs=[], interval_requests=PAIR, progress=phases.append)
    assert phases.count("intervals") == 1
    assert project.content_fingerprint(source) == source["content_fingerprint"] == original
    assert project.content_fingerprint(notified) == notified["content_fingerprint"]
    assert notified["content_fingerprint"] == direct["content_fingerprint"]
    path = tmp_path / "comparison.mfrm"
    notified.save(path)
    restored = mf.load_project(path)
    pd.testing.assert_frame_equal(restored.tables("intervals")[0][1],
                                  direct.tables("intervals")[0][1], check_exact=True)


@pytest.mark.parametrize("method", ["JMLE", "MML"])
def test_invalid_later_contrast_stops_before_diagnostics_and_bias_fits(method, tmp_path, monkeypatch):
    path = tmp_path / "source.mfrm"
    fitted(method).save(path)
    raw = path.read_bytes()
    source = mf.load_project(path)
    saved = source["content_fingerprint"]
    invalid = dict(facet="Rater", contrasts={"missing": {"A": 1, "Unknown": -1}})
    phases = []

    def unexpected(*args, **kwargs):
        pytest.fail("Started calculations before checking all requested contrasts")

    monkeypatch.setattr(engine, "mfrm_estimate", unexpected)
    with monkeypatch.context() as guard:
        guard.setattr(engine, "mfrm_diagnostics", unexpected)
        guard.setattr(desktop_analysis.bias, "estimate_bias_interaction", unexpected)
        guard.setattr(desktop_analysis.intervals, "compute_structural_intervals", unexpected)
        with pytest.raises(ValueError, match="Unknown Rater level"):
            source.diagnose(outputs="measures", bias_requests=[dict(facet_a="Person", facet_b="Rater")],
                            interval_requests=[*PAIR, invalid], progress=phases.append)
    assert phases == []
    assert path.read_bytes() == raw and project.content_fingerprint(source) == saved
    assert source["computed_outputs"] == [] and not source.tables("intervals")
    result = source.diagnose(outputs="measures", interval_requests=PAIR)
    assert result.tables("measures") and result.tables("intervals")
    assert project.content_fingerprint(source) == saved


def test_reused_digest_is_local_to_the_new_result(monkeypatch):
    source = fitted("JMLE")
    real = project.content_fingerprint
    seen = []

    def compute(analysis):
        seen.append(analysis)
        return real(analysis)

    monkeypatch.setattr(project, "content_fingerprint", compute)
    result = source.diagnose(outputs=[], interval_requests=PAIR)
    assert any(obj is source for obj in seen)
    assert sum("interval_analyses" in obj for obj in seen) == 1
    assert result["content_fingerprint"] == real(result)
    # Both previously checked objects must still be verified on the next call.
    for analysis in (source, result):
        stale = deepcopy(analysis)
        stale["source"]["mfrmpy_version"] = "changed"
        with pytest.raises(mf.ProjectError, match="content changed"):
            stale.diagnose(outputs=[], interval_requests=PAIR)
