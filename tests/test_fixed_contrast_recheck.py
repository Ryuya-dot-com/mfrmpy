"""A fixed-SD request must have current evidence, regardless of its spelling."""
from copy import deepcopy
import gc
import weakref

import numpy as np
import pytest

import mfrmpy as mf
from mfrmpy._core import engine, mml_fixed_sd_review, project

PAIR = dict(facet="Rater", difference=("R1", "R2"))
OTHER = dict(facet="Rater", difference=("R2", "R3"))
NAMED = dict(facet="Rater", contrasts={"same": {"R1": 1, "R2": -1}, "reverse": {"R1": -1, "R2": 1}})


def fit(**kwargs):
    return mf.fit(mf.load_example(), method="MML", score="Score", person="Person",
                  facets=["Rater","Task","Criterion"], rating_min=0, rating_max=5,
                  quad_points="adaptive", population_sd="fixed", population_prior_sd=2.5,
                  interval_requests=[PAIR, OTHER, NAMED], **kwargs)


@pytest.fixture(scope="module")
def fixed():
    return fit()


def check_tables(a, sign=1):
    pair, other, named = [table for _, table, _ in a.tables("intervals")]
    row = pair.iloc[-1]
    assert row.Target=="R1 − R2" and other.iloc[-1].Target=="R2 − R3"
    assert named.Target.tolist()==["same", "reverse"]
    assert row.CIEligible and named.CIEligible.all()
    for value, mult in zip(named.itertuples(), (sign, -sign), strict=True):
        assert value.Estimate == pytest.approx(mult * row.Estimate)
        assert value.SE == pytest.approx(row.SE)
        np.testing.assert_allclose([value.Lower, value.Upper], sorted([mult*row.Lower, mult*row.Upper]))


def test_interval_level_survives_display_and_reopening(fixed, tmp_path):
    levels = [.95, .95123456, .99999999]
    result = fixed.diagnose(outputs=[], interval_requests=[dict(PAIR, level=p) for p in levels])
    path = tmp_path / "levels.mfrm"
    result.save(path)
    restored = mf.load_project(path)
    pairs = restored.tables("intervals")[-len(levels):]
    for (_, frame, note), level, label in zip(pairs, levels, ["95%", "95.123456%", "99.999999%"], strict=True):
        assert frame.iloc[-1].Target == "R1 − R2"
        assert frame.iloc[-1].IntervalLevel == level
        assert note.startswith(label + ":")
        assert "100%:" not in note


def test_signed_direction_and_replacement(fixed):
    check_tables(fixed)
    check_tables(fit(positive_facets=["Rater"]), -1)
    checked = fixed.diagnose(outputs=[], interval_requests=[PAIR])
    assert checked.tables("intervals")[-1][1].iloc[-1].Target == "R1 − R2"
    assert len(checked.tables("intervals")) == 3
    check_tables(fixed)


@pytest.mark.parametrize("failure", [None, ValueError, ArithmeticError, RuntimeError])
def test_source_change_and_recheck(fixed, tmp_path, monkeypatch, failure):
    path = tmp_path/"original.mfrm"
    fixed.save(path)
    original = path.read_bytes()
    prepare = mml_fixed_sd_review.prepare_fixed_sd_check
    evaluate = mml_fixed_sd_review.evaluate_fixed_sd_quadrature_check
    calls = []
    def changed(result):
        return dict(prepare(result), input_id="different implementation")
    def count(*args, **kwargs):
        calls.append(1)
        if failure and len(calls) == 1:
            raise failure("Failed sensitivity check")
        return evaluate(*args, **kwargs)
    monkeypatch.setattr(engine, "mfrm_estimate", lambda *a, **k: pytest.fail("Unexpected refit"))
    monkeypatch.setattr(mml_fixed_sd_review, "prepare_fixed_sd_check", changed)
    monkeypatch.setattr(mml_fixed_sd_review, "evaluate_fixed_sd_quadrature_check", count)
    saved = mf.load_project(path)
    assert all(f.Use.eq("Withheld").all() for _, f, _ in saved.tables("intervals"))
    assert "withheld" in str(saved).lower() and not calls
    checked = saved.diagnose(outputs=[], interval_requests=[PAIR, OTHER, NAMED])
    assert calls == [1]
    checked.save(tmp_path/"checked.mfrm")
    reopened = mf.load_project(tmp_path/"checked.mfrm")
    if failure:
        status = "unavailable" if failure is ValueError else "failed"
        reason = ("" if failure is ValueError else failure.__name__ + ": ") + "Failed sensitivity check"
        assert all(e["status"] == status for e in reopened["interval_analyses"])
        for _, f, _ in reopened.tables("intervals"):
            assert f.Use.eq("Withheld").all() and f.Reason.eq(reason).all()
        assert "withheld" in str(reopened).lower()
    else:
        check_tables(reopened)
    assert calls == [1] and reopened["analysis_id"]==fixed["analysis_id"]
    assert original == path.read_bytes()


def test_legacy_named_entry_needs_explicit_request(fixed, tmp_path):
    old = deepcopy(fixed)
    old["interval_analyses"][-1].update(status="derived", record=None, reason="")
    old["content_fingerprint"] = project.content_fingerprint(old)
    old.save(tmp_path/"old.mfrm")
    loaded = mf.load_project(tmp_path/"old.mfrm")
    frame = loaded.tables("intervals")[-1][1]
    assert frame.Use.eq("Withheld").all() and frame.SE.isna().all()
    check_tables(loaded.diagnose(outputs=[], interval_requests=[NAMED]))


def test_changed_named_weights_are_rejected(fixed):
    a = deepcopy(fixed)
    a["interval_analyses"][-1]["settings"]["contrasts"]["same"] = {"R2": 1., "R3": -1.}
    a["content_fingerprint"] = project.content_fingerprint(a)
    with pytest.raises(project.ProjectError, match="named contrasts"):
        project.validate_analysis(a)


def test_reductions_do_not_outlive_indices():
    arrays = []
    for n in range(2, 14):
        idx = np.arange(n).repeat(2)
        red = engine._cached_group_reduction(idx, n)
        assert engine._cached_group_reduction(idx, n) is red
        arrays.append(weakref.ref(red["order"]))
        del red, idx
    gc.collect()
    assert all(ref() is None for ref in arrays)
