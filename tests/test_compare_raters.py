"""The requested estimand, the direction being reported and the native result stay identifiable."""
import pandas as pd
import numpy as np
import pytest

import mfrmpy as mf
from mfrmpy.experimental import compare_with_reference

COL = dict(person="Person", facets=["Rater", "Task", "Criterion"], score="Score",
           rating_min=0, rating_max=5, rater="Rater", work_facets=["Task"])


def compare(data, pair=("R1", "R2"), target="severity", errors="independent", **opts):
    return mf.compare_raters(data, **COL, difference=pair, target=target, reader_errors=errors, **opts)


def test_default_no_fit_and_unsupported_assumptions(monkeypatch):
    data = mf.load_example()
    monkeypatch.setattr(mf, "fit", lambda *a, **kw: pytest.fail("unexpected fit"))
    result = mf.compare_raters(data, **COL, difference=("R1","R2"))
    assert result.status == "descriptive" and result.less_severe_reader is None
    assert result.evidence.loc["Median","Estimate"] == .5 and "R1 scored higher" in str(result)
    for errors in ("shared", "unknown"):
        r = compare(data, errors=errors)
        assert r.status == "withheld" and r.reasons == ("reader_errors",)
        assert pd.isna(r.evidence.loc["MML","Estimate"]) and "0.5 points" in str(r)
    for invalid in ({"target":"best"}, {"errors":"yes"}):
        with pytest.raises(ValueError):
            compare(data, **invalid)
    matched = compare(data, target="matched_severity")
    assert list(matched.evidence.index) == ["Median", "Paired"]
    assert matched.less_severe_reader == "R1"


def test_three_logit_rows_have_one_orientation_and_no_pooling():
    d = mf.load_example()
    x, y = compare(d), compare(d.iloc[::-1], ("R2","R1"))
    assert x.less_severe_reader == y.less_severe_reader == "R1"
    assert x.status == y.status == "exploratory"
    assert "+0.5 points, R1 minus R2" in x.summary
    assert "-0.5 points, R2 minus R1" in y.summary and "R1 scored higher" in y.summary
    a, b = x.evidence, y.evidence
    assert list(a.index[a.Role=="primary"]) == ["MML"]
    assert a.Estimate.tolist() == pytest.approx([.5,.614,.633,.632], abs=.001)
    assert a.Estimate.to_numpy() == pytest.approx(-b.Estimate.to_numpy(), abs=1e-6)
    assert a.Lower.to_numpy() == pytest.approx(-b.Upper.to_numpy(), abs=1e-6)
    native = x.details["sensitivity"]["estimates"].iloc[0]
    assert a.loc["MML","SE"] == native.SE
    assert a.loc["MML","Lower"] == -native.Upper
    assert a.loc["MML","Upper"] == -native.Lower
    assert a.loc["MML","Estimate"] == -native.Estimate
    assert a.LessSevereReader.eq("R1").all() and a.ComparisonReasons.eq("").all()
    assert a.Unit.tolist() == ["points", "logits", "logits", "logits"]


def test_reversal_roster_and_held_direction():
    d = mf.load_example()
    order = d.groupby("Person").Score.mean().sort_values().index
    keep = d.Person.isin(order[:15]) == d.Rater.isin(["R1","R3"])
    part = d[keep | (d.Person.eq(order[14]) & d.Rater.eq("R2"))]
    q = compare(part)
    assert {"reversed","single_link"} <= set(q.reasons) and not q.less_severe_reader
    assert "opposite" in q.summary and "Hold" in q.summary
    assert "1 matched person · 2 works" in q.summary
    q = compare(d, ("R3","R4"))
    assert "includes_zero" in q.reasons and not q.less_severe_reader
    q = compare(d.iloc[1:], planned_assignments=d.drop(columns="Score"), selection="planned")
    assert "reconcile_roster" in q.reasons and not q.less_severe_reader
    assert q.evidence.ComparisonStatus.eq(q.status).all()
    assert q.evidence.ComparisonReasons.str.contains("reconcile_roster").all()
    assert q.evidence.LessSevereReader.isna().all()
    assert compare(d, selection="score").status == "withheld"


def test_no_fallback_on_failed_primary(monkeypatch):
    original = mf.fit
    def fail(data, **kw):
        if kw["method"] == "MML":
            raise ValueError("missing primary")
        return original(data, **kw)
    monkeypatch.setattr(mf, "fit", fail)
    q = compare(mf.load_example())
    assert q.status == "withheld" and q.less_severe_reader is None
    assert pd.isna(q.evidence.loc["MML", "Estimate"]) and q.evidence.loc["JMLE", "Estimate"] > 0
    assert q.evidence.loc["MML","Reason"] == "missing primary"


def test_identical_profiles_do_not_report_zero_disagreements():
    d = mf.load_example()
    both = pd.concat([d, d.assign(Criterion=d.Criterion+"2")], ignore_index=True)
    q = compare(both, target="matched_severity")
    assert q.status == "withheld" and "identical_profiles" in q.reasons
    assert q.details["paired"]["informative_ids"] == 30
    assert "30 IDs with unequal marks" in q.details["paired"]["summary"]
    repeated = compare(pd.concat([d, d.iloc[:1]]), target="matched_severity")
    assert repeated.details["paired"]["informative_ids"] is None


def test_practice_and_review_have_dedicated_entry_points():
    data = mf.load_example().query("Task == 'Task1'").rename(columns={"Criterion":"Probe","Score":"Grade"}).drop(columns="Task")
    for name, args, fun in [("rubric", dict(levels=6, boundary=2), mf.review_rubric),
                            ("coaching", dict(levels=6), mf.plan_workshop)]:
        old = mf.allocate_double_ratings(data, work="Person", n=0, seed=0, review={name:args})
        new = fun(data, work="Person", **args)
        assert set(old) == set(new)
        for key in old:
            pd.testing.assert_frame_equal(old[key],new[key])


def test_experimental_requires_a_design():
    data = mf.load_example().query("Task == 'Task1' and Criterion == 'Content'")
    grades = data[data.Rater.isin(["R1","R2"])]
    ref = data[~data.Rater.isin(["R1","R2"])]
    opts = dict(COL, difference=("R1","R2"))
    assert compare_with_reference(grades,ref,**opts)["reason"] == "allocation_review"
    opts.update(allocation="independent",selection="planned")
    q = compare_with_reference(grades,ref,**opts)
    assert q["reason"] == "primary_reader_required" and len(q["locations"]["positions"]) == 30
    planned = compare_with_reference(grades,ref,**opts,primary_reader="R4")
    assert planned["reader"] == "R4" and not planned["supports_formal_inference"]


def test_near_duplicate_marks_require_review_even_at_diagnostic_size_limit():
    data = mf.load_example()
    parts = [data.assign(Criterion=data.Criterion + str(i)) for i in range(4)]
    for i, part in enumerate(parts[1:], 1):
        changed = part.groupby("Criterion").cumcount() == i
        part.loc[changed,"Score"] += np.where(part.loc[changed,"Score"] == 5, -1, 1)
    q = compare(pd.concat(parts, ignore_index=True), ("R3","R4"))
    assert q.evidence.loc["MML","Lower"] > 0
    assert q.status == "direction_held" and q.less_severe_reader is None
    assert {"profile_review","dependence_unchecked"} <= set(q.reasons)


def test_different_estimands_give_opposite_patterns_without_a_vote():
    # A gives a slightly lower grade on most works, but a much higher grade on a few.
    x = pd.DataFrame([(str(i), "W", "C", r, y) for i in range(30)
                      for r, y in (("R1", 0 if i < 16 else 5), ("R2", 1 if i < 16 else 0))],
                     columns=["Person","Task","Criterion","Rater","Score"])
    q = compare(x, target="matched_severity")
    assert q.evidence.loc["Median","Estimate"] < 0 < q.evidence.loc["Paired","Lower"]
    assert "different_patterns" in q.reasons and q.status == "direction_held"
    assert q.less_severe_reader is None


def test_ten_people_missing_grade_and_ties():
    data = mf.load_example()
    small = data[data.Person.isin(data.Person.unique()[:10])]
    missing = small.assign(Score=small.Score.mask(small.index==small.index[0]))
    q = compare(missing)
    assert q.status == "direction_held" and q.less_severe_reader is None
    assert q.evidence.loc["Median", "Estimate"] == .625
    assert q.evidence.loc["MML", "Lower"] > 0
    assert "79 matched marks" in q.summary and "reconcile_roster" in q.reasons
    q = compare(small.assign(Score=2))
    assert q.status == "withheld" and "All matched marks agree" in q.summary
    assert "MML unavailable" in q.summary and q.evidence.loc["Median", "Estimate"] == 0
