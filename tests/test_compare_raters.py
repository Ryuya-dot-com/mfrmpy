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


@pytest.mark.parametrize(("rule", "reason"), [
    ("score", "score_selection"), ("quota", "fixed_quota"), ("unknown", "selection_unconfirmed")
])
def test_observed_subset_survives_selection_hold_without_population_bounds(rule, reason):
    data = mf.load_example()
    data.attrs["mfrmpy_selection"] = rule
    for target in ("scores", "matched_severity", "severity"):
        q = compare(data, target=target)
        row = q.evidence.loc["Median"]
        assert q.status == ("descriptive" if target == "scores" else "withheld")
        assert row.Estimate == .5 and row.Use == "descriptive" and row.Reason == reason
        assert q.evidence[["Lower", "Upper", "SE"]].isna().all().all()
        assert q.evidence.Selection.eq(rule).all() and "Observed matches only" in q.summary
        assert q.less_severe_reader is None
        assert "MedianScoreGap" not in q.details["pair_evidence"]
    if rule != "unknown":
        with pytest.raises(ValueError, match="conflicts"):
            compare(data, selection="planned")


def test_return_counts_follow_planned_keys_even_if_another_pair_replaces_them(tmp_path):
    data = mf.load_example()
    first = data.iloc[0]
    both = data.Person.eq(first.Person) & data.Task.eq(first.Task) & data.Criterion.eq(first.Criterion)
    both &= data.Rater.isin(["R1","R2"])
    changed = data.copy()
    changed.loc[both, "Criterion"] = "Unscheduled"
    q = compare(changed, target="scores", planned_assignments=data.drop(columns="Score"))
    assert q.coverage.loc["Marks"].tolist() == [240,240,240,240,240,239]
    assert q.coverage.loc["People"].tolist() == [30]*6
    assert q.coverage.loc["Works"].tolist() == [60]*6
    assert q.reasons == ("reconcile_roster",)
    assert "Returned 239 of 240" in q.summary and "2 missing" in q.summary and "2 unplanned" in q.summary
    assert pd.isna(q.evidence.loc["Median","Lower"])
    q.evidence.to_csv(tmp_path/"evidence.csv")
    restored = pd.read_csv(tmp_path/"evidence.csv").iloc[0]
    assert (restored.MatchedMarks, restored.PlannedMatches, restored.CompletedMatches) == (240,240,239)
    assert restored.ComparisonReasons == "reconcile_roster"


def test_shared_people_shared_work_and_matched_criteria_are_different():
    data = mf.load_example()
    data = data[data.Rater.isin(["R1", "R2"])]
    left = data.Rater == "R1"
    task = data.Task == "Task1"
    odd = data.Person.str[1:].astype(int).mod(2).eq(1)
    cross = data[left == (odd == task)]
    q = compare(cross, target="scores", planned_assignments=cross.drop(columns="Score"))
    assert q.coverage.loc["People"].tolist() == [30,30,30,0,0,0]
    assert q.coverage.loc["Works"].tolist() == [30,30,0,0,0,0]
    assert q.reasons == ("no_matches",) and "additive design links" in q.summary
    confounded = compare(data[left == task], target="scores")
    assert "unsupported" in confounded.reasons and "additive design links" not in confounded.summary
    part = data[left == data.Criterion.eq("Content")]
    by_mark = compare(part, target="scores")
    assert by_mark.coverage.at["Works","Shared"] == 60
    assert by_mark.coverage.at["Works","Matched"] == 0
    assert by_mark.coverage.at["Marks","Matched"] == 0 and by_mark.status == "withheld"
    assert by_mark.coverage[["Planned","Completed"]].isna().all().all()


def test_unknown_denominator_and_zero_returns_are_not_interchangeable():
    data = mf.load_example()
    plan = data.drop(columns="Score")
    q = compare(data.iloc[:0], target="scores", planned_assignments=plan)
    assert {"reconcile_roster", "no_matches"} <= set(q.reasons)
    assert q.coverage.loc["Marks"].tolist() == [0,0,0,0,240,0]
    assert q.status == "withheld" and "Matched score gap unavailable" in q.summary
    subset = data[data.Rater.ne("R2") | data.Task.eq("Task1")]
    q = compare(subset, target="scores")
    assert q.coverage.loc["Marks"].iloc[:4].tolist() == [240,120,120,120]
    assert pd.isna(q.coverage.at["Marks","Planned"])
    assert "selection_unconfirmed" in q.reasons and q.evidence.loc["Median","Estimate"] == .375
    assert pd.isna(q.evidence.loc["Median","Lower"])
    rev = compare(subset.iloc[::-1], ("R2","R1"), target="scores")
    assert rev.coverage.loc["Marks"].iloc[:4].tolist() == [120,240,120,120]
    assert rev.evidence.loc["Median","Estimate"] == -.375


def test_repeated_keys_do_not_recover_an_observed_median_and_labels_are_normalized():
    data = mf.load_example()
    q = compare(pd.concat([data,data.iloc[:1]]), target="scores", selection="quota")
    assert {"repeated_cells", "fixed_quota"} <= set(q.reasons)
    assert q.status == "withheld" and pd.isna(q.evidence.loc["Median","Estimate"])
    q = compare(data, (" R1 ", "R2  "))
    assert q.difference == ("R1","R2") and q.less_severe_reader == "R1"
    assert q.evidence.FirstReader.eq("R1").all() and q.evidence.SecondReader.eq("R2").all()


def test_exact_zero_with_different_criterion_counts_and_a_small_real_gap():
    def panel(change):
        return pd.DataFrame([
            (str(person), work, str(c), r, 2+(gap if c==0 and r=="R1" else 0))
            for person in range(11)
            for work, n, gap in (("a",3,-1), ("b",6,-1), ("c",2,1+change))
            for c in range(n) for r in ("R1","R2")
        ],columns=["Person","Task","Criterion","Rater","Score"])
    for change in (-1,0,1):
        q = compare(panel(change), target="scores")
        assert q.evidence.loc["Median","Estimate"] == change/6
        assert ("No median gap" in q.summary) == (change == 0)
        assert ("scored higher" in q.summary) == (change != 0)
