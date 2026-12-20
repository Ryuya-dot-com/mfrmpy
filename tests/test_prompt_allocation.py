"""The same prompt calls, with optional evidence from the planned roster."""
import numpy as np
import pandas as pd
import pytest

from mfrmpy.explanatory import (
    check_prompt_contrast, check_prompt_separation, estimate_prompt_contrast,
)

OPTIONS = dict(work="work", prompt="task", rater="who", feature="X", score="mark", difference=("A", "B"))
FLAGS = dict(randomized="random", recording_guaranteed="guarantee", missing_reason="why")
POINTS = dict(between=(-1, 1), within=(-.5, .5))


def frame():
    rows = []
    for name, pair, random, offset in [("AB", "AB", True, 1), ("AC", "AC", False, -1),
                                       ("BC", "BC", False, 0)]:
        for m in [-1, 1]:
            for w in [-2, 2]:
                gaps = (1, -1, 1 if (w > 0) == random else -1)
                for j, gap in enumerate(gaps):
                    key = f"{name}/{m}/{w}/{j}"
                    for who, mark in zip(pair, (2., 2.+gap)):
                        rows.append((key, str(m), who, m+w+offset, mark, random, random, None))
    return pd.DataFrame(rows, columns=["work", "task", "who", "X", "mark", "random", "guarantee", "why"])


def call(data, **options):
    return estimate_prompt_contrast(data, **(OPTIONS | POINTS | dict(allocation=FLAGS) | options))


def same(left, right):
    assert left.keys() == right.keys()
    for name, value in left.items():
        if isinstance(value, pd.DataFrame):
            pd.testing.assert_frame_equal(value, right[name])
        elif isinstance(value, dict):
            same(value, right[name])
        else:
            assert value == right[name]


@pytest.mark.parametrize("func", [check_prompt_contrast, check_prompt_separation, estimate_prompt_contrast])
def test_opt_in_leaves_every_pooled_table_unchanged(func):
    df = frame()
    original = df.copy()
    kw = OPTIONS | (POINTS if func is estimate_prompt_contrast else {})
    base = func(df, **kw)
    enriched = func(df, **kw, allocation=FLAGS)
    audit = enriched.pop("allocation")
    same(base, enriched)
    assert ("changes" in audit) == (func is estimate_prompt_contrast)
    for key in ("links", "support", "changes"):
        assert (key in audit) == (key in base)
        if key in base:
            pooled = audit[key].query("stratum == 'all' and route == 'all'")
            pd.testing.assert_frame_equal(pooled[base[key].columns], base[key], check_dtype=False)
    assert audit["summary"].query("route == 'all'").works.tolist() == [36, 24, 12]
    assert audit["assignments"].row_position.tolist() == list(range(len(df)))
    pd.testing.assert_frame_equal(df, original)


def test_common_means_and_inputs_after_holdout():
    df = frame()
    extra = df.iloc[:2].assign(work="eval", X=9999, test=True)
    df = pd.concat([df.assign(test=False), extra]).sample(frac=1, random_state=17)
    df.index = np.zeros(len(df), dtype=int)
    result = call(df, holdout="test")
    assert result["mean_scope"] == "training_only" and result["held_out_works"] == ("eval",)
    audit = result["allocation"]
    trace = audit["assignments"]
    assert "eval" not in set(trace.work)
    assert trace.row_position.tolist() == np.flatnonzero(~df.test).tolist()
    assert trace.work.tolist() == df.loc[~df.test, "work"].tolist()
    np.testing.assert_allclose(trace["mean"], trace.prompt.astype(int))
    assert trace.groupby("stratum").within.mean().abs().min() > 0
    table = audit["changes"].set_index(["stratum", "route", "target"])
    for random, label, route in [(True, "randomized+guaranteed", "direct"),
                                  (False, "not_randomized+not_guaranteed", "indirect")]:
        selected = df[~df.test & df.random.eq(random)]
        fixed = call(selected.assign(M=selected.task.astype(int)), prompt_mean="M", allocation=None)
        expected = fixed["changes"].set_index("target")
        for key in [(label, "all"), ("all", route)]:
            for target in ("between", "within"):
                row = table.loc[(*key, target)]
                assert row.status == expected.loc[target, "status"] == "finite"
                assert row.change_logit == pytest.approx(expected.loc[target, "change_logit"])
    reversed_fit = call(df, holdout="test", difference=("B", "A"))
    np.testing.assert_allclose(audit["changes"].change_logit,
                               -reversed_fit["allocation"]["changes"].change_logit, atol=1.e-10)


def test_plan_flags_are_independent_of_recording_and_each_other():
    df = frame()
    df.loc[df.work.str.startswith("AC"), "guarantee"] = True
    df.loc[df.work.str.startswith("AB/1/"), "guarantee"] = False
    df.loc[[0, 1, 2], "mark"] = np.nan
    df.loc[0, "why"] = "録音欠損"
    df.loc[2, "why"] = "  "
    df.loc[5, "mark"] = 2.
    audit = call(df)["allocation"]
    trace = audit["assignments"]
    assert trace.loc[0, "missing_reason"] == "録音欠損"
    assert trace.loc[0:2, "recording_gap"].all()
    summary = audit["summary"].query("route == 'all'").set_index("stratum")
    assert len(summary) == 5
    row = summary.loc["randomized+guaranteed"]
    assert (row.works, row.assignments, row.observed_marks) == (6, 12, 9)
    assert (row.scored_by_two_or_more, row.ties, row.discordant_works) == (4, 1, 3)
    assert (row.missing_marks, row.recording_gaps, row.unexplained_missing) == (3, 3, 2)
    assert audit["changes"].query("stratum == 'randomized+guaranteed' and route == 'all'").recording_gaps.eq(3).all()


def test_missing_target_and_empty_route_have_no_pooled_values():
    df = frame()
    df["random"] = df.work.str.startswith("AC")
    audit = call(df, allocation={"randomized": "random"})["allocation"]
    table = audit["changes"]
    bad = table[table.stratum.eq("randomized")]
    assert set(bad.status) == {"empty", "missing_rater"}
    assert bad[["change_logit", "slope", "in_range"]].isna().all().all()
    assert table.query("stratum == 'all' and route == 'all'").change_logit.notna().all()
    assert "recording_gaps" not in table
    assert "recording_guaranteed" not in audit["assignments"]
    assert audit["support"].stratum.ne("randomized").all()


def test_planned_multirater_anchors_keep_whole_works():
    df = frame()
    df.loc[0, "mark"] = np.nan
    df = pd.concat([df, df.iloc[[0]].assign(who="D", mark=0.)])
    design = check_prompt_contrast(df, **OPTIONS, allocation=FLAGS)["allocation"]
    row = design["summary"].query("stratum == 'all' and route == 'direct'").iloc[0]
    assert row.works == 12 and row.assignments == 25
    assert row.scored_by_two_or_more == 12 and row.direct_observed == 11
    assert row.discordant_works == 12 and row.direct_discordant == 11
    plan = check_prompt_contrast(df.drop(columns="mark"), **(OPTIONS | {"score": None}),
                                 allocation={"randomized": "random"})["allocation"]
    assert "missing_marks" not in plan["summary"]
    assert plan["contrasts"].scope.eq("planned").all()
    assert plan["contrasts"].query("route == 'indirect' and stratum == 'all'").link.eq("indirect").all()
    with pytest.raises(ValueError, match="two planned"):
        call(df)


def test_no_discordant_scores_and_subset_separation_are_distinct():
    df = frame()
    df.loc[df.random, "mark"] = np.nan
    df.loc[1, "mark"] = 1.
    subset = call(df)["allocation"]["changes"]
    assert subset.query("route == 'direct' and stratum == 'all'").status.eq("no_comparisons").all()
    df.loc[df.random, "mark"] = df.loc[df.random, "who"].eq("B").astype(float)
    check = check_prompt_separation(df, **OPTIONS, allocation=FLAGS)
    rows = check["allocation"]["contrasts"]
    assert rows.query("route == 'direct' and stratum == 'all'").status.eq("separated").all()
    assert rows.query("route == 'indirect' and stratum == 'all'").status.eq("finite").all()


@pytest.mark.parametrize("allocation", [{}, "random", {"unknown": "random"}, {"randomized": "work"},
                                        {"recording_guaranteed": "absent"}, {"randomized": "X"},
                                        {"randomized": "random", "recording_guaranteed": "random"}])
def test_invalid_column_bindings(allocation):
    with pytest.raises(ValueError, match="allocation|boolean"):
        call(frame(), allocation=allocation)


def test_flags_and_missing_reasons_are_checked_by_assignment():
    df = frame()
    with pytest.raises(ValueError, match="one randomized"):
        call(df.assign(random=df.who.eq("A")))
    with pytest.raises(ValueError, match="boolean"):
        call(df.assign(guarantee=pd.array([None]*len(df), dtype="boolean")))
    with pytest.raises(ValueError, match="missing_reason"):
        call(df.assign(why="late"))
    with pytest.raises(ValueError, match="missing_reason"):
        check_prompt_contrast(df, **(OPTIONS | {"score": None}), allocation=FLAGS)
    with pytest.raises(ValueError, match="allocation"):
        call(df, holdout="random", difference=("A", "C"))
