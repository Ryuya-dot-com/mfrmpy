"""Public estimates for two prespecified feature points. See prompt_linear.md."""
import numpy as np
import pandas as pd
import pytest

from mfrmpy import _prompt_likelihood as likelihood
from mfrmpy.explanatory import check_prompt_separation, estimate_prompt_contrast


def panel():
    rows = []
    for m, w, gaps in [(-1, 0, [1, -1]), (1, 1, [1, 1, 1, -1]), (1, -1, [1, -1, -1])]:
        for gap in gaps:
            work = str(len(rows) // 2)
            rows.extend((work, str(m), name, m, m+w, y) for name, y in zip("AB", [2, 2+gap]))
    return pd.DataFrame(rows, columns=["work", "task", "who", "M", "X", "mark"])


OPTIONS = dict(work="work", prompt="task", rater="who", score="mark",
               feature="X", prompt_mean="M", difference=("A", "B"))
EXPECTED = np.array([np.log(1.5)/2, np.log(6.)])


def estimate(df, **updates):
    return estimate_prompt_contrast(
        df, **(OPTIONS | dict(between=(-1, 1), within=(-1, 1)) | updates))


def test_hand_calculation_and_shared_diagnostics():
    df = panel()
    original = df.copy()
    result = estimate(df)
    assert result["mean_scope"] == "supplied_unverified"
    assert result["feature"] == "X"
    changes = result["changes"]
    assert changes.target.tolist() == ["between", "within"]
    assert changes.in_range.all() and changes.status.tolist() == ["finite", "finite"]
    np.testing.assert_allclose(changes.change_logit, EXPECTED, rtol=0, atol=1.e-7)
    np.testing.assert_allclose(changes.slope, EXPECTED/2, rtol=0, atol=1.e-7)
    support = result["support"]
    assert support.rater.tolist() == ["A", "B"]
    assert support.works.tolist() == [9, 9] and support.prompts.tolist() == [2, 2]
    check = check_prompt_separation(df, **OPTIONS)
    for key in ("works", "contrasts"):
        pd.testing.assert_frame_equal(result["diagnostic"][key], check[key])
    pd.testing.assert_frame_equal(df, original)


def test_orientation_and_units():
    df = panel().sample(frac=1, random_state=42)
    df.index = np.zeros(len(df), dtype=int)
    for kw in [dict(difference=["B", "A"]), dict(between=[1, -1], within=[1, -1])]:
        np.testing.assert_allclose(estimate(df, **kw)["changes"].change_logit, -EXPECTED)
    alt = df.assign(X=df.X*7+8, M=df.M*7+8, who=df.who.map({"A": "z", "B": "a"}))
    changes = estimate(alt, between=(1, 15), within=(-7, 7), difference=("z", "a"))["changes"]
    np.testing.assert_allclose(changes.change_logit, EXPECTED)
    np.testing.assert_allclose(changes.slope, EXPECTED/14)
    double = estimate(df.assign(mark=2*df.mark), between=None, within=(-.25, .75))
    assert double["changes"].target.tolist() == ["within"]
    assert double["changes"].change_logit.iloc[0] == pytest.approx(EXPECTED[1]/4)


def test_holdout_works_are_removed_before_averaging_and_fitting():
    df = panel()
    # Include twins of the last profile to balance W in the training mean.
    tie = df.tail(2).assign(work="tie", mark=2)
    train = pd.concat([df, tie])
    extra = tie.assign(X=10000, mark=[0, 4], work="eval")
    data = pd.concat([train.assign(test=False), extra.assign(test=True)])
    fit = estimate(data, holdout="test", prompt_mean=None)
    reference = estimate(train, prompt_mean=None)
    assert fit["held_out_works"] == ("eval",) and fit["mean_scope"] == "training_only"
    assert reference["mean_scope"] == "all_planned"
    assert estimate(data, holdout="test")["mean_scope"] == "supplied_unverified"
    pd.testing.assert_frame_equal(fit["changes"], reference["changes"])
    pd.testing.assert_frame_equal(fit["diagnostic"]["works"], reference["diagnostic"]["works"])
    assert fit["diagnostic"]["works"].status.eq("tie").sum() == 1
    np.testing.assert_allclose(fit["changes"].change_logit, EXPECTED)
    pooled = estimate(data, prompt_mean=None)["diagnostic"]["works"]
    assert pooled["mean"].max() == pytest.approx((8+10000)/9)


@pytest.mark.parametrize("flag", [True, 0, None, "false", "mixed"])
def test_holdout_requires_a_work_level_split(flag):
    df = panel()
    df["test"] = df.who.eq("A") if flag == "mixed" else flag
    with pytest.raises(ValueError, match="holdout"):
        estimate(df, holdout="test")


def test_finite_but_outside_one_raters_range():
    # A and B have indirect links through C. The wide values occur only
    # for B, apart from a tie and a missing mark for A.
    df = panel()
    ac = df.assign(who=df.who.replace({"B": "C"}))
    bc = df.assign(who=df.who.replace({"A": "C"}), work="b"+df.work, X=2*df.X-df.M)
    incomplete = ac.tail(4).assign(work=["m", "m", "t", "t"], X=5,
                                    mark=[1, np.nan, 1, 1])
    result = estimate(pd.concat([ac, bc, incomplete]), within=(-1, 1.5))
    assert result["support"].within_max.tolist() == [1., 2.]
    assert result["diagnostic"]["contrasts"].status.tolist() == ["finite", "finite"]
    changes = result["changes"]
    assert changes.status.tolist() == ["finite", "outside_range"]
    assert changes.in_range.tolist() == [True, False]
    assert changes.loc[1, ["slope", "change_logit"]].isna().all()


def test_target_specific_holds():
    df = panel()
    sep = df.copy()
    sep.loc[3, "mark"] = 3
    # Balance each profile so the optimum is at zero even with weak curvature.
    balanced = pd.concat([df, df.assign(work="rev"+df.work, mark=4-df.mark)])
    weak = balanced.assign(X=2*balanced.M + 1.e-4*(balanced.X-balanced.M))
    for data, statuses in [
        (sep, ["separated", "finite_limit"]),
        (df.assign(mark=2), ["no_comparisons"]*2),
        (weak, ["weak_curvature"]*2),
        (df.assign(mark=(df.who == "B").astype(int)), ["separated"]*2),
    ]:
        changes = estimate(data)["changes"]
        assert changes.status.tolist() == statuses
        assert changes[["slope", "change_logit"]].isna().all().all()
    only = estimate(df.assign(X=df.M))["changes"]
    assert only.status.tolist() == ["finite", "not_estimable"]
    assert only.change_logit.notna().tolist() == [True, False]
    ac = df.assign(who=df.who.replace({"B": "C"}))
    bc = df.assign(who=df.who.replace({"A": "C"}), work="b"+df.work, task="b"+df.task)
    indirect = estimate(pd.concat([ac, bc]))["changes"]
    assert indirect.status.tolist() == ["no_common_prompt", "finite"]
    assert indirect.change_logit.notna().tolist() == [False, True]


def test_numerical_hold_does_not_leak_a_point_estimate(monkeypatch):
    monkeypatch.setattr(likelihood, "_fit", lambda *args: None)
    changes = estimate(panel())["changes"]
    assert changes.status.eq("nonconvergence").all()
    assert changes.change_logit.isna().all()


@pytest.mark.parametrize("values", [None, (), (1,), (2, 2), (True, 2), ("0", 2),
                                    (0, np.inf), (np.nan, 0), (1, 2, 3)])
def test_comparison_points_are_explicit(values):
    with pytest.raises(ValueError, match="between"):
        estimate(panel(), between=values, within=None)
