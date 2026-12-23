"""Paired conditional contrasts with nuisance rater-specific steps."""
from itertools import product

import numpy as np
import pandas as pd
import pytest

from mfrmpy.explanatory import check_prompt_separation, estimate_prompt_contrast


OPTIONS = dict(work="work", prompt="p", rater="r", score="mark", feature="x",
               prompt_mean="m", difference=("A", "B"))


def panel(cells):
    rows = []
    for w, low, high, plus, minus in cells:
        for i in range(plus+minus):
            marks = (low, high) if i < plus else (high, low)
            work = len(rows)//2
            for name, mark in zip("AB", marks):
                rows.append((work, "p", name, 0, w, mark, (w == -1) == (low == 0)))
    return pd.DataFrame(rows, columns=["work", "p", "r", "m", "x", "mark", "aligned"])


def crossed():
    # Odds multiply by three as W increases within either pair of marks.
    return panel([(-1, 0, 1, 1, 2), (1, 0, 1, 3, 2),
                  (-1, 1, 2, 2, 1), (1, 1, 2, 6, 1)])


def fit(data, steps="rater", within=(-1, 1), **kwargs):
    return estimate_prompt_contrast(data, **(OPTIONS | kwargs), steps=steps, within=within)


def test_confounding_by_step_and_loss_of_support_in_subsets():
    data = crossed()
    result = fit(data, allocation={"randomized": "aligned"})
    check = result["diagnostic"]
    assert check["steps"] == "rater"
    assert check["contrasts"].status.tolist() == ["not_estimable", "finite"]
    np.testing.assert_allclose(result["changes"].change_logit, [np.log(3)], atol=1e-8)
    assert (check["works"].high - check["works"].low).eq(1).all()
    grouped = result["allocation"]["changes"].set_index(["stratum", "route"])
    for stratum in ("randomized", "not_randomized"):
        for route in ("all", "direct"):
            part = grouped.loc[stratum, route]
            assert part.status == "step_confounded"
            assert np.isnan(part.change_logit)
        assert grouped.loc[stratum, "indirect"].status == "empty"
    assert fit(data.loc[data.aligned], steps="common")["changes"].status.item() == "finite"
    held = fit(data, holdout="aligned")["changes"].iloc[0]
    assert held.status == "step_confounded" and np.isnan(held.slope)


def test_mixed_gaps_and_three_distinct_shifts():
    # At W=-1 both steps have odds 1, then 2 at W=1. The full gap has odds 4.
    data = panel([(w, low, high, 2**(high-low) if w==1 else 1, 1)
                  for w, (low, high) in product((-1, 1), [(0, 1), (1, 2), (0, 2)])])
    for shifted in [data, data.assign(mark=data.mark-37), data.sample(frac=1, random_state=2)]:
        assert fit(shifted)["changes"].change_logit.item() == pytest.approx(np.log(2))
    assert fit(data, difference=("B","A"))["changes"].change_logit.item() == pytest.approx(-np.log(2))
    assert fit(data, within=(1,-1))["changes"].change_logit.item() == pytest.approx(-np.log(2))
    assert fit(data, within=(0,2))["changes"].status.item() == "outside_range"


def test_nuisance_rank_does_not_force_a_hold():
    # Each pair of score codes lies in a separate component, but W varies in both.
    data = panel([(w, l, l+1, 1 if w==-1 else 2, 1)
                  for w, l in product((-1, 1), (0, 20))])
    assert fit(data)["changes"].change_logit.item() == pytest.approx(np.log(2))


def test_two_observed_codes_keep_the_actual_gap_and_default_shape():
    data = panel([(-1, 1, 4, 1, 1), (1, 1, 4, 3, 1)])
    base = estimate_prompt_contrast(data, **OPTIONS, within=(-1,1))
    assert "steps" not in base["diagnostic"] and "low" not in base["diagnostic"]["works"]
    for mode in ("common", "rater"):
        pd.testing.assert_frame_equal(fit(data, mode)["changes"], base["changes"])
    assert base["changes"].change_logit.item() == pytest.approx(np.log(3)/3)


def test_adding_steps_can_induce_separation():
    data = panel([(-1, 0, 1, 1, 1), (-1, 1, 2, 0, 2),
                  (1, 0, 1, 2, 0), (1, 1, 2, 1, 1)])
    assert fit(data, "common")["changes"].status.item() == "finite"
    result = fit(data)
    assert result["diagnostic"]["separation"] == "quasi_complete"
    assert result["changes"].status.item() == "separated"
    assert np.isnan(result["changes"].change_logit.item())
    assert check_prompt_separation(data, **OPTIONS, steps="rater")["contrasts"].iloc[1].direction == "increase"


def test_separation_of_a_nuisance_term_still_withholds_limiting_estimate():
    data = panel([(-1, 0, 1, 1, 1), (1, 0, 1, 2, 1), (1, 1, 2, 1, 0)])
    result = fit(data)
    assert result["changes"].status.item() == "finite_limit"
    assert np.isnan(result["changes"].change_logit.item())


def test_missing_ties_and_disconnection():
    data = crossed()
    data["mark"] = 1.
    data.loc[0, "mark"] = np.nan
    data = data.drop(index=3)
    result = fit(data)
    assert result["changes"].status.item() == "no_comparisons"
    works = result["diagnostic"]["works"]
    assert set(works.status) == {"tie", "unpaired", "missing"}
    assert works.loc[works.status != "tie", ["low", "high"]].isna().all().all()
    x = crossed()
    y = x.assign(work=x.work+100, r=x.r.map({"A":"C", "B":"D"}))
    result = fit(pd.concat([x,y]), difference=("A", "C"))
    assert result["changes"].status.item() == "disconnected"


@pytest.mark.parametrize("value", ["ratings", None, True, ["common"]])
def test_reject_unrecognized_step_models(value):
    with pytest.raises(ValueError, match="steps"):
        check_prompt_separation(crossed(), **OPTIONS, steps=value)
    with pytest.raises(ValueError, match="steps"):
        fit(crossed(), value)
