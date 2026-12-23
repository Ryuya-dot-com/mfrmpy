"""Identification and scale checks for feature-dependent category steps."""
from itertools import product

import numpy as np
import pandas as pd
import pytest

from mfrmpy.explanatory import check_prompt_separation, estimate_prompt_contrast

OPTIONS = dict(work="work", prompt="prompt", rater="rater", score="mark",
               feature="x", prompt_mean="m", difference=("A","B"),
               steps="rater_feature", rating_min=0, rating_max=2)


def panel(cells):
    rows = []
    for pair, m, w, low, high, plus, minus in cells:
        for j in range(plus+minus):
            marks = (low, high) if j < plus else (high, low)
            work = len(rows)//2
            for r, mark in zip(pair, marks):
                rows.append((work, str(m), r, m, m+w, mark, low == 0))
    return pd.DataFrame(rows, columns=["work","prompt","rater","m","x","mark","flag"])


def fit(data, **opts):
    return estimate_prompt_contrast(data, within=(-1,1), **(OPTIONS | opts))


def simple():
    return panel([("AB",0,-1,0,1,3,1), ("AB",0,1,0,1,1,3),
                  ("AB",0,-1,1,2,1,5), ("AB",0,1,1,2,5,1)])


def test_step_slopes_averaged_over_rubric_and_allocation_subsets():
    data = simple()
    result = fit(data, allocation={"randomized": "flag"})
    check = result["diagnostic"]
    assert (check["steps"], check["rating_min"], check["rating_max"]) == ("rater_feature",0,2)
    assert result["changes"].change_logit.item() == pytest.approx(np.log(5/3))
    parts = result["allocation"]["changes"].query("route == 'all' and stratum != 'all'")
    assert len(parts) == 2 and parts.status.eq("step_feature_confounded").all()
    assert parts.change_logit.isna().all()
    assert fit(data, holdout="flag")["changes"].status.item() == "step_feature_confounded"
    assert fit(data, rating_max=3)["changes"].status.item() == "step_feature_confounded"
    assert fit(data, rating_min=-1)["changes"].status.item() == "step_feature_confounded"
    assert fit(data, steps="rater", rating_max=3)["changes"].status.item() == "finite"
    shifted = fit(data.assign(mark=data.mark+5), rating_min=np.int64(5), rating_max=7)
    pd.testing.assert_frame_equal(shifted["changes"], result["changes"])


def test_indirect_two_slopes_match_known_five_category_odds():
    cells = []
    for m,w in product((-1,1), repeat=2):
        u, v = (w+1)//2, (m+1)//2
        for pair, slopes in [("AC",[u,2*v,-u,u+v]), ("BC",[v,-u,0,-v])]:
            for lo,hi in [(0,1),(1,2),(2,3),(3,4),(1,3),(0,4)]:
                power = sum(slopes[lo:hi])
                cells.append((pair,m,w,lo,hi,2**max(power,0),2**max(-power,0)))
    data = panel(cells).sample(frac=1,random_state=7)
    for pair, sign in [(("A","B"),1),(("B","A"),-1)]:
        value = fit(data, difference=pair, between=(-1,1), rating_max=4,
                    allocation={"recording_guaranteed":"flag"})
        expected = sign*np.log(2)*np.array([.75,.5])
        np.testing.assert_allclose(value["changes"].change_logit, expected, atol=1.e-8)
        routes = value["allocation"]["changes"].query("stratum == 'all'")
        assert routes.query("route == 'direct'").status.eq("empty").all()
        np.testing.assert_allclose(routes.query("route == 'indirect'").change_logit, expected)


def test_marginal_support_cannot_rescue_one_slope():
    data = panel([("AB",m,w,0,1,1,1) for m,w in product((-1,1),repeat=2)] +
                 [("AB",m,0,1,2,2 if m>0 else 1,1) for m in (-1,1)])
    value = fit(data, between=(-1,1))["changes"]
    assert value.status.tolist() == ["finite","step_feature_confounded"]
    assert value.change_logit.iloc[0] == pytest.approx(np.log(2)/2)
    assert np.isnan(value.change_logit.iloc[1]) and value.in_range.all()


def test_full_gap_identifies_target_without_interior_marks():
    data = panel([("AB",0,-1,0,2,1,1),("AB",0,1,0,2,4,1)])
    value = fit(data)["changes"]
    assert value.change_logit.item() == pytest.approx(np.log(2))
    binary = data.assign(mark=data.mark//2)
    assert fit(binary,rating_max=1)["changes"].change_logit.item() == pytest.approx(np.log(4))
    assert fit(binary)["changes"].status.item() == "step_feature_confounded"
    assert fit(data,rating_max=4)["changes"].status.item() == "step_feature_confounded"


def test_distinct_loss_under_stable_steps_and_separation_under_interaction():
    sparse = panel([("AB",0,-1,0,1,1,1),("AB",0,1,1,2,1,1)])
    assert fit(sparse)["changes"].status.item() == "step_confounded"
    data = simple().drop(index=[6,7])
    assert fit(data, steps="rater")["changes"].status.item() == "finite"
    result = fit(data)
    assert result["diagnostic"]["separation"] == "quasi_complete"
    assert result["changes"].status.item() == "separated"
    assert np.isnan(result["changes"].change_logit.item())


def test_missing_and_held_out_work_cannot_anchor_rubric():
    data = simple()
    data.loc[data.flag, "mark"] = 1
    data.loc[0, "mark"] = 0
    data.loc[1, "mark"] = np.nan
    result = fit(data)
    assert result["changes"].status.item() == "step_feature_confounded"
    assert set(result["diagnostic"]["works"].status) == {"retained","missing","tie"}
    data.loc[data.flag, "mark"] = 3
    with pytest.raises(ValueError,match="rating range"):
        fit(data)
    assert fit(data,holdout="flag")["changes"].status.item() == "step_feature_confounded"
    assert fit(data.assign(mark=np.nan))["changes"].status.item() == "no_comparisons"


@pytest.mark.parametrize("lower,upper", [(None,None),(0,None),(None,2),(False,2),
                                          (0,2.),(1,1),(2,1),(0,2**53)])
def test_require_the_complete_integer_rubric(lower,upper):
    opts = OPTIONS | {"rating_min":lower,"rating_max":upper}
    with pytest.raises(ValueError, match="rubric"):
        check_prompt_separation(simple(), **opts)
    with pytest.raises(ValueError, match="rubric"):
        estimate_prompt_contrast(simple(), **opts, within=(-1,1))
