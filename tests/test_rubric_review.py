"""Checks against enumerated work and reader contrasts."""
import numpy as np
import pandas as pd
import pytest
import mfrmpy as mf


def scores():
    return pd.DataFrame(dict(ID=list("aabbbcdd"), Rater=list("xyxyzxxz"), Probe="Q",
                             Grade=[0, 2, 1, 1, 2, 1, 0, 0], Pair=list("11111222"),
                             Side=["low"]*2 + ["high"]*3 + ["low"] + ["high"]*2))


def review(d, **kwargs):
    return mf.allocate_double_ratings(d, work="ID", seed=0, n=0,
                                      review={"rubric": dict(levels=3, boundary=1, **kwargs)})


def test_equal_work_weights_and_distinct_readers():
    d = scores()
    out = review(d, min_separation=.25)
    s = out["rubrics"].iloc[0]
    assert s.SharedWorks == 3 and s.Works == 4 and s.Pairs == 2
    assert s.Disagreement == pytest.approx(1/3)
    assert s.CrossingGap == pytest.approx(-.25)
    assert s.WinWithHalfTies == pytest.approx(3.5/12)
    assert s.RangeGap == pytest.approx(-1/6) and s.MinLeaveOneGap == pytest.approx(-.5)
    assert out["examples"].values.tolist() == [["Q", "a", 1, 1]]
    assert out["categories"].Share.sum() == pytest.approx(1.)
    assert out["categories"].Share.iat[0] == pytest.approx(.375)
    assert "direction" in set(out["changes"].Reason)
    for key, frame in review(d.sample(frac=1, random_state=2), min_separation=.25).items():
        pd.testing.assert_frame_equal(out[key], frame)
    assert "decisions" not in out


def test_no_contrast_or_common_ratings():
    d = scores().drop_duplicates("ID").drop(columns=["Pair", "Side"])
    out = review(d)
    assert out["rubrics"][["Disagreement","RangeGap","WinWithHalfTies"]].isna().all().all()
    assert out["examples"].empty
    assert {"floor", "unused_grade", "no_contrast", "single_rating"} <= set(out["changes"].Reason)
    with pytest.raises(ValueError):
        review(d, min_separation=.25)


def test_sparse_incomplete_rater_overlap_and_one_pair():
    d = scores().iloc[[0,2]].copy()
    d["Grade"] = [1,2]
    d["Rater"] = ["z","x"]
    z = review(d, min_separation=.6)
    assert z["rubrics"].WinWithHalfTies.item() == 1
    assert np.isnan(z["rubrics"].MinLeaveOneGap.item())
    assert {"reader_split", "fragile", "weak_contrast", "ceiling"} <= set(z["changes"].Reason)


@pytest.mark.parametrize("issue", ["pair","side","id","rating","duplicate","empty","strata","mix","boundary","bool","missing","target"])
def test_invalid_rubric_inputs(issue):
    d = scores()
    r = dict(rubric=dict(levels=3, boundary=2))
    if issue == "pair": d.loc[1, "Pair"] = "2"
    if issue == "side": d.loc[0, "Side"] = "high"
    if issue == "id": d.loc[0, "Rater"] = " "
    if issue == "rating": d.loc[1, "Grade"] = 3
    if issue == "duplicate": d = pd.concat([d,d])
    if issue == "empty": d = d.iloc[:0]
    if issue == "mix": r["release"] = {}
    if issue == "boundary": r["rubric"]["boundary"] = 3
    if issue == "bool": r["rubric"]["levels"] = True
    if issue == "missing": d = d.drop(columns="Side")
    if issue == "target": r["rubric"]["min_separation"] = np.nan
    with pytest.raises(ValueError):
        mf.allocate_double_ratings(d, work="ID", seed=0, n=0, review=r,
                                   strata="Probe" if issue=="strata" else None)
