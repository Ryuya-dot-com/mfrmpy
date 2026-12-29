"""Workshop screens use independent works and separate material from reader comparisons."""
import numpy as np
import pandas as pd
import pytest

import mfrmpy as mf


def study(d, verify=None, levels=4):
    opt = dict(levels=levels)
    if verify is not None:
        # A verified register supplies the matching keys in these fixtures.
        d = d.assign(Source=d.ID)
        opt["confirm"] = verify.assign(Source=verify.ID)
    return mf.allocate_double_ratings(d, work="ID", n=0, seed=0, review={"coaching": opt})


def grades(label="A", n=12):
    return pd.DataFrame([(label+str(i), p, r, 1 if r == "a" and p == "content" else 2)
                         for i in range(n) for p in ("content", "form") for r in "abcd"],
                        columns=["ID", "Probe", "Rater", "Grade"])


def test_one_influential_reader_and_exact_mixture():
    d = grades()
    ans = study(d, grades("B"))
    a, b, c = ans["priorities"].itertuples(index=False)
    assert (a.Rater, a.Pattern, a.Mean, a.Boundary) == ("a", "lower", -1, 2)
    assert a.Peers == ("b", "c", "d") and (a.LowerCrossings, a.HigherCrossings) == (36, 0)
    assert a.Status == "replicated" and a.NewUnits == 12
    assert a.AdjustedBound == pytest.approx(2/np.mean(np.array([1.25, 1.5, 1.75, 2.])**12))
    assert b.ReaderSensitive and "Cross-score" in b.Action and b.Mean == .5
    assert c.Status == "insufficient"
    assert all(w.startswith("A") for ws in ans["examples"].Works for w in ws)
    raw = ans["evidence"].dropna(subset=["Agreement"])
    assert len(raw) == 8 and raw.MeanAbsGap.max() == 1 and raw.Agreement.min() == 0
    for name, table in study(d.sample(frac=1, random_state=45), grades("B")).items():
        pd.testing.assert_frame_equal(table, ans[name])


def test_repeated_work_within_unit_and_disjoint_check():
    d = grades()
    d["Unit"] = d.ID
    x = d.assign(ID="other"+d.ID)
    with pytest.raises(ValueError, match="disjoint"):
        study(d, x)
    with pytest.raises(ValueError, match="disjoint"):
        study(d, d.assign(Unit="other"+d.ID))
    fresh = grades("fresh")
    fresh["Unit"] = fresh.ID
    out = study(d, pd.concat([fresh, fresh.assign(ID="clone"+fresh.ID)]))
    pd.testing.assert_frame_equal(out["priorities"], study(d, fresh)["priorities"])
    assert study(d.assign(Unit="one"))["priorities"].Status.eq("insufficient").all()


def test_unavailable_comparisons_or_reversal():
    d, y = grades(), grades("B")
    assert study(d[d.Rater == "a"])["evidence"].empty
    assert study(d, y[y.Rater != "b"])["priorities"].iloc[0].Status == "panel_changed"
    changed = study(d, y.assign(Grade=3-y.Grade))["priorities"].iloc[0]
    assert changed.Status == "not_replicated" and changed.AdjustedBound == 1
    two = study(d[d.Rater.isin(["a", "b"])])
    assert "both readers" in two["priorities"].iloc[0].Action
    assert "extra_splits" not in set(two["evidence"].Pattern)
    y = d.query("Probe == 'content' and Rater in ['a','b'] or Probe == 'form' and Rater in ['c','d']")
    assert study(y)["priorities"].iloc[1].Status == "insufficient"


@pytest.mark.parametrize("move", ["toward_middle", "toward_ends"])
def test_both_extremes_required(move):
    d = grades().query("Probe == 'form'").copy()
    high = d.ID.str[1:].astype(int) >= 6
    inward = (d.Rater == "a") if move == "toward_middle" else (d.Rater != "a")
    d["Grade"] = np.where(high, 3-inward.astype(int), inward.astype(int))
    assert study(d)["priorities"].iloc[0].Pattern == move
    assert study(d[high])["priorities"].iloc[0].Pattern != move


def labelled(tag):
    return pd.DataFrame([(tag+str(i)+s, p, r, int(s == "high" and p == "clear"), tag+str(i), s)
                         for i in range(20) for p in ("weak", "clear") for s in ("high", "low") for r in "ab"],
                        columns=["ID", "Probe", "Rater", "Grade", "Pair", "Side"])


def test_perfect_agreement_can_hide_lost_ordering():
    d = labelled("x")
    obj = study(d, labelled("y"), levels=2)
    a, b, c = obj["priorities"].itertuples(index=False)
    assert a.Status == b.Status == "insufficient"
    assert "No split grades" in a.Action and "third reader" not in a.Action
    assert c.Probe == "weak" and c.Mean == .5 and c.Status == "replicated"
    assert not c.ReaderSensitive and len(obj["examples"].iloc[0].Works) == 2
    y = d[(d.Rater == "a") == (d.Side == "high")]
    assert study(y)["priorities"].iloc[2].Status == "insufficient"
    with pytest.raises(ValueError):
        study(d[d.Side == "low"])


@pytest.mark.parametrize("change", [lambda x: x.assign(Grade=4), lambda x: x.assign(Grade=1.3),
                                     lambda x: x.assign(Rater=" "), lambda x: pd.concat([x,x]),
                                     lambda x: x.assign(Unit="u", Pair="p", Side="high")])
def test_reject_invalid_data(change):
    with pytest.raises(ValueError):
        study(change(grades()))


def test_raw_gap_averages_are_per_unit():
    d = pd.DataFrame([("W","A","x",0,"1"), ("W","A","y",3,"1"), ("W","A","z",0,"1"),
                      ("X","A","x",1,"2"), ("X","A","y",1,"2")],
                     columns=["ID","Probe","Rater","Grade","Unit"])
    a = study(d)["evidence"].dropna(subset=["Agreement"]).set_index("Rater").loc["x"]
    assert (a.Mean, a.Agreement, a.MeanAbsGap) == (-.25, .75, .75)


def test_impossible_confirmation_is_explained():
    a = study(grades(), grades("B", 5))["priorities"].iloc[0]
    assert a.Status == "not_replicated" and "Too few" in a.Action
    b = study(grades(), grades("C", 12).assign(Grade=2))["priorities"].iloc[0]
    assert b.Status == "not_replicated" and "Too few" not in b.Action


def checked(initial, check):
    return mf.allocate_double_ratings(initial, work="ID", n=0, seed=1,
        review={"coaching": {"levels": 4, "confirm": check}})


def with_source(d):
    return d.assign(Source="private-"+d.ID)


@pytest.mark.parametrize("mode", ["absent", "one-sided", "alias", "repeated", "unicode"])
def test_incomplete_or_reused_sources_cannot_support_confirmation(mode):
    d, y = with_source(grades()), with_source(grades("B"))
    expected = "source_missing"
    if mode == "absent":
        d = d.drop(columns="Source")
        y = y.drop(columns="Source")
    if mode == "one-sided":
        y = y.drop(columns="Source")
    if mode == "alias":
        y.loc[y.ID == "B1", "Source"] = "private-A1"
        expected = "source_overlap"
    if mode == "unicode":
        d.loc[d.ID == "A1", "Source"] = "é"
        y.loc[y.ID == "B1", "Source"] = "e\u0301"
        expected = "source_overlap"
    if mode == "repeated":
        y.loc[y.ID == "B1", "Source"] = "private-B0"
        expected = "source_conflict"
    result = checked(d, y)
    selected = result["priorities"].iloc[:2]
    assert selected.Status.eq(expected).all()
    assert selected.AdjustedBound.isna().all() and selected.NewMean.isna().all()
    assert expected in str(result)
    pd.testing.assert_frame_equal(result["examples"], study(d)["examples"])


def test_paired_side_reused_under_new_pair_and_work_names():
    d, y = with_source(labelled("X")), with_source(labelled("Y"))
    y.loc[y.ID == "Y1low", "Source"] = "private-X3high"
    assert checked(d, y)["priorities"].iloc[2].Status == "source_overlap"
    y.loc[0,"Source"] = "other"
    with pytest.raises(ValueError, match="consistent"):
        checked(d, y)


def test_all_results_and_short_views_retain_status_and_full_advice():
    d = with_source(grades().replace({"content": "<test>"}))
    y = with_source(grades("B").replace({"content": "<test>"}))
    obj = checked(d, y)
    t = obj["priorities"]
    with pd.option_context("display.width", 40, "display.max_colwidth", 8, "display.max_columns", 2):
        for view in (obj, t, t[["Area", "Probe", "Rater", "Pattern", "Status", "Action"]]):
            plain = str(view)
            html = view._repr_html_()
            assert "private-" not in plain and "&lt;test&gt;" in html
            assert "<test>" not in html and "does not establish" in plain
            for r in t.itertuples():
                assert f"{r.Area} | {r.Status}" in plain and r.Action in plain.replace("\n", " ")
    assert "Probe <test> | Reader a | Pattern lower" in repr(obj)
    assert "Pattern more_crossings | Grades 1/2" in repr(obj)
    assert "AdjustedBound" in t.to_string() and "AdjustedBound" in t.to_csv(index=False)


@pytest.mark.parametrize("flip", [True,False])
def test_direction_specific_step_and_nonleading_work_in_unit(flip):
    d = grades().query("Probe == 'content'").copy()
    extra = d.assign(ID="Z"+d.ID, Unit=d.ID)
    d["Unit"] = d.ID
    d.loc[d.Rater == "a", "Grade"] = 0
    d.loc[d.Rater != "a", "Grade"] = 1
    d = pd.concat([d,extra],ignore_index=True)
    # Make 1/2 the most common step with at least one earlier split elsewhere.
    d.loc[(d.ID=="A1"),"Grade"]=2
    if flip:
        d["Grade"]=3-d.Grade
    res=study(d)
    assert res["priorities"].iloc[0].Boundary==2
    assert set(res["examples"].Works)=={("ZA"+str(i),) for i in range(12)}


def test_wide_gaps_are_not_practice_examples_or_replaced_by_check_works():
    d=grades()
    d.loc[(d.Rater=="a")&(d.Probe=="content"), "Grade"]=0
    obj=study(d, grades("Y"))
    assert obj["examples"].empty
    for row in obj["priorities"].iloc[:2].itertuples():
        assert "No exact" in row.Action and "Collect" in row.Action


def test_shifted_reader_cannot_use_two_other_readers_step():
    d = grades().query("Probe == 'content'").copy()
    d.loc[(d.ID=="A1")&(d.Rater=="a"), "Grade"]=2
    d.loc[(d.ID=="A1")&(d.Rater=="b"), "Grade"]=1
    assert ("A1",) not in list(study(d)["examples"].Works)


def test_range_practice_shows_both_ends_in_different_units():
    d = grades().query("Probe == 'content'").copy()
    high = d.ID.str[1:].astype(int) >= 6
    d["Grade"] = np.where(high, 3-(d.Rater=="a").astype(int),(d.Rater=="a").astype(int))
    obj=study(d)
    assert obj["examples"].Works.tolist()==[("A0",), ("A10",)]
    assert pd.isna(obj["priorities"].iloc[0].Boundary)
