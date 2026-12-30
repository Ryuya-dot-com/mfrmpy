"""A local influence calculation and a second fit answer different questions."""
import numpy as np
import pandas as pd
import pytest
import mfrmpy as mf

COLUMNS = dict(person="Writer", facets=["Reader"], score="Grade", rating_min=0, rating_max=3)
PAIR = dict(facet="Reader", difference=("A","B"), work_facets=[], allocation="independent")


def records(n=40):
    pairs = [(0,1), (0,1), (1,0), (1,1), (1,1), (1,1), (1,2), (1,2), (2,1),
             (2,2), (2,2), (2,2), (2,3), (2,3), (3,2), (0,2), (1,3)]
    repeated = [(i,r,x) for i,p in enumerate(pairs) for r,x in zip("AB",p)]
    singles = [(100+i,"AB"[i%2],1+(i//2)%2) for i in range(n)]
    return pd.DataFrame(repeated+singles,columns=["Writer","Reader","Grade"])


def fit(d, selection="planned", requests=None, **extra):
    return mf.fit(d, **COLUMNS, outputs=[], method="JMLE", selection=selection,
                  interval_requests=requests or [PAIR], **extra)


def compare(d, method, **extra):
    return mf.compare_raters(d, **COLUMNS, target="severity", estimator=method, work_facets=[],
                             rater="Reader", difference=("A","B"), selection="planned",
                             allocation="independent", reader_errors="independent", **extra)


def test_one_mark_influence_is_not_deletion(tmp_path, monkeypatch):
    d = records()
    a = fit(d)
    original = a.tables("intervals")[0][1].copy()
    expected = fit(records(0)).jmle_bias_check().iloc[0]
    file = tmp_path/"sparse.mfrm"
    a.save(file)
    saved = file.read_bytes()
    calls = []
    base = mf.fit
    def traced(data, **kw):
        calls.append((len(data), kw["maxit"], kw["reltol"]))
        return base(data, **kw)
    monkeypatch.setattr(mf, "fit", traced)
    loaded = mf.load_project(file)
    local = loaded.jmle_bias_check().iloc[0]
    assert not calls and "RepeatJMLE" not in local
    assert local.DirectionReversed and local.SingleRatingPeople == local.InteriorSingleRatingPeople == 40
    assert local.RepeatedPeople == local.NonExtremeRepeatedPeople == 17
    assert local.SingleRatingContribution == pytest.approx(-3.807175,abs=2e-4)
    assert local.Adjustment == pytest.approx(local.SingleRatingContribution+local.MultipleRatingContribution)
    q = loaded.jmle_bias_check(refit_repeated=True).iloc[0]
    assert calls == [(34,400,1e-11)]
    assert q.AdjustedJMLE == local.AdjustedJMLE and not q.RepeatDirectionReversed
    assert q.RepeatJMLE == pytest.approx(expected.JMLE, abs=1e-7)
    assert q.RepeatAdjustedJMLE == pytest.approx(expected.AdjustedJMLE, abs=1e-7)
    assert abs(q.RepeatAdjustedJMLE-q.JMLE-q.MultipleRatingContribution) > 1
    assert q.RepeatUse == "sensitivity_only" and not q.SupportsFormalInference
    pd.testing.assert_frame_equal(loaded.tables("intervals")[0][1], original)
    assert saved == file.read_bytes()
    assert loaded.summary().set_index("Field").Value.SingleRatingPeople == "40"


def test_reference_order_and_named_contrast():
    d = records().sample(frac=1, random_state=59)
    requests = [PAIR, dict(facet="Reader", contrasts={"stricter":{"A":1, "B":-1}})]
    a = fit(d,requests=requests,positive_facets=["Reader"])
    x = a.jmle_bias_check(refit_repeated=True)
    for col in ("JMLE","SingleRatingContribution","MultipleRatingContribution","AdjustedJMLE",
                "RepeatJMLE","RepeatAdjustedJMLE"):
        assert x[col].iat[0] == pytest.approx(-x[col].iat[1], abs=1e-7)
    assert x.DirectionReversed.all() and not x.RepeatDirectionReversed.any()


def test_assignment_checks_and_common_reporting_direction():
    d = records()
    c = mf.check_design(d, **COLUMNS, selection="planned", interval_requests=[PAIR])["comparisons"][0]
    assert c["record_support"]["SingleRatingPeople"] == 40
    assert "shared steps" in c["estimator_guidance"] and "40" in c["estimator_guidance"]
    m = compare(d,"MML")
    assert "bias_reversal" in m.reasons and m.less_severe_reader is None
    a = m.evidence.loc["JMLE"]
    assert a.SingleRatingContribution > 0
    assert a.SensitivityPointOnly == pytest.approx(a.Estimate+a.SingleRatingContribution+a.MultipleRatingContribution)
    cml = compare(d,"CML")
    other = compare(records(0),"CML")
    assert "no conditional information" in str(cml)
    assert cml.details["person_total"]["informative_people"] == 17
    for k in ("Estimate","SE","Lower","Upper"):
        assert cml.evidence.loc["CML",k] == pytest.approx(other.evidence.loc["CML",k], abs=1e-7)


def test_endpoint_singles_do_not_move_the_adjustment():
    d = records()
    d.loc[d.Writer >= 100, "Grade"] = 0
    row = fit(d).jmle_bias_check(refit_repeated=True).iloc[0]
    assert row.InteriorSingleRatingPeople == 0 and row.SingleRatingPeople == 40
    assert row.SingleRatingContribution == 0
    assert row.AdjustedJMLE == pytest.approx(row.RepeatAdjustedJMLE,abs=1e-5)


@pytest.mark.parametrize("choice",["score","quota","unknown",None])
def test_subset_never_bypasses_selection(choice,monkeypatch):
    a = fit(records(),choice)
    monkeypatch.setattr(mf, "fit", lambda *args,**kw:pytest.fail("unexpected refit"))
    row = a.jmle_bias_check(refit_repeated=True).iloc[0]
    assert row.RepeatReason == "requires_planned_selection" and pd.isna(row.RepeatJMLE)
    with pytest.raises(ValueError,match="refit_repeated"):
        a.jmle_bias_check(refit_repeated="yes")


def test_extra_levels_excluded_rows_and_repeated_keys_are_explicit():
    d = records()
    new = d.copy()
    new.loc[new.Writer>=100,"Reader"] = "C"
    loss = d.copy()
    loss.loc[0,"Grade"] = np.nan
    for frame,reason in ((records(0),"no_single_ratings"), (new,"lost_facet_levels"),
                         (loss,"reconcile_roster")):
        row = fit(frame).jmle_bias_check(refit_repeated=True).iloc[0]
        assert row.RepeatReason == reason and row.RepeatUse == "withheld"
    with pytest.warns(UserWarning,match="Repeated"):
        a = fit(pd.concat([d,d.iloc[:1]],ignore_index=True))
    assert a.jmle_bias_check(refit_repeated=True).iloc[0].RepeatReason == "repeated_cells"
