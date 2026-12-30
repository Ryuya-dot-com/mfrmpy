"""Bias sensitivity and prespecified conditional severity for short person records."""
import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq
from scipy.stats import chi2

import mfrmpy as mf
from mfrmpy._core import engine

DESIGN = dict(person="ID", facets=["Rater"], score="Grade", rating_min=0, rating_max=1)
PAIR = dict(facet="Rater", difference=("A", "B"))


def binary(a=3, b=9):
    return pd.DataFrame({"ID": np.repeat(np.arange(a+b), 2), "Rater": list("AB"*(a+b)),
                         "Grade": [1, 0]*a+[0, 1]*b})


def compare(data, **kwargs):
    options = dict(DESIGN, rater="Rater", difference=("A", "B"), work_facets=[],
                   target="severity", estimator="CML", reader_errors="independent", selection="planned")
    return mf.compare_raters(data, **(options | kwargs))


def ordinary(data, **kwargs):
    return mf.fit(data, **DESIGN, method="JMLE", outputs=[], interval_requests=[PAIR], **kwargs)


def test_binary_adjustment_includes_person_block_and_survives_reload(tmp_path, monkeypatch):
    a = ordinary(binary())
    original = a.tables("intervals")[0][1].copy()
    path = tmp_path/"ordinary.mfrm"
    a.save(path)
    monkeypatch.setattr(engine, "mfrm_estimate", lambda **kw: pytest.fail("unexpected refit"))
    b = mf.load_project(path)
    # At the MLE, det(I) is proportional to (p*(1-p))**(n+1).
    n, p = 12, .75
    shift = (n+1)*(1-2*p)/(2*n*p*(1-p))
    for fitted in (a, b):
        table = fitted.jmle_bias_check()
        assert len(table) == 1 and not {"SE", "Lower", "Upper"}.intersection(table)
        point = table.iloc[0]
        assert point.Use == "sensitivity_only" and not point.SupportsFormalInference
        assert point.JMLE == pytest.approx(2*np.log(3), abs=1e-6)
        assert point.Adjustment == pytest.approx(shift, abs=1e-6)
        assert point.AdjustedJMLE == pytest.approx(2*np.log(3)+shift, abs=1e-6)
        assert not point.DirectionReversed and point.MedianRatings == 2
        assert "Ratings per person" in str(fitted)
        assert fitted.summary().set_index("Field").Value.MedianRatingsPerPerson == "2"
        pd.testing.assert_frame_equal(original, fitted.tables("intervals")[0][1])


def test_contrast_sign_and_sensitivity_stay_in_requested_units():
    requests = [PAIR, dict(facet="Rater", contrasts={"severity": {"A": 1, "B": -1}})]
    a = mf.fit(binary().iloc[::-1], **DESIGN, method="JMLE", positive_facets=["Rater"],
               outputs=[], interval_requests=requests)
    rows = a.jmle_bias_check()
    assert rows.Scale.tolist() == ["Facet coefficient", "Severity"]
    assert rows.AdjustedJMLE.tolist() == pytest.approx([-.75278, .75278], abs=1e-5)
    q = compare(binary(), estimator="MML")
    assert list(q.evidence.index[q.evidence.Role == "primary"]) == ["MML"]
    assert q.evidence.loc["JMLE", "SensitivityPointOnly"] == pytest.approx(-.75278, abs=1e-5)
    assert q.evidence.SensitivityPointOnly.count() == 1 and "No adjusted interval" in str(q)
    assert q.status == "withheld"  # MML at its SD bound, never switch estimators


def test_adjustment_can_reverse_direction_and_does_not_clear_holds():
    d = binary(1, 29)
    assert ordinary(d).jmle_bias_check().iloc[0].DirectionReversed
    q = compare(d, estimator=None)
    assert "bias_reversal" in q.reasons and q.less_severe_reader is None
    assert "bias_reversal" in q.details["sensitivity"]["review_reasons"]
    for fit in (ordinary(binary(0)), ordinary(binary(), selection="score"),
                ordinary(binary(), model="PCM", step_facet="Rater")):
        point = fit.jmle_bias_check().iloc[0]
        assert point.Use == "withheld" and point.Reason and pd.isna(point.AdjustedJMLE)
    with pytest.raises(ValueError, match="JMLE contrast"):
        mf.fit(binary(), **DESIGN, outputs=[]).jmle_bias_check()


def test_person_total_binomial_profile_and_direction(monkeypatch):
    monkeypatch.setattr(mf, "fit", lambda *a, **kw: pytest.fail("unexpected fit"))
    d = binary()
    q = compare(d)
    assert list(q.evidence.index) == ["Median", "CML"]
    assert q.details["person_total"]["informative_people"] == 12
    b = np.log(3)
    def loss(x):
        return 12*np.logaddexp(0., x)-9*x
    def lr(x):
        return 2*(loss(x)-loss(b))-chi2.ppf(.95, 1)
    values = ["Estimate", "SE", "Lower", "Upper"]
    expected = [-b, np.sqrt(1/3+1/9), -brentq(lr, b, 20), -brentq(lr, -20, b)]
    assert q.evidence.loc["CML", values].tolist() == pytest.approx(expected, abs=1e-6)
    assert q.less_severe_reader is None and "includes_zero" in q.reasons
    reverse = compare(d.iloc[::-1].assign(Grade=d.Grade+3), difference=("B", "A"), rating_min=3, rating_max=4)
    assert reverse.evidence.loc["CML", values].tolist() == pytest.approx(
        [b, expected[1], -expected[3], -expected[2]], abs=1e-6)


@pytest.mark.parametrize("args,reason", [
    (dict(reader_errors="shared"), "reader_errors"), (dict(selection="score"), "score_selection"),
    (dict(selection="quota"), "fixed_quota"), (dict(selection=None), "selection_unconfirmed"),
    (dict(selection="unknown"), "selection_unconfirmed")])
def test_prespecified_choice_and_retention(args, reason):
    r = compare(binary(), **args)
    assert reason in r.reasons and r.status == "withheld" and r.less_severe_reader is None
    assert pd.isna(r.evidence.loc["CML", "Estimate"])
    assert r.evidence.loc["Median", "Estimate"] == -1


def test_no_information_separation_plan_and_size():
    d = binary()
    plan = d.drop(columns="Grade")
    for data, reason, args in [
            (binary(0), "separation", {}),
            (d.assign(Grade=1), "no_informative_totals", {}),
            (pd.concat([d,d.iloc[:1]]), "repeated_cells", {}),
            (d.iloc[1:], "reconcile_roster", dict(planned_assignments=plan)),
            (d.iloc[1:], "allocation_review", {}),
            (d.assign(Grade=d.Grade.mask(d.index == 2)), "reconcile_roster", {}),
            (d.assign(ID=d.index), "no_matches", {})]:
        q = compare(data, **args)
        assert reason in q.reasons and q.status == "withheld" and q.less_severe_reader is None
    short = d.iloc[1:]
    q = compare(short, selection=None, planned_assignments=plan.iloc[1:], allocation="ability")
    assert q.details["person_total"]["informative_people"] == 11
    assert q.evidence.loc["CML","Estimate"] == pytest.approx(-np.log(9/2))
    long = compare(mf.load_example(), person="Person", facets=["Rater","Task","Criterion"],
                   score="Score", rating_max=5, difference=("R1","R2"), work_facets=["Task"])
    assert "pattern_limit" in long.reasons and long.evidence.loc["Median","Estimate"] == .5


def test_additive_conditional_treatment_is_invariant_to_label_order():
    rng = np.random.default_rng(58)
    d = pd.DataFrame([(i, r, t, rng.integers(3)) for i in range(20) for r in "ABC" for t in "xy"],
                     columns=["ID", "Rater", "Task", "Grade"])
    settings = dict(facets=["Task","Rater"], work_facets=["Task"], rating_max=2)
    a = compare(d, **settings)
    renamed = d.replace({"Rater":{"A":"Z","B":"R"}, "Task":{"x":"zz"}})
    b = compare(renamed.sample(frac=1,random_state=1), difference=("Z","R"), **settings)
    cols = ["Estimate", "SE", "Lower", "Upper"]
    assert a.evidence.loc["CML","Use"] == "screening_only"
    assert b.evidence.loc["CML",cols].tolist() == pytest.approx(a.evidence.loc["CML",cols].tolist(), abs=1e-7)
    for kw in (dict(target="scores"), dict(target="matched_severity"), dict(estimator="best")):
        with pytest.raises(ValueError, match="estimator"):
            compare(d, **settings, **kw)


def test_guidance_before_fitting_uses_assignment_and_retention(monkeypatch):
    monkeypatch.setattr(engine, "mfrm_estimate", lambda **kw: pytest.fail("unexpected fit"))
    def guidance(allocation, selection):
        request = dict(PAIR, work_facets=[], allocation=allocation)
        result = mf.check_design(binary(), **DESIGN, selection=selection, interval_requests=[request])
        return result["comparisons"][0]["estimator_guidance"]

    assert "MML with estimated SD" in guidance("independent", "planned")
    assert "Hold the common-population MML" in guidance("ability", "planned")
    assert "CML" in guidance("ability", "planned")
    assert "selection" in guidance("independent", "score")
    assert "CML" not in guidance("independent", "score")


def test_ability_assignment_keeps_mml_out_of_headline():
    d = mf.load_example()
    q = compare(d, person="Person", facets=["Rater", "Task", "Criterion"], score="Score",
                difference=("R1", "R2"), work_facets=["Task"], rating_max=5,
                estimator="MML", allocation="ability")
    assert q.status == "withheld" and "allocation_review" in q.reasons
    assert "Hold the common-population MML" in q.summary and "MML · Full roster" not in q.summary
    assert pd.notna(q.evidence.loc["MML", "Estimate"]) and pd.isna(q.evidence.loc["MML", "Lower"])
