"""Assignment support, prior scores and optional same-rating comparisons."""
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

import mfrmpy as mf


COLUMNS = dict(person="Person", facets=["Rater", "Task", "Criterion"], score="Score",
               rating_min=0, rating_max=5)
PAIR = dict(rater="Rater", difference=("R4", "R1"))


def subset(k):
    df = mf.load_example()
    roster = ["13"] * (15-k) + ["12"] * k + ["34"] * k + ["24"] * (15-k)
    keep = [r[1] in roster[int(p[1:])-1] for p, r in zip(df.Person, df.Rater)]
    return df.loc[keep].copy()


@pytest.mark.parametrize("k,cut", [(0, 0), (1, 2), (7, 14)])
def test_parallel_paths_and_hold(k, cut, monkeypatch):
    df = subset(k)
    def no_fit(*args, **kwargs):
        pytest.fail("No estimation for a structural check or a disconnected pair")
    monkeypatch.setattr(mf, "fit", no_fit)
    audit = mf.check_rater_contrast(df, **COLUMNS, **PAIR, compare_methods=k == 0)
    link = audit["assignment"][0]
    assert link["shared_persons"] == 0
    assert link["first_persons"] == link["second_persons"] == 15
    assert link["min_link_persons"] == cut
    assert "ability mix" in link["caution"]
    if k:
        assert audit["status"] == "observed" and "sensitivity" not in audit
    else:
        test = audit["sensitivity"]
        assert test["estimates"].Reason.eq("common_location_only").all()
        assert test["zero_inclusion_changed"] is test["mml_minus_jmle"] is None


def test_person_cut_against_exhaustive_removal():
    rng = np.random.default_rng(784)
    for _ in range(24):
        people = range(6)
        raters = [set(np.flatnonzero(row)) for row in rng.integers(2, size=(6, 4))]
        raters[0].add(0)
        raters[1].add(3)
        def disconnected(remove):
            seen = {0}
            for _ in range(4):
                for i in people:
                    if i not in remove and seen & raters[i]:
                        seen.update(raters[i])
            return 3 not in seen
        cut = next(n for n in range(7) if any(disconnected(x) for x in combinations(people, n)))
        df = pd.DataFrame([(str(i), str(j), i % 2) for i in people for j in raters[i]],
                          columns=["who", "judge", "y"])
        audit = mf.check_rater_contrast(df, person="who", facets=["judge"], score="y",
                                        rater="judge", difference=("0", "3"))
        assert audit["assignment"][0]["min_link_persons"] == cut


def test_prior_is_per_person_and_uses_only_retained_rows():
    df = subset(1)
    df["pre"] = df.Person.str[1:]
    df = pd.concat([df, df.iloc[:9], df.iloc[:1].assign(Score=np.nan, pre=None)])
    df.index = [1]*len(df)
    result = mf.check_rater_contrast(df, **COLUMNS, **PAIR, assignment_score="pre")
    link = result["assignment"][0]
    assert (link["first_mean"], link["second_mean"], link["mean_difference"]) == (23, 8, 15)
    assert result["excluded_rows"] == 1


@pytest.mark.parametrize("value", [None, 42, True, np.inf, "NaN", "abc"])
def test_invalid_prior(value):
    data = subset(1)
    data["prior"] = pd.Series([0]*len(data), index=data.index, dtype=object)
    data.loc[data.index[0], "prior"] = value
    with pytest.raises(ValueError, match="assignment_score"):
        mf.check_rater_contrast(data, **COLUMNS, **PAIR, assignment_score="prior")


def test_sensitivity_follows_the_public_intervals():
    df = subset(1)
    check = mf.check_rater_contrast(df, **COLUMNS, **PAIR, compare_methods=True)
    sensitivity = check["sensitivity"]
    estimates = sensitivity["estimates"].set_index("Method")
    for method in ("MML", "JMLE"):
        options = dict(population_sd="estimate", quad_points="adaptive") if method == "MML" else {}
        request = dict(facet="Rater", difference=("R4", "R1"))
        fit = mf.fit(df, **COLUMNS, method=method, interval_requests=[request], **options)
        _, table, note = fit.tables("interval")[0]
        if method == "MML":
            assert table.iloc[-1].AssignmentSupport == "observed" and table.iloc[-1].DifferentPersons
            assert table.DifferentPersons.iloc[:-1].eq("").all()
            assert all("ability mix" in text for text in (str(fit), note,
                       fit.summary().set_index("Field").Value.IntervalCaution))
        row = estimates.loc[method]
        assert row.CIUse == "screening_only" and not row.SupportsFormalInference
        for key in ("Estimate", "SE", "Lower", "Upper"):
            assert row[key] == pytest.approx(table.iloc[-1][key])
    assert sensitivity["mml_minus_jmle"] == pytest.approx(estimates.Estimate.MML - estimates.Estimate.JMLE)
    assert sensitivity["zero_inclusion_changed"] == (estimates.IncludesZero.nunique() == 2)


def test_full_crossing_and_scope():
    df = mf.load_example()
    result = mf.check_rater_contrast(df, **COLUMNS, **PAIR)
    assert result["assignment"][0]["min_link_persons"] == 30
    assert "caution" not in result["assignment"][0]
    fit = mf.fit(df, **COLUMNS, method="MML", quad_points="adaptive",
                 interval_requests=[dict(facet="Rater", difference=("R4", "R1"))])
    assert "ability mix" not in str(fit)
    assert "DifferentPersons" not in fit.tables("interval")[0][1]
    with pytest.raises(ValueError, match="assignment_score"):
        mf.check_rater_contrast(df, **COLUMNS, **PAIR, assignment_score="Score")
    with pytest.raises(ValueError, match="compare_methods"):
        mf.check_rater_contrast(df, **COLUMNS, **PAIR, compare_methods=True, positive_facets=["Rater"])


def test_failed_fit_does_not_imply_agreement(monkeypatch):
    fit = mf.fit
    def fail_mml(*args, **kwargs):
        if kwargs["method"] == "MML":
            raise ValueError("Fit unavailable")
        return fit(*args, **kwargs)
    monkeypatch.setattr(mf, "fit", fail_mml)
    result = mf.check_rater_contrast(subset(1), **COLUMNS, **PAIR, compare_methods=True)["sensitivity"]
    assert result["estimates"].Status.tolist() == ["failed", "provided"]
    assert result["zero_inclusion_changed"] is result["mml_minus_jmle"] is None


def test_unsupported_categories_retain_reasons():
    df = subset(7)
    df.loc[df.Score.eq(3), "Score"] = 4
    test = mf.check_rater_contrast(df, **COLUMNS, **PAIR, compare_methods=True)["sensitivity"]
    assert not test["estimates"].CIEligible.any()
    assert test["estimates"].Reason.str.len().gt(0).all()
    assert test["mml_minus_jmle"] is test["zero_inclusion_changed"] is None
