"""Checks of the two-school decision study without MCMC."""
import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from validation import school_review_predict as p
from validation.school_review_fit import CASES, base, design
from validation.summarize_school_review import EVIDENCE, decisions, losses, summarize


def test_shared_ratings_and_gap_direction():
    rows, s, sd = design("reference", 11)
    same, s2, sd2 = design("tight", 11)
    assert rows.equals(same) and np.array_equal(s, s2) and (sd, sd2) == (1, .25)
    assert base.gap(s) == pytest.approx(1.2)
    assert base.gap(design("equal", 11)[1]) == 0.
    assert np.array_equal(p.generate("reference", 11, s), p.generate("tight", 11, s2))
    a, b = p.generate("reference", 11, s), p.generate("wider", 11, s)
    assert np.array_equal(a[:20], b[:20]) and (a[20:] != b[20:]).any()
    assert np.allclose(p.empirical(rows), p.empirical(rows.iloc[::-1]))


def test_use_first_score_and_hide_second():
    matrix = np.tile(np.ones((5,5))+5*np.eye(5), (8,1,1))/50
    first = np.tile(np.arange(5), 8)
    risk = p.risks(matrix, first, np.full((2,5), .4))
    # First score 1 leaves three discrepant categories. The marginal is uniform.
    np.testing.assert_allclose(risk[0], [.3, .24, .6, .4])
    np.testing.assert_allclose(risk[2], [.2, .24, .4, .4])
    weights = p.allocation(risk)
    for second, expected in ((first, 0), ((first+2)%5, 8)):
        row = decisions(risk, weights, np.stack((first,second),axis=1))
        assert row["conditional_hits"] == pytest.approx(expected)
    with pytest.raises(ValueError):
        p.risks(matrix, first+1, np.full((2,5), .4))


def test_fixed_budget_with_ties_and_empty_score_cell():
    risk = np.full((40,4), .2)
    risk[:3] = .8
    risk[3:7] = .5
    expected = np.repeat([1., .25, 0., .2], [3,4,13,20])
    w = p.allocation(risk)
    np.testing.assert_allclose(w, np.repeat(expected[:,None],4,axis=1))
    np.testing.assert_allclose(p.allocation(risk[::-1]), w[::-1])
    all_ones = p.empirical(design("equal", 0)[0].assign(Score=1))
    np.testing.assert_allclose(all_ones[:,0], .5/41)
    np.testing.assert_allclose(all_ones[:,1:], .5)
    with pytest.raises(ValueError):
        p.allocation(risk*np.nan)


def test_new_effect_integration_against_adaptive_quadrature():
    _, s, _ = design("reference", 1)
    q = p.single_prediction(s[None,:], p.COEF[None,:], 241)
    def probability(x):
        weights = [1.]
        for step in p.COEF[:4]:
            weights.append(weights[-1]*np.exp(x-step))
        return weights[3]/sum(weights)
    for row, offset, sd in ((1, -.9, 1), (5, .8, 2)):
        # Integrate work and the fresh effect separately.
        for j, effect_sd in enumerate((sd,0)):
            def outer(u):
                if not effect_sd:
                    return norm.pdf(u)*probability(u-offset)
                def inner(v):
                    return norm.pdf(v)*probability(u-offset-effect_sd*v)
                return norm.pdf(u)*quad(inner, -9,9,epsabs=1e-10)[0]
            assert q[row,j,3] == pytest.approx(quad(outer,-9,9,epsabs=1e-10)[0], abs=1e-9)
    np.testing.assert_allclose(losses(np.full((40,5),.2),np.zeros(40,int)), [np.log(5),.30])


def test_saved_decisions_and_denominators():
    data = pd.read_csv(EVIDENCE/"fits.csv", dtype={"hold": "string"})
    for name, table in zip(("rates","metrics"), summarize(data), strict=True):
        pd.testing.assert_frame_equal(table,pd.read_csv(EVIDENCE/f"{name}.csv"),rtol=1e-12,atol=1e-12)
    for altered in (data.iloc[:-1], data.assign(rep=1), data.assign(truth=0), data.assign(conditional_hits=9)):
        with pytest.raises((ValueError, AssertionError)):
            summarize(altered)
    damaged = data.copy()
    damaged.loc[0, "status"] = "failed"
    damaged.loc[1, ["status","hold"]] = ["held", "test"]
    rates, _ = summarize(damaged)
    block = rates[rates.case == CASES[0]].set_index("metric")
    assert block.loc["returned", "k"] == (damaged[damaged.case == CASES[0]].status == "returned").sum()
    assert block.loc["all","n"] == 59 and block.loc["returned_covered","n"] == 60
    works = pd.read_csv(EVIDENCE/"works.csv.gz")
    assert len(works) == 40*(data.status != "failed").sum()
    for (case, rep), g in works.groupby(["case","rep"]):
        risk = g[list(p.METHODS)].to_numpy()
        weights = g[[key+"_weight" for key in p.METHODS]].to_numpy()
        score = decisions(risk, weights, g[["first","second"]].to_numpy()-1)
        row = data[(data.case==case) & (data.rep==rep)].iloc[0]
        np.testing.assert_allclose(row[list(score)].to_numpy(float), list(score.values()), atol=1e-12, rtol=0)
