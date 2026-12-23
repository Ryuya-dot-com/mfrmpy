"""Small checks against hand calculations, plus the saved medium-scale experiment."""
import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from validation.school_sbc import gap, probabilities, simulate
from validation.school_sbc_predict import (empirical_pairs, future_pairs, losses, predict_pairs,
                                             product_marginals, rank)
from validation.summarize_school_sbc import EVIDENCE, disagreements, summary


def test_generation_and_subtraction_order():
    for rep in (0, 1, 200):
        data, works, indices, truth, seed, _, future, _ = simulate(rep)
        assert data.shape == (480, 5) and len(works) == 120
        assert data.Score.between(1, 5).all()
        assert data.groupby(["School", "Rater"]).size().eq(80).all()
        assert gap(truth[1]) == pytest.approx(np.dot([1,0,-1,-1,0,1], truth[1]))
        u, severity, coef = truth
        p = probabilities(*truth, indices)
        person, item, rater = indices
        adjacent = (u[person] - severity[rater] - np.choose(item, [0., *coef[4:]]))[:, None] - coef[:4]
        np.testing.assert_allclose(np.diff(np.log(p), axis=1), adjacent, atol=1e-13)
        again = simulate(rep)
        assert again[4] == seed
        assert len(np.unique(data.Person)) == 120
        np.testing.assert_array_equal(future_pairs(truth, future), future_pairs(again[3], again[6]))
    np.testing.assert_allclose(gap(np.arange(6.)), 0.)


def test_new_work_is_integrated_once_per_pair():
    coef = np.array([[.1, -.5, .7, 1.1, -.7, .4, .3]])
    severity = np.array([[.4, 0., -.2, -.3, 0., .75]])
    p = predict_pairs(severity, coef, 121)

    def prob(u, s, k):
        weights = [1.]
        for step in coef[0, :4]:
            weights.append(weights[-1] * np.exp(u - .3 - s - step))
        return weights[k]/sum(weights)

    # Last cell is school B / item I4. Reverse order gives a different probability.
    exact, _ = quad(lambda u: norm.pdf(u)*prob(u, -.3, 3)*prob(u, .75, 1), -10, 10, epsabs=1e-13)
    assert p[7, 3, 1] == pytest.approx(exact, abs=1e-12)
    assert abs(p[7, 1, 3]-exact) > .01
    ind = product_marginals(p)
    for axis in (1, 2):
        np.testing.assert_allclose(ind.sum(axis=axis), p.sum(axis=axis))
    assert p[7, 0, 0] > ind[7, 0, 0]


def test_scoring_and_unseen_category_smoothing():
    y = np.zeros((8, 5, 2), int)
    table = np.full((8, 5, 5), .04)
    result = losses(table, y)
    assert result["logloss"] == pytest.approx(np.log(25))
    assert result["brier"] == pytest.approx(.96)
    assert result["rps"] == pytest.approx(.30)
    _, _, indices, *_ = simulate(0)
    smoothed = empirical_pairs(indices, np.ones(480, int))
    assert smoothed.min() > 0
    np.testing.assert_allclose(smoothed.sum(axis=(1,2)), 1.)
    with pytest.raises(ValueError, match="25 outcomes"):
        losses(table*0., y)


def test_ranks_and_denominators_include_failures():
    rng = np.random.default_rng(13)
    assert rank(0, np.array([-1., -.1, .3, .4]), rng) == 2
    assert rank(0, np.zeros(4), rng) in range(5)
    with pytest.raises(ValueError):
        rank(0, np.array([np.nan]), rng)
    failed = pd.DataFrame({"rep": [1, 2], "status": ["failed", "failed"]})
    rates, _, _ = summary(failed, n=2)
    rates = rates.set_index("metric")
    assert rates.loc["failed","rate"] == 1.
    assert np.isnan(rates.loc["covered_returned","rate"])
    assert rates.loc["returned_and_covered","rate"] == 0.


def test_saved_calibration_replays_and_rejects_damaged_records():
    data = pd.read_csv(EVIDENCE/"trials.csv")
    for name, frame in zip(("rates", "ranks", "metrics"), summary(data), strict=True):
        pd.testing.assert_frame_equal(frame, pd.read_csv(EVIDENCE/f"{name}.csv"), atol=1e-12, rtol=1e-12)
    for damaged in (data.iloc[1:], data.assign(rep=0), data.assign(gap_rank=5),
                    data.assign(covered=1-data.covered), data.assign(shared_rps=data.shared_rps+.1)):
        with pytest.raises((ValueError, AssertionError)):
            summary(damaged)


def test_disagreement_excludes_holds_and_uses_each_pair_once():
    data = pd.DataFrame({"rep": [1, 2], "status": ["held", "returned"]})
    cells = pd.MultiIndex.from_product(
        [[2], ["A", "B"], ["I1", "I2", "I3", "I4"], range(1, 6), range(1, 6)],
        names=["rep", "school", "item", "R1", "R3"],
    ).to_frame(index=False)
    # One score gap of exactly two and four gaps of one per cell.
    cells["count"] = (cells.R1 == 1) * ((cells.R3 == 3).astype(int) + 4*(cells.R3 == 2))
    cells["shared"] = cells["frequency"] = .04
    result = disagreements(data, cells.iloc[::-1])
    assert result.index.tolist() == [2]
    assert result.loc[2, "observed"] == pytest.approx(.2)
    assert result.loc[2, "shared"] == pytest.approx(12/25)
    assert result.loc[2, "separate_brier"] == pytest.approx(.2*(13/25)**2 + .8*(12/25)**2)
    with pytest.raises(ValueError, match="ordered pairs"):
        disagreements(data, cells.iloc[:-1])
    with pytest.raises(ValueError, match="five observations"):
        disagreements(data, cells.assign(count=1))

