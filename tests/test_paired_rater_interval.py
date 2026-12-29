"""Finite-sample paired severity inference, including incomplete and separated panels."""
from itertools import product

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit
from scipy.stats import beta

import mfrmpy as mf


def panel(a, b):
    return pd.DataFrame(dict(Work=range(len(a)), A=a, B=b))


def compare(d, **kwargs):
    return mf.paired_rater_interval(d, work="Work", difference=("A", "B"), **kwargs)


@pytest.mark.parametrize("g", [1, 1.5, 3])
@pytest.mark.parametrize("wins", [0, 1, 4, 8])
def test_equal_gaps_match_binomial_limits(wins, g):
    a = [0]*wins + [2]*(8-wins)
    ans = compare(panel(a, [2-x for x in a]), level=.9, retention_ratio=g, rating_levels=[0,1,2])
    lo = (logit(beta.ppf(.05, wins, 9-wins))-np.log(g))/2 if wins else -np.inf
    hi = (logit(beta.ppf(.95, wins+1, 8-wins))+np.log(g))/2 if wins<8 else np.inf
    np.testing.assert_allclose([ans.lower, ans.upper], [lo, hi], atol=1e-11, rtol=0)
    assert ans.status == ("unbounded" if wins in (0, 8) else "bounded")
    if 0 < wins < 8 and g == 1:
        assert ans.estimate == pytest.approx(logit(wins/8)/2)
    else:
        assert ans.estimate is None


@pytest.mark.parametrize("g", [1., 3.])
def test_all_orientations_exact_tails_and_coverage(g):
    gaps = np.array([1, 1, 2, 3, 3, 3])
    signs = np.array(list(product([0, 1], repeat=len(gaps))))
    totals = signs @ gaps

    def probability(delta, shift):
        p = expit(delta*gaps + shift)
        return np.where(signs, p, 1-p).prod(axis=1)

    intervals = {}
    for z, t in zip(signs, totals, strict=True):
        ans = compare(panel((1-z)*gaps, z*gaps), retention_ratio=g)
        if t in intervals:
            assert ans == intervals[t]
        intervals[t] = ans
        for x, shift, tail in [(ans.lower, np.log(g), totals>=t), (ans.upper, -np.log(g), totals<=t)]:
            if np.isfinite(x):
                assert probability(x, shift)[tail].sum() == pytest.approx(.025, abs=1e-12)
    for delta in (-3., -.5, 0., 1.2, 5.):
        covered = [intervals[t].lower<=delta<=intervals[t].upper for t in totals]
        for orientation in signs:
            shift = (2*orientation-1)*np.log(g)
            assert probability(delta, shift)[covered].sum() >= .95-1e-12


def test_unequal_gaps_reversal_missing_data_ties_and_sensitivity():
    d = panel([0,0,1,1,0,0,1,0,1,None,None,2], [2,1,2,2,1,0,3,2,1,1,0,1])
    before = d.copy()
    primary = compare(d, selection="planned")
    assert (primary.works, primary.complete, primary.discordant) == (12, 10, 8)
    assert "10/12" in str(primary) and "equal retention" in str(primary)
    np.testing.assert_allclose([primary.estimate, primary.lower, primary.upper],
                               [1.668, .014, 5.286], atol=.0005)
    wide = compare(d, retention_ratio=3)
    assert wide.estimate is None and wide.lower < 0 < primary.lower < primary.upper < wide.upper
    assert "bound 3" in repr(wide)
    reverse = mf.paired_rater_interval(d.iloc[::-1], work="Work", difference=["B","A"], retention_ratio=3)
    assert (reverse.lower,reverse.upper) == pytest.approx((-wide.upper,-wide.lower))
    pd.testing.assert_frame_equal(d, before)


def test_holds_and_missing_on_either_side():
    missing = compare(panel([None, 0, np.nan], [1, pd.NA, None]))
    assert missing.status == "no_complete_pairs" and "No complete pairs" in str(missing)
    assert missing.estimate is missing.lower is missing.upper is None
    ties = compare(panel(pd.array([1, 0, None], dtype="Int64"), [1, 0, 1]))
    assert ties.status == "all_tied" and "tied" in str(ties)
    assert ties.complete == 2 and ties.lower is ties.upper is None
    single = compare(panel([0], [1]))
    assert single.upper == np.inf and "∞" in str(single)


@pytest.mark.parametrize("x", [False, 1.1, "1", np.inf, -np.inf, 2**54])
def test_invalid_scores_even_when_other_rating_missing(x):
    with pytest.raises(ValueError, match="integer"):
        compare(panel([x], [None]))


@pytest.mark.parametrize("ids", [["r","r"], ["x", " x"], [1,"1"], ["x",None], ["x",""]])
def test_work_ids(ids):
    with pytest.raises(ValueError, match="unique"):
        compare(panel([1, 2], [2, 3]).assign(Work=ids))


@pytest.mark.parametrize("kw", [dict(level=1.), dict(level=False), dict(level=np.nan),
                                dict(retention_ratio=.99), dict(retention_ratio=True),
                                dict(retention_ratio=np.inf)])
def test_invalid_settings(kw):
    with pytest.raises(ValueError):
        compare(panel([1], [2]), **kw)


def test_duplicate_columns_invalid_pairs_and_cost_limit():
    d = panel([1], [2])
    with pytest.raises(ValueError, match="columns"):
        compare(pd.concat([d,d.A],axis=1))
    for pair in ["AB", ("A","A"), ("A","Work"), ("B","unknown")]:
        with pytest.raises(ValueError):
            mf.paired_rater_interval(d, work="Work", difference=pair)
    with pytest.raises(ValueError, match="4096"):
        compare(panel([0], [4097]), rating_levels=range(4098))
