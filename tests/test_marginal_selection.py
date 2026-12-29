"""Finite-roster sensitivity to direction-dependent missing ratings."""
from itertools import product
import math

import numpy as np
import pandas as pd
import pytest

import mfrmpy as mf
from mfrmpy._marginal import _log_e


def panel(differences, ids):
    d = np.asarray(differences, dtype=float)
    return pd.DataFrame(dict(person=ids, work=range(len(d)),
                             A=np.maximum(-d, 0), B=np.maximum(d, 0)))


def compare(data, ratio=1., difference=("A", "B"), **kw):
    return mf.paired_rater_interval(data, work="work", cluster="person", difference=difference,
                                    method="marginal", retention_ratio=ratio, selection="planned",
                                    rating_levels=range(4098), **kw)


def test_exact_expectation_under_dependent_retention():
    # At delta zero the two rows in a person share a fair sign. Both are
    # kept with probability .75 on a win and .25 on a loss. Cross people.
    states = [(3/8, (1, 3)), (1/8, (-1, -3)), (.5, ())]
    for ratio, expected in [(3., 1.), (4., None)]:
        mean = 0.
        for draw in product(states, repeat=3):
            prob = math.prod(p for p, _ in draw)
            blocks = [(2, signs) for _, signs in draw]
            mean += prob*math.exp(_log_e(blocks, ratio)(0.))
        if expected is None:
            assert mean < 1
        else:
            assert mean == pytest.approx(expected)


@pytest.mark.parametrize("gap", [1, 2, 1000])
def test_single_person_extreme_and_planned_count(gap):
    # The three stakes plus .95 average to .6125. Ties and unobserved
    # works are neutral, even when both ratings are unavailable.
    data = panel([gap, 0, None, gap], ["a"]*4)
    ans = compare(data, 3)
    assert ans.status == "unbounded" and ans.upper == np.inf
    assert ans.lower == pytest.approx(-math.log(39*2*3/.6125)/gap, abs=1e-12)
    assert ans.estimate is None and ans.method=="marginal"
    assert (ans.works, ans.complete, ans.discordant)==(4, 3, 2)
    assert compare(data.dropna(), 3).lower > ans.lower
    assert compare(data, 3, ("B", "A")).upper == -ans.lower


def test_equal_gaps_shift_endpoints_and_duplicate_roster():
    d = panel([2,2,-2,None,0,-2], [1,1,2,2,3,3])
    base, wide = compare(d), compare(d, 3)
    assert wide.lower == pytest.approx(base.lower-math.log(3)/2)
    assert wide.upper == pytest.approx(base.upper+math.log(3)/2)
    assert wide.estimate is base.estimate is None
    assert "retention ratio bound 3" in str(wide)
    twice = compare(pd.concat([d,d]).assign(work=range(12)), 3)
    assert (twice.lower, twice.upper) == pytest.approx((wide.lower, wide.upper))
    assert twice.informative_clusters == 3


def test_sensitivity_guide_and_invariance():
    d = panel([2,1,1,1,1,0,2,2,0,None,None,-1], np.repeat(range(6), 2))
    out = compare(d, 3)
    assert (out.lower,out.upper)==pytest.approx((-1.499,8.784),abs=.0005)
    assert out==compare(d.sample(frac=1,random_state=2),3)
    reverse = compare(d, 3, ("B","A"))
    assert (reverse.lower,reverse.upper)==(-out.upper,-out.lower)
    assert out.lower < compare(d, 3, level=.9).lower
    assert out.upper > compare(d, 3, level=.9).upper


@pytest.mark.parametrize("values,status", [([None]*2,"no_complete_pairs"), ([0,None],"all_tied"),
                                            ([1]*180+[-10]*20,"incompatible")])
def test_unavailable(values,status):
    ans = compare(panel(values, range(len(values))))
    assert ans.status == status and ans.estimate is ans.lower is ans.upper is None
    if status=="incompatible":
        assert "No common difference" in str(ans)


def test_input_contract_and_numerical_extremes():
    d = panel([1,-3], [1,2])
    for kwargs in [dict(method="marginal"), dict(method="automatic"), dict(method=None)]:
        with pytest.raises(ValueError, match="method"):
            mf.paired_rater_interval(d, work="work", difference=("A","B"), **kwargs)
    with pytest.raises(ValueError, match="two raters"):
        compare(d.assign(C=0), additional_raters=["C"])
    with pytest.raises(ValueError, match="4096"):
        compare(panel([4097], [1]))
    ans = compare(d, 1e300, level=np.nextafter(1.,0.))
    assert np.isfinite([ans.lower,ans.upper]).all() and ans.lower < -700 < 0 < ans.upper
