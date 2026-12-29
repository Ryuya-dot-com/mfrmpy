"""Direct and indirect rater contrasts on the same independent works."""
from collections import Counter
from itertools import permutations, product

import numpy as np
import pandas as pd
import pytest
from scipy.special import softmax

import mfrmpy as mf
from mfrmpy._core import engine


def frame(rows):
    names = list("ABCD"[:len(rows[0])])
    return pd.DataFrame(rows, columns=names).assign(Work=range(len(rows)))


def compare(d, additional=("C",), difference=("A", "B"), **kw):
    return mf.paired_rater_interval(d, work="Work", difference=difference,
                                    additional_raters=additional, **kw)


def enumerate_totals(rows):
    """Assign scores to named positions independently of the package recursion."""
    obs = np.array([[0 if x is None else x for x in row] for row in rows]).sum(axis=0)
    def options(row):
        for order in sorted(set(permutations(x for x in row if x is not None))):
            it = iter(order)
            yield [0 if x is None else next(it) for x in row]
    counts = Counter()
    for assignments in product(*(options(row) for row in rows)):
        total = np.sum(assignments,axis=0)
        if np.array_equal(total[2:],obs[2:]):
            counts[total[1]] += 1
    return obs[1],counts


def check_enumerated(rows, level):
    target,counts = enumerate_totals(rows)
    extra = ("C",) if len(rows[0])==3 else ("C","D")
    d = frame(rows)
    levels = range(-4,4)
    result = compare(d,extra,level=level,rating_levels=levels)
    support = np.array(sorted(counts))
    assert result.support_size == len(support)
    if len(support)==1:
        assert result.status=="fixed_total"
        return
    weights = np.log([counts[x] for x in support])
    def prob(delta):
        return softmax(weights+delta*support)
    if np.isfinite(result.lower):
        assert prob(result.lower)[support>=target].sum() == pytest.approx((1-level)/2,abs=1e-12)
    else:
        assert target==min(support)
    if np.isfinite(result.upper):
        assert prob(result.upper)[support<=target].sum() == pytest.approx((1-level)/2,abs=1e-12)
    else:
        assert target==max(support)
    if result.status=="bounded":
        assert support @ prob(result.estimate) == pytest.approx(target,abs=1e-11)
    else:
        assert result.estimate is None
    reverse = compare(d.iloc[::-1],list(reversed(extra)),("B","A"),level=level,rating_levels=levels)
    assert (reverse.lower, reverse.upper) == pytest.approx((-result.upper,-result.lower),abs=1e-10)
    if result.estimate is not None:
        assert reverse.estimate == pytest.approx(-result.estimate,abs=1e-10)


@pytest.mark.parametrize("rows", [
    [(0,None,2),(1,None,0),(None,1,0),(None,0,1)],
    [(0,2,1),(1,1,2),(3,2,1),(2,None,1),(None,0,1)],
    [(1,0,0),(1,2,2),(1,1,1),(0,1,2)],
    [(-4,-1,0), (1,0,None), (None,1,-2), (1,None,0)],
    [(0,None,1,None),(None,None,1,2),(None,3,None,2)],
    [(0,None,1,None),(2,None,0,None),(None,None,1,2),(None,None,3,0),
     (None,2,None,0),(None,0,None,1),(0,2,0,1)],
    [(0,None,1),(None,0,2)],
])
@pytest.mark.parametrize("level", [.9,.95])
def test_distribution_against_joint_enumeration(rows, level):
    check_enumerated(rows,level)


def test_direct_and_indirect_counts_and_example(monkeypatch):
    d = frame([(0,None,1),(0,None,2),(1,None,2),(2,None,1),
               (None,2,1),(None,3,1),(None,2,1),(None,1,2)])
    original = d.copy()
    monkeypatch.setattr(engine, "mfrm_estimate", lambda *a,**k: pytest.fail("Unexpected fit"))
    assert compare(d,()).status == "no_complete_pairs"
    ans = compare(d)
    assert (ans.works,ans.complete,ans.discordant,ans.linked_works,ans.support_size)==(8,0,0,8,6)
    assert (ans.estimate,ans.lower,ans.upper)==pytest.approx((1.584,-.969,5.866),abs=.0005)
    assert "0 direct pairs" in str(ans)
    pd.testing.assert_frame_equal(original,d)


def test_distinct_holds_and_separation():
    broken = compare(frame([(0,None,1),(None,1,1),(None,2,None)]))
    assert broken.status == "disconnected" and "No connection" in str(broken)
    # C's observed total is the maximum. Even though both links are unequal,
    # conditioning on it leaves a single possible total for B.
    fixed = compare(frame([(0,None,1),(None,0,1)]))
    assert fixed.status == "fixed_total" and "no variation" in str(fixed)
    for result in (broken,fixed):
        assert result.lower is result.upper is result.estimate is None
    separated = compare(frame([(0,None,1),(None,1,0)]))
    assert separated.upper == np.inf and separated.estimate is None
    assert separated.status == "unbounded" and "∞" in repr(separated)


def test_reduction_to_original_and_irrelevant_component():
    d = frame([(0,2,None,None),(2,1,None,None),(0,0,None,None),(2,3,None,None),
               (None,None,-1,0),(None,None,1,3),(None,1,2,2)])
    a = compare(d,(),selection="planned")
    b = compare(d.iloc[:6],("C","D"))
    assert b.linked_works == 3 and (b.complete,b.discordant)==(4,3)
    assert (a.lower,a.upper,a.estimate)==pytest.approx((b.lower,b.upper,b.estimate),abs=1e-11)
    d.loc[0,"C"] = np.inf
    with pytest.raises(ValueError,match="integer"):
        compare(d)


@pytest.mark.parametrize("additional", ["C", ["A"], ["B"], ["Work"], ["C","C"], ["missing"], [1], None])
def test_auxiliary_validation(additional):
    with pytest.raises(ValueError):
        compare(frame([(0,1,2)]),additional)


def test_no_unsupported_selection_or_silent_approximation(monkeypatch):
    from mfrmpy import _linked
    d = frame([(0,None,1),(None,1,0)])
    with pytest.raises(ValueError,match="symmetric retention"):
        compare(d, retention_ratio=2)
    with pytest.raises(ValueError,match="ranges"):
        compare(frame([(0,4097,1)]),rating_levels=range(4098))
    monkeypatch.setattr(_linked,"_MAX_STATES",1)
    with pytest.raises(ValueError,match="state limit"):
        compare(d)
    monkeypatch.setattr(_linked,"_MAX_TRANSITIONS",1)
    with pytest.raises(ValueError,match="transition limit"):
        compare(d)
