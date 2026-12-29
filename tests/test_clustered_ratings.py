"""Repeated pairs with known marginals and unknown within-person dependence."""
from itertools import product

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

import mfrmpy as mf
from mfrmpy._clustered import _tail_function


def compare(frame, difference=("A", "B"), **kw):
    return mf.paired_rater_interval(frame, work="work", difference=difference, cluster="ID", selection="planned", **kw)


def panel(a, b, ids):
    return pd.DataFrame(dict(work=range(len(a)), A=a, B=b, ID=ids))


@pytest.mark.parametrize("delta", [-2., -.7, 0., .9, 2.])
def test_dependence_extremes(delta):
    # Two Bernoulli marginals determine a segment of possible joint laws.
    # Across independent persons tail probabilities are multilinear, so
    # checking every vertex suffices for all couplings in this example.
    groups = [[2, 1], [1, 1], [2, 3]]
    def vertices(d, e):
        p, q = expit(delta*np.array([d, e]))
        for both in (max(0., p+q-1), min(p, q)):
            yield [(0, 1-p-q+both), (d, p-both), (e, q-both), (d+e, both)]
    tail = _tail_function(groups)
    total = sum(map(sum, groups))
    bounds = np.array([tail(delta, t) for t in range(1, total+1)])
    for laws in product(*(vertices(*g) for g in groups)):
        mass = np.zeros(total+1)
        for combination in product(*laws):
            scores, prob = zip(*combination, strict=True)
            mass[sum(scores)] += np.prod(prob)
        assert np.all(mass[:0:-1].cumsum()[::-1] <= bounds + 1e-13)
    # Even fair signs can always disagree. Using the ordinary tail under
    # a shared uniform would give only .5 for this threshold.
    assert _tail_function([[1, 1]])(0., 1) == 1.


def test_paired_guide_and_reversal():
    d = panel([0,0,1,1,0,0,1,0,1,None,None,2], [2,1,2,2,1,0,3,2,1,1,0,1],
              np.repeat(range(6), 2))
    plain = mf.paired_rater_interval(d, work="work", difference=("A", "B"), selection="planned")
    ans = compare(d)
    assert ans == compare(d.sample(frac=1, random_state=3))
    assert ans.estimate == plain.estimate
    assert ans.lower < 0 < plain.lower < plain.upper < ans.upper
    assert (ans.works, ans.complete, ans.discordant) == (12, 10, 8)
    assert (ans.cluster, ans.clusters, ans.informative_clusters) == ("ID", 6, 5)
    assert "5/6" in str(ans) and "[-0.453, 5.299]" in str(ans)
    rev = compare(d, ("B", "A"))
    assert rev.lower == -ans.upper and rev.upper == -ans.lower
    assert rev.estimate == pytest.approx(-ans.estimate)


def test_singletons_and_incomplete_clusters():
    d = panel([0, 0, 1, 2, 1], [1, None, 1, 0, 3], ["a","a","b","b","c"])
    plain = mf.paired_rater_interval(d, work="work", difference=("A", "B"), selection="planned")
    ans = compare(d)
    assert (ans.lower, ans.upper, ans.estimate) == (plain.lower, plain.upper, plain.estimate)
    assert ans.informative_clusters == 3
    for val, reason in [(None, "no_complete_pairs"), (d.A, "all_tied")]:
        hold = compare(d.assign(B=val))
        assert hold.status == reason and hold.informative_clusters == 0
        assert hold.lower is hold.upper is hold.estimate is None


@pytest.mark.parametrize("copies", [2, 17, 128])
def test_separation_with_identical_copies(copies):
    ids = np.repeat(range(4), copies)
    d = panel([0]*len(ids), [2]*len(ids), ids)
    ans = compare(d, level=.9, rating_levels=[0,1,2])
    assert ans.lower == pytest.approx(logit(.05**.25)/2, abs=2e-12)
    assert ans.status == "unbounded" and ans.upper == np.inf and ans.estimate is None
    rev = compare(d, ("B","A"), level=.9, rating_levels=[0,1,2])
    assert (rev.lower, rev.upper) == (-np.inf, -ans.lower)


@pytest.mark.parametrize("ids", [[1,None], ["x"," "], ["x"," x"], [1,"1"], [True,1]])
def test_missing_or_ambiguous_cluster(ids):
    with pytest.raises(ValueError, match="cluster"):
        compare(panel([0,1], [1,None], ids))


def test_unsupported_options():
    d = panel([0, 1], [1, 2], [1, 1]).assign(C=2)
    for name in ("work", "A", "B", "absent", "", 1):
        with pytest.raises(ValueError, match="cluster"):
            mf.paired_rater_interval(d, work="work", difference=("A","B"), cluster=name)
    for kw in [dict(additional_raters=["C"]), dict(retention_ratio=2)]:
        with pytest.raises(ValueError, match="cluster"):
            compare(d, **kw)
    with pytest.raises(ValueError, match="4096"):
        compare(d.assign(B=4096), rating_levels=range(4097))
