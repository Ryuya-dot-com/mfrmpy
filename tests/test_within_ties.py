"""Work-level conditional tie counts and independent exhaustive checks."""
from itertools import product, combinations

import numpy as np
import pandas as pd
import pytest

import mfrmpy as mf
from mfrmpy._within_ties import _exchanges


def test_swap_counts_match_enumeration():
    rng = np.random.default_rng(65010)
    for n in range(2,9):
        pairs = list(combinations(range(n),2))
        for _ in range(12):
            x,y = rng.integers(-2,3,size=(2,n))
            expected = {}
            a = np.array(list(product(*(set(z) for z in zip(x,y)))))
            a = a[a.sum(1)==x.sum()]
            b = x+y-a
            for j,k in pairs:
                v = (a[:,j]==a[:,k]).astype(int)+(b[:,j]==b[:,k])
                if np.ptp(v):
                    expected[j,k] = (int(x[j]==x[k])+int(y[j]==y[k]),v.mean())
            assert {(j,k):(r,m) for (j,k),r,m in _exchanges(x,y,pairs)} == expected


def check(d, **kw):
    opts = dict(person="Person",task="Task",rater="Rater",criterion="Criterion",
                score="Score",rating_min=0,rating_max=5)
    return mf.check_within_reader_ties(d,**(opts|kw))


def example():
    return mf.load_example().query("Rater in ['R1','R2']").reset_index(drop=True)


def test_conditional_coverage_and_uninformative_rubrics():
    d = example()
    q = check(d)
    assert q["coverage"]["Complete"]==60 and q["use"]=="descriptive"
    assert q["pairs"].InformativeWorks.sum()==60
    assert q["pairs"].iloc[0].Excess==pytest.approx(-.75)
    reverse = d.sample(frac=1,random_state=7).replace({"Rater":{"R1":"B","R2":"A"}})
    pd.testing.assert_frame_equal(q["pairs"],check(reverse)["pairs"])
    subset = d[d.Criterion.isin(["Content","Language"])]
    assert check(subset)["reason"]=="no_informative_swaps"
    assert check(subset)["pairs"].Excess.isna().all()
    assert check(mf.load_example())["coverage"]["OtherReaderCount"]==60
    for bad in [d.iloc[1:],d.assign(Score=d.Score.mask(d.index==0))]:
        assert check(bad)["coverage"]==dict(Works=60,Complete=59,Incomplete=1,OtherReaderCount=0)
    with pytest.raises(ValueError, match="one mark"):
        check(pd.concat([d,d.iloc[:1]]))
    with pytest.raises(ValueError):
        check(d.assign(Person=d.Person.mask(d.index==0)))
    with pytest.raises(ValueError):
        check(d.assign(Score=6))
    with pytest.raises(ValueError):
        check(d,rating_max=None)
