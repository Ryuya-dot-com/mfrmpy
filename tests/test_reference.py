from itertools import product
import numpy as np
import pandas as pd
from scipy.special import expit
import pytest
import mfrmpy as mf
from mfrmpy._core.reference import _edge, _positions, _span_floor, _reader_check


def sample(k=3):
    rng=np.random.default_rng(54)
    labels=list("ABCDEFGH")[:k+2]
    df=pd.DataFrame([(f"P{i}",r,int(rng.integers(3))) for i in range(24) for r in labels],
                    columns=["ID","Judge","Grade"])
    main=df[df.Judge.isin(['A','B'])]
    ref=df[~df.Judge.isin(['A','B'])].copy()
    ref['Boundary']=np.repeat([1,2],len(ref)//2)
    return main,ref


def review(main,ref,options=None,**kwargs):
    args=dict(person='ID',facets=['Judge'],score='Grade',rater='Judge',difference=('A','B'),
              work_facets=[],rating_min=0,rating_max=2,selection='planned',allocation='independent',
              compare_methods=dict(independent_reference=ref,**(options or {})))
    return mf.check_rater_contrast(main,**(args|kwargs))['reference']


def test_reference_limits_by_enumeration():
    d=np.array([1,2,2,3])
    outcomes=np.array(list(product([0,1],repeat=len(d))))
    lo,hi=_edge(tuple(d),5,.025)
    for endpoint,mask in [(lo,outcomes@d>=5),(hi,outcomes@d<=5)]:
        p=expit(d*endpoint)
        mass=np.prod(np.where(outcomes,p,1-p),axis=1)
        assert mass[mask].sum()==pytest.approx(.025)
    assert np.isposinf(_edge((2,2),4,.01)[1])
    assert np.isneginf(_edge((1,2),0,.01)[0])


def test_paths_and_unlinked_positions():
    y=np.array([[0,1,np.nan,np.nan],[1,0,0,1],[np.nan,np.nan,1,0]])
    z,u=_positions(y)
    assert np.allclose(z,0)
    assert u[0,2]==pytest.approx(u[0,1]+u[1,2])
    z,u=_positions(y[::2])
    assert z is None and np.isposinf(u[0,1])
    x=np.repeat(np.arange(2),20)
    grades=np.tile(x[:,None],(1,4))
    assert _span_floor(grades,np.zeros(len(x)),2)>.5
    assert _span_floor(grades,np.zeros(len(x)),0)==0


def test_hold_and_sparse_reference_choice():
    main,ref=sample()
    q=review(main,ref)
    assert q["reader"]=="C" and q['people']==24
    assert q['lower'] is not None and q['supports_formal_inference'] is False
    sparse=review(main,ref.iloc[1:])
    assert sparse['reader']=='D'
    alt=review(main.iloc[::-1],ref.iloc[::-1],difference=('B','A'))
    assert alt['upper']==pytest.approx(-q['lower'])
    assert alt['locations']==q['locations']
    assert review(main,ref[ref.Judge=='C'],dict(max_width=.5))['locations']['span']['status']=='inconclusive'
    assert review(main,ref[ref.ID.isin(['P1','P2'])])['reason']=='few_people'
    assert review(main,ref,allocation='unknown')['reason']=='allocation_review'
    assert review(main,ref,selection='score')['lower'] is None
    assert _reader_check(np.zeros((14,3)),('A','B'),'C')['reason']=='all_tied'
    assert _reader_check(np.tile([1.,0.,2.],(14,1)),('A','B'),'C')['reason']=='weak_support'


def test_reference_ids_and_work_keys():
    main,ref=sample()
    for bad in [ref.replace({'C':'A'}),ref.iloc[:-1].assign(ID="unknown"),ref.assign(Grade=np.nan),
                ref.assign(Grade=99),pd.concat([ref,ref.iloc[:1]]),ref.assign(extra=0),
                ref.assign(Boundary=ref.Judge)]:
        with pytest.raises(ValueError):
            review(main,bad)
    for bad in [dict(max_width=-1),dict(max_width=True),dict(step_spacing=(0,1))]:
        with pytest.raises(ValueError):
            review(main,ref,bad)
    with pytest.raises(ValueError):
        review(main.assign(Task='a'),ref.assign(Task='b'),facets=['Judge','Task'],work_facets=['Task'])
    with pytest.raises(ValueError):
        review(main.iloc[1:],ref)
    ref.attrs['mfrmpy_selection']='score'
    with pytest.raises(ValueError):
        review(main,ref)


def test_duplicate_references_and_recoding():
    main,ref=sample(1)
    q=review(main,ref)
    copies=pd.concat([ref,ref.assign(Judge='Z')])
    duplicate=review(main,copies)
    assert duplicate['locations']['reason']=='identical_reference_profiles'
    assert duplicate['lower']==q['lower']
    def scale(x):
        return x.assign(Grade=x.Grade.map({0:1,1:3,2:7}))
    mapped=review(scale(main),scale(ref),rating_min=None,rating_max=None,rating_levels=[1,3,7])
    assert mapped['upper']==pytest.approx(q['upper'])
    assert mapped['locations']==q['locations']
    assert review(main,ref.drop(columns='Boundary'))['locations']['widths'][0]['bank']=='All'


def test_span_check_does_not_recycle_or_change_the_target():
    main,ref=sample(5)
    narrow=review(main,ref,dict(max_width=0))
    broad=review(main,ref,dict(max_width=30))
    assert narrow['lower']==broad['lower'] and narrow['upper']==broad['upper']
    assert narrow['locations']['positions']==broad['locations']['positions']
    ref=ref.assign(Task='essay',Criterion='voice')
    m=main.assign(Task='essay',Criterion='voice')
    q=review(m,ref,facets=['Judge','Task','Criterion'],work_facets=['Task'])
    assert q['people']==24
    assert q['lower']==narrow['lower']
    one=ref.iloc[:1].assign(Criterion='other')
    with pytest.raises(ValueError):
        review(m,pd.concat([ref,one]),facets=['Judge','Task','Criterion'],work_facets=['Task'])
