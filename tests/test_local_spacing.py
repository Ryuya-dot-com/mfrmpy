import numpy as np
import pandas as pd
import pytest
from scipy.stats import nchypergeom_fisher
from mfrmpy._core.local_spacing import _single, _adjacent, _paired_banks
import mfrmpy as mf


def sample():
    rng = np.random.default_rng(300)
    g = pd.DataFrame([(str(i),r,int(rng.integers(3))) for i in range(36) for r in "AB"],
                     columns=["ID","Reader","Grade"])
    y = [(f"P{b}-{i}",r,b,b-1+int((i+(r=="B"))%12<k+(r=="B")))
         for b,k in ((1,7),(2,5)) for i in range(12) for r in "AB"]
    p = pd.DataFrame(y,columns=["ID","Reader","Boundary","Grade"])
    return g,p


def check(p,g=None,settings=None,**kw):
    opts = dict(person="ID",facets=["Reader"],score="Grade",rater="Reader",
                difference=("A","B"),work_facets=[],selection="planned",allocation="independent",
                rating_min=0,rating_max=2)
    if settings is None:
        settings=dict(distance=(3.5,4.5),width=.5)
    return mf.check_rater_contrast(sample()[0] if g is None else g,**(opts|kw),
        compare_methods={"step_spacing":dict(pilot=p,pilot_reader="A",**settings)})["same_work"]


def test_odds_limits_and_empty_cells():
    l,u,x=_adjacent((12,7),(12,5),.01)
    assert nchypergeom_fisher(24,12,12,np.exp(-l)).cdf(5)==pytest.approx(.005)
    assert nchypergeom_fisher(24,12,12,np.exp(-u)).sf(4)==pytest.approx(.005)
    assert nchypergeom_fisher(24,12,12,np.exp(-x)).mean()==pytest.approx(5)
    assert _adjacent((12,12),(12,0),.01)[1:] == (None,None)
    assert _adjacent((12,0),(0,0),.01)==(None,None,None)
    assert _single(0,10,0,.01)[1] is None
    assert _single(5,9,7,.01)==pytest.approx(_single(7,9,5,.01))


def test_calibration_and_bounds_do_not_borrow():
    g,p=sample()
    opt=dict(distance=(3.5,4.5),width=.5,external=(0.,2.),tolerance=.5)
    q=check(p,settings=opt)
    c=q["calibration"]
    assert c['people']==24 and c['reader']=='A' and c['transfer']=='inconclusive'
    assert c['steps'][0]['counts']==[12,12] and c['reader_check']['lower'] is not None
    old=check(p,settings=opt|dict(external=(15.,16.)))
    assert old['calibration']['transfer']=='outside_tolerance'
    assert q['upper'] is not None and old['upper']==pytest.approx(q['upper'])
    assert check(p,settings=opt|dict(tolerance=20.))['calibration']['transfer']=='within_tolerance'
    assert check(p,settings=opt|dict(drift=1.))['width']>q['width']
    rev=check(p.iloc[::-1],difference=("B","A"))
    assert rev['lower']==pytest.approx(-q['upper'])
    assert rev['calibration']['reader_check']['upper']==pytest.approx(-c['reader_check']['lower'])
    levels=[2,3,9]
    def code(t):
        return t.assign(Grade=t.Grade.map(dict(enumerate(levels))))
    gap=check(code(p),code(g),rating_levels=levels,rating_min=None,rating_max=None)
    assert gap['width']==pytest.approx(q['width'])
    assert check(p[p.Reader=='A'])['calibration']['reader_check'] is None


def test_ordinary_records_cannot_give_an_upper_spacing_without_a_span():
    g,p=sample()
    p=p.drop(columns='Boundary')
    q=check(p,settings={})
    assert q['reason']=='local_spacing_unresolved' and q['upper'] is None
    assert q['calibration']['steps'][0]['upper'] is None
    assert q['calibration']['estimate_basis']=='marginal_only'
    wider=check(p,settings={'width':4.})['calibration']['steps'][0]
    narrow=check(p,settings={'width':0.})['calibration']['steps'][0]
    assert wider['upper']-narrow['upper']==pytest.approx(2*np.log(np.cosh(2.)))
    assert wider['lower']==pytest.approx(narrow['lower'])


def test_plan_and_identifier_guards():
    g,p=sample()
    for bad in (p.iloc[1:],p.assign(ID='0'),p.replace({'P1-0':' 0 '}),
                pd.concat([p,p.iloc[:1]]),p.assign(Boundary=1),p.assign(Grade=np.nan),
                p.assign(Grade=True),p.assign(Grade=3),p.assign(Reader="other")):
        with pytest.raises(ValueError):
            check(bad)
    for bad in [dict(distance=(2,1)),dict(distance=(1,2),width=-.1),
                dict(distance=(1,2),external=(1,2)),dict(distance=(1,np.inf)),dict(unknown=True)]:
        with pytest.raises(ValueError):
            check(p,settings=bad)
    for opts in (dict(selection='score'),dict(allocation='unknown'),dict(selection=None)):
        out=check(p,**opts)
        assert out['lower'] is None and 'calibration' not in out
    p.attrs['mfrmpy_selection']='score'
    with pytest.raises(ValueError):
        check(p)


def test_sparse_banks_and_zero_uncertainty_hold():
    assert _paired_banks([np.zeros((5,2))]*2,.5)['reason']=='few_people'
    assert _paired_banks([np.zeros((10,2))]*2,.5)['reason']=='weak_support'
    g,p=sample()
    all_middle=check(p.assign(Grade=1))
    assert all_middle['calibration']['step_spacing'] is None and all_middle['lower'] is None
    assert all_middle['calibration']['reader_check']['reason']=='weak_support'


def test_order_conflict_is_not_concealed_by_drift():
    _, p = sample()
    p = p.assign(Grade=2*(p.Boundary==2).astype(int))
    q = check(p,settings=dict(distance=(0.,.1),external=(0.,2.),tolerance=.5,drift=10.))
    assert q["calibration"]["transfer"] == "check_order"
    assert q["lower"] is None
    assert "too wide" in check(sample()[1],settings=dict(distance=(3.5,4.5),
                                external=(0.,2.),tolerance=.5))["summary"]


def test_pilot_reader_is_a_role_not_an_alphabetic_choice():
    data, pilot = sample()
    def run(main, p, pair, **settings):
        return mf.check_rater_contrast(main, person="ID", facets=["Reader"], rater="Reader",
            difference=pair, score="Grade", rating_min=0, rating_max=2, work_facets=[],
            selection="planned", allocation="independent", compare_methods={"step_spacing":
                dict(pilot=p, distance=(3.5,4.5), width=.5, **settings)})["same_work"]
    q = run(data, pilot, ("A", "B"))
    assert q["upper"] is None and q["calibration"]["reason"] == "pilot_reader_required"
    a = run(data, pilot, ("A","B"), pilot_reader="A")
    b = run(data.replace({"A":"Z"}), pilot.replace({"A":"Z"}).iloc[::-1], ("Z","B"), pilot_reader="Z")
    assert a["calibration"]["steps"] == b["calibration"]["steps"]
    assert a["upper"] == b["upper"]
    with pytest.raises(ValueError, match="pilot_reader"):
        run(data, pilot, ("A","B"), pilot_reader="Z")


def test_pilot_entry_matches_direct_settings():
    from mfrmpy.experimental import compare_with_pilot
    g,p = sample()
    q = compare_with_pilot(g, p, pilot_reader="A", person="ID", facets=["Reader"], score="Grade",
        rater="Reader", difference=("A","B"), work_facets=[], rating_min=0, rating_max=2,
        distance=(3.5,4.5), width=.5, selection="planned", allocation="independent")
    assert q == check(p)
