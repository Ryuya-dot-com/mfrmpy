import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import t
import mfrmpy as mf


def check(data, **override):
    flags=dict(person="Person", facets=["Rater","Task","Criterion"], score="Score",
               rating_min=0, rating_max=5, rater="Rater", difference=("R1","R2"),
               work_facets=["Task"], compare_methods="crossover", parallel_tasks=True,
               selection="planned", allocation="independent")
    return mf.check_rater_contrast(data, **(flags|override))["crossover"]


def test_cross_order_influence_and_sign():
    data=mf.load_example()
    q=check(data)
    assert q["matched_ids"]==30 and q["matched_cells"]==(120,120)
    assert q["use"]=="screening_only" and not q["supports_formal_inference"]
    w=data.pivot(index=["Person","Criterion"], columns=["Task","Rater"],values="Score")
    score=[]; roots=[]
    for x,y in [("Task1","Task2"),("Task2","Task1")]:
        z=(w[y,"R2"]-w[x,"R1"]).unstack().to_numpy()
        f=lambda beta:z*expit(-beta*z)
        root=brentq(lambda beta:f(beta).sum(),-20,20)
        roots.append(root)
        # Numerical derivative of everyone except the omitted writer.
        eps=1.e-5
        slope=(f(root+eps)-f(root-eps)).sum(1)/(2*eps)
        score.append(f(root).sum(1)/(slope.sum()-slope))
    radius=t.ppf(.975,29)*np.linalg.norm(np.mean(score,axis=0))
    assert q["estimates"]==pytest.approx(roots)
    assert q["lower"]==pytest.approx(np.mean(roots)-radius)
    assert q["upper"]==pytest.approx(np.mean(roots)+radius)
    rev=check(data.iloc[::-1],difference=("R2","R1"))
    assert rev["lower"]==pytest.approx(-q["upper"])
    assert rev["observed_gap"]==pytest.approx(-q["observed_gap"])
    swap=check(data.assign(Task=data.Task.map({"Task1":"Z","Task2":"A"})))
    assert swap["upper"]==pytest.approx(q["upper"])
    encoded=check(data.assign(Score=10+data.Score*2),rating_min=None,rating_max=None,
                  rating_levels=list(range(10,21,2)))
    assert encoded["estimate"]==pytest.approx(q["estimate"])


def test_crossover_is_not_a_fallback():
    data=mf.load_example()
    same=check(data,parallel_tasks=False)
    assert same["observed_gap"]>0 and same["reason"]=="task_assumptions"
    assert same["lower"] is same["estimate"] is None and same["hold_direction"]
    for kw in (dict(selection="score"),dict(allocation="unknown"),dict(allocation="ability"),
               dict(selection=None),dict(work_facets=[])):
        p=check(data,**kw)
        assert p["lower"] is None and p["hold_direction"] and p["reason"]
    for kw in (dict(compare_methods="paired"),dict(parallel_tasks="true"),
               dict(work_facets=["Task","Criterion"]),dict(additional=1)):
        with pytest.raises(ValueError):
            check(data,**kw)
    assert check(data[data.Task=="Task1"])["reason"]=="two_tasks"
    assert check(pd.concat([data,data.iloc[:1]]))["reason"]=="repeated_cells"
    assert check(data.iloc[1:],planned_assignments=data.drop(columns="Score"))["reason"]=="reconcile_roster"
    assert check(data,planned_assignments=data.drop(columns="Score"),selection=None)["lower"] is not None
    assert check(data[data.Person.isin(data.Person.unique()[:5])])["reason"]=="few_informative_ids"
    assert check(data.assign(Score=np.where(data.Rater=="R1",1,2)).query("Rater in ['R1','R2'] and Criterion=='Content'"))["reason"]=="unstable_order"


def files(n=24):
    return pd.DataFrame([(f"{i}-{s}",str(i),s) for i in range(n) for s in ('X','Y')],
                        columns=['Work','Unit','Task'])


def schedule(x,n=12,**options):
    return mf.allocate_double_ratings(x,work='Work',seed=31,n=n,
        plan=dict(difference=('R1','R2'),crossover=True,**options))


def test_unassigned_roster_and_audit():
    x=files()
    p=schedule(x)
    pd.testing.assert_frame_equal(p["roster"],schedule(x.sample(frac=1,random_state=1))["roster"])
    assert len(p["roster"])==60 and p['planned']['orders']==(15,15)
    assert p["roster"].groupby(['Task','Rater']).size().eq(15).all()
    assert p["assignments"].groupby('Unit').size().eq(2).all()
    assert schedule(x,11)['used']==10 and schedule(x,99)['used']==48
    assert schedule(x,0)['planned']['orders']==(12,12)
    log=p['roster'][['Work','Rater']].assign(Grade=2).iloc[1:]
    def audit():
        return mf.audit_double_ratings(p,log,work="Work",difference=("R1","R2"))
    a=audit()
    assert set(a["returned"]["orders"])=={14,15} and len(a["follow_up"])==1
    assert "Hold the interval" in a['summary']
    p.pop('crossover')
    with pytest.raises(ValueError,match="unchanged"):
        audit()


def test_no_direct_pairs_and_one_orientation():
    x=mf.load_example()
    primary=x.Rater.eq('R1')==x.Task.eq("Task1")
    d=x[x.Rater.isin(['R1','R2'])]
    assert check(d.loc[primary.loc[d.index]])["reason"]=="missing_order"
    chosen=d[primary.loc[d.index]==d.Person.isin(d.Person.unique()[:15])]
    q=check(chosen)
    assert q["matched_ids"]==30 and q["matched_cells"]==(60,60)
    assert q["lower"] is not None
    for invalid in (files().iloc[1:], files().assign(Rater='A'),files().assign(Score=1),
                    files().assign(Work='X'),files().assign(Task='A')):
        with pytest.raises(ValueError):schedule(invalid)
    with pytest.raises(ValueError):schedule(files(),practice=('X',0,1))
