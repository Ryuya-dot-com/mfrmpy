"""Individual cut decisions, simultaneous paths, dispatch and reconciliation."""
from itertools import product

import numpy as np
import pandas as pd
import pytest

import mfrmpy as mf
from mfrmpy._review import _choose, _evidence


def setup_review():
    data = pd.DataFrame(dict(person=list("12345"), work=list("abcde"), task="T",
                             first="R", mark=[0., .5, 2., 3., 5.]))
    req = dict(person="person", task="task", rater="first", score="mark",
               rating_levels=[0., .5, 2., 3., 5.], cut=0.,
               steps={("T", r): [-1.2, -.4, .4, 1.2] for r in "RS"},
               source="Independent pilot", work_ids=["pilot"], calibration_alpha=0.,
               work_effects={0.: 1.}, eligible={w: ["S"] for w in data.work}, capacity={"S": 2},
               assume_planned=True, assume_calibrated=True, assume_blind=True)
    return data, req


def run(data, req, n=3):
    return mf.allocate_double_ratings(data, work="work", n=n, seed=51, review=req)


def test_dispatch_update_partial_and_completed():
    data, req = setup_review()
    plan = run(data, req)
    a = plan["assignments"]
    assert list(a) == ["Person", "Work", "Task", "Rater", "PlanID"]
    assert a.Work.tolist() == ["a", "e"] and plan["unused"] == 1
    assert plan["decisions"].Reason.tolist() == ["awaiting_score", "capacity_or_budget",
        "one_more_cannot_resolve", "capacity_or_budget", "awaiting_score"]
    assert plan["decisions"].Decision.eq("hold").all()
    assert np.allclose(plan["outcomes"].groupby("Work").PredictedProbability.sum(), 1.)
    assert plan["candidates"].PredictedResolution[2] == 0.
    complete = a.assign(Score=[.5, 3.])
    req["completed"] = complete[:1]
    partial = run(data[::-1], req)
    assert partial["decisions"].iloc[0].Decision == "fail"
    assert partial["decisions"].iloc[-1].Reason == "awaiting_score"
    req["completed"] = complete
    result = run(data, req)
    assert result["completed"] == 2
    assert result["decisions"].Decision.tolist() == ["fail", "hold", "hold", "hold", "pass"]
    assert result["decisions"].ReviewScore.dropna().tolist() == [.5, 3.]
    pd.testing.assert_frame_equal(result["assignments"], a)
    for bad in (complete.assign(Rater="R"), complete.assign(Score=1.), complete.assign(Score=None),
                complete.assign(PlanID="old"), pd.concat([complete, complete])):
        with pytest.raises(ValueError):
            run(data, dict(req, completed=bad))
    with pytest.raises(ValueError, match="PlanID"):
        run(data.assign(mark=[0., 2., 2., 3., 5.]), req)


@pytest.mark.parametrize("change", [
    dict(assume_planned=False), dict(assume_blind=False), dict(assume_calibrated=False),
    dict(work_ids=["a"]), dict(work_ids=[]), dict(steps={}), dict(eligible={}),
    dict(cut=(1, -1)), dict(calibration_alpha=.05), dict(work_effects={0.: .9}),
    dict(capacity={"S": -1}), dict(work_bound=-.1), dict(scope="selected"),
    dict(eligible={w: ["R"] for w in "abcde"}, capacity={"R": 2}), dict(typo=True)
])
def test_reject_unsupported_settings(change):
    data, req = setup_review()
    with pytest.raises(ValueError):
        run(data, dict(req, **change))


def test_fixed_roster_and_nonidentical_work_errors():
    data, req = setup_review()
    for bad in (pd.concat([data, data]), data.assign(person="p"), data.assign(work="a"),
                data.assign(mark=None), data.assign(mark=1.)):
        with pytest.raises(ValueError):
            run(bad, req)
    with pytest.raises(ValueError, match="prospective"):
        mf.allocate_double_ratings(data, work="work", seed=5, n=1, review=req, strata="task")
    assert run(data, req, 0)["decisions"].Reason.eq("no_budget").all()
    assert run(data, dict(req, capacity={"S": 0}))["decisions"].Reason.eq("no_eligible_reader").all()
    shifted = dict(req, work_effects={-2.: .5, 2.: .5})
    assert run(data, shifted)["assignments"].empty
    for wide in (dict(cut=(-2., 2.)), dict(work_bound=2.), dict(calibration_alpha=.049)):
        out = run(data, dict(req, **wide))
        assert out["assignments"].empty and out["unused"] == 3
    cohort = run(data, dict(req, scope="cohort"))
    assert (cohort["outcomes"].PassP >= run(data, req)["outcomes"].PassP).all()
    assert (cohort["outcomes"].Decision == "pass").sum() == 1
    # Translating the complete calibration, including the standard, changes no evidence.
    shifted = dict(req, cut=3., steps={key: [v+3 for v in values] for key, values in req["steps"].items()})
    pd.testing.assert_frame_equal(run(data, shifted)["outcomes"], run(data, req)["outcomes"])


def test_match_full_joint_under_shared_effect_and_repeated_initial_raters():
    # Two performances, three initial ratings, three possible additional ones.
    # Direct enumeration independent of the polynomial algorithm.
    offsets = [-.5, .2, .3, .9, .4, -.2]
    def steps(i):
        return tuple((s+offsets[i]-.1, s+offsets[i]+.1) for s in (-.7, .7))
    design = (((steps(0), steps(1)), (steps(3), steps(4))), ((steps(2),), (steps(5),)))
    effects = ((-.8, .3), (.3, .7))
    scores = np.array(list(product(range(3), repeat=6)))
    for sign in (-1, 1):
        initial, after = _evidence(design, effects, .2*sign, sign)
        mass = np.zeros(len(scores))
        for (x, a), (y, b) in product(effects, repeat=2):
            eta = .3*sign + np.array([x, x, y, x, x, y]) - offsets
            p = np.stack([np.ones(6), np.exp(eta+.7), np.exp(2*eta)], axis=1)
            p /= p.sum(1)[:, None]
            mass += a*b*p[np.arange(6), scores].prod(axis=1)
        s = scores[:, :3].sum(axis=1)
        def rank(v):
            return np.round(np.array([mass[sign*(v-i)>=0].sum() for i in range(v.max()+1)])[v], 12)
        ranks = [rank(s)] + [rank(s+t) for t in scores[:, 3:].T]
        best = np.min(ranks, axis=0)
        for i, values in enumerate(ranks):
            expected = np.array([mass[best <= t].sum() for t in np.minimum(values, ranks[0])])
            found = initial[s] if i == 0 else after[i-1][s, scores[:, i+2]]
            assert np.max(abs(expected-found)) < 1.e-11
        joint = np.minimum.reduce([initial[s]] + [a[s, scores[:, j+3]]
                                                   for j, a in enumerate(after)])
        assert np.max(joint - best) > .01
        for level in np.unique(joint):
            assert mass[joint <= level].sum() <= level + 1.e-12


def test_optimization_reserves_scarce_reader_and_respects_budget():
    choices = [dict(Person=p, Rater=r, CanResolve=True, PredictedResolution=q) for p,r,q in
               [("a","x",.9), ("a","y",.8), ("b","x",.85), ("c","y",.1)]]
    assert _choose(choices, {"x":1,"y":1}, 2, 42) == {1, 2}
    assert _choose(choices, {"x":1,"y":1}, 1, 42) == {0}


def future_plan():
    data, req = setup_review()
    req["steps"]["Z", "S"] = req["steps"]["T", "S"]
    req["new_tasks"] = pd.DataFrame(dict(person=data.person, work="z"+data.work,
                                         task="Z", first="S", Cost=2, Completion=.8))
    req["eligible"] = {w: [] for w in data.work}
    return data, req


def test_new_task_cost_replay_and_no_scoring_before_return():
    data, req = future_plan()
    a = run(data, req, 3)
    assert len(a["assignments"]) == 1 and a["unused"] == 1
    assert a["decisions"].Decision.eq("hold").all()
    assert run(data, req, 1)["assignments"].empty
    assert run(data, dict(req, new_tasks=req["new_tasks"].assign(Completion=0)))["assignments"].empty
    ret = a["assignments"].copy()
    assert ret.Action.tolist() == ["new_task"]
    p = ret.Person.item()
    assert p in ("1", "5")
    ret["Score"] = 5. if p == "5" else 0.
    b = run(data[::-1], dict(req, new_tasks=req["new_tasks"][::-1], completed=ret))
    assert b["plan_id"] == a["plan_id"]
    assert b["decisions"].set_index("Person").loc[p,"Decision"] == ("pass" if p == "5" else "fail")
    for bad in (ret.assign(Action="blind_review"),ret.assign(Task="T"),ret.assign(Work="x")):
        with pytest.raises(ValueError, match="PlanID"):
            run(data, dict(req,completed=bad))
    with pytest.raises(ValueError, match="PlanID"):
        run(data, dict(req,completed=ret,new_tasks=req["new_tasks"].assign(Completion=.7)))


@pytest.mark.parametrize("change", [
    {"person":"absent"}, {"task":"T"}, {"first":"X"}, {"work":"a"}, {"work":"pilot"},
    {"work":"same"}, {"Cost":1.5}, {"Cost":0}, {"Completion":1.1}, {"Completion":np.nan},
    {"Score":2}, {"mark":0},
])
def test_invalid_new_task_roster(change):
    data, req = future_plan()
    with pytest.raises(ValueError):
        run(data,dict(req,new_tasks=req["new_tasks"].assign(**change)))


def test_mixed_optimum_accounts_for_cost_and_completion():
    options = [dict(Person=p, Rater="C", Cost=k, Completion=q, CanResolve=True, PredictedResolution=v)
               for p,k,q,v in [("p",2,.8,1.), ("p",1,1.,.45), ("q",1,1.,.4)]]
    assert _choose(options, {"C":2}, 2, 5)=={1,2}
    options[0]["Completion"]=1.
    assert _choose(options, {"C":2}, 2, 5)=={0}


def test_common_uniform_rank_matches_direct_joint_enumeration():
    # One initial rating, two possible rereaders, one independent new task.
    def step(v):
        return ((v,v),)
    design=(((step(.3),),(step(-.4),step(.9))), ((),(step(-.1),)))
    effects=((-1.,.3),(.5,.7))
    for direction in (1,-1):
        first,extra=_evidence(design,effects,0.,direction)
        p=lambda u,d: 1/(1+np.exp(d-u))
        fresh=sum(w*p(u,-.1) for u,w in effects)
        rows=[]
        for u,w in effects:
            probs=np.array([p(u,-.4),p(u,.9),fresh])
            cuts=np.unique(np.r_[0,probs,1])
            for a,b in zip(cuts,cuts[1:]):
                for x in [0,1]:
                    mass=w*(b-a)*(p(u,.3) if x else 1-p(u,.3))
                    rows.append([mass,x,*((a+b)/2<probs)])
        mass,x,*ys=np.asarray(rows).T
        x=x.astype(int)
        def tail(v):
            return np.array([mass[direction*v>=direction*t].sum() for t in v]).round(12)
        initial=tail(x)
        ends=[tail(x+y) for y in ys]
        best=np.minimum.reduce([initial,*ends])
        for j,end in enumerate([initial,*ends]):
            expected=[mass[best<=min(a,b)].sum() for a,b in zip(initial,end)]
            actual=first[x] if not j else extra[j-1][x,ys[j-1].astype(int)]
            np.testing.assert_allclose(actual,expected,rtol=0,atol=1.e-12)
