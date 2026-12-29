"""Blind sequential dispatch, exact stopping and independent release checks."""
from itertools import product
from math import prod

import numpy as np
import pandas as pd
import pytest

import mfrmpy as mf
from mfrmpy._sequential import _catalog, _crossings, _curtail, _pick


def bank(n=18):
    return pd.DataFrame(dict(Probe=[f"B{i:02}" for i in range(n)], Lower=.5, Upper=.5))


def run(sequential=None, *, grades=None, completed=None, n=0, **release):
    if sequential is None:
        sequential = dict(bank=bank())
    data = pd.DataFrame([(p, p+t, t, "A", y)
                         for p, y in (grades or [("P", 4), ("F", 0), ("U", 2)]) for t in "XYZ"],
                        columns=["Name", "Work", "Task", "Rater", "Score"])
    req = dict(person="Name", task="Task", rater="Rater", score="Score",
               rating_levels=list(range(5)), cut=0.,
               steps={(t, r): [-1.2, -.4, .4, 1.2] for t, r in product("XYZ", "AR")},
               source="pilot", work_ids=["pilot"], calibration_alpha=.005, work_effects={0.: 1.},
               eligible={w: ["R"] for w in data.Work}, capacity={"R": 2},
               assume_blind=True, assume_planned=True, assume_calibrated=True,
               completed=completed, release=dict(source="oral", independent=True, alpha=.05,
                                                 sequential=sequential, **release))
    return mf.allocate_double_ratings(data, work="Work", seed=32, n=n, review=req)


def answer(plan):
    df = plan["confirmation"]
    return df.assign(EvidenceID=df.Person+"-"+df.Probe, Response=df.Person.eq("P").astype(int))


def test_blind_dispatch_and_early_stop():
    plan = run()
    assert plan["decisions"].Decision.eq("hold").all()
    assert set(plan["confirmation"]) == {"Person", "Trial", "Probe", "BatchID", "Cost"}
    assert set(plan["confirmation"].Person) == {"P", "F"}
    assert plan["schedules"].Allowance.eq(.025).all()
    history = []
    step = plan
    while not step["confirmation"].empty:
        chunk = answer(step)
        assert chunk.Trial.eq(len(history)+1).all()
        history.append(chunk)
        step = run(dict(bank=bank()[::-1]), evidence=pd.concat(history)[::-1])
    d = step["decisions"].set_index("Person")
    assert d.Decision.to_dict() == {"F": "fail", "P": "pass", "U": "hold"}
    assert d.TrialsUsed.eq(d.Supporting).all() and (d.TrialsUsed < d.TrialLimit).any()
    assert d.TrialsUsed.sum() == step["confirmation_spent"] <= step["confirmation_reserved"]
    pd.testing.assert_frame_equal(step["schedules"], plan["schedules"])
    extra = pd.concat(history)
    last = extra.iloc[[-1]]
    nxt = last.Trial.iat[0] + 1
    over = last.assign(Trial=nxt, Probe=f"B{nxt-1:02}", EvidenceID="again")
    with pytest.raises(ValueError, match="stopping"):
        run(evidence=pd.concat([extra, over]))


def test_futility_missing_pending_and_no_reversal():
    first = run()
    prefix = answer(first)
    missing = run(evidence=prefix.iloc[:1].assign(Response=np.nan))
    assert missing["confirmation_spent"] == 1 and len(missing["confirmation"]) == 1
    assert missing["decisions"].Reason.eq("missing_confirmation").sum() == 1
    history = []
    step = first
    while not step["confirmation"].empty:
        chunk = answer(step)
        history.append(chunk.assign(Response=1-chunk.Response))
        step = run(evidence=pd.concat(history))
    assert step["decisions"].Reason.eq("confirmation_futile").sum() == 2
    assert step["decisions"].Decision.eq("hold").all()
    assert step["confirmation_reserved"] > step["confirmation_spent"]


def test_replay_rejects_wrong_or_reused_evidence():
    first = run()
    df = answer(first)
    second = answer(run(evidence=df))
    for bad in (df.assign(Response=2), df.assign(Response=True), df.assign(Probe="X"),
                df.assign(Trial=1.5), df.assign(BatchID="stale"), df.assign(Cost=2),
                df.assign(EvidenceID="same"), df.assign(Grade=3), second,
                df.iloc[:1].assign(EvidenceID="B03"), df.iloc[:1].assign(EvidenceID="FX"),
                pd.concat([df, df.assign(EvidenceID="other-"+df.Person)]),
                pd.concat([df.assign(Response=None), second])):
        with pytest.raises(ValueError):
            run(evidence=bad)
    with pytest.raises(ValueError, match="BatchID"):
        run(dict(bank=bank(), split="roster"), evidence=df)


def test_review_deadline_and_revised_grade():
    grades = [("P", 4), ("R", 3)]
    plan = run(n=1, grades=grades)
    assert len(plan["assignments"]) == 1 and plan["confirmation"].empty
    assert "ratings_pending" in list(plan["decisions"].Reason)
    closed = run(n=1, grades=grades, closed=True)
    assert list(closed["confirmation"].Person) == ["P"]
    log = plan["assignments"].assign(Score=4)
    complete = run(n=1, grades=grades, completed=log)
    assert set(complete["confirmation"].Person) == {"P", "R"}
    with pytest.raises(ValueError, match="BatchID"):
        run(n=1, grades=grades, completed=log, evidence=answer(closed))


@pytest.mark.parametrize("bad", [
    dict(budget=-1), dict(cost_weight=np.nan), dict(split="live"), dict(calibration_alpha=.05),
    dict(max_trials=0), dict(other=1), dict(bank=bank().assign(Upper=.49)),
    dict(bank=bank().assign(Cost=True)), dict(bank=bank().assign(Family="X")),
    dict(bank=bank().assign(Probe="PX")), dict(bank=bank().assign(Score=3)),
    dict(bank=bank().assign(Person="absent")), dict(bank=pd.concat([bank(), bank()])),
])
def test_reject_bad_design(bad):
    with pytest.raises(ValueError):
        run({"bank": bank(), **bad})


def test_resource_limits_and_person_specific_permissions():
    table = bank().assign(Family=[str(i//2) for i in range(18)], Cost=2)
    tables = pd.concat([table.assign(Person="P"), table[:4].assign(Person="F")])
    result = run(dict(bank=tables, budget=18, max_trials=12, calibration_alpha=.01, split="roster"))
    assert result["confirmation_reserved"] <= 18
    assert set(result["confirmation"].Person) == {"P"}
    assert result["schedules"].Allowance.eq(.04/3).all()
    assigned = result["stopping"].merge(table, on="Probe")
    assert assigned.Family.is_unique and len(assigned) <= 9
    for kw in (dict(max_trials=2), dict(budget=0), dict(cost_weight=1.)):
        plan = run(dict(bank=bank(), **kw))
        assert plan["confirmation"].empty and plan["decisions"].Decision.eq("hold").all()
    with pytest.raises(ValueError):
        run(probes=dict(cut=.5, trials=20))


def test_audit_includes_holds_and_rejects_direction_changes():
    cases = pd.DataFrame([(str(i), "oral", side, "hold" if i%5 == 0 else side, x, x)
                          for i, x in enumerate([-.8, -.1, .1, .8]*100)
                          for side in ["pass" if x >= 0 else "fail"]],
                         columns=["Panel", "Protocol", "Provisional", "Decision", "TruthLower", "TruthUpper"])
    spec = dict(cases=cases, representative=True, target=.1, alpha=.05, width=.2)
    assert run(audit=spec)["audit"].Qualified.all()
    assert run(audit=dict(spec, method="probe_bound"))["audit"].ClearanceBound.eq(.05).all()
    with pytest.raises(ValueError):
        run(dict(bank=bank(), calibration_alpha=.01), audit=dict(spec, method="probe_bound"))
    cases["Decision"] = "hold"
    blocked = run(audit=spec)
    assert blocked["confirmation"].empty and not blocked["audit"].Qualified.any()
    cases.loc[0, "Decision"] = "pass"
    with pytest.raises(ValueError):
        run(audit=spec)


def test_exhaustive_first_hit_cost_and_earliest_possible_stop():
    null = (.23, .45, .52, .32, .56, .19, .35, .62, .28)
    costs = (2, 1, 3)*3
    entries = {path: (bound, power[20], cost[20]) for path, bound, power, cost, _
               in _catalog(tuple(zip(null, null, costs)), .08, 1.)}
    for early in (False, True):
        for cuts in _crossings(null, .08, early):
            path = _curtail(cuts)
            hits = effort = 0.
            for outcome in product((0, 1), repeat=len(cuts)):
                weight = prod(p if bit else 1-p for p, bit in zip(null, outcome))
                def won(bits):
                    return any(x >= c for x, c in zip(np.cumsum(bits), cuts))
                for t, (win, stop) in enumerate(path, 1):
                    x = sum(outcome[:t])
                    effort += weight*costs[t-1]
                    if x >= win or x <= stop:
                        assert (x >= win) == won(outcome)
                        hits += weight * (x >= win)
                        break
                    assert not won(outcome[:t]+(0,)*(len(cuts)-t))
                    assert won(outcome[:t]+(1,)*(len(cuts)-t))
                else:
                    pytest.fail("Unterminated path")
            assert hits <= .08 and entries[path] == pytest.approx((hits, hits, effort))


def test_budget_optimum_against_every_joint_choice():
    menus = [[dict(Reserved=c, Utility=u, ExpectedCost=c/2) for c, u in rows]
             for rows in [[(6, .4), (8, .5)], [(5, .35), (9, .7)], [(4, .3), (6, .41)]]]
    for b in range(25):
        chosen = _pick(menus, b)
        score = max(sum(x["Utility"] for x in choices if x)
                    for choices in product(*[[None, *m] for m in menus])
                    if sum(x["Reserved"] for x in choices if x) <= b)
        assert sum(x["Utility"] for x in chosen) == pytest.approx(score)
