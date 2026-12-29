"""Independent bridge and release rules on the public allocation path."""
from itertools import product

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom

import mfrmpy as mf


def setup():
    df = pd.DataFrame([(p, p+t, t, r, y) for p, r, y in [("p", "A", 4), ("f", "B", 0)]
                       for t in "XYZ"], columns=["Person", "Work", "Task", "Rater", "Grade"])
    req = dict(person="Person", task="Task", rater="Rater", score="Grade",
               rating_levels=list(range(5)), cut=0., steps={(t,r): [-1.2,-.4,.4,1.2]
               for t,r in product("XYZ","ABC")}, source="pilot", work_ids=["external"],
               calibration_alpha=.005, work_effects={0.:1.}, eligible={w:["C"] for w in df.Work},
               capacity={"C":1}, assume_blind=True, assume_planned=True, assume_calibrated=True)
    return df, req


def run(n=1, **settings):
    df, req = setup()
    return mf.allocate_double_ratings(df, work="Work", seed=32, n=n, review={**req, **settings})


def bridge(by="common"):
    pairs = pd.DataFrame(dict(Work=[f"bridge{i}" for i in range(60)], Task="X", Rater="A",
                              Reference=[2]*60, Current=[1]*40+[3]*20))
    return dict(pairs=pairs, alpha=.01, by=by, independent=True)


def release(**kw):
    return dict(source="local protocol 1", independent=True, alpha=.05, **kw)


def test_severity_direction_confidence_and_scope():
    b = bridge()
    result = run(transfer=b)
    t = result["transfer"].iloc[0]
    assert t.Estimate == pytest.approx(np.log(2))
    assert binom.sf(39,60,1/(1+np.exp(-t.Lower))) == pytest.approx(.005)
    assert binom.cdf(40,60,1/(1+np.exp(-t.Upper))) == pytest.approx(.005)
    assert result["settings"]["calibration_alpha"] == .015
    assert result["settings"]["local_steps"][0][2][0][0] == pytest.approx(-1.2+t.Lower)
    assert run(transfer=dict(b,pairs=b["pairs"][::-1]))["plan_id"] == result["plan_id"]
    t2 = run(transfer=dict(b,residual=.25))["transfer"].iloc[0]
    assert t2.Lower == pytest.approx(t.Lower-.5) and t2.Upper == pytest.approx(t.Upper+.5)
    partial = run(transfer=bridge("rater"))
    assert partial["transfer"].Level.min() >= 1-.01/3
    assert partial["decisions"].Reason.iloc[0] == "transfer_unavailable"
    assert partial["decisions"].Decision.iloc[1] == "pass"
    assert partial["candidates"].empty
    blocked = run(transfer=bridge("cell"))
    assert blocked["decisions"].PassP.isna().all() and blocked["assignments"].empty


@pytest.mark.parametrize("score,status", [(2,"all_tied"),(4,"unbounded")])
def test_no_information(score,status):
    b = bridge()
    b["pairs"]["Current"] = score
    r = run(transfer=b)
    assert r["transfer"].Status.eq(status).all()
    assert r["decisions"].Decision.eq("hold").all()


@pytest.mark.parametrize("bad", [dict(Work="pX"),dict(Work="external"),dict(Current=None),
                                  dict(Rater="Q"),dict(Work="bridge2")])
def test_invalid_pair(bad):
    b = bridge()
    for k,v in bad.items():
        b["pairs"].loc[0,k] = v
    with pytest.raises(ValueError):
        run(transfer=b)


def test_held_until_matching_independent_evidence():
    plan = run(release=release())
    assert plan["decisions"].Decision.eq("hold").all()
    assert plan["decisions"].Provisional.tolist() == ["fail","pass"]
    assert set(plan["confirmation"]) == {"Person","BatchID"}
    e = plan["confirmation"].assign(EvidenceID=["a","b"],Lower=[-1,0],Upper=[-.1,0])
    def submit(table):
        return run(release=release(evidence=table))["decisions"]
    assert submit(e[::-1]).Decision.tolist() == ["fail","pass"]
    assert submit(e.assign(Upper=[0,0])).Reason.iloc[0] == "uncertain_confirmation"
    assert submit(e.assign(Lower=[0,0],Upper=[0,0])).Reason.iloc[0] == "conflicting_confirmation"
    assert submit(e.assign(Lower=None,Upper=None)).Reason.eq("missing_confirmation").all()
    for bad in [e[:1],e.assign(BatchID="stale"),e.assign(EvidenceID="a"),e.assign(EvidenceID=["fX","b"]),
                e.assign(Upper=-2.),e.assign(Lower=np.inf),e.assign(Lower=np.nan)]:
        with pytest.raises(ValueError):
            submit(bad)


def test_probes_and_replay_after_new_scores():
    s = release(probes=dict(cut=(.48,.52),trials=12))
    plan = run(release=s)
    e = plan["confirmation"].assign(EvidenceID=["a","b"],Successes=[0.,12.])
    d = run(release=dict(s,evidence=e))["decisions"]
    assert d.Decision.tolist() == ["fail","pass"]
    assert d.Lower.iloc[1] == pytest.approx(.0125**(1/12)-.52)
    assert run(release=dict(s,evidence=e.assign(Successes=[6,np.nan])))["decisions"].Decision.eq("hold").all()
    for bad in [e.assign(Successes=13),e.assign(Successes=True),e.assign(Successes=2.2),e.assign(Lower=0)]:
        with pytest.raises(ValueError):
            run(release=dict(s,evidence=bad))
    with pytest.raises(ValueError,match="BatchID"):
        run(n=0,release=dict(s,evidence=e))


def audit(n):
    return dict(target=.05, width=.5, alpha=.05, representative=True, cases=pd.DataFrame(dict(
        Panel=[f"valid{i}" for i in range(n*4)],Protocol="local protocol 1",
        Provisional=["pass","pass","fail","fail"]*n,
        Lower=[1,1,-1,-1]*n,Upper=[1,1,-1,-1]*n,
        TruthLower=[1,0,-.5,-1]*n,TruthUpper=[1,0,-.5,-1]*n)))


def test_validation_exact_minimum_uncertainty_and_missing():
    assert run(release=release(audit=audit(85)))["decisions"].Reason.eq("uncertified_selective_risk").all()
    a = audit(86)
    fit = run(release=release(audit=a))
    assert fit["audit"].Qualified.all() and len(fit["confirmation"]) == 2
    assert np.allclose(fit["audit"].Upper, 1-.0125**(1/86))
    a["cases"].loc[1,"TruthLower"] = -.01
    held = run(release=release(audit=a))
    assert held["audit"].PossibleErrors.tolist() == [0,1,0,0]
    assert held["audit"].CertainCorrect.tolist() == [86,86,85,86]
    assert held["confirmation"].empty and held["assignments"].empty
    a["cases"].loc[1,"Panel"] = "valid0"
    with pytest.raises(ValueError):
        run(release=release(audit=a))


def test_probe_audit_and_rejections():
    a = audit(90)
    a["cases"] = a["cases"].drop(columns=["Lower","Upper"]).assign(Successes=[12,12,0,0]*90)
    p = release(probes=dict(trials=12,cut=.5),audit=a)
    assert run(release=p)["audit"].Qualified.all()
    for bad in [dict(release=dict(p,source="other")),dict(release=dict(p,independent=False)),
                dict(release=release(audit=dict(a,representative=False))),
                dict(transfer=dict(bridge(),alpha=.045)),dict(transfer=dict(bridge(),by="guess")),
                dict(transfer=dict(bridge(),independent=False)),dict(release=release(probes=dict(trials=5,cut=0)))]:
        with pytest.raises(ValueError):
            run(**bad)


def test_confirmation_feasibility_before_dispatch():
    short = release(probes=dict(cut=.5, trials=5))
    out = run(release=short)
    assert out["unused"] == 1 and out["assignments"].empty and out["confirmation"].empty
    assert out["decisions"].Reason.eq("confirmation_unreachable").all()
    assert out["decisions"].SelectiveRisk.eq("not_assessed").all()
    one = run(release=release(probes=dict(cut=.2, trials=10)))
    assert one["confirmation"].Person.tolist() == ["p"]
    assert one["decisions"].Reason.iloc[0] == "confirmation_unreachable"
    with pytest.raises(ValueError,match="Ambiguous numeric IDs"):
        b = bridge()
        b["pairs"].loc[0,"Work"] = "12.0"
        run(transfer=b, work_ids=[12])


def test_release_matches_the_final_cumulative_scores():
    data, req = setup()
    data.loc[data.Person=="p","Grade"] = [4,3,2]
    s = release()
    def apply(**updates):
        return mf.allocate_double_ratings(data, work="Work", n=1,seed=43,
                                          review=dict(req,release=s,**updates))
    plan = apply()
    assert plan["outcomes"].Decision.eq("hold").all() and len(plan["assignments"]) == 1
    log = plan["assignments"].assign(Score=4)
    next_plan = apply(completed=log)
    assert next_plan["plan_id"] == plan["plan_id"]
    e = next_plan["confirmation"].copy()
    e["EvidenceID"] = "check-" + e.Person
    e["Lower"] = e["Upper"] = e.Person.map({"f":-1, "p":1})
    s["evidence"] = e
    assert apply(completed=log)["decisions"].Decision.tolist() == ["fail","pass"]
    with pytest.raises(ValueError,match="BatchID"):
        apply(completed=log.assign(Score=3))


def test_bound_counts_wrong_proposals_even_without_release():
    from scipy.stats import beta
    a = audit(10)
    df = a["cases"].drop(columns=["Lower","Upper"]).assign(Successes=[12,12,0,0]*10)
    a["cases"] = df
    s = release(probes=dict(trials=12,cut=.5),audit=a)
    assert run(release=s)["confirmation"].empty
    a["method"] = "probe_bound"
    qualified = run(release=s)
    assert len(qualified["confirmation"]) == 2
    assert qualified["audit"].Qualified.all()
    df.loc[[1,5],"Provisional"] = "fail"
    df.loc[1,"Successes"] = np.nan
    fit = run(release=s)
    row = fit["audit"].iloc[2]
    assert row.PossibleWrongProposals == 2 and row.PossibleErrors == 0 and row.CertainCorrect == 8
    u = beta.isf(.0125,3,8)
    assert row.Upper == pytest.approx(.0125*u/(1-u+.0125*u))
    assert row.Qualified and len(fit["confirmation"]) == 2
    df.loc[[13,17,21,25,29,33],"Provisional"] = "fail"
    assert run(release=s)["confirmation"].empty
    df.loc[9,"TruthLower"] = -.1
    assert run(release=s)["audit"].iloc[1].PossibleWrongProposals == 1
    with pytest.raises(ValueError,match="probe_bound"):
        run(release=release(audit=a))
    with pytest.raises(ValueError,match="probe_bound"):
        run(release=dict(s,audit=dict(a,method="auto")))
    df["Successes"] = np.nan
    assert run(release=s)["audit"].Upper.eq(1.).all()


def test_legacy_output_order_with_and_without_independent_confirmation():
    keys = ["plan_id", "budget", "unused", "completed", "settings", "seed"]
    tables = ["decisions", "assignments", "candidates", "outcomes"]
    assert list(run()) == keys + tables
    result = run(transfer=bridge(), release=release(probes=dict(cut=.5, trials=24)))
    assert list(result) == keys + ["transfer", "confirmation"] + tables
