"""Local validation must be a distinct experiment from live release."""
from itertools import product
import math

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from scipy.stats import binom

import mfrmpy as mf
from mfrmpy._local_risk import _cross, _factor


def setup():
    data = pd.DataFrame([(f"P{i}", f"W{i}", "X", "A", y) for i, y in enumerate([4, 3, 2, 1, 0, 3])],
                        columns=["Person", "Work", "Task", "Reader", "Grade"])
    bank = pd.DataFrame(dict(Probe=[f"Q{i:02}" for i in range(24)], Lower=.5, Upper=.5))
    env = dict(source="External scale", min_slope=8., completion=1., alpha=0., independent=True)
    policy = dict(bank=bank, split="roster", screen="direction", cost_weight=.005, envelope=env)
    rel = dict(source="v2", alpha=.005, independent=True, sequential=policy)
    req = dict(person="Person", task="Task", rater="Reader", score="Grade", rating_levels=list(range(5)),
               cut=0., steps={("X", "A"): [-1.2, -.4, .4, 1.2]}, work_effects={0.: 1.},
               source="pilot", work_ids=["cal"], calibration_alpha=.01, capacity={},
               eligible={w: [] for w in data.Work}, assume_planned=True, assume_blind=True,
               assume_calibrated=True, release=rel)
    return data, req


def evaluate(data, req, cases=None, **options):
    if cases is not None:
        audit = dict(cases=cases, width=.1, target=.05, alpha=.05, representative=True, **options)
        req = dict(req, release=dict(req["release"], audit=audit))
    return mf.allocate_double_ratings(data, work="Work", seed=43, n=0, review=req)


def records(n, plan=None):
    proposed = []
    for x in [-1., -.1, .1, 1.]:
        side = "fail" if x < 0 else "pass"
        for _ in range(n):
            row = dict(Panel=f"V{len(proposed)}", Protocol="v2", Provisional=side,
                       TruthLower=x, TruthUpper=x)
            if plan is None:
                row["Decision"] = side
            else:
                p = "P4" if x < 0 else "P0"
                r = plan["schedules"].query("Selected and Person == @p").iloc[0]
                row.update(PolicyID=r.PolicyID, Trials=r.Trials, Rule=r.Rule)
            proposed.append(row)
    return pd.DataFrame(proposed)


def test_single_joint_threshold_and_legacy_limits():
    data, req = setup()
    a = evaluate(data, req, records(59))
    assert not a["audit"].Qualified.any() and a["confirmation"].empty
    assert evaluate(data, req, records(86))["audit"].Qualified.all()
    b = evaluate(data, req, records(59), criterion="joint")
    assert b["audit"].Qualified.all() and "Upper" not in b["audit"]
    np.testing.assert_allclose(b["audit"].JointP, .95**59)
    assert b["decisions"].Decision.eq("hold").all()
    assert len(b["confirmation"]) == 5
    for d in [records(59).iloc[1:], records(59).iloc[59:]]:
        z = evaluate(data, req, d, criterion="joint")
        assert z["confirmation"].empty and z["audit"].JointP.min() > .05
    with pytest.raises(ValueError):
        evaluate(data, req, records(5), criterion="choose")


def test_sequential_validation_and_uncertain_membership():
    data, req = setup()
    n = math.floor(-math.log(.05)/math.log1p(.8/19))+1
    z = evaluate(data, req, records(n-1), criterion="anytime")
    assert z["audit"].BestCaseAdditional.eq(1).all() and z["confirmation"].empty
    d = records(n)
    assert evaluate(data, req, d, criterion="anytime")["audit"].Qualified.all()
    d.loc[n, "TruthUpper"] = 0.
    a = evaluate(data, req, d, criterion="anytime")["audit"]
    assert a.PossibleErrors.sum() == 1 and a.CertainCorrect.sum() == len(d)-1
    assert not a.Qualified.all()
    w = records(2)
    z = evaluate(data, req, w, method="probe_bound", criterion="anytime")
    assert z["audit"].Qualified.all()
    w.loc[2, "Decision"] = "hold"
    w.loc[2, "Provisional"] = "pass"
    a = evaluate(data, req, w, method="probe_bound", criterion="anytime")["audit"]
    assert a.PossibleErrors.sum() == 0 and a.PossibleWrongProposals.sum() == 1


def test_response_rule_signed_and_zero_shifts():
    path = ((2, -1), (2, -1), (2, 1))
    pairs = ((.32, .48), (.51, .70), (.33, .39))
    for u, wrong in product([0., 1.], [True, False]):
        shift = -u if wrong else u
        ps = [expit(math.log(x[wrong]/(1-x[wrong]))+shift) for x in pairs]
        exact = sum(math.prod(p if v else 1-p for p, v in zip(ps, y))
                    for y in product([0, 1], repeat=3) if sum(y) >= 2)
        assert _cross((path, pairs), shift, wrong) == pytest.approx(exact)


def test_supermartingale_at_boundary_and_mixture():
    for b in (.5, .005/6, 1.):
        prob = .05 / (.05+.95*b)
        loss = math.exp(_factor(b, 0., b, .05))
        gain = math.exp(_factor(0., 1., b, .05))
        assert loss > 0 and prob*loss + (1-prob)*gain == pytest.approx(1.)
        assert (prob+.00001)*loss + (1-prob-.00001)*gain < 1.


def test_integrated_approval_and_replay():
    data, req = setup()
    preview = evaluate(data, req)
    assert preview["decisions"].set_index("Person").loc["P2", "Provisional"] == "hold"
    assert preview["decisions"].Decision.eq("hold").all()
    cases = records(6, preview)
    fit = evaluate(data, req, cases, method="integrated")
    assert fit["audit"].Qualified.all() and fit["audit"].LocalCheck.eq("not_run").all()
    assert fit["audit"].WrongMassUpper.sum() == 0
    assert len(fit["confirmation"]) == 5 and fit["decisions"].Decision.eq("hold").all()
    swapped = evaluate(data[::-1], req, cases[::-1], method="integrated")
    assert swapped["plan_id"] == fit["plan_id"]
    d = cases.copy()
    d.loc[d.TruthLower.eq(.1), "TruthLower"] = -.01
    z = evaluate(data, req, d, method="integrated")
    assert z["confirmation"].empty and z["audit"].WrongMassUpper.sum() > 0
    assert z["audit"].iloc[2].CorrectMassLower == 0.
    assert z["decisions"].SelectiveRisk.eq("unverified").all()
    for bad in [cases.assign(Trials=1), cases.assign(Rule="unknown"), cases.assign(PolicyID="stale"),
                cases.assign(Panel="one"), cases.assign(Decision="pass"), cases.assign(Protocol="v1")]:
        with pytest.raises(ValueError):
            evaluate(data, req, bad, method="integrated")
    req["release"]["sequential"]["envelope"]["min_slope"] = 7.
    with pytest.raises(ValueError, match="PolicyID"):
        evaluate(data, req, cases, method="integrated")


def test_hard_bands_and_confidence_budget():
    data, req = setup()
    seq = req["release"]["sequential"]
    for change in (dict(split="proposals"), dict(calibration_alpha=.001),
                   dict(bank=seq["bank"].assign(Person="P1"))):
        with pytest.raises(ValueError):
            evaluate(data, dict(req, release=dict(req["release"], sequential={**seq, **change})))
    for change in (dict(independent=False), dict(min_slope=-1), dict(source="pilot"), dict(completion=0)):
        with pytest.raises(ValueError):
            evaluate(data, dict(req, release=dict(req["release"], sequential=dict(
                seq, envelope={**seq["envelope"], **change}))))
    seq["envelope"].update(alpha=.01, completion=.9)
    rows = records(5, evaluate(data, req))
    z = evaluate(data, req, rows, method="integrated")
    np.testing.assert_allclose(z["audit"].RequiredLog, -math.log(.04))
    assert not z["audit"].Qualified.all()
    seq["envelope"]["alpha"] = .05
    with pytest.raises(ValueError, match="Reserve"):
        evaluate(data, req, rows, method="integrated")


def test_control_pairs_only_veto():
    data, req = setup()
    cases = records(6, evaluate(data, req))
    rows = []
    for th in (-.1, .1, 0.):
        for i in range(8):
            y, z = (int(th>0),)*2 if th else (i%2, (i//2)%2)
            rows.append((f"C{len(rows)}", "v2", cases.PolicyID.iat[0], "Q01", "Q02", th, th, y, z))
    controls = pd.DataFrame(rows, columns="Panel Protocol PolicyID FirstProbe SecondProbe TruthLower TruthUpper FirstResponse SecondResponse".split())
    def checked(d):
        return evaluate(data, req, cases, method="integrated", checks=d)
    a = checked(controls)
    assert a["audit"].LocalCheck.eq("not_rejected").all() and not a["confirmation"].empty
    bad = controls.assign(SecondResponse=controls.FirstResponse)
    b = checked(bad)
    assert b["audit"].LocalCheck.eq("contradicted").all() and b["confirmation"].empty
    assert checked(controls.iloc[:-2])["audit"].LocalCheck.eq("insufficient").all()
    assert checked(controls.assign(FirstResponse=np.nan))["audit"].LocalCheck.eq("missing").all()
    for invalid in [controls.assign(SecondProbe="Q01"), controls.assign(FirstProbe="X"),
                    controls.assign(PolicyID="old"), controls.assign(FirstResponse=2)]:
        with pytest.raises(ValueError):
            checked(invalid)
    controls.loc[0, "Panel"] = "V0"
    with pytest.raises(ValueError):
        checked(controls)


def test_screen_does_not_override_unsupported_calibration():
    data, req = setup()
    req["transfer"] = dict(
        pairs=pd.DataFrame(dict(Work=["B1", "B2"], Task="X", Rater="A",
                                Reference=[1, 3], Current=[1, 3])),
        by="common", independent=True, alpha=.01)
    plan = evaluate(data, req)
    assert plan["confirmation"].empty
    assert plan["decisions"].Provisional.eq("hold").all()
    assert plan["decisions"].Reason.eq("transfer_unavailable").all()


def test_anytime_joint_bound_with_reference_error_and_wrong_holds():
    data, req = setup()
    rows = records(3)
    rows.loc[0, "Decision"] = "hold"
    rows.loc[0, "Provisional"] = "pass"
    plan = evaluate(data, req, rows, criterion="joint", method="probe_bound")
    row = plan["audit"].iloc[0]
    assert row.PossibleErrors == 0 and row.PossibleWrongProposals == 1
    assert row.TestP == pytest.approx(binom.cdf(1, 3, .05/(.05+.95*.005/6)))
    rows.loc[0, "TruthUpper"] = .1
    z = evaluate(data, req, rows, criterion="anytime", method="probe_bound")
    assert z["audit"].PossibleWrongProposals.tolist() == [1, 1, 0, 0]


def test_discrete_external_anchors_never_extrapolate_toward_cut():
    from mfrmpy._local_risk import _gain
    data, req = setup()
    env = req["release"]["sequential"]["envelope"]
    env.pop("min_slope")
    table = pd.DataFrame(dict(Distance=[-.1, .1], Supports=[700, 720], Trials=[1000, 1000]))
    env.update(anchors=table, alpha=.01)
    preview = evaluate(data, req)
    stored = preview["settings"]["release"]["sequential"]["envelope"]
    assert _gain(stored, -.05) == _gain(stored, .05) == _gain(stored, 0.) == 0.
    assert 0 < _gain(stored, -.1) < _gain(stored, .1) == _gain(stored, .5)
    lower = stored["anchors"][0][3]
    assert binom.sf(699, 1000, lower) == pytest.approx(.005)
    rows = records(12, preview)
    z = evaluate(data, req, rows, method="integrated")
    assert z["audit"].Qualified.all()
    rows.loc[rows.TruthLower.eq(.1), ["TruthLower", "TruthUpper"]] = .05
    assert evaluate(data, req, rows, method="integrated")["confirmation"].empty
    env["anchors"] = table[::-1]
    assert evaluate(data, req)["plan_id"] == preview["plan_id"]
    for bad in (table.assign(Trials=5), table.assign(Distance=0.), table.assign(Supports=-1),
                pd.concat([table, table]), table.assign(Trials=12.5), table.assign(Unused=0)):
        env["anchors"] = bad
        with pytest.raises(ValueError):
            evaluate(data, req)
    env.update(anchors=table, min_slope=2.)
    with pytest.raises(ValueError):
        evaluate(data, req)
    env.pop("min_slope")
    env.update(alpha=0.)
    with pytest.raises(ValueError):
        evaluate(data, req)
    env.update(alpha=.01)
    req["release"]["sequential"]["bank"]["Lower"] = .49
    with pytest.raises(ValueError):
        evaluate(data, req)


def test_preflight_can_stop_an_impossible_near_audit_before_sampling():
    data, req = setup()
    env = req["release"]["sequential"]["envelope"]
    env.pop("min_slope")
    env.update(alpha=.01, anchors=pd.DataFrame(dict(Distance=[-.25, .25], Supports=[180, 180],
                                                   Trials=[200, 200])))
    cases = records(1, evaluate(data, req)).iloc[:0]
    fit = evaluate(data, req, cases, method="integrated")
    a = fit["audit"]
    assert not a.Qualified.any() and fit["confirmation"].empty
    assert (a.MinimumCases == a.BestCaseAdditional).all()
    assert a.MinimumCases.iloc[1:3].min() > 60
    assert a.MinimumCases.iloc[0] < a.MinimumCases.iloc[1]
