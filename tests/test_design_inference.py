"""Independent checks of six design and inference decisions."""
from itertools import product
from math import comb

import numpy as np
import pandas as pd
import pytest
from scipy.special import softmax
from scipy.stats import fisher_exact

import mfrmpy as mf
from mfrmpy._double import _conditional
from mfrmpy._parallel import _expect, _group, _location, _outer_location


def test_allocation_and_losses():
    roster = pd.DataFrame({"work": list("abcde"), "task": list("XXYYY")}, index=[3]*5)
    def draw(data):
        return mf.allocate_double_ratings(data, work="work", n=2, seed=17, strata="task")
    plan = draw(roster)
    assert "DoubleScore" not in roster
    assert plan.groupby("task").DoubleScore.sum().tolist() == [2, 2]
    assert plan.InclusionProbability.tolist() == [1, 1, 2/3, 2/3, 2/3]
    pd.testing.assert_frame_equal(plan.sort_values("work"), draw(roster[::-1]).sort_values("work"))
    a, b, c, d = plan.work[plan.DoubleScore]
    other, = plan.work[~plan.DoubleScore]
    log = pd.DataFrame({"work": [b, other, a, c], "A": [1, 1, 0, 0], "B": [0, 1, 1, None],
                        "kept": [False, True, True, False]})
    def audit(frame):
        return mf.audit_double_ratings(plan, frame, work="work", difference=("A", "B"), retained="kept")
    report = audit(log)
    assert report["selected"] == 4 and report["off_plan"] == 1 and report["retained"] == 1
    assert report["unknown_direction"] == 2 and not report["symmetric_retention_verified"]
    assert report["directions"].loc["second_lower", "excluded"] == 1
    assert report["directions"].loc["unknown", "unrecorded"] == 1
    assert report["pairs"].work.tolist() == [a, b, c, d]
    ci = mf.paired_rater_interval(report["pairs"], work="work", difference=("A", "B"))
    assert ci.complete == ci.discordant == 1 and np.isposinf(ci.upper)
    assert audit(log.iloc[:0])["unknown_direction"] == 4
    with pytest.raises(ValueError):
        audit(log.assign(work=["z", "a", "b", "c"]))
    with pytest.raises(ValueError):
        draw(roster.assign(work=["a", "a", "b", "c", "d"]))
    with pytest.raises(ValueError):
        draw(roster.iloc[:3])


def binary():
    data = pd.DataFrame(np.repeat([[0, 1], [1, 0], [0, 0], [0, 1], [1, 0], [1, 1]],
                                  [9, 2, 3, 2, 7, 1], axis=0), columns=["A", "B"])
    data["task"] = ["X"]*14+["Y"]*10
    return data.rename_axis("work").reset_index()


def contrast(data, **settings):
    return mf.paired_task_contrast(data, task="task", work="work", difference=("A", "B"),
                                   tasks=("X", "Y"), **settings)


def test_exact_and_selection():
    data = binary()
    res = contrast(data)
    assert res["p_value"] == pytest.approx(2*fisher_exact([[9, 2], [2, 7]], alternative="greater")[1])
    assert res["lower"] > 0 and res["lower"] < res["estimate"] < res["upper"]
    sensitive = contrast(data, retention_ratio=2.)
    assert sensitive["lower"] == pytest.approx(res["lower"]-np.log(2))
    assert sensitive["upper"] == pytest.approx(res["upper"]+np.log(2))
    assert sensitive["p_value"] >= res["p_value"] and sensitive["estimate"] is None
    reverse = contrast(data.assign(A=data.B, B=data.A))
    assert reverse["estimate"] == pytest.approx(-res["estimate"])
    assert reverse["upper"] == pytest.approx(-res["lower"])
    assert reverse["p_value"] == pytest.approx(res["p_value"])
    assert contrast(data.assign(B=data.A))["status"] == "fixed_margins"
    assert contrast(data.assign(A=(data.task=="Y").astype(int), B=(data.task=="X").astype(int)))["upper"] == np.inf
    with pytest.raises(ValueError):
        contrast(data.assign(A=2))
    with pytest.raises(ValueError):
        contrast(pd.concat([data, data]))
    with pytest.raises(ValueError):
        contrast(data, retention_ratio=.8)


def test_invert_tail_by_enumeration():
    r = _conditional(5, 1, 2, 6, .95, 1.)
    x = np.arange(7)
    w = np.array([comb(6, i)*comb(8, 7-i) for i in x])
    for key, tail in (("lower", x >= 5), ("upper", x <= 5)):
        mass = w*np.exp(x*r[key])
        assert mass[tail].sum()/mass.sum() == pytest.approx(.025)
    w2 = w*2.**x
    assert _conditional(5, 1, 2, 6, .95, 2.)["p_value"] == pytest.approx(2*w2[5:].sum()/w2.sum())


def test_jmle_information_uses_retained_rows_only():
    d = binary().melt(id_vars="work", value_vars=["A", "B"], var_name="r", value_name="s")
    def check(frame):
        return mf.check_design(frame, person="work", facets=["r"], score="s", rating_min=0, rating_max=1)
    screen = check(d)["jmle_sparsity"]
    assert screen["recommendation"] == "paired_rater_interval"
    assert screen["difference"] == ("A", "B")
    assert screen["profile_jmle_gap"] == pytest.approx(2*np.log(11/9))
    assert screen["conditional_gap"] == pytest.approx(np.log(11/9))
    assert check(d.assign(s=0))["jmle_sparsity"]["profile_jmle_gap"] is None
    d.loc[0, "s"] = np.nan
    val = check(d)["jmle_sparsity"]
    assert val["ratings_per_person"] == {1: 1, 2: 23} and not val["paired_binary_candidate"]
    assert not val["bias_assessed"]


def synthetic(mu, sd, t):
    x, w = np.polynomial.hermite_e.hermegauss(96)
    z = mu + sd*x
    mass = softmax(np.stack([0*z, z+t, 2*z], 1), axis=1)
    return (mass.T*(w/w.sum())) @ mass


def test_parallel_moments_and_conservative_bounds():
    for mu, sd, t in ((-1.3, 1.8, -.5), (2., .7, 3.), (.3, 1., 0.)):
        table = np.round(synthetic(mu, sd, t)*1e7).astype(int)
        out = _group(table, .05/6)
        assert out["location"] == pytest.approx(mu, abs=.001)
        assert out["sd"] == pytest.approx(sd, abs=.001)
        assert out["lower"] <= mu <= out["upper"] and sd <= out["sd_upper"]
    for t, sd in product([-2., 1., 2., 4.], [0., .4, 3.]):
        for mean in [.2, .6]:
            assert _outer_location(mean, 3., -2., 4.) <= _location(mean, sd, t)+1e-10
        assert _expect(0, 3., 4., True) >= _expect(1., 3., t, True)-1e-10
    assert _group(np.eye(3, dtype=int), .01)["status"] == "step_unresolved"
    assert _group(np.ones((3, 3), dtype=int), .01)["status"] == "variance_boundary"


def test_group_decision_and_assumptions():
    counts = np.round(synthetic(1.2, 1.1, .4)*2000).astype(int)
    z = np.repeat(list(product(range(3), repeat=2)), counts.ravel(), axis=0)
    data = pd.DataFrame(np.vstack([z, 2-z]), columns=["u", "v"])
    data["g"] = np.repeat(["B", "A"], len(z))
    data["id"] = data.index
    def run(d, margin=.2, assume=True):
        return mf.parallel_group_contrast(d, work="id", group="g", groups=("B", "A"),
                                          ratings=("u", "v"), margin=margin, assume_parallel=assume)
    result = run(data)
    assert result["decision"] == "first_higher" and result["model_identified"]
    assert result["lower"] <= 2.4 <= result["upper"]
    assert run(data, result["estimate"])["decision"] == "withheld"
    assert run(data, result["upper"]+1)["decision"] == "within_margin"
    assert run(data, assume=False)["status"] == "assumptions_unconfirmed"
    assert run(data.assign(v=np.nan))["status"] == "incomplete_pairs"
    with pytest.raises(ValueError):
        run(data.assign(u=3))


def test_replay_finite_estimates_and_schedule():
    choices = mf.plan_replay(8)
    top = choices.iloc[0]
    assert (top["first"], top["second"]) == (12, 4)
    assert top.finite_probability == pytest.approx((1-2*.75**4+.5**4)**2)
    assert top.expected_information_se == pytest.approx(2.)
    assert not mf.plan_replay(8, within=(.5, 0)).finite_probability.any()
    def roster(prefix):
        return pd.DataFrame({"Work": [prefix+str(j) for j in range(8)], "Unit": range(8), "Task": "t"})
    plan = mf.generate_rating_schedule(roster("a"), references=roster("b"), window_sizes={"X":4,"Y":4},
                                       reference_budget={"X":12, "Y":4}, seed=42)
    plan["heard"] = ~(plan.Reference & (plan.Window == "Y"))
    report = mf.check_rating_schedule(plan, observed="heard")
    assert report["planned"]["reference_pairs"]["across"] == 4
    assert report["observed"]["reference_pairs"]["singletons"] == 4
    with pytest.raises(ValueError):
        mf.plan_replay(5, within=(.9, .2))


def test_bootstrap_refits_and_preserves_tied_space():
    rows = [(p, str(r), score)
            for p, (x, y, z) in enumerate(list(product([0, 1], repeat=3))*3)
            for r, score in enumerate([x, 1-x]*4+[y, 1-y, z, 1-z]*2)]
    d = pd.DataFrame(rows, columns=["p", "r", "s"])
    settings = dict(person="p", facets=["r"], score="s", rating_min=0, rating_max=1,
                    replicates=3, seed=1)
    def run(axes):
        return mf.bootstrap_residual_pca(d, axes=axes, **settings)
    assert run((2,))["status"] == "unresolved_boundary"
    ok = run((2, 3))
    assert ok["returned"] == 3
    assert ok["draws"].PC2_abs_cosine.isna().all()
    assert ok["draws"].max_angle_degrees.between(0, 90).all()
    assert ok["contributions"].mean_projection.sum() == pytest.approx(2.)
    assert ok["contributions"].top_share.sum() == pytest.approx(1.)
    pd.testing.assert_frame_equal(ok["draws"], run((2, 3))["draws"])
    with pytest.raises(ValueError):
        mf.bootstrap_residual_pca(pd.concat([d, d]), axes=(1,), **settings)
