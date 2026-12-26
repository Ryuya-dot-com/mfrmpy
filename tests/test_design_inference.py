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


def test_profile_full_patterns_legacy_and_reversal():
    counts = np.array([[40, 35, 15, 35, 135, 95, 15, 95, 535],
                       [230, 105, 40, 105, 155, 85, 40, 85, 155]])
    pairs = np.repeat(list(product(range(3), repeat=2))*2, counts.ravel(), axis=0)
    df = pd.DataFrame(pairs, columns=["u", "v"]).rename_axis("id").reset_index()
    df["g"] = np.repeat(["B", "A"], counts.sum(1))

    def run(d=df, groups=("B", "A"), **kw):
        return mf.parallel_group_contrast(d, groups=groups, group="g", work="id",
                                          ratings=("u", "v"), margin=.1, assume_parallel=True, **kw)

    q = run()
    assert q["method"] == "profile" and not q["variance_boundary"]
    assert q["estimate"] == pytest.approx(2.72434, abs=.0003)  # independent MML fits
    for side in ("lower", "upper"):
        x, y = (row["at_"+side] for row in q["details"].values())
        assert x["location"]-y["location"] == pytest.approx(q[side])
    r = run(groups=("A", "B"))
    assert r["lower"] == pytest.approx(-q["upper"], abs=1e-6)
    assert r["upper"] == pytest.approx(-q["lower"], abs=1e-6)
    old = run(method="legacy")
    assert old["lower"] == _group(counts[0].reshape(3, 3), (1-.95)/6)["lower"] - (
        _group(counts[1].reshape(3, 3), (1-.95)/6)["upper"])
    assert run(df.assign(u=0, v=1))["status"] == "missing_category"
    assert run(df.assign(u=df.v))["status"] == "no_disagreement"
    with pytest.raises(ValueError):
        run(method="other")


def test_marginal_gradient_and_shrinkage():
    from scipy.integrate import quad_vec
    from mfrmpy._population import _patterns, fit_groups

    def independent(theta):
        mu, v, t = theta
        def kernel(z):
            x = mu+np.sqrt(v)*z
            p = softmax([0, x+t, 2*x])
            return np.outer(p, p).ravel()*np.exp(-z*z/2)/np.sqrt(2*np.pi)
        return quad_vec(kernel, -12, 12, epsabs=1e-12)[0]
    for x in [np.array([.2, .02, -.3]), np.array([3.45, 33., 2.8])]:
        p, jac = _patterns(x)
        np.testing.assert_allclose(p, independent(x), atol=1e-11)
        for col, h in enumerate(np.eye(3)*1e-5):
            np.testing.assert_allclose(jac[:, col], (independent(x+h)-independent(x-h))/2e-5,
                                       atol=1e-9)
    tables = np.array([independent([.3, 1., .4]), independent([0., 2., .7])]).reshape(2, 3, 3)
    widths = []
    for n in (1000, 4000, 16000):
        r = fit_groups(n*tables, .95)
        assert r["estimate"] == pytest.approx(.3, abs=1e-5)
        widths.append(r["upper"]-r["lower"])
    np.testing.assert_allclose(np.diff(np.log2(widths)), -1., atol=.02)
    boundary = fit_groups(np.ones((2, 3, 3))*100, .95)
    assert boundary["variance_boundary"] and boundary["lower"] < 0 < boundary["upper"]


def test_conditional_rating_scale_and_bridges():
    def fit(rows, k=2, other=("C",)):
        data = pd.DataFrame(rows, columns=["A", "B", *other]).reset_index()
        return mf.conditional_rater_contrast(data, work="index", difference=("A", "B"),
                                             rating_max=k, additional_raters=other)
    direct = [[0, 1]]*9+[[1, 0]]*2
    assert fit(direct, 1, ())["estimate"] == pytest.approx(np.log(9/2), abs=1e-5)
    assert fit([[0, 1]]*5, 1, ())["status"] == "separation"
    assert fit(direct, 2, ())["status"] == "rank_deficient"
    bridge = [[0, None, 1]]*8+[[1, None, 0]]*4+[[None, 0, 1]]*3+[[None, 1, 0]]*9
    assert fit(bridge, 1)["estimate"] == pytest.approx(np.log(6), abs=1e-5)
    assert fit(bridge[:12], 1)["status"] == "disconnected"
    rows = list(product(range(3), repeat=3))*4
    q = fit(rows)
    assert q["linked_works"] == 100
    assert q["estimate"] == pytest.approx(0, abs=1e-8)
    assert q["upper"] == pytest.approx(-q["lower"])
    assert q["category_offsets"] == pytest.approx([0, 0, 0])
    with pytest.raises(ValueError):
        fit([[0, 1, 3]])


def test_plan_costs_power_and_equivalence():
    from scipy.stats import norm
    def plan(budget, d=.4, margin=.1):
        return mf.plan_group_contrast(locations=(d, 0.), sds=(1., 2.), steps=(.4, .8),
                                      margin=margin, costs=(3, 7), budget=budget)
    q = plan(177)
    a, b = q["variance_per_person"]
    assert q["se"]**2 == pytest.approx(min(a/n+b/m for n in range(1, 60) for m in range(1, 26)
                                            if 3*n+7*m <= 177))
    assert q["power"] == pytest.approx(norm.cdf(.3/q["se"]-norm.ppf(.975)))
    for d in (.4, 0., -.3):
        req = plan(177, d)["required"]
        assert req["power"] >= .8 and plan(req["spent"]-1, d)["power"] < .8
    assert plan(177, .1)["required"] is None
    assert plan(177, 0.)["reject_zero"] == pytest.approx(.05)
    with pytest.raises(ValueError):
        plan(9)

def common_example():
    def pairs(mass, n):
        return np.repeat(list(product(range(3), repeat=2)), np.rint(mass.ravel()*n).astype(int), axis=0)

    # A and B have the same population mean. B is 0.6 logits stricter.
    b = pairs(synthetic(.4, 1.3, -.4), 5000)
    a = pairs(synthetic(1., .8, .9), 5000)
    data = pd.DataFrame(np.vstack([b, a]), columns=["u", "v"])
    data["g"] = np.repeat(["B", "A"], [len(b), len(a)])
    data["id"] = data.index
    # Arbitrary calibration distribution and unequal steps.
    prob = sum(w*np.outer(softmax([0, x-.6-.4, 2*(x-.6)]), softmax([0, x+.9, 2*x]))
               for x, w in [(-1, .2), (.2, .5), (1.7, .3)])
    common = pd.DataFrame(pairs(prob, 900), columns=["B", "A"])
    common["id"] = "c" + common.index.astype(str)
    return data, common


def group_difference(data, common=None, groups=("B", "A"), assume=True, **kw):
    return mf.parallel_group_contrast(data, work="id", group="g", groups=groups,
                                      ratings=("u", "v"), margin=.1, assume_parallel=assume,
                                      common=common, **kw)


def test_common_scale_sign_joint_endpoints_and_information():
    data, common = common_example()
    naive = group_difference(data)
    assert naive["decision"] == "second_higher" and "common" not in naive
    out = group_difference(data, common)
    link = out["common"]
    assert out["status"] == "estimated" and out["decision"] == "withheld"
    assert link["severity_difference"] == pytest.approx(.6, abs=.01)
    assert out["estimate"] == pytest.approx(0, abs=.01)
    assert link["local_difference"] + link["severity_difference"] == pytest.approx(out["estimate"])
    assert link["se_floor"] < link["se_double_populations"] < out["expected_information_se"]
    assert link["se_double_common"] < link["se_double_populations"]
    assert link["severity_se"] >= link["se_floor"]
    assert sum(link["by_total"]) == link["n"] == len(common)
    assert link["informative_ids"] == common.loc[(common.B+common.A).between(1, 3), "id"].tolist()
    assert len(link["informative_ids"]) == link["informative"] == sum(link["by_total"][1:4])
    reverse = group_difference(data, common.iloc[::-1], groups=("A", "B"))
    assert reverse["common"]["severity_difference"] == pytest.approx(-link["severity_difference"], abs=1e-6)
    for side, other in (("lower", "upper"), ("upper", "lower")):
        x, y = (r["at_"+side] for r in out["details"].values())
        assert x["location"]-y["location"]+link["severity_at_"+side] == pytest.approx(out[side])
        assert out[side] == pytest.approx(-reverse[other], abs=1e-6)


def test_origin_sensitivity_uses_the_full_interval():
    data, common = common_example()
    for frame, method in [(common, "profile"), (None, "profile"), (None, "legacy")]:
        base = group_difference(data, frame, method=method)
        q = group_difference(data, frame, method=method, severity_bound=.6)
        assert q["status"] == "bounded_origin" and q["decision"] == "withheld"
        assert not q["model_identified"] and q["estimate"] is None
        assert q["at_zero_shift"] == {k: base[k] for k in ("estimate", "lower", "upper")}
        assert q["lower"] == base["lower"]-.6 and q["upper"] == base["upper"]+.6
    assert group_difference(data, severity_bound=.01)["decision"] == "second_higher"
    for bound in (True, -1, np.nan, np.inf):
        with pytest.raises(ValueError):
            group_difference(data, common, severity_bound=bound)


def test_common_works_require_independent_complete_pairs():
    data, common = common_example()
    assert group_difference(data, common, assume=False)["status"] == "assumptions_unconfirmed"
    assert group_difference(data, common.assign(A=np.nan))["status"] == "incomplete_common_pairs"
    for bad in [common.drop(columns="A"), pd.concat([common, common]),
                common.assign(id=data.id.iloc[:len(common)]),
                common.assign(id=data.id.iloc[:len(common)].astype(str)),
                common.assign(A=True), common.assign(B=3)]:
        with pytest.raises(ValueError):
            group_difference(data, bad)
    with pytest.raises(ValueError):
        group_difference(data, common, method="legacy")
    for b, a, reason in [(0, 0, "no_common_information"), (2, 2, "no_common_information"),
                         (2, 0, "common_separation"), (1, 2, "common_separation")]:
        q = group_difference(data, common.assign(B=b, A=a))
        assert q["status"] == reason and q["decision"] == "withheld"
        assert q["estimate"] is q["lower"] is q["upper"] is None
    # A tie at the middle score has two other splits at the same total.
    ties = group_difference(data, common.iloc[:10].assign(B=1, A=1))
    assert ties["common"]["informative"] == 10
    assert ties["common"]["severity_difference"] == pytest.approx(0., abs=1e-6)


def test_common_score_and_curvature_from_all_nine_pairs():
    from mfrmpy._common import conditional

    theta = np.array([.1, 2., .9, .2, 1., -.7, -.3])
    counts = np.arange(1, 10).reshape(3, 3)

    def direct(x):
        # The same conditional likelihood at any fixed ability.
        z = 1.9
        p = np.outer(softmax([0, z-x[6]+x[2], 2*(z-x[6])]), softmax([0, z+x[5], 2*z]))
        totals = np.add.outer(np.arange(3), np.arange(3))
        return -sum(counts[i, j]*np.log(p[i, j]/p[totals == i+j].sum())
                    for i, j in product(range(3), repeat=2))

    loss, gradient, info = conditional(theta, counts)
    assert loss == pytest.approx(direct(theta))
    for i, step in enumerate(np.eye(7)*1e-5):
        assert gradient[i] == pytest.approx((direct(theta+step)-direct(theta-step))/2e-5, abs=1e-8)
        slopes = conditional(theta+step, counts)[1]-conditional(theta-step, counts)[1]
        np.testing.assert_allclose(info[:, i], slopes/2e-5, atol=1e-8)


def test_precision_forecast_distinguishes_two_sampling_budgets():
    from mfrmpy._population import fit_groups

    # Expected counts at the generating parameters. Identical steps and
    # equal severity make every common pair symmetric.
    groups = 1000*np.stack([synthetic(.5, 1., .5), synthetic(1.1, .9, .5)])
    p = softmax([0., .5, 0.])
    common = 200*np.outer(p, p)
    out = fit_groups(groups, .95, common)
    link = out["common"]
    assert out["estimate"] == pytest.approx(-.6, abs=1e-5)
    for n, k, key in [(2, 1, "se_double_populations"), (1, 2, "se_double_common")]:
        change = fit_groups(n*groups, .95, k*common)
        assert change["expected_information_se"] == pytest.approx(link[key], abs=1e-6)
    # With both steps fixed the severity information in a symmetric
    # independent pair is E[(B-A)^2]/4.
    assert link["se_floor"] == pytest.approx(1/np.sqrt(200*p[0]), abs=1e-6)
