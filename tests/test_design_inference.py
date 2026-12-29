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
    assert ci.complete == ci.discordant == 1 and ci.upper is None
    assert ci.status == "selection_conflict" and "off_plan" in report["selection_issues"]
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
    assert val["ratings_per_person"] == {1: 1, 2: 23} and val["paired_binary_candidate"]
    assert val["complete_pairs"] == 23 and val["hold_reason"] == "selection_unconfirmed"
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
    partial = fit(direct, 2, ())
    assert partial["category_offsets"] == [0., None, 0.]
    assert partial["estimate"] == pytest.approx(np.log(9/2), abs=1e-5)
    bridge = [[0, None, 1]]*8+[[1, None, 0]]*4+[[None, 0, 1]]*3+[[None, 1, 0]]*9
    legacy = mf.conditional_rater_contrast(
        pd.DataFrame(bridge, columns=list("ABC")).reset_index(), work="index",
        difference=("A", "B"), rating_max=1, additional_raters=("C",), method="profile")
    assert legacy["estimate"] == pytest.approx(np.log(6), abs=1e-5)
    assert fit(bridge, 1)["method"] == "rater_totals"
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
    assert q["minimum_variance"]["se"]**2 == pytest.approx(min(a/n+b/m for n in range(1, 60) for m in range(1, 26)
                                            if 3*n+7*m <= 177))
    assert q["normal_power"] == pytest.approx(norm.cdf(.3/q["se"]-norm.ppf(.975)))
    assert q["power"] == pytest.approx(q["normal_power"]*q["eligibility"])
    for d in (.4, 0., -.3):
        req = plan(177, d)["required"]
        assert req["power"] >= .8 and plan(req["spent"]-1, d)["power"] < .8
    assert plan(177, .1)["required"] is None
    assert plan(177, 0.)["normal_reject_zero"] == pytest.approx(.05)
    assert plan(177, 0.)["reject_zero"] <= .05+1e-12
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


def panel_gap(rows, maximum=1, pair=("A", "B"), **kwargs):
    labels = list("ABCD")[:len(rows[0])]
    data = pd.DataFrame(rows, columns=labels).reset_index()
    return mf.conditional_rater_contrast(data, work="index", difference=pair,
                                         additional_raters=tuple(x for x in labels if x not in pair),
                                         rating_max=maximum, **kwargs)


def test_auxiliary_conditioning_matches_full_enumeration_and_direction():
    from scipy.optimize import brentq
    from scipy.stats import chi2
    # C sees 4 A and 3 B, D sees 2 A and 3 B. Enumerate all assignments.
    rows = ([[0,None,1,None]]*3 + [[1,None,0,None], [None,0,1,None]] +
            [[None,1,0,None]]*2 + [[0,None,None,1], [1,None,None,0]] +
            [[None,1,None,0]]*2 + [[None,0,None,1], [0,1,None,None], [1,0,None,None]])
    totals = np.nansum(np.array(rows, float), axis=0)
    indices = [np.flatnonzero(~np.isnan(row)) for row in np.array(rows, float)]
    possible = []
    for choices in product(*indices):
        sums = np.bincount(choices, minlength=4)
        if np.array_equal(totals[2:], sums[2:]):
            possible.append(sums[1])
    delta = np.array(possible)-totals[1]
    point = brentq(lambda d: delta @ softmax(d*delta), -15, 15)
    r = panel_gap(rows)
    assert r["estimate"] == pytest.approx(point, abs=1e-9)
    assert r["interval_method"] == "exact"
    assert softmax(delta*r["lower"])[delta >= 0].sum() == pytest.approx(.025)
    assert softmax(delta*r["upper"])[delta <= 0].sum() == pytest.approx(.025)
    old = panel_gap(rows, interval="likelihood_ratio")
    assert (old["lower"], old["upper"]) == pytest.approx(r["likelihood_ratio_interval"])
    for z in r["likelihood_ratio_interval"]:
        assert 2*np.log(np.exp(delta*z).sum()/np.exp(delta*point).sum()) == pytest.approx(chi2.ppf(.95,1))
    reverse = panel_gap(rows, pair=("B","A"))
    assert reverse["lower"] == pytest.approx(-r["upper"])
    assert reverse["estimate"] == pytest.approx(-point)
    assert r["informative_blocks"] == 2


def test_binary_blocks_conditioning_with_many_sparse_raters():
    # Independent two-edge bridges, one of them on its boundary.
    rows = []
    for i in range(100):
        for side, successes in enumerate((4, 1) if i else (0, 0)):
            for j in range(5):
                row = np.full(102, np.nan)
                row[[side, i+2]] = [int(j >= successes), int(j < successes)]
                rows.append(row)
    df = pd.DataFrame(rows, columns=["A","B",*[f"C{i}" for i in range(100)]]).reset_index()
    fit = mf.conditional_rater_contrast(df, work="index", rating_max=1,
        difference=("A","B"), additional_raters=tuple(df.columns[3:]))
    assert fit["informative_blocks"] == 99 and fit["contributing_works"] == 990
    mass = np.array([comb(5,k)**2 for k in range(6)])*np.exp(np.arange(6)*fit["estimate"])
    assert np.arange(6) @ mass/mass.sum() == pytest.approx(4.)
    raw = df.melt(id_vars="index", var_name="r", value_name="s").dropna()
    screen = mf.check_design(raw, person="index", facets=["r"], score="s",
                             rating_min=0, rating_max=1)["jmle_sparsity"]
    assert screen["unequal_works_by_rater"]["C1"] == 10
    assert screen["conditional_method"] == "rater_totals"
    assert screen["recommendation"] == "review_rater_information"


def test_irregular_paths_and_unordered_ordinal_sets():
    rows = [[0,None,1,None],[None,None,0,1],[None,1,None,0]]*3 + [
            [1,None,0,None],[None,None,1,0],[None,0,None,1]]
    for maximum in (1,2):
        pairs = [[maximum*v if v is not None else None for v in row] for row in rows]
        d = pd.DataFrame(pairs, columns=list("ABCD")).reset_index()
        exact = mf.paired_rater_interval(d, work="index", difference=("A","B"),
                                          additional_raters=("C","D"), rating_levels=range(maximum+1))
        fit = panel_gap(pairs, maximum, method="rater_totals")
        assert fit["estimate"] == pytest.approx(exact.estimate)
    mixed = [[0,2],[1,0],[0,1],[2,0],[0,2],[1,1]]
    x = panel_gap(mixed, 2, method="rater_totals")
    assert x["direct_pairs"] == 5
    assert x["estimate"] == pytest.approx(mf.paired_rater_interval(
        pd.DataFrame(mixed, columns=["A","B"]).reset_index(), work="index",
        difference=("A","B")).estimate)
    with pytest.raises(ValueError):
        panel_gap(mixed, 2, method="rater_totals", step_groups=dict(A="X", B="Y"))


def test_target_survives_nuisance_separation_but_true_separation_holds():
    ab = [[0,1,None]]*120+[[1,0,None]]*40
    for method in ("auto", "profile"):
        before = panel_gap(ab, method=method)
        fit = panel_gap(ab+[[0,None,1]], method=method)
        for key in ("estimate","lower","upper"):
            assert fit[key] == pytest.approx(before[key], abs=1e-5)
        if method == "profile":
            assert fit["removed_patterns"] == 1 and fit["severities"]["C"] is None
        assert panel_gap(ab[:10]+[[0,None,1]], method=method)["status"] == "separation"
        assert panel_gap([[0,None,1],[None,1,None]], method=method)["status"] == "disconnected"
    q = panel_gap([[0,1],[1,2]]*60 + [[1,0],[2,1]]*20, 2)
    assert q["rank"] == 1 and q["parameters"] == 2
    assert q["estimate"] == pytest.approx(np.log(3), abs=1e-5)
    assert q["category_offsets"] == [0.,None,0.]


def test_shared_thresholds_separate_origins_and_neutral_bridge():
    ab = [[0,2,None,None]]*20+[[1,1,None,None]]*70+[[2,0,None,None]]*10
    cd = [[None,None,0,2],[None,None,2,0]]*120+[[None,None,1,1]]*760
    edges = [[0,None,1,None],[1,None,0,None]]
    both = panel_gap(ab+cd, 2)
    assert both["linked_works"] == 100 and both["used_works"] == 1100
    assert set(both["reference_raters"]) == {"B","C"}
    assert both["origin_by_rater"] == dict(A="B", B="B", C="C", D="C")
    assert both["lower"] == pytest.approx(.011639026, abs=1e-6)
    for m in (1, 50):
        linked = panel_gap(ab+cd+edges*m, 2)
        for k in ("estimate","lower","upper"):
            assert linked[k] == pytest.approx(both[k], abs=1e-5)
    groups = dict(A="X",B="X",C="Y",D="Y")
    separate = panel_gap(ab+cd, 2, step_groups=groups)
    assert separate["excluded_works"] == 1000
    assert separate["lower"] < 0 and separate["estimate"] == pytest.approx(np.log(2)/2, abs=1e-5)
    linked = panel_gap(ab+cd+edges, 2, step_groups=groups)
    assert set(linked["offsets_by_group"]) == {"X","Y"}
    assert linked["category_offsets"] is None
    assert linked["estimate"] == pytest.approx(separate["estimate"], abs=1e-5)
    assert panel_gap(ab+cd,2,pair=("A","D"))["status"] == "disconnected"
    for bad in ({"A":"X"}, {**groups,"D":""}):
        with pytest.raises(ValueError):
            panel_gap(ab+cd, 2, step_groups=bad)


def test_joint_support_when_population_misses_middle():
    def frame(y):
        return pd.DataFrame(np.repeat(list(product(range(3), repeat=2)), y, axis=0),
                            columns=["u","v"])
    a = frame([43,47,57,60,124,136,35,158,340])
    b = frame([20,0,8,0,0,0,6,0,16])
    data = pd.concat([a.assign(g="A"), b.assign(g="B")], ignore_index=True).reset_index(names="id")
    common = frame([2242,110,1130,1542,117,1990,668,67,2134]).rename(columns={"u":"A","v":"B"})
    common["id"] = common.index+len(data)
    assert group_difference(data)["status"] == "missing_category"
    r = group_difference(data, common, groups=("A","B"))
    assert r["decision"] == "first_higher" and r["details"]["B"]["missing_categories"] == [1]
    # Independent R integration and direct profile inversion in log-SD coordinates.
    assert r["estimate"] == pytest.approx(1.352703884, abs=1e-5)
    assert r["lower"] == pytest.approx(.841445442, abs=1e-6)
    assert r["upper"] == pytest.approx(1.932863399, abs=1e-6)
    rev = group_difference(data, common)
    assert rev["lower"] == pytest.approx(-r["upper"])
    assert rev["details"]["B"]["missing_categories"] == [1]
    # Opposing extremes inform the link, but the step can escape to -infinity.
    only_extremes = common[common.A.ne(1) & common.B.ne(1)]
    bad = group_difference(data, only_extremes)
    assert bad["status"] == "joint_separation" and bad["decision"] == "withheld"
    assert bad["lower"] is None


def test_count_gate_matches_enumeration_of_pairs():
    from mfrmpy._planning import _eligibility
    p = synthetic(.4, 1., -1.2).ravel()
    eligible = _eligibility(p)
    for n in range(1, 5):
        total = 0.
        for outcomes in product(range(9), repeat=n):
            if (len({v for o in outcomes for v in divmod(o,3)}) == 3 and
                    any(o//3 != o%3 for o in outcomes)):
                total += np.prod(p[list(outcomes)])
        assert eligible(n) == pytest.approx(total, abs=1e-11)


def test_rare_categories_limit_power_and_simulation_includes_holds():
    def plan(budget, **kw):
        return mf.plan_group_contrast(locations=(.4,-.4), sds=(1.,1.), steps=(-5.,-5.),
                                      margin=.1, budget=budget, **kw)
    q = plan(296, replicates=12, seed=7)
    assert q["sizes"] == (74,74) and q["normal_power"] > .8
    assert q["power"] <= q["eligibility"] == pytest.approx(.0902080381)
    r = q["required"]
    assert r["sizes"] == (466,466) and r["eligibility"] >= r["power"] >= .8
    assert plan(r["spent"]-1)["power"] < .8
    for item in (q, r):
        draw = item["simulation"]
        assert sum(draw["statuses"].values()) == 12
        assert draw["successes"] <= draw["returned"]
        assert draw["power"] == draw["successes"]/12
        assert draw["power_interval_95"][0] <= draw["power"] <= draw["power_interval_95"][1]
    assert q["simulation"]["returned"] < 12
    assert plan(296, replicates=12, seed=7) == q
    with pytest.raises(ValueError):
        plan(30, replicates=-1)


def test_asymmetric_planning_cost_against_all_allocations():
    from scipy.special import ndtr, ndtri
    from mfrmpy._planning import _eligibility
    prob = [_eligibility(synthetic(mu,1.,t).ravel()) for mu,t in [(.8,-3),(-.8,.4)]]
    q = mf.plan_group_contrast(locations=(.8,-.8), sds=(1.,1.), steps=(-3.,.4), costs=(2,3),
                               margin=.1, budget=240, target_power=.6)
    a, b = q["variance_per_person"]
    def power(n,m):
        return prob[0](n)*prob[1](m)*ndtr(1.5/np.sqrt(a/n+b/m)-ndtri(.975))
    cost = min(2*n+3*m for n in range(1,121) for m in range(1,81) if power(n,m) >= .6)
    assert cost == q["required"]["spent"]
    assert q["power"] >= .6


def test_limits_are_explicit_and_do_not_switch_estimators():
    # Every C score is fixed, so no conditional variation survives.
    r = panel_gap([[0,None,1],[None,0,1]])
    assert r["status"] == "fixed_total" and r["estimate"] is None
    d = pd.DataFrame([[0,1,1,1,0,0,1],[1,0,0,0,1,1,0]], columns=list("ABCDEFG")).reset_index()
    q = mf.conditional_rater_contrast(d, work="index", difference=("A","B"), rating_max=1,
                                      additional_raters=tuple("CDEFG"))
    assert q["status"] == "conditioning_limit" and q["estimate"] is None
    with pytest.raises(ValueError):
        panel_gap([[0,1]], method="unverified")
    q = panel_gap([[0,1],[1,0]]*10, 2, step_groups={"A":"X","B":"Y"})
    assert q["status"] == "rank_deficient" and q["estimate"] is None


def test_at_margin_and_very_small_budgets():
    q = mf.plan_group_contrast(locations=(.1,0.), sds=(1,1), steps=(.5,.5),
                               margin=.1, budget=4, replicates=4)
    assert q["power"] is q["required"] is None
    assert q["eligibility"] == 0 and q["simulation"]["power"] is None
    assert q["simulation"]["returned"] == 0 and q["simulation"]["coverage_if_returned"] is None


def test_parallel_assumption_refuted_and_distinct_raters_recover_mean():
    a = [741,1547,2015,569,2013,4509,273,1659,6674]
    b = [829,1057,829,1057,2250,3003,829,3003,7143]
    data = _pair_frame(a, b)
    q = group_difference(data, groups=("A", "B"))
    assert q["status"] == "asymmetric_ratings" and q["decision"] == "withheld"
    assert q["symmetry"]["A"]["rejected"] and not q["symmetry"]["B"]["rejected"]
    assert q["symmetry"]["A"]["cells"][0]["forward"] == 1547
    opts = dict(method="rater_profile", assume=False)
    assert group_difference(data, **opts)["status"] == "assumptions_unconfirmed"
    with pytest.raises(ValueError):
        group_difference(data, method="rater_profile", assume_centered_raters=True)
    opts.update(assume_centered_raters=True)
    with pytest.raises(ValueError):
        group_difference(data, data, **opts)
    fit = group_difference(data, groups=("A","B"), **opts)
    # TAM, fixed population residual mean, opposite severities, free SD.
    assert fit["decision"] == "within_margin"
    assert fit["estimate"] == pytest.approx(-.00001368, abs=1e-6)
    assert fit["details"]["A"]["severities"] == pytest.approx([.49988185, -.49988185], abs=1e-6)
    reverse = group_difference(data, **opts)
    assert reverse["lower"] == pytest.approx(-fit["upper"], abs=1e-6)
    swapped = group_difference(data.rename(columns={"u":"v","v":"u"}), groups=("A","B"), **opts)
    assert swapped["lower"] == pytest.approx(fit["lower"], abs=1e-6)
    assert swapped["details"]["A"]["severities"][0] == pytest.approx(-.49988185, abs=1e-6)


def _pair_frame(a, b):
    pairs = np.repeat(list(product(range(3), repeat=2))*2, list(a)+list(b), axis=0)
    df = pd.DataFrame(pairs, columns=["u", "v"]).reset_index(names="id")
    df["g"] = np.repeat(["A", "B"], [sum(a), sum(b)])
    return df


def test_distinct_rater_derivatives_and_integrated_probabilities():
    from mfrmpy._population import _patterns
    v = np.array([1., 1., .5, .5])
    y, jac = _patterns(v)
    x, w = np.polynomial.hermite_e.hermegauss(120)
    def score(u):
        return softmax(np.stack([0*u, u+.5, 2*u]), axis=0)
    expected = (score(x+.5)*(w/w.sum())) @ score(x+1.5).T
    np.testing.assert_allclose(y.reshape(3,3), expected, atol=1e-10)
    for h, column in zip(np.eye(4)*1e-5, jac.T):
        diff = (_patterns(v+h)[0]-_patterns(v-h)[0])/2e-5
        np.testing.assert_allclose(diff, column, atol=1e-9)
    assert np.allclose(_patterns([1,1,.5,0])[0], _patterns(v[:3])[0])


def test_distribution_bounds_cover_opposite_means_and_can_decide():
    a = [5221,1504,564,1505,1533,1582,564,1582,5945]
    data = _pair_frame(a, a[::-1])
    opts = dict(method="bounded", ability_bounds=(-6,6))
    fit = group_difference(data, groups=("A","B"), **opts)
    assert fit["status"] == "bounded_distribution" and fit["decision"] == "withheld"
    assert fit["estimate"] is None and not fit["model_identified"]
    assert fit["lower"] < -.30 < .30 < fit["upper"]
    rev = group_difference(data, severity_bound=.2, **opts)
    assert rev["upper"] == pytest.approx(-fit["lower"]+.2)
    assert rev["lower"] == pytest.approx(-fit["upper"]-.2)
    for bad in (None, (2,-2), (False,3), (0,float("inf"))):
        with pytest.raises(ValueError):
            group_difference(data, method="bounded", ability_bounds=bad)
    with pytest.raises(ValueError):
        group_difference(data, ability_bounds=(-6,6))
    q = np.round(2e4*synthetic(1.,.5,.5)).astype(int).ravel()
    strong = _pair_frame(q,q[::-1])
    out = group_difference(strong, **opts)
    assert out["decision"] == "second_higher" and out["lower"] < -2 < out["upper"]
    impossible = group_difference(strong, method="bounded", ability_bounds=(4,5))
    assert impossible["status"] == "incompatible_bounds"
    assert impossible["decision"] == "withheld"
    few = _pair_frame([0,1,0,1,0,2,0,2,0],[1]*9)
    assert group_difference(few, **opts)["details"]["A"]["status"] == "step_unresolved"


def test_continuous_bounds_contain_interior_probabilities():
    from mfrmpy._population_bounds import _envelope
    edges = np.linspace(-8, 8, 641)
    low, high = _envelope(edges, (-.6, 1.))
    for t, fraction in product([-.6,.2,1.], [0.,.33,1.]):
        x = edges[:-1] + fraction*np.diff(edges)
        p = softmax(np.stack([0*x, x+t, 2*x]), axis=0)
        i, j = np.triu_indices(3)
        cells = p[i]*p[j]*(1+(i!=j))[:,None]
        def interpolate(values):
            return (1-fraction)*values[:,:-1] + fraction*values[:,1:]
        assert (interpolate(low)-1e-13 <= cells).all()
        assert (cells <= interpolate(high)+1e-13).all()


def test_observable_lack_of_fit_and_distribution_sensitivity():
    a = np.array([[4561,4797,2612],[4797,7101,6319],[2612,6319,10882]])
    b = np.array([[7506,5631,2641],[5631,7180,5631],[2641,5631,7506]])
    from mfrmpy._population import fit_groups, _response_fit
    from mfrmpy._population_bounds import population_bounds
    for centered in (False, True):
        q = fit_groups([a,b], .95, centered=centered)
        first, second = (v["response_fit"] for v in q["details"])
        assert first["df"] == (4 if centered else 2)
        assert first["approximate_p"] < 1e-12 and second["approximate_p"] > .99
        assert sum(first["observed"]) == a.sum() == pytest.approx(sum(first["expected"]))
        assert q["upper"] < .4
    assert _response_fit(np.ones((3,3)),np.ones(9)/9,False,False)["approximate_p"] is None
    assert _response_fit(a,a.ravel()/a.sum(),False,True)["approximate_p"] is None
    x,y = population_bounds([a,b],(-6,6),.95)
    assert x["lower"]-y["upper"] < .4 < x["upper"]-y["lower"]
    assert (x["upper"]-y["lower"])-(x["lower"]-y["upper"]) < 1.15


def test_small_binary_exact_tails_direct_indirect_and_separation():
    from scipy.stats import binomtest
    from scipy.special import logit
    for k in range(8):
        direct = [[0,1]]*k + [[1,0]]*(7-k)
        raw = np.full((14,9), np.nan)
        for j,(a,b) in enumerate(direct):
            raw[2*j,[0,j+2]] = a,b
            raw[2*j+1,[1,j+2]] = b,a
        d = pd.DataFrame(raw,columns=list("ABCDEFGHI")).reset_index()
        indirect = mf.conditional_rater_contrast(d, work="index", rating_max=1,
            difference=("A","B"), additional_raters=tuple("CDEFGHI"))
        for fit in (panel_gap(direct), indirect):
            assert fit["interval_method"] == "exact" and fit["support_size"] == 8
            assert [fit["lower"],fit["upper"]] == pytest.approx(logit(binomtest(k,7).proportion_ci()))
            if k in (1,6):
                assert fit["zero_decision_changed"]
            if k in (0,7):
                assert fit["estimate"] is None and fit["status"] == "separation"
    assert panel_gap([[0,1],[1,0]]*2100)["interval_method"] == "exact"
    wide = [[0,2],[2,0]]*1100
    hold = panel_gap(wide,2,method="rater_totals",interval="exact")
    assert hold["status"] == "conditioning_limit" and hold["lower"] is None
    approx = panel_gap(wide,2,method="rater_totals")
    assert approx["interval_method"] == "likelihood_ratio" and approx["exact_unavailable"]
    with pytest.raises(ValueError):
        panel_gap(direct, method="profile", interval="exact")
    with pytest.raises(ValueError):
        panel_gap(direct, interval="other")


def test_pooled_steps_keep_information_without_ties():
    n = 100
    rows = []
    for t,k in ((1,50),(3,90)):
        for j in range(n):
            h = int(j<k)
            name = f"C{t}_{j}"
            rows.extend([{"A":1-h,name:h},{"B":3-t+h,name:t-h}])
    df = pd.DataFrame(rows).reset_index(names="id")
    settings = dict(work="id", difference=("A","B"), rating_max=3,
                    additional_raters=tuple(c for c in df if c.startswith("C")))
    old = mf.conditional_rater_contrast(df, **settings, method="rater_totals")
    assert old["status"] == "fixed_total" and old["alternative_if_ignorable"] == "shared_steps"
    fit = mf.conditional_rater_contrast(df, **settings, method="shared_steps")
    assert fit["support_size"] == 61 and fit["interval_method"] == "exact"
    # Independent noncentral hypergeometric inversion in R.
    assert [fit[k] for k in ("estimate","lower","upper")] == pytest.approx(
        [1.09273962678,.69648502359,1.53277026823], abs=1e-8)
    settings["difference"] = ("B","A")
    reverse = mf.conditional_rater_contrast(df, **settings, method="shared_steps")
    assert reverse["upper"] == pytest.approx(-fit["lower"])


def test_pooled_steps_match_multirater_enumeration_with_ties():
    from mfrmpy._score_support import shared_distribution
    from collections import Counter
    a = [((0,2,3),(2,0,1)),((1,2),(1,1)),((1,3),(0,1))]
    b = [((0,1),(0,2))]
    rows = a+b
    observed = [s for _, scores in rows for s in scores]
    totals = Counter()
    for labels,scores in rows:
        totals.update(dict(zip(labels,scores)))
    choices = [[p for p in product(range(3),repeat=len(labels)) if sum(p)==sum(scores)]
               for labels,scores in rows]
    ref = Counter()
    for case in product(*choices):
        if sum(x.count(1) for x in case) != observed.count(1):
            continue
        counts = Counter()
        for (labels,_),values in zip(rows,case):
            counts.update(dict(zip(labels,values)))
        if all(counts[c]==totals[c] for c in (2,3)):
            ref[counts[1]] += 1
    hits, distribution = shared_distribution(rows,[a,b],2)
    assert len(ref)>1 and ref == distribution and hits == totals[1]
    with pytest.raises(ValueError):
        panel_gap([[1,1]],2,method="shared_steps",step_groups={"A":"x","B":"y"})
    with pytest.raises(ValueError):
        panel_gap([[0,1]],method="shared_steps")


def test_budget_objectives_are_independent_of_target():
    def plan(t):
        return mf.plan_group_contrast(locations=(.5,-.5),sds=(.4,3.),steps=(-6.,.5),
                                      margin=.1,budget=2156,target_power=t)
    a,b = plan(.80),plan(.85)
    assert a["sizes"] == b["sizes"] == (821,257)
    assert a["power"] == b["power"] == pytest.approx(.80004540)
    assert a["minimum_variance"]["sizes"] == (250,828)
    assert a["minimum_variance"]["power"] < .41
    assert a["required"]["spent"] == 2156 and b["required"]["spent"] == 2468


def _calibrated_example(data, **kw):
    args = dict(work="id", group="g", groups=("A", "B"), tasks={"u": (0,.5), "v": (0,.5)},
                assume_calibrated=True, ability_bounds=(-6,6), margin=.1)
    return mf.calibrated_group_contrast(data, **{**args, **kw})


def test_calibrated_discrete_grid_sensitivity_and_same_fit_ranges():
    a = [4561,4797,2612,4797,7101,6319,2612,6319,10882]
    b = [7506,5631,2641,5631,7180,5631,2641,5631,7506]
    data = _pair_frame(a,b)
    q = _calibrated_example(data, support_grids=[np.linspace(-6,6,k) for k in (13,25)])
    assert q["decision"] == "withheld"
    first, second = q["discrete_fits"]
    # Independent convex optimum and equality LP on the observed total distribution.
    for y in [first,second]:
        assert y["all_converged"]
        for g in y["groups"].values():
            for r in g["runs"].values():
                assert sum(r["weights"]) == pytest.approx(1.)
                assert r["gap_per_person"] < 1e-6
    assert first["groups"]["A"]["runs"]["normal"]["mean"] == pytest.approx(.389423,abs=1e-5)
    assert first["groups"]["A"]["deviance"] == pytest.approx(.194106,abs=1e-5)
    for g, limits in [("A",(.33225542,.55563920)),("B",(-.12991909,.12991909))]:
        assert second["groups"][g]["same_fit_mean_range"] == pytest.approx(limits,abs=1e-5)
    assert second["same_fit_difference_range"] == pytest.approx((.20233633,.68555829),abs=2e-5)
    assert q["lower"] < .4 < q["upper"]


def test_unconverged_grid_does_not_replace_robust_interval():
    data = _pair_frame([1,1,1,1,2,2,3,4,18],[4]*9)
    q = _calibrated_example(data, support_grids=[(-3,-1,0,1,3)], maxiter=1)
    assert not q["discrete_fits"][0]["all_converged"]
    assert q["discrete_fits"][0]["same_fit_difference_range"] is None
    rev = _calibrated_example(data.iloc[::-1], groups=("B","A"))
    assert [q["lower"],q["upper"]] == pytest.approx([-rev["upper"],-rev["lower"]])


def test_task_total_kernel_and_equal_response_witness():
    from mfrmpy._calibrated_score import kernel, score_spec
    tasks = ((-2.,.25),(.3,-.8),(1.,.5))
    def probabilities(x):
        p = [softmax([0.,x-b+t,2*(x-b)]) for b,t in tasks]
        return np.convolve(np.convolve(p[0],p[1]),p[2])
    xs = [-6.,-.003,.35,5.]
    np.testing.assert_allclose(kernel(tasks,xs), [probabilities(x) for x in xs],atol=1e-12)
    for eps in (1.,.05):
        core = None if eps == 1 else (-1.,1.,1.)
        spec = score_spec(tasks, ((-6.,6.),core,eps), (4000,5000), .95)
        proof = spec["identification"]["example"]
        def law(xw):
            return sum(w*probabilities(x) for x,w in xw), sum(x*w for x,w in xw)
        p,a = law(proof["first"])
        q,b = law(proof["second"])
        np.testing.assert_allclose(p,q,atol=1e-13)
        assert eps*abs(a-b) == pytest.approx(proof["mean_gap"])
        assert 0 < proof["mean_gap"] <= spec["identification"]["ambiguity_bound"]+1e-8
        assert spec["bias_bound"] <= spec["half_width"]


def test_calibrated_bias_and_variance_cover_off_grid_contamination():
    from mfrmpy._calibrated_score import score_spec
    tasks = tuple((float(x),.5) for x in (-4,-2,0,0,2,4))
    spec = score_spec(tasks, ((-6,6),(-1,1,1.),.05), (50000,50000), .95)
    weights = np.array(spec["score"])
    x,w = np.polynomial.hermite_e.hermegauss(120)
    def law(z):
        p = np.ones(1)
        for b,t in tasks:
            p = np.convolve(p,softmax([0,z-b+t,2*(z-b)]))
        return p
    biases = []
    for mean in (-1.,-.357,.007,.672,1.):
        normal = sum(a*law(z+mean) for a,z in zip(w/w.sum(),x))
        for f, h in product((0,.018,.05),(-6,-2.312,.009,4.104,6)):
            p = (1-f)*normal+f*law(h)
            biases.append(p@weights-((1-f)*mean+f*h))
            assert p@(weights-p@weights)**2 <= spec["variance_bound"]+1e-10
    assert np.ptp(biases) <= spec["bias_bound"]
    assert spec["sampling_bound"] == spec["bernstein_bound"] < spec["hoeffding_bound"]
    assert spec["half_width"] < .07


def test_battery_design_shared_budget_and_outside_model():
    def battery(xs):
        return {str(i): (x,.5) for i,x in enumerate(xs)}
    ref = [(1,0,1)]
    args = dict(designs={"same":battery([0]*6),"span":battery([-4,-2,0,0,2,4])},
                scenarios={"null":(ref,ref),"difference":([(.95,.1052631579,1),(.05,6,0)],ref),
                           "outside":([(.8,0,1),(.2,6,0)],ref)},
                budget=600000, margin=.1, ability_bounds=(-6,6), contamination=.05,
                normal_sd=1., location_bounds=(-1,1), seed=94, replicates=400)
    plan = mf.plan_calibrated_contrast(**args)
    assert plan == mf.plan_calibrated_contrast(**args)
    assert plan["recommended"] == "span"
    same, spread = (plan["designs"][name] for name in ("same","span"))
    assert same["per_group"] == spread["per_group"] == 50000
    assert same["half_width"] > .1 > spread["half_width"]
    assert same["scenarios"]["null"]["power"] == 0.
    assert not spread["scenarios"]["outside"]["in_model"]
    for q in spread["scenarios"].values():
        assert q["correct"]+q["wrong"]+q["withheld"] == 400
        assert 0 <= q["simultaneous_power_lower"] <= q["power"]
    args["scenarios"] = {"outside":([(.5,1,1),(.5,0,1)],ref)}
    assert mf.plan_calibrated_contrast(**args)["recommended"] is None
    for bad in (dict(budget=11),dict(replicates=False),dict(normal_sd=None),
                dict(scenarios={"bad":([(.3,0,1)],ref)})):
        with pytest.raises(ValueError):
            mf.plan_calibrated_contrast(**{**args,**bad})


def test_calibrated_input_and_calibration_confirmation():
    data = _pair_frame([2]*9,[3]*9)
    assert _calibrated_example(data,assume_calibrated=False)["status"] == "assumptions_unconfirmed"
    assert _calibrated_example(data.assign(v=None))["status"] == "incomplete_battery"
    for opts in (dict(tasks={"g":(0,.5)}),dict(tasks={"v":(0,np.inf)}),
                 dict(tasks={}),dict(contamination=.1),dict(support_grids=[(0,1,1)]),
                 dict(groups=("A","A")),dict(ability_bounds=(0,0)),dict(normal_sd=1)):
        with pytest.raises(ValueError):
            _calibrated_example(data,**opts)
    for frame in (data.assign(id=1),data.assign(u=True),data.assign(u=3)):
        with pytest.raises(ValueError):
            _calibrated_example(frame)


def test_calibrated_wide_core_ambiguity_and_solver_recovery(monkeypatch):
    from types import SimpleNamespace
    import mfrmpy._calibrated_score as scoring
    params = tuple((b+.5,.5) for b in range(-5,5))
    model = ((-5.713,5.827),(-1.017,1.183,3.),.75)
    r = scoring.score_spec(params, model, (27000,27000), .95)
    assert r["identification"]["ambiguity_bound"] == pytest.approx(.03007844,abs=1e-5)
    assert r["identification"]["bound_source"] in ("highs","highs-ipm")
    real = scoring.linprog
    calls = []

    def first_fails(cost, **kwargs):
        calls.append(kwargs["method"])
        # Fail both paths only for the auxiliary optimization.
        if kwargs["method"] == "highs" or cost[5] == 0:
            return SimpleNamespace(success=False)
        assert not kwargs["options"]["presolve"]
        return real(cost, **kwargs)

    monkeypatch.setattr(scoring,"linprog",first_fails)
    pair = ((0.,.5),)*2
    x = scoring.score_spec(pair,model,(999,998),.95)
    assert calls == ["highs","highs-ipm"]*2
    assert x["solver"] == "highs-ipm"
    assert x["identification"]["bound_source"] == "score_bias"
    assert x["identification"]["ambiguity_bound"] == x["bias_bound"] <= x["half_width"]
    monkeypatch.setattr(scoring,"linprog",lambda *a, **k: SimpleNamespace(success=False))
    with pytest.raises(ArithmeticError):
        scoring.score_spec(pair,model,(998,998),.95)
    scoring.transform.cache_clear()


def test_calibrated_inverse_shrinks_and_checks_each_group():
    model = dict(tasks={"u": (0., .5)}, location_bounds=(-3.,3.), normal_sd=1., contamination=0., sensitivity_bound=0.)
    lengths = []
    for n in (1000, 10000):
        # Rounded N(0,1) integrated probabilities for b=0, t=.5.
        edge = round(.31557757*9*n)
        counts = [edge,0,0,0,9*n-2*edge,0,0,0,edge]
        data = _pair_frame(counts, counts)
        q = _calibrated_example(data, **model)
        assert q["method"] == "normal_inverse"
        assert q["calibration_check"]["status"] == "single_task"
        assert q["lower"] == pytest.approx(-q["upper"])
        assert q["half_width"] <= q["design_half_width"]
        lengths.append(q["half_width"])
    assert lengths[1] < .1 < lengths[0] and lengths[1] < lengths[0]/3
    # Even identical groups can contradict both absolute location bounds.
    bad = _calibrated_example(data.assign(u=2), **model)
    assert bad["empty_intersection"] and bad["status"] == "model_conflict"
    assert bad["decision"] == "withheld" and bad["lower"] is bad["upper"] is None


def test_calibrated_inverse_agrees_with_independent_integration():
    from scipy.integrate import quad
    from mfrmpy._calibrated_interval import _curve, _expected, _variance_bound
    tasks = ((-4., .5), (2., -2.), (1., 2.))
    for sd in (.05, 1., 5.):
        core = (-6., 5.7, sd)
        nodes = np.array([-6., -2.37, 0., 1.01, 5.7])
        expected = _expected(_curve(tasks, core), core, nodes)
        for m, actual in zip(nodes, expected):
            def moment(z, power):
                law = np.ones(1)
                for b, t in tasks:
                    x = m-b+sd*z
                    law = np.convolve(law, softmax([0., x+t, 2*x]))
                return (law @ (np.arange(7)/3)**power)*np.exp(-z*z/2)/np.sqrt(2*np.pi)
            mu, second = [quad(moment, -11, 11, args=(k,), epsabs=1e-12,
                               epsrel=1e-12)[0] for k in (1, 2)]
            assert abs(mu-actual) < 1e-10
            assert second-mu**2 <= _variance_bound(tasks, core)


def test_calibration_patterns_same_totals_different_evidence():
    data = _pair_frame([100]*9, [100]*9)
    tasks = {"u": (0., 0.), "v": (0., 0.)}
    ok = _calibrated_example(data, tasks=tasks)
    assert ok["status"] == "bounded"
    changed = data.copy()
    changed.loc[(data.g == "A") & (data.u == 2) & (data.v == 0), ["u","v"]] = [0,2]
    bad = _calibrated_example(changed, tasks=tasks)
    assert bad["counts"] == ok["counts"] and bad["status"] == "calibration_conflict"
    assert bad["lower"] is None and bad["decision"] == "withheld"
    assert len(bad["calibration_check"]["tests"]) == 8
    # A displacement of the intermediate category can preserve exchangeability.
    other = _calibrated_example(_pair_frame([0,0,100,0,0,0,100,0,0], [100]*9), tasks=tasks)
    assert other["status"] == "calibration_conflict"


def test_calibrated_robust_interval_intersection_and_conditional_power():
    data = _pair_frame([0,0,0,0,0,0,0,0,10000],[10000]+[0]*8)
    q = _calibrated_example(data, ability_bounds=(-.2,.2))
    assert q["status"] == "model_conflict" and q["lower"] is None
    pop = [(1.,0.,1.)]
    plan = mf.plan_calibrated_contrast(designs={"one":{"u":(0.,.5)}, "pair":{"u":(0.,.5),"v":(.5,.5)}},
        scenarios={"zero":(pop,pop),"outside":([(1.,2.,1.)],pop)}, budget=400000,
        ability_bounds=(-4,4), normal_sd=1., location_bounds=(-1.,1.), contamination=0.,
        margin=.1, replicates=100, seed=4, sensitivity_bound=0.)
    for name,row in plan["designs"].items():
        a,b = row["scenarios"]["zero"], row["scenarios"]["outside"]
        assert b["returned"] == 0 and b["coverage_if_returned"] is None
        assert b["wrong"] == 0 and b["withheld"] == 100
        assert a["power"] > .95 and a["pattern_hold_allowance"] == (0 if name=="one" else .01)
        assert a["simultaneous_power_lower"] <= a["power"]-a["pattern_hold_allowance"]


def test_discrete_mml_ceiling_and_location_invariance():
    from mfrmpy._discrete_mml import sensitivity
    counts = [np.array([0,0,1000000]), np.array([0,1,999999])]
    for shift in (0.,-6.):
        fit, = sensitivity(counts, ("A","B"), ((-6.+shift,-6.),),
                           [(4.+shift,6.+shift)], 1000, .1)
        assert fit["all_converged"] and fit["same_fit_difference_range"] == pytest.approx((2.,2.))
        assert fit["numerical_status"] == "margin_sensitive"
        assert fit["numerical_difference_range"] == pytest.approx((-2.,2.))
    fits = [sensitivity(counts, ("A","B"), ((-6.+s,-6.),),
                        [(4.+s,5.+s,6.+s)], 1000, .1)[0] for s in (0.,-6.)]
    assert fits[0]["numerical_difference_range"] == pytest.approx(fits[1]["numerical_difference_range"])


@pytest.mark.parametrize("columns", [40,41,48])
def test_all_column_pca_stability_is_permutation_invariant(columns):
    from mfrmpy._core.engine import compute_pca_bundle
    from mfrmpy._core.desktop_analysis import saved_pca_hold
    rng = np.random.default_rng(152)
    x = rng.normal(size=(220,columns))
    x[:, -7:] += rng.normal(size=(220,1))*np.array([4,-4,4,-4,4,-4,4])
    if columns==41:
        x[::9,::3] = np.nan
    p, q = [compute_pca_bundle(pd.DataFrame(y)) for y in (x,x[:,::-1])]
    a, b = p["stability"], q["stability"]
    assert a["LOOColumnsEvaluated"] == a["BootstrapColumns"] == columns
    assert a["PCAStabilityStatus"] == b["PCAStabilityStatus"]
    for key in ["FullEV1","LOOEV1Min","LOOEV1Max","BootstrapEV1P05","BootstrapEV1P95"]:
        assert a[key] == pytest.approx(b[key], abs=1.e-8)
    if columns==48:
        rng = np.random.default_rng(20260513)
        independent = [np.linalg.eigvalsh(np.corrcoef(x[rng.integers(len(x), size=len(x))], rowvar=False))[-1]
                       for _ in range(40)]
        np.testing.assert_allclose(np.percentile(independent,[5,95]),[a["BootstrapEV1P05"],a["BootstrapEV1P95"]])
        a.pop("BootstrapColumns")
        assert "all columns" in saved_pca_hold({"diagnostics":{"pca":p}})


def test_inverse_all_two_group_score_sums_and_empty_intersections():
    from mfrmpy._calibrated_interval import interval_design, intervals
    tasks = ((0.,.5),)
    model = ((-6.,6.), (-1.,1.,1.), 0.)
    spec = interval_design(tasks, model, (80,100), .95)
    def hist(n):
        # Only the empirical mean enters. Enumerate every possible sum.
        t = np.arange(2*n+1)
        return np.column_stack([n-t//2-t%2, t%2, t//2])/n
    a,b = hist(80),hist(100)
    lo, hi = intervals(tasks,model,spec,a[:,None,:],b[None,:,:])
    assert lo.shape == hi.shape == (161,201)
    assert lo[0,0] > hi[0,0] and lo[-1,-1] > hi[-1,-1]
    assert lo[80,100] == pytest.approx(-hi[80,100])
    assert np.max(hi-lo) <= 2*spec["half_width"]+1e-10
    for i,j in [(27,96),(65,105),(120,132)]:
        expected = intervals(tasks,model,spec,a[i],b[j])
        np.testing.assert_allclose([lo[i,j],hi[i,j]],expected)


def test_total_distribution_conflict_despite_same_mean_and_calibrated_tasks():
    # One task offers no pairwise check. With known SD, symmetry fixes
    # the mean but does not make a 50/50 mixture of 0 and 2 plausible.
    data = _pair_frame([3000,0,0,0,0,0,3000,0,0],[1000]*9)
    model = dict(tasks={"u":(0.,.5)}, normal_sd=1., contamination=0., location_bounds=(-3.,3.))
    q = _calibrated_example(data, **model)
    assert q["calibration_check"]["status"] == "single_task"
    assert "A" in q["total_conflicts"] and not q["empty_intersection"]
    assert q["status"] == "model_conflict" and q["decision"] == "withheld"
    z = [(1.,0.,1.)]
    plan = mf.plan_calibrated_contrast(designs={"one":model.pop("tasks")},
        scenarios={"ok":(z,z),"wrong_sd":([(1.,0.,3.)],z)}, ability_bounds=(-6,6),
        margin=.1,budget=200000,replicates=100,seed=101,**model)
    rows = plan["designs"]["one"]["scenarios"]
    assert rows["ok"]["total_conflicts"] == 0
    assert not rows["wrong_sd"]["in_model"] and rows["wrong_sd"]["total_conflicts"] == 100
    assert rows["wrong_sd"]["returned"] == 0 and rows["wrong_sd"]["coverage_if_returned"] is None
    assert rows["wrong_sd"]["coverage_before_screening"] > .95


def test_cumulative_screen_accepts_feasible_between_node_mixtures():
    from mfrmpy._calibration_check import incompatible_totals
    from mfrmpy._calibrated_score import kernel
    from scipy.special import roots_hermitenorm
    z, w = roots_hermitenorm(101)
    tasks = ((-1.,.5), (.4,-.3), (2.,2.))
    model = ((-6.,6.), (-1.002,.919,.8), .05)
    values = []
    for x in (-1.002, -.997, .071, .919):
        p = w @ kernel(tasks, x+.8*z)/w.sum()
        values.extend([p,.95*p+.05*kernel(tasks, [6.])[0],.95*p+.05*kernel(tasks, [-6.])[0]])
    assert not incompatible_totals(tasks, model, np.array(values), 10**12).any()
