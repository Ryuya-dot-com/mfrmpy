import numpy as np
import pandas as pd
import pytest

from mfrmpy import RatingDesign, compare_assumptions


def design():
    index = pd.MultiIndex.from_product([["Task"], [1, 2, 3]], names=["item", "score"])
    a = pd.DataFrame({"one": [0., -1., -1.], "two": [0., 0., -1.]}, index=index)
    q = pd.DataFrame({"ability": [1.]}, index=pd.Index(["Task"], name="item"))
    return RatingDesign(q_matrix=q, a_matrix=a)


def model(rows, **kwargs):
    return design().rater_model(rows, person="work", rater="judge", score="score", **kwargs)


def ratings():
    # A links R1 and R3 indirectly via R2; B links them directly.
    data = pd.DataFrame([("A", "1", "R1", 2), ("A", "1", "R2", 1), ("A", "2", "R2", 3),
                         ("A", "2", "R3", 1), ("B", "1", "R1", 2), ("B", "1", "R3", 2),
                         ("B", "2", "R3", 1)], columns=["school", "work", "judge", "score"])
    data["item"] = "Task"
    data.index = [0] * len(data)
    return data


def test_nested_work_and_contrast_orientation_with_duplicate_row_labels():
    rows = ratings()
    kwargs = dict(units={"ability": ("school", "work")}, group="school")
    m = model(rows, **kwargs)
    c = m.contrast(("R3", "R1"), group_difference=("B", "A"))
    assert c.report()["estimable"] is True
    np.testing.assert_equal(c.direct_rows(), [4, 5])
    # A3-A1 = 1, B3-B1 = 4
    severity = {("A", "R3"): 2, ("A", "R1"): 1, ("B", "R3"): 3, ("B", "R1"): -1}
    assert c.evaluate(np.array([severity.get(cell, 0) for cell in m.raters])) == 3
    rows.iloc[5, rows.columns.get_loc("score")] = np.nan
    c = model(rows, **kwargs).contrast(("R3", "R1"), group_difference=("B", "A"))
    assert c.report()["location_support"] == "assumption_dependent"
    assert c.report()["n_ratings"] == 6 and len(c.direct_rows()) == 0
    # Treating ID 1 as the same work across schools changes the model and support.
    c = model(rows, units={"ability": "work"}, group="school").contrast(
        ("R1", "R3"), group_difference=("A", "B"))
    assert c.report()["estimable"] is True


def test_structural_support_with_aliased_rater_column_in_a():
    rows = ratings()
    index = pd.MultiIndex.from_product([["Task"], ["R1", "R2", "R3"], [1, 2, 3]],
                                       names=["item", "judge", "score"])
    a = pd.DataFrame({"extra": [-(k-1)*(r == "R3") for _, r, k in index]}, index=index)
    q = pd.DataFrame({"ability": [1.]}, index=pd.Index(["Task"], name="item"))
    d = RatingDesign(q_matrix=q, a_matrix=a)
    kw = dict(person="work", rater="judge", score="score", units={"ability": ("school", "work")})
    assert d.rater_model(rows, **kw).contrast(("R3", "R1")).report()["estimable"] is False
    assert d.rater_model(rows, fixed={"extra": .3}, **kw).contrast(("R3", "R1")).report()["estimable"] is True
    with pytest.raises(ValueError, match="every Q dimension"):
        d.rater_model(rows, **{**kw, "units": {}})
    with pytest.raises(ValueError, match="observed ratings"):
        d.rater_model(rows, **kw).contrast(("absent", "R1"))


def test_optional_pymc_named_model_likelihood_and_saved_contrast(tmp_path):
    pm = pytest.importorskip("pymc", minversion="6.4")
    import pytensor.tensor as pt
    import xarray as xr

    rows = ratings().sample(frac=1, random_state=7)
    m = model(rows, group="school", units={"ability": ("school", "work")}, fixed={"two": .75})
    cells = {c: i * .2 for i, c in enumerate(m.raters)}
    abilities = {u: i * .3 for i, u in enumerate(m.unit_levels["ability"])}
    severity = np.array(list(cells.values()))
    scale = 1 + severity
    logits = m.pymc_logits(effects={"ability": list(abilities.values())}, severity=severity,
                           coefficients=[-.25], log_scale=np.log(scale))
    expected = []
    for g, w, r in rows[["school", "work", "judge"]].itertuples(index=False, name=None):
        delta = abilities[g, w] - cells[g, r]
        expected.append(np.array([0, delta + .25, 2*delta - .5]) / (1+cells[g, r]))
    np.testing.assert_allclose(logits.eval(), expected, atol=1e-14)
    with pm.Model(name="rubric") as graph:
        m.pymc_model(model=graph, effects={"ability": list(abilities.values())}, severity=severity,
                     coefficients=pt.as_tensor_variable([-.25]))
        prior = pm.sample_prior_predictive(draws=2, random_seed=123, var_names=["rubric::rater_severity"])
    # Deterministic test draws with known ordered cells; no MCMC required.
    trace = xr.DataTree.from_dict({"posterior": prior.prior.to_dataset(),
                                   "constant_data": prior.constant_data.to_dataset()})
    # SciPy ships with mfrmpy and can store each xarray group as a NetCDF file.
    groups = {}
    for name, node in trace.children.items():
        path = tmp_path / f"{name}.nc"
        node.to_dataset().drop_attrs().to_netcdf(path, engine="scipy")
        groups[name] = xr.load_dataset(path, engine="scipy")
    restored = xr.DataTree.from_dict(groups)
    c = m.contrast(("R3", "R1"), group_difference=("B", "A"))
    result = c.report(restored)
    assert result["estimable"] and result["low95"] == result["high95"] == c.evaluate(severity)
    summary = compare_assumptions(rows, {"named": m}, target="severity_difference", difference=("R3", "R1"),
                                  group_difference=("B", "A"), traces={"named": restored})["summary"]
    assert summary.iloc[0]["mean"] == result["mean"] and summary.iloc[0].posterior_source == "trace"
    other = model(rows, group="school", units={"ability": "work"}, fixed={"two": .75})
    with pytest.raises(ValueError, match="this observed rating design"):
        other.contrast(("R3", "R1"), group_difference=("B", "A")).report(restored)


def test_group_scale_separates_population_and_finite_location_and_severity():
    rows = ratings()
    kwargs = dict(group="school", units={"ability": ("school", "work")})
    m = model(rows, **kwargs)

    def targets(scale):
        return scale.report("B", difference=("R3", "R1")).set_index("target")

    base = targets(m.group_scale(reference="A"))
    assert base.at["population_mean_difference", "support"] == "unlinked"
    assert base.at["relative_severity_difference", "support"] == "observed"
    linked = targets(m.group_scale(reference="A", invariant_raters=["R1"]))
    assert linked.at["population_mean_difference", "support"] == "linked"
    assert linked.at["population_mean_difference", "finite_unit_mean_estimable"]
    assert linked.at["variance_ratio", "support"] == "distribution_parameter"
    both = targets(m.group_scale(reference="A", invariant_raters=["R3", "R1"]))
    assert both.at["relative_severity_difference", "support"] == "fixed_by_invariance"

    # Remove B's bridge. The group distribution links through R1, but B's
    # R3-only works can still shift along with that rater when levels are free.
    cut = targets(model(rows.iloc[[0, 1, 2, 3, 4, 6]], **kwargs).group_scale(reference="A", invariant_raters=["R1"]))
    assert cut.at["population_mean_difference", "support"] == "linked"
    assert not cut.at["population_mean_difference", "finite_unit_mean_estimable"]
    assert cut.at["relative_severity_difference", "support"] == "assumption_dependent"
    with pytest.raises(ValueError, match="at least two groups"):
        m.group_scale(reference="B", invariant_raters=["R2"])
    with pytest.raises(ValueError, match="exactly one group"):
        model(rows, group="school", units={"ability": "work"}).group_scale(reference="B")


def test_group_location_intercepts_and_unit_changes():
    rows = pd.concat([ratings(), ratings().assign(school="C")], ignore_index=True)
    index = pd.MultiIndex.from_product([["Task"], ["A", "B", "C"], [1, 2, 3]], names=["item", "school", "score"])
    q = pd.DataFrame({"ability": [1.e-12]}, index=pd.Index(["Task"], name="item"))
    a = pd.DataFrame({"step": [-(k == 3) for _, _, k in index],
                      "C_location": [-(k-1)*(g == "C") for _, g, k in index]}, index=index)
    design = RatingDesign(q_matrix=q, a_matrix=a)
    kwargs = dict(person="work", score="score", rater="judge", group="school", units={"ability": ("school","work")})
    m = design.rater_model(rows.sample(frac=1, random_state=12), **kwargs)
    scale = m.group_scale(reference="B", invariant_raters=["R1"])
    assert scale.report("A").iloc[0].support == "linked"
    assert scale.report("C").iloc[0].support == "unlinked"
    fixed = design.rater_model(rows, fixed={"C_location": 0}, **kwargs)
    assert fixed.group_scale(reference="B", invariant_raters=["R1"]).report("C").iloc[0].support == "linked"


def test_group_scale_pymc_likelihood_and_trace_identity():
    pm = pytest.importorskip("pymc", minversion="6.4")
    import xarray as xr
    from scipy.special import logsumexp

    rows = ratings()
    m = model(rows, group="school", units={"ability": ("school", "work")})
    scale = m.group_scale(reference="B", invariant_raters=["R1"], origin="reference")
    graph = scale.pymc_model()
    point = graph.initial_point()
    # Free severity order follows observed cells, pooling the second R1 with the first.
    r = {("A", "R1"): .5, ("B", "R1"): .5, ("A", "R2"): -.2, ("A", "R3"): 1., ("B", "R3"): .8}
    point.update(free_population_mean=np.array([.7]), population_sd_log__=np.log([.65, 1.4]),
                 unit_z=np.array([-.8, .2, .9, -.4]), severity_parameter=np.array([.5, -.2, 1., .8]),
                 rating_coefficient=np.array([-.3, .6]))
    expected = []
    for row in rows.itertuples():
        unit = m.unit_levels["ability"].index((row.school, row.work))
        mu, sd = (.7, 1.4) if row.school == "A" else (0., .65)
        delta = mu + sd*point["unit_z"][unit] - r[row.school, row.judge]
        logits = np.array([0., delta+.3, 2*delta-.3])
        expected.append(logits[row.score-1] - logsumexp(logits))
    observed, = graph.compile_logp(vars=[graph["rating"]], sum=False)(point)
    np.testing.assert_allclose(observed, expected, atol=1e-12, rtol=0)
    with graph:
        samples = pm.sample_prior_predictive(draws=4, random_seed=32)
    trace = xr.DataTree.from_dict({"posterior": samples.prior.to_dataset(),
                                   "constant_data": samples.constant_data.to_dataset()})
    report = scale.report("A", difference=("R3","R1"), trace=trace).set_index("target")
    target = dict(target="severity_difference", difference=("R3","R1"), group_difference=("A","B"))
    summary = compare_assumptions(rows, {"R1": scale}, **target, traces={"R1": trace})["summary"]
    assert summary.loc[0, "mean"] == report.at["relative_severity_difference", "mean"]
    with pytest.raises(ValueError, match="fitted GroupScale"):
        m.contrast(("R3", "R1"), group_difference=("A", "B")).report(trace)
    with pytest.raises(ValueError, match="fitted GroupScale"):
        compare_assumptions(rows, {"wrong": m}, **target, traces={"wrong": trace})
    sd = trace.posterior["population_sd"]
    log_ratio = 2 * np.log(sd.sel(population_group="A") / sd.sel(population_group="B"))
    assert pd.isna(report.at["variance_ratio", "mean"])
    np.testing.assert_allclose(report.at["variance_ratio", "median"], np.exp(np.median(log_ratio)))
    args = dict(target="variance_ratio", group_difference=("A", "B"))
    scenarios = {"R1": scale}
    ratios = compare_assumptions(rows, scenarios, **args, traces={"R1": trace})["summary"]
    assert ratios.loc[0, "median_change"] == 0 and pd.isna(ratios.loc[0, "mean_change"])
    from io import StringIO
    saved = pd.read_csv(StringIO(ratios.to_csv(index=False)))
    restored = compare_assumptions(rows, scenarios, **args, saved=saved)["summary"]
    np.testing.assert_allclose(restored["median"], ratios["median"])
    with pytest.raises(ValueError, match="undefined"):
        compare_assumptions(rows, scenarios, **args, saved=saved.assign(mean=10.))
    with pytest.raises(ValueError, match="quantiles"):
        compare_assumptions(rows, scenarios, **args, saved=saved.assign(median=0.))
    with pytest.raises(ValueError, match="scale specification"):
        m.group_scale(reference="B", invariant_raters=["R3"]).report("A", trace=trace)


@pytest.mark.parametrize("boolean", [True, np.bool_(False)])
def test_boolean_scores_cannot_match_equal_integer_categories(boolean):
    q = pd.DataFrame({"ability": [1.]}, index=pd.Index(["Task"], name="item"))
    index = pd.MultiIndex.from_product([q.index, [0, 1]], names=["item", "score"])
    d = RatingDesign(q_matrix=q, a_matrix=pd.DataFrame({"step": [0., 1.]}, index=index))
    value = int(boolean)
    rows = pd.DataFrame(dict(work=["a"] * 3, item=["Task"] * 3, judge=["X", "Y", "X"],
                             score=[value, value, 1-value]))
    m = d.rater_model(rows, person="work", rater="judge", score="score", units={"ability": "work"})
    for scores in ([boolean, value, 1-value], [value, boolean, 1-value]):
        bad = rows.assign(score=pd.Series(scores, dtype=object))
        with pytest.raises(ValueError, match="declared category"):
            d.event_inputs(bad, person="work", score="score")
        with pytest.raises(ValueError, match="declared category"):
            compare_assumptions(bad, {"bound": m}, target="severity_difference", difference=("X", "Y"))


def test_group_scale_uses_only_rated_people_on_a_shared_role_axis():
    rows = pd.DataFrame(dict(work=["b", "a", "b", "a"], judge=["judge_only", "b", "b", "judge_only"],
                             school=["B", "A", "B", "A"], item=["Task"] * 4, score=[1, 3, 2, 1]))
    kw = dict(group="school", units={"ability": "work"})
    separate = model(rows, **kw).group_scale(reference="A", invariant_raters=["b"])
    bound = model(rows, shared_ids=[("judge", "work")], **kw)
    assert bound.unit_levels["ability"] == ("judge_only", "b", "a")
    shared = bound.group_scale(reference="A", invariant_raters=["b"])
    pd.testing.assert_frame_equal(shared.report("B"), separate.report("B"))
    assert shared.report("B").iloc[0].finite_unit_mean_estimable
    with pytest.raises(ValueError, match="exactly one group"):
        model(rows.assign(work="same"), shared_ids=[("judge", "work")], **kw).group_scale(reference="A")


def test_group_scale_shared_axis_pymc_likelihood():
    pytest.importorskip("pymc", minversion="6.4")
    from scipy.special import logsumexp

    rows = pd.DataFrame(dict(work=["b", "a"], judge=["judge_only", "b"],
                             school=["B", "A"], item=["Task"] * 2, score=[1, 3]))
    bound = model(rows, group="school", units={"ability": "work"}, shared_ids=[("judge", "work")])
    graph = bound.group_scale(reference="A", origin="reference").pymc_model()
    point = graph.initial_point()
    assert point["unit_z"].shape == (2,)
    point.update(free_population_mean=np.array([.7]), population_sd_log__=np.log([.5, 1.2]),
                 unit_z=np.array([.25, -.4]))
    abilities = np.array([.7 + 1.2 * .25, .5 * -.4])
    logits = abilities[:, None] * np.arange(3)
    observed, = graph.compile_logp(vars=[graph["rating"]], sum=False)(point)
    np.testing.assert_allclose(observed, logits[[0, 1], [0, 2]] - logsumexp(logits, axis=1))


def test_sensitivity_matches_source_positions_and_rejects_changed_ratings():
    # Duplicate index labels, an excluded row, and a genuine repeated rating.
    rows = pd.concat([ratings().iloc[[0]].assign(score=np.nan), ratings(), ratings().iloc[[5]]])
    shuffled = rows.iloc[::-1].reset_index(drop=True)
    kw = dict(group="school", units={"ability": ("school", "work")})
    scenarios = {"first": model(shuffled, **kw), "second": model(rows, **kw)}
    target = dict(target="severity_difference", difference=("R3", "R1"), group_difference=("B", "A"))
    result = compare_assumptions(rows, scenarios, **target)
    table = result["summary"]
    assert table.n_ratings.tolist() == [8, 8]
    assert table.n_direct_ratings.tolist() == [3, 3]
    assert table["mean_change"].isna().all() and not table.support_changed.any()
    for _, refs in result["ratings"].groupby("scenario"):
        assert sorted(refs.row_position) == list(range(1, 9))
        assert sorted(refs.loc[refs.direct_match, "row_position"]) == [5, 6, 8]
    for col, value in [("score", 3), ("work", "other"), ("work", 1)]:
        changed = rows.copy()
        changed[col] = changed[col].astype(object)
        changed.iloc[1, changed.columns.get_loc(col)] = value
        with pytest.raises(ValueError, match="same observed ratings"):
            compare_assumptions(changed, scenarios, **target)
    with pytest.raises(ValueError, match="same observed ratings"):
        compare_assumptions(rows.iloc[:-1], scenarios, **target)

    # A changed speaker label can leave the likelihood identical when ability is per script.
    rows = rows.assign(script="shared")
    def by_script(data):
        return model(data, units={"ability": "script"}, group="school")
    saved = compare_assumptions(rows, {"script": by_script(rows)}, **target)["summary"]
    renamed = rows.assign(work="another speaker")
    with pytest.raises(ValueError, match="different scenario"):
        compare_assumptions(renamed, {"script": by_script(renamed)}, **target, saved=saved)


def test_sensitivity_matches_population_metric_and_saved_target(tmp_path):
    rows = ratings()
    kw = dict(group="school", units={"ability": ("school", "work")})
    m = model(rows, **kw)
    r1 = m.group_scale(reference="A", invariant_raters=["R1"])
    free = m.group_scale(reference="A")
    scenarios = {"R1": r1, "free": free}
    target = dict(target="population_mean_difference", group_difference=("B", "A"))
    audit = compare_assumptions(rows, scenarios, baseline="R1", **target)["summary"]
    assert audit.support.tolist() == ["linked", "unlinked"]
    assert audit.support_changed.tolist() == [False, True]
    assert audit.finite_unit_mean_estimable.tolist() == [True, False]
    assert audit.n_direct_ratings.isna().all()
    saved = audit.assign(mean=[.75, .25], low95=[-.1, -.4], high95=[1.1, 1.], width95=[1.2, 1.4])
    path = tmp_path / "saved.csv"
    saved.to_csv(path, index=False)
    restored = compare_assumptions(rows, scenarios, baseline="free", **target, saved=pd.read_csv(path))["summary"]
    np.testing.assert_allclose(restored.mean_change, [.5, 0.])
    assert restored.support_changed.tolist() == [True, False]
    with pytest.raises(ValueError, match="different scenario"):
        compare_assumptions(rows, scenarios, target="variance_ratio", group_difference=("B", "A"), saved=saved)
    with pytest.raises(ValueError, match="different scenario"):
        compare_assumptions(rows, {"R1": free, "free": r1}, **target, saved=saved)
    with pytest.raises(ValueError, match="limits and width"):
        compare_assumptions(rows, scenarios, **target, saved=saved.assign(width95=0))
    q = pd.DataFrame({"ability": [2.]}, index=pd.Index(["Task"], name="item"))
    a = pd.DataFrame({"one": [0., -1., -1.]},
                     index=pd.MultiIndex.from_product([["Task"], [1, 2, 3]], names=["item", "score"]))
    other = RatingDesign(q_matrix=q, a_matrix=a).rater_model(rows, person="work", score="score", rater="judge", **kw)
    with pytest.raises(ValueError, match="target measurement units"):
        compare_assumptions(rows, {"original": r1, "rescaled": other.group_scale(reference="A")}, **target)


def test_pymc_workflow_prior_and_diagnostic_hold(monkeypatch, tmp_path):
    from pathlib import Path

    pytest.importorskip("pymc", minversion="6.4")
    pytest.importorskip("arviz_stats", minversion="1.3")
    import xarray as xr

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples" / "peer_pymc"))
    import workflow as wf

    monkeypatch.setattr(wf, "PRIOR_DRAWS", 8)
    monkeypatch.setattr(wf, "PRIORS", {"baseline": 1.})
    root = tmp_path / "check"
    checks, posterior = wf.run("prior", root)
    assert posterior is None and len(checks) == 10
    assert not (root / "baseline" / "posterior.nc").exists()
    wf.check_inventory(root, "prior")
    with pytest.raises(FileExistsError):
        wf.run("prior", root)

    rng = np.random.default_rng(24)
    dims = ("chain", "draw")
    posterior = xr.Dataset({"gap": (dims, rng.normal(size=(4, 1000)))})
    stats = xr.Dataset({"energy": (dims, rng.normal(size=(4, 1000))),
                        "diverging": (dims, np.zeros((4, 1000), dtype=bool)),
                        "reached_max_treedepth": (dims, np.zeros((4, 1000), dtype=bool))})
    stats["diverging"][0, 0] = True
    trace = xr.DataTree.from_dict({"posterior": posterior, "sample_stats": stats})
    assert "divergences" in wf.diagnostics(trace)["hold"]


def test_symbolic_scales_and_unmarked_draws_cannot_certify_location():
    pm = pytest.importorskip("pymc", minversion="6.4")
    import pytensor.tensor as pt
    import xarray as xr

    rows = ratings()
    m = model(rows, units={"ability": "work"})
    cc = m.contrast(("R3", "R1"))
    assert cc.report()["estimable"]
    with pm.Model() as model_graph:
        log_scale = pm.Normal("log_scale", shape=len(m.raters))
        m.pymc_model(model=model_graph, log_scale=log_scale - pt.mean(log_scale))
        prior = pm.sample_prior_predictive(draws=3, random_seed=13)
    def trace(data):
        return xr.DataTree.from_dict({"posterior": prior.prior.to_dataset(), "constant_data": data})
    info = prior.constant_data.to_dataset()
    for metadata in [info, info.drop_vars("rating_scale_spec")]:
        draws = trace(metadata)
        report = cc.report(draws)
        assert report["fixed_scale_support"] == "observed" and report["estimable"] is None
        assert report["location_support"] == "scale_unverified"
        assert report["scale_spec"] == ("stochastic" if metadata is info else "legacy")
        args = dict(target="severity_difference", difference=("R3", "R1"))
        saved = compare_assumptions(rows, {"one": m}, **args, traces={"one": draws})["summary"]
        restored = compare_assumptions(rows, {"one": m}, **args, saved=saved)["summary"]
        assert saved.loc[0, "support"] == restored.loc[0, "support"] == "scale_unverified"
        assert saved.loc[0, "mean"] == restored.loc[0, "mean"]
    fixed = m.pymc_model(log_scale=np.arange(len(m.raters)) / 10)
    assert bytes(fixed["rating_scale_spec"].get_value().tolist()).startswith(b"fixed-")

    common = m.pymc_model(log_scale=np.full(len(m.raters), .3))
    assert bytes(common["rating_scale_spec"].get_value().tolist()).startswith(b"common-")
    with pm.Model() as custom:
        m.pymc_model(model=custom, log_scale=pm.Data("external_scale", np.ones(len(m.raters))))
    assert bytes(custom["rating_scale_spec"].get_value().tolist()) == b"external"


@pytest.mark.parametrize("loading,origin", [(2., "free"), (1., "centered")])
def test_population_origin_follows_design_not_report_reference(loading, origin):
    pytest.importorskip("pymc", minversion="6.4")
    items = ["i","j"]
    index = pd.MultiIndex.from_product([items,[0,1]], names=["item","score"])
    a = pd.DataFrame({"i1":[0,-1,0,0], "i2":[0,0,0,-1]}, index=index)
    q = pd.DataFrame({"ability":[1.,loading]}, index=pd.Index(items,name="item"))
    rows = pd.DataFrame([(g,str(i),item,"r",y) for g in ("A","B")
                         for i,pair in enumerate([(0,0),(1,0),(0,1),(1,1)])
                         for item,y in zip(items,pair)], columns=["g","id","item","r","y"])
    fitted = RatingDesign(q_matrix=q,a_matrix=a).rater_model(rows,person="id",score="y",rater="r",
                group="g",units={"ability":("g","id")},fixed={"i1":0., "i2":0.})
    with pytest.raises(ValueError, match="origin"):
        fitted.group_scale(reference="A",origin="unknown")
    def logp(ref):
        scale = fitted.group_scale(reference=ref,invariant_raters=["r"])
        old = fitted.group_scale(reference=ref,invariant_raters=["r"],origin="reference")
        assert scale.origin == origin and not np.array_equal(old._id, scale._id)
        assert scale.report(scale.groups[1]).iloc[0].origin == origin
        graph = scale.pymc_model()
        point = graph.initial_point()
        loc = {"A":.3,"B":.7}
        point.update(free_population_mean=np.array([loc[g] for g in scale.groups]),
                     population_sd_log__=np.zeros(2),unit_z=np.zeros(8),severity_parameter=np.array([.2]))
        values, = graph.compile_logp(vars=[graph["rating"]],sum=False)(point)
        mu = rows.g.map(loc).to_numpy()-(.5 if loading==1 else 0.)
        eta = mu*rows.item.map({"i":1.,"j":loading}).to_numpy()-.2
        np.testing.assert_allclose(values,rows.y.to_numpy()*eta-np.logaddexp(0.,eta),atol=1e-12)
        return graph.compile_logp()(point)
    assert logp("A") == pytest.approx(logp("B"), abs=1.e-10)


def test_bayesian_facet_likelihood_uses_one_shared_latent_rating():
    pytest.importorskip("pymc", minversion="6.4")
    from mfrmpy._core import bayes_facets as b
    frame = pd.DataFrame(dict(person="P",work="W",Rater=["A","B"],y=[1,3]))
    opts = dict(person_col="person",facet_cols=["Rater"],score_col="y",rating_min=0,rating_max=3)
    plan = b._prepare(frame,opts,["Rater"],dict(performance="work",spread="rater"),None,None,None,None)
    graph = b._graph(plan)
    point = graph.initial_point()
    point.update(z0=np.array([0.]),z1=np.array([.35,-.35]),sd1_log__=np.array(0.),
                 steps=np.array([-1.,0.,1.]),log_noise=np.log([.8,.55]))
    latent = np.exp([0.,1.,1.,0.])
    latent /= latent.sum()
    def emission(v,s):
        p = np.exp(-.5*((np.arange(4)-v)/s)**2)
        return p/p.sum()
    expected = sum(p*emission(k-.35,.8)[1]*emission(k+.35,.55)[3] for k,p in enumerate(latent))
    assert np.exp(graph.compile_logp(vars=graph.potentials)(point)) == pytest.approx(expected,abs=1.e-12)


def test_facet_sampler_scopes_strict_arithmetic_even_on_error(monkeypatch):
    pm = pytest.importorskip("pymc", minversion="6.4")
    import pytensor
    from mfrmpy._core import bayes_facets as b
    from contextlib import nullcontext

    def stop(**kw):
        assert not pytensor.config.numba__fastmath and pytensor.config.floatX == "float64"
        raise RuntimeError("test sampler stop")

    monkeypatch.setattr(pm, "sample", stop)
    monkeypatch.setattr(b, "_graph", lambda plan: nullcontext())
    with pytensor.config.change_flags(numba__fastmath=True):
        with pytest.raises(RuntimeError, match="test sampler stop"):
            b._sample({"settings":{"control":b._settings(None)}})
        assert pytensor.config.numba__fastmath
