"""Contrasts, posterior shifts and assignment sensitivity in public reports."""
from itertools import product

import numpy as np
import pandas as pd
import pytest

import mfrmpy as mf


@pytest.mark.parametrize("shared", [False, True])
def test_linked_ordinal_singletons_do_not_establish_mean_order(shared):
    q = pd.DataFrame({"ability": [1.]}, index=pd.Index(["I"], name="item"))
    index = pd.MultiIndex.from_product([["I"], ["A", "B"], [0, 1, 2]], names=["item", "group", "score"])
    a = pd.DataFrame(dict(tA=[0, 1, 0, 0, 0, 0], tB=[0, 0, 0, 0, 1, 0]), index=index)
    if shared:
        a = a.sum(axis=1).to_frame("common")
    data = pd.DataFrame([(g, f"{g}{i}", "I", "C", s) for g in "AB"
                         for i, s in enumerate([0, 1, 2]*5)], columns=["group", "work", "item", "judge", "score"])
    design = mf.RatingDesign(q_matrix=q, a_matrix=a)

    def scale(frame):
        m = design.rater_model(frame, person="work", rater="judge", group="group", score="score",
                               units={"ability": ("group", "work")})
        return m.group_scale(reference="A", invariant_raters=["C"])

    one = scale(data)
    row = one.report("B").iloc[0]
    assert row.location_support == "linked" and row.finite_unit_mean_estimable
    assert row.support == "distribution_unverified" and not row.global_order_verified
    opts = dict(target="population_mean_difference", group_difference=("B", "A"))
    summary = mf.compare_assumptions(data, {"one": one}, **opts)["summary"]
    assert summary.iloc[0].support == row.support
    assert summary.iloc[0].marginal_support == "unverified"
    two = scale(pd.concat([data, data.assign(judge="D")], ignore_index=True))
    assert two.report("B").iloc[0].marginal_support == "local_only"
    three = pd.concat([data.assign(judge=j) for j in "CDE"], ignore_index=True)
    for frame in (three, three.sample(frac=1., random_state=37)):
        assert scale(frame).report("B").iloc[0].marginal_support == "local_only"


def test_joint_measure_precision_on_a_sparse_chain(tmp_path):
    d = pd.DataFrame([(f"{pair}{i}", r, y) for pair, n, k in [("AB", 100, 50), ("CD", 100, 50), ("BC", 4, 3)]
                      for i in range(n) for r, y in zip(pair, [int(i >= k), int(i < k)])], columns=list("prs"))
    req = dict(facet="r", contrasts={"Bcenter": dict(A=-.25, B=.75, C=-.25, D=-.25)})
    a = mf.fit(d, person="p", facets=["r"], score="s", rating_min=0, rating_max=1, method="JMLE",
               outputs="measures", interval_requests=[req], reltol=1.e-11)
    a.save(tmp_path/"chain.mfrm")
    for fit in (a, mf.load_project(tmp_path/"chain.mfrm")):
        table = fit.tables("measures")[0][1]
        b = table[(table.Facet == "r") & (table.Level == "B")].iloc[0]
        joint = fit.tables("intervals")[0][1].iloc[0]
        assert b.ModelSE == pytest.approx(np.sqrt(.01 + 2/3), abs=.0006)
        assert b.ConditionalSE == pytest.approx(1/np.sqrt(25.75), abs=.0006)
        assert b.Lower == pytest.approx(joint.Lower, abs=.0006)
        assert b.Lower < 0 < b.Upper and not b.SupportsFormalInference


def test_marginal_bias_preserves_null_and_detects_interaction(tmp_path):
    def fit(pairs):
        rows = [(f"{i}-{j}", r, t, 1 + y)
                for i, (tasks, counts) in enumerate(pairs)
                for j, ys in enumerate(np.repeat([[0, 0], [0, 1], [1, 0], [1, 1]], counts, axis=0))
                for r, t, y in zip("AB", tasks, ys)]
        return mf.fit(pd.DataFrame(rows, columns=list("pris")), person="p",
                      facets=["r", "i"], score="s", rating_min=1, rating_max=2,
                      method="MML", population_prior_sd=2., quad_points=101, outputs="measures",
                      bias_requests=[dict(facet_a="r", facet_b="i")])
    a = fit([("XY", [193, 505, 9, 193]), ("YX", [193, 505, 9, 193])])
    a.save(tmp_path/"bias.mfrm")
    for analysis in (a, mf.load_project(tmp_path/"bias.mfrm")):
        cells = analysis.tables("bias")[0][1]
        assert len(cells) == 4 and cells.Use.eq("screening_only").all()
        assert max(abs(cells.ObsScore-cells.ExpScore)) < .01
        assert max(abs(cells.BiasSize)) < .001
    alt = fit([("XX", [10, 50, 5, 10]), ("YY", [10, 5, 50, 10]),
               ("XY", [10, 10, 10, 10]), ("YX", [10, 10, 10, 10])])
    cells = alt.tables("bias")[0][1].set_index(["Level A", "Level B"])
    assert cells.at[("A", "X"), "BiasSize"] > 0 > cells.at[("A", "Y"), "BiasSize"]


def test_replay_is_recounted_and_estimability_can_be_recovered():
    def works(prefix, n):
        ids = [f"{prefix}{i}" for i in range(n)]
        return pd.DataFrame(dict(Work=ids, Unit=ids, Task="same"))
    for c in (8, 12):
        d = mf.generate_rating_schedule(works("W", 80), window_sizes={"early": 40, "late": 40},
                                        references=works("Z", 8), reference_budget={"early": c, "late": 16-c},
                                        seed=113)
        d["heard"] = ~(d.Reference & d.Window.eq("early") & d.Replay.eq(0))
        report = mf.check_rating_schedule(d, observed="heard")
        row, = [x for x in report["planned"]["contrasts"] if x["unit"] == "work"]
        assert row["estimable_without_replay"] and row["estimable"] == (c == 12)
        assert not any(report["observed"]["replay_counts"].values())


@pytest.mark.parametrize("size", [4, 8])
def test_tied_axes_are_withheld_without_hiding_the_subspace(size):
    d = pd.DataFrame([(i, str(j), s) for i, (x, y, z) in enumerate(list(product([0, 1], repeat=3))*8)
                      for j, s in enumerate([x, 1-x]*(size//2) + [y, 1-y, z, 1-z]*2)], columns=list("prs"))
    a = mf.fit(d, person="p", facets=["r"], score="s", method="JMLE",
               rating_min=0, rating_max=1, outputs=["measures", "pca"])
    (_, ev, _), (_, load, _) = a.tables("pca")
    assert ev.StabilityStatus.iloc[1] == "Axis withheld" and load.PC2.eq("").all()
    assert load.PC1.eq("").all() == (size == 4)
    proj, = [c for c in load if c.startswith("Projection")]
    assert load[proj].sum() == pytest.approx(3 if size == 4 else 2, abs=.01)
    pytest.importorskip("matplotlib")
    ax = a.plot("pca_loadings", view="circle").axes[0]
    assert not ax.collections and any("withheld" in t.get_text() for t in ax.texts)
