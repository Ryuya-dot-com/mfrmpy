"""Invariance, independent likelihood references and public reporting boundaries."""
from itertools import combinations, product
from math import log

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

import mfrmpy as mf
from mfrmpy._core import engine


BASE = dict(person="p", score="s", rating_min=0, rating_max=1, outputs="measures")
PAIR = [dict(facet="r", difference=("A", "B"))]


def fit(rows, *, method="MML", facets=("r",), **options):
    return mf.fit(rows, method=method, facets=list(facets), **(BASE | options))


def reopen(a, tmp_path, monkeypatch):
    path = tmp_path / "review.mfrm"
    a.save(path)
    with monkeypatch.context() as patch:
        patch.setattr(engine, "mfrm_estimate", lambda *a, **k: pytest.fail("unexpected refit"))
        b = mf.load_project(path)
        assert a["content_fingerprint"] == b["content_fingerprint"]
        for left, right in zip(a.tables(), b.tables(), strict=True):
            pd.testing.assert_frame_equal(left[1], right[1], check_dtype=False)
        return b


@pytest.mark.parametrize("crossed", [False, True])
@pytest.mark.parametrize("origin", [None, "Person"])
def test_target_support_survives_renaming(tmp_path, monkeypatch, crossed, origin):
    patterns = [(0,0,1), (0,1,0), (1,0,0), (1,1,0), (0,1,1), (0,1,1)]
    observed = []
    for codes in ("IJK", "IKJ"):
        data = pd.DataFrame([(p, r, codes[(j + (p//6 if crossed else 0)) % 3], s)
                             for p, scores in enumerate(patterns * 4)
                             for j, (r, s) in enumerate(zip("ABC", scores))], columns=list("pris"))
        a = fit(data, facets=("r", "i"), quad_points=61, noncenter_facet=origin, reltol=1e-12)
        if codes == "IJK":
            a = a.diagnose(outputs=[], interval_requests=PAIR + [
                dict(facet="r", contrasts={"gap": {"A": 1., "B": -1.}})])
            if not crossed:
                for _, t, _ in a.tables("intervals"):
                    assert t.Estimate.isna().all() and not t.CIEligible.any()
            a = reopen(a, tmp_path, monkeypatch)
        seen = a.category_design(levels={"r": "A", "i": codes[0]})
        other = a.category_design(levels={"r": "A", "i": codes[1]})
        assert not seen["withheld_reason"]
        observed.append(seen["categories"].Probability.iloc[1])
        table = a.tables("measures")[0][1]
        structural = table.loc[table.Facet.ne("Person")]
        if crossed:
            assert structural.Estimate.ne("").all() and not other["withheld_reason"]
            assert other["categories"].Probability.sum() == pytest.approx(1)
        else:
            assert structural.Estimate.eq("").all()
            assert structural.LocationHold.eq("stat.mml.aliased_location").all()
            assert seen["terms"].Estimate.iloc[:2].isna().all()
            assert other["withheld_reason"] and other["categories"].Probability.isna().all()
    assert observed[0] == pytest.approx(observed[1], abs=1e-5)


def test_free_origin_matches_independent_tam_fit_and_replay(tmp_path, monkeypatch):
    rows = []
    for j in range(10):
        for n in range(100):
            rows.append((100*j+n, "B", int(n % 10 < 8)))
            if n < 10:
                rows.append((100*j+n, "A", int(n != 7)))
    data = pd.DataFrame(rows, columns=list("prs"))
    for options, expected, ll in [({}, -.900600140, -534.953471824),
                                  (dict(noncenter_facet="Person", reltol=1e-11), 2.364312421, -635.296139032)]:
        a = fit(data, interval_requests=PAIR, **options)
        # TAM 4.3.25, same fixed variance, free locations or sum-zero.
        row = a.tables("intervals")[0][1].iloc[-1]
        origin = "Person" if options else "r"
        assert a.summary().set_index("Field").at["NoncenterFacet", "Value"] == origin
        assert "noncenter_facet=" + origin in str(a)
        assert "noncenter_facet=" + origin in a.report("text")
        context = a.summary().set_index("Field").at["MMLConstraints", "Value"]
        assert ("specified" if options else "automatic") in context
        assert "mean fixed at 0, SD fixed at 1" in context
        assert ("All facet sums fixed" if options else "r sum is free") in context
        assert context in a.tables("intervals")[0][2]
        restored = reopen(a, tmp_path, monkeypatch)
        assert context in restored.report("text", kind="intervals")
        reverse = a.diagnose(outputs=(), interval_requests=[dict(facet="r", difference=("B", "A"))])
        rev = reverse.tables("intervals")[-1][1].iloc[-1]
        np.testing.assert_allclose([rev.Estimate, rev.Lower, rev.Upper],
                                   [-row.Estimate, -row.Upper, -row.Lower], atol=1e-7)
        assert row.Estimate == pytest.approx(expected, abs=6e-5)
        assert a["result"]["summary"].LogLik.item() == pytest.approx(ll, abs=1e-6)
        assert row.Upper < 0 if not options else row.Lower > 0
        replay = mf.fit(data, **a["fit_settings"])
        assert replay["result"]["config"]["noncenter_facet"] == ("Person" if options else "r")
        np.testing.assert_allclose(replay["result"]["opt"].x, a["result"]["opt"].x)
    assert reopen(a, tmp_path, monkeypatch)["result"]["config"]["noncenter_facet"] == "Person"


@pytest.mark.parametrize("start", [.5, 2.])
def test_binary_singletons_do_not_identify_scale(tmp_path, monkeypatch, start):
    data = pd.DataFrame(dict(p=range(100), r="A", s=[0]*25 + [1]*75))
    from mfrmpy._core import mml_support
    with pytest.raises(ValueError, match="single binary"):
        fit(data, population_sd="estimate", population_prior_sd=start, quad_points=61)
    # Simulate a legacy optimizer that did not reject this design. Today's
    # qualification still applies when the archived terminal point is read.
    with monkeypatch.context() as patch:
        patch.setattr(mml_support, "binary_scale_alias", lambda *args: False)
        a = fit(data, population_sd="estimate", population_prior_sd=start, quad_points=61)
    restored = reopen(a, tmp_path, monkeypatch)
    # The optimum success probability, not a specific SD, is identified.
    assert a["result"]["summary"].LogLik.item() == pytest.approx(75*log(.75)+25*log(.25), abs=1e-7)
    for x in (a, restored):
        fields = x.summary().set_index("Field").Value
        assert "EstimatedPopulationSD" not in fields and "single binary" in fields.PopulationSDHold
        assert x.tables("measures")[0][1].Estimate.eq("").all()
        assert engine.qualified_estimation_summary(x["result"]).EstimatedPopulationSD.isna().all()
        profile = x.category_design(levels={"r": "A"})
        assert profile["population"]["sd"] is None and profile["categories"].Probability.isna().all()
    fixed = fit(data, population_prior_sd=start, quad_points=61)
    assert float(fixed.tables("measures")[0][1].Estimate.iloc[-1]) < 0


def test_repeated_binary_ratings_can_identify_population_sd():
    rows = [(p, r, s) for p, scores in enumerate([(0,0), (1,1)]*4 + [(0,1), (1,0)]*3)
            for r, s in zip("AB", scores)]
    a = fit(pd.DataFrame(rows, columns=list("prs")), population_sd="estimate", quad_points=61)
    fields = a.summary().set_index("Field").Value
    assert 0 < float(fields.EstimatedPopulationSD) < 10
    assert a.tables("measures")[0][1].Estimate.iloc[-2:].ne("").all()


@pytest.mark.parametrize("crossed", [True, False])
def test_residual_pca_preserves_trace_and_checks_original_matrix(crossed, tmp_path, monkeypatch):
    if crossed:
        rows = [(p, r, v) for p, vec in enumerate(list(product((0,1), repeat=4))[1:-1]*5)
                for r, v in zip("ABCD", vec)]
    else:
        rows = [(f"{a}{b}{n}", r, v) for a, b in combinations("ABCD", 2)
                for n in range(60) for r, v in [(a, n%2), (b, 1-n%2)]]
    x = fit(pd.DataFrame(rows, columns=list("prs")), method="JMLE", outputs=["measures", "pca"])
    x = reopen(x, tmp_path, monkeypatch)
    pca = x["diagnostics"]["pca"]
    assert np.allclose(np.diag(pca["cor_matrix"]), 1)
    assert sum(pca["eigenvalues"]) == pytest.approx(4)
    assert min(pca["eigenvalues"]) >= -1e-12
    assert np.max(np.abs(pca["loadings"].values)) <= 1+1e-12
    public = x.tables("pca")[0][1]
    if crossed:
        assert len(public.Eigenvalue) == 4 and pca["correlation_adjustment"] < 1e-12
    else:
        assert pca["pairwise_overlap"].iloc[0, 1] == 60
        assert pca["minimum_original_eigenvalue"] == pytest.approx(-2)
        assert pca["correlation_adjustment"] == pytest.approx(2/3)
        assert public.Status.item() == "Withheld" and "Eigenvalue" not in public


def panel(wins):
    wide = pd.DataFrame(dict(p=range(40), A=[0]*wins+[1]*(40-wins)))
    wide["B"] = 1-wide.A
    return wide, wide.melt(id_vars="p", var_name="r", value_name="s")


@pytest.mark.parametrize("wins", [0, 14, 26, 40])
def test_conditional_companion_and_sign(wins, tmp_path, monkeypatch):
    wide, long = panel(wins)
    ref = mf.paired_rater_interval(wide, work="p", difference=("A", "B"))
    requests = PAIR + [dict(facet="r", contrasts={"reverse": {"A": -1., "B": 1.}})]
    a = fit(long, method="JMLE", interval_requests=requests)
    if wins == 26:
        a = reopen(a, tmp_path, monkeypatch)
        assert "Conditional" in str(a) and "exaggerate" in str(a)
        assert "ConditionalComparison" in a.summary().Field.values
    row, reverse = [entry[1].iloc[0] for entry in a.tables("intervals")]
    assert row.DiscordantPairs == 40
    assert row.ConditionalLower == pytest.approx(ref.lower)
    assert row.ConditionalUpper == pytest.approx(ref.upper)
    assert reverse.ConditionalLower == pytest.approx(-row.ConditionalUpper)
    assert reverse.ConditionalUpper == pytest.approx(-row.ConditionalLower)
    if wins in (14, 26):
        assert row.Estimate == pytest.approx(2 * log(wins/(40-wins)), abs=2e-5)
        assert expit(row.ConditionalEstimate) == pytest.approx(wins/40)
        assert row.ConditionalLower < 0 < row.ConditionalUpper
        assert (row.Lower > 0 or row.Upper < 0) and not row.CoverageQualified


def test_conditional_orientation_and_incomplete_panel():
    _, long = panel(26)
    fit_pair = dict(method="JMLE", interval_requests=PAIR, positive_facets=["r"])
    a = fit(long, **fit_pair)
    assert a.tables("intervals")[0][1].ConditionalEstimate.item() == pytest.approx(-log(26/14))
    b = fit(long.iloc[:-1], **fit_pair)
    row = b.tables("intervals")[0][1].iloc[0]
    assert row.ConditionalEstimate == pytest.approx(-log(26/13))
    assert (row.CompletePairs, row.IncompletePairs, row.DiscordantPairs) == (39, 1, 39)
    assert not row.CIEligible and row.SelectionHold == "selection_unconfirmed"


def test_one_estimable_contrast_inside_an_aliased_facet():
    data = pd.DataFrame([(p, r, "I" if r in "AB" else "J", v)
                         for p, scores in enumerate([(1,0,0), (0,1,1), (1,1,0)]*6)
                         for r, v in zip("ABC", scores)], columns=list("pris"))
    named = dict(facet="r", contrasts={"within": {"A": 1, "B": -1}, "across": {"A": 1, "C": -1}})
    a = fit(data, facets=("r", "i"), interval_requests=[named])
    frame = a.tables("intervals")[0][1].set_index("Target")
    assert np.isfinite(frame.at["within", "Estimate"])
    assert np.isnan(frame.at["across", "Estimate"])
    assert not frame.CIEligible.any()


def test_tied_pairs_supply_no_conditional_information():
    _, long = panel(20)
    long["s"] = long.p % 2
    a = fit(long, method="JMLE", interval_requests=PAIR)
    row = a.tables("intervals")[0][1].iloc[-1]
    assert row.DiscordantPairs == 0 and row.ConditionalStatus == "no_discordance"
