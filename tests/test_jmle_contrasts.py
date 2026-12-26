"""Contrasts with the same assignment can have different likelihood boundaries."""
import numpy as np
import pandas as pd
import pytest

import mfrmpy as m
from mfrmpy._core import desktop_analysis, engine, jmle_boundary, output_qualification, project


PAIRS = {"between": {"C": 1, "B": -1}, "within": {"A": 1, "B": -1},
         "panels": {"A": -.5, "B": -.5, "C": .5, "D": .5}}
NUMERIC = ["Estimate", "SE", "Lower", "Upper"]


def fit(works, raters, scores, *, model="RSM", reltol=1e-11, **kwargs):
    data = pd.DataFrame(dict(Work=list(works), Rater=list(raters), Score=scores))
    return m.fit(data, person="Work", facets=["Rater"], score="Score", rating_min=0,
                 rating_max=max(scores), step_facet="Rater" if model=="PCM" else None,
                 model=model, reltol=reltol, **kwargs)


def panels(n, **kwargs):
    return fit("aabbccddeeff"[:n], "ABABCDCDBCBC"[:n], ([1, 0, 0, 1]*3)[:n], **kwargs)


def request(a, contrasts=PAIRS, level=.95):
    return a.diagnose(outputs=[], interval_requests=[dict(facet="Rater", contrasts=contrasts, level=level)])


def table(a):
    return a.tables(kind="intervals")[0][1].set_index("Target")


@pytest.mark.parametrize("high", [999, 1000])
def test_wide_rubric_with_only_endpoints_withholds_uncertainty(high, tmp_path, monkeypatch):
    a = fit("aabb", "ABAB", [0, high, high, 0], reltol=1e-6)
    assert a["result"]["config"]["jmle_separation_reason"] == jmle_boundary.SEPARATION
    path = tmp_path / "only-endpoints.mfrm"
    a.save(path)
    original = path.read_bytes()
    monkeypatch.setattr(engine, "mfrm_estimate", lambda **kw: pytest.fail("Unexpected refit"))
    b = m.load_project(path).diagnose(outputs="measures")
    for result in (a, b):
        summary = result.summary().set_index("Field").Value
        assert summary.ScreeningBlockReason == output_qualification.CATEGORY_UNSUPPORTED_HOLD_REASON
        assert desktop_analysis.category_gap(result["result"]) == f"Scores 1, 2, 3 and {high - 4} more were never observed."
    measures = b.tables("measures")[0][1]
    assert measures.SEUse.eq("withheld").all() and measures.CIUse.eq("withheld").all()
    assert measures[["ModelSE", "Lower", "Upper"]].eq("").all().all()
    assert path.read_bytes() == original


def test_wide_rubric_distinguishes_global_and_local_gaps():
    data = pd.DataFrame({"Score": range(-500, 501), "Rater": "A"})
    data.loc[data.Score.isin([-500, 500]), "Rater"] = "B"
    cfg = dict(model="RSM", method="MML", facet_names=["Rater"])
    prep = dict(data=data, rating_min=-500, rating_max=500)
    result = dict(config=cfg, prep=prep, params={})
    audit = output_qualification.audit_boundary_and_support(result)
    assert audit["active"] and not audit["unsupported_internal"]
    assert not audit["unobserved_global_boundary"]
    cfg.update(model="PCM", step_facet="Rater")
    audit = output_qualification.audit_boundary_and_support(result)
    assert audit["unsupported_internal"]
    assert audit["unobserved_owner_endpoints"] == {("Rater", "A")}
    assert audit["unbounded_step_owners"] == {("Rater", "A"), ("Rater", "B")}


def test_gap_message_does_not_need_the_full_score_range():
    data = pd.DataFrame({"Score": [0, 2, 5, 10000]})
    result = dict(config={"model": "RSM"}, params={},
                  prep=dict(data=data, rating_min=0, rating_max=10000))
    missing = {}
    output_qualification.audit_boundary_and_support(result, missing_scores=missing)
    assert missing == {None: ([1, 3, 4], 9997)}
    assert desktop_analysis.category_gap(result) == "Scores 1, 3, 4 and 9994 more were never observed."


def test_missing_support_data_cannot_clear_a_recorded_separation():
    cfg = dict(method="JMLE", jmle_separation_reason=jmle_boundary.SEPARATION)
    result = dict(config=cfg, prep={}, params={})
    assert output_qualification.calibration_screening_block_reason(result) == jmle_boundary.SEPARATION


def test_pair_and_named_requests_use_their_recorded_scales():
    pair = dict(facet="Rater", difference=["B", "A"])
    named = dict(facet="Rater", contrasts={"B-A": {"B": 1, "A": -1}})
    a = fit("aabbcc", "AB"*3, [1,0,1,0,0,1], positive_facets=["Rater"],
            interval_requests=[pair])
    b = a.diagnose(outputs=[], interval_requests=[pair, named, named])
    assert len(a.tables("intervals")) == 1
    first, second = [frame.iloc[0] for _, frame, _ in b.tables("intervals")]
    assert (first.Scale, second.Scale) == ("Facet coefficient", "Severity")
    np.testing.assert_allclose([first.Estimate, second.Estimate], [-np.log(4), np.log(4)], atol=1e-5)
    assert first.SE == pytest.approx(second.SE)
    for n, status in [(8, "unidentified_contrast"), (10, "no_finite_contrast_mle"), (12, "provided")]:
        a = panels(n, interval_requests=[dict(facet="Rater", difference=["C", "B"])])
        assert table(a).Status.item() == status


def test_saved_early_candidate_request_is_read_without_modifying_the_archive(tmp_path):
    a = request(panels(12))
    a["jmle_contrasts"] = a.pop("interval_analyses")[0]["settings"]
    a["content_fingerprint"] = project.content_fingerprint(a)
    path = tmp_path / "early.mfrm"
    a.save(path)
    saved = m.load_project(path)
    upgraded = request(saved)
    pd.testing.assert_frame_equal(table(saved), table(upgraded))
    assert "jmle_contrasts" in saved and "jmle_contrasts" not in upgraded
    assert len(upgraded["interval_analyses"]) == 1


def test_separation_and_flat_alias_are_contrast_specific():
    separated = table(request(panels(10)))
    assert separated.Status.tolist() == ["no_finite_contrast_mle", "contrast_invariant_covariance_unverified",
                                         "no_finite_contrast_mle"]
    assert separated[NUMERIC].isna().all().all()
    split = table(request(panels(8)))
    assert split.Status.tolist() == ["unidentified_contrast", "provided", "unidentified_contrast"]
    assert split.loc["within", "SE"] == pytest.approx(2.)
    assert split.loc["between", NUMERIC].isna().all()
    linked = table(request(panels(12)))
    # Each edge has two opposite pairs and information 1/4 on the edge
    # difference. Panel means apply edge weights 1/2, 1, 1/2.
    np.testing.assert_allclose(linked.Estimate, 0, atol=1e-8)
    np.testing.assert_allclose(linked.SE, [2, 2, np.sqrt(6)])
    assert linked.CIUse.eq("screening_only").all() and not linked.SupportsFormalInference.any()


@pytest.mark.parametrize("model", ["RSM", "PCM"])
def test_polytomous_shared_work_and_free_steps(model):
    terms = {"B - A": {"A": -1, "B": 1}}
    a = fit("aabbcc", "AB"*3, [2,0,0,2,1,1], model=model)
    # All three categories are equiprobable. Each score has variance
    # 2/3 and slope +/-1/2 on B-A, orthogonal to ability and centered steps.
    assert table(request(a, terms)).SE.item() == pytest.approx(1.)
    for bridge in ([0,2], [2,0]):
        b = fit("aabbccddeeffgg", "ABABABCDCDCDBC", [2,0,0,2,1,1]*2 + bridge, model=model)
        assert table(request(b)).loc["between", "Status"] == "no_finite_contrast_mle"


@pytest.mark.parametrize("options", [{}, {"positive_facets": ["Rater"]}, {"noncenter_facet": "Rater"}])
def test_signed_severity_and_full_information(options):
    a = fit("aabbcc", "AB"*3, [1,0,1,0,0,1], **options)
    t = table(request(a, {"B-A": {"B":1, "A":-1}, "A-B": {"B":-1, "A":1}}, level=.90))
    # Profiling out the three abilities gives P(A=1)=2/3 and P(B=1)=1/3.
    np.testing.assert_allclose(t.Estimate, [2*np.log(2), -2*np.log(2)], atol=1e-5)
    np.testing.assert_allclose(t.SE, np.sqrt(3), atol=1e-5)
    assert t.Lower.iloc[0] == pytest.approx(-t.Upper.iloc[1])
    assert t.Upper.iloc[0] - t.Estimate.iloc[0] == pytest.approx(1.644853627*np.sqrt(3), abs=1e-5)


def test_fixed_benchmarks_and_panel_constraints():
    anchors = [dict(Facet="Person", Level=w, Anchor=0.) for w in "abcdefgh"]
    a = fit("abcdefgh", "AAAABBBB", [0,0,0,1,0,0,1,1], anchors=anchors, noncenter_facet="Rater")
    row = table(request(a, {"A-B": {"A":1, "B":-1}})).iloc[0]
    assert row.Estimate == pytest.approx(np.log(3), abs=1e-5)
    assert row.SE == pytest.approx(np.sqrt(4/3 + 1), abs=1e-5)
    anchors = [dict(Facet="Rater", Level=x, Anchor=v) for x,v in zip("AD", [-.1,.1])]
    assert table(request(panels(10, anchors=anchors[:1]))).loc["between","Status"] == "no_finite_contrast_mle"
    constrained = table(request(panels(10, anchors=anchors), {**PAIRS, "fixed": {"D":1, "A":-1}}))
    assert constrained.loc["between","Status"] == "provided"
    assert constrained.loc["fixed","Status"] == "fixed_by_design"
    assert constrained.loc["fixed","Estimate"] == pytest.approx(.2)
    assert np.isnan(constrained.loc["fixed","SE"])
    means = [dict(Facet="Rater", Level=x, Group=g, GroupValue=v)
             for x,g,v in zip("ABCD", "LLRR", [-.1,-.1,.1,.1])]
    t = table(request(panels(8, group_anchors=means)))
    assert t.loc["panels","Status"] == "fixed_by_design"
    assert t.loc["panels","Estimate"] == pytest.approx(.2)
    assert t.loc["between","SE"] == pytest.approx(np.sqrt(2.))


def test_bad_requests_and_unverified_results_are_not_released(monkeypatch):
    a = panels(12)
    for terms in ({}, {"unknown":{"A":1,"X":-1}}, {"bad":{"A":1,"B":2}}, {"zero":{"B":0}},
                  {"bad":{"A":np.nan}}, {"bad":{"A":True,"B":-1}}):
        with pytest.raises(ValueError):
            request(a, terms)
    with pytest.raises(ValueError, match="level"):
        request(a, level=1.)
    with pytest.raises(ValueError, match="difference"):
        a.diagnose(outputs=[], interval_requests=[dict(facet="Rater", difference=["A", "B"], contrasts=PAIRS)])
    pair = {"B-A": {"B":1, "A":-1}}
    unfinished = fit("aabbcc", "AB"*3, [1,0,1,0,0,1], maxit=1)
    held = table(request(unfinished, pair))
    assert held.Status.item() == "optimizer_unverified" and held[NUMERIC].isna().all().all()
    # A loose optimizer stop must now be refined before reporting the fit.
    refined = fit("aabbcc", "AB"*3, [1,0,1,0,0,1], reltol=.3)
    assert refined["result"]["config"]["jmle_point_check"] == "provided"
    assert abs(table(request(refined, pair)).Estimate.item()) == pytest.approx(2*np.log(2), abs=1e-5)
    monkeypatch.setattr(jmle_boundary, "maximum_gain", lambda *args: None)
    held = table(request(a))
    assert held.Status.eq("boundary_check_unavailable").all() and held[NUMERIC].isna().all().all()


def test_extreme_free_work_does_not_link_two_panels():
    a = fit("aabbccddee", "ABABCDCDBC", [1,0,0,1]*2 + [1,1])
    result = table(request(a))
    assert result.loc["between", "Status"] == "unidentified_contrast"
    assert result.loc["within", "SE"] == pytest.approx(2., abs=1e-5)


@pytest.mark.figures
def test_saved_contrasts_are_rechecked_without_refitting(tmp_path, monkeypatch):
    source = panels(8)
    a = request(source)
    assert not source.get("interval_analyses") and a["analysis_id"] == source["analysis_id"]
    path = tmp_path / "calibration.mfrm"
    a.save(path)
    monkeypatch.setattr(engine, "mfrm_estimate", lambda *args, **kw: pytest.fail("unexpected refit"))
    b = m.load_project(path)
    pd.testing.assert_frame_equal(table(a), table(b))
    assert "unidentified_contrast" in b.report("html")
    assert "unidentified_contrast" in b.report(kind="intervals")
    csv = pd.read_csv(b.export(tmp_path/"tables", format="csv", kind="intervals")[1])
    assert csv.Status.tolist() == table(a).Status.tolist()
    assert csv.loc[csv.Status!="provided", NUMERIC].isna().all().all()
    ax = b.plot(kind="interval").axes[0]
    assert len(ax.containers) == 1 and len(ax.texts) == 2
    assert b["content_fingerprint"] == project.content_fingerprint(b)
    b["interval_analyses"][0]["settings"]["level"] = 1
    b["content_fingerprint"] = project.content_fingerprint(b)
    with pytest.raises(m.ProjectError, match="level"):
        table(b)


def _bridge(edge=(1, 1)):
    return pd.DataFrame(dict(Work=list("aabbccddee"), Rater=list("ABABCDCDBC"),
                             Score=[1, 0, 0, 1] * 2 + list(edge)))


BRIDGE = dict(person="Work", facets=["Rater"], score="Score", rating_min=0, rating_max=1)


@pytest.mark.parametrize("endpoint", [0, 1])
@pytest.mark.parametrize("method", ["JMLE", "FACETS"])
def test_only_extreme_work_links_panels(endpoint, method, tmp_path):
    data = _bridge((endpoint, endpoint))
    pre = m.check_design(data, **BRIDGE)
    assert not pre["ok"] and pre["status"] == "jmle_calibration_rank_deficient"
    assert pre["connectivity_ok"] and pre["category_support_ok"] and pre["nullity"] == 0
    assert pre["included_rows"] == 10 and pre["excluded_rows"] == 0
    assert pre["jmle_calibration"] == {"omitted_persons": 1, "ratings": 8, "nullity": 1}
    fit = m.fit(data, **BRIDGE, method=method, reltol=1e-11, outputs="standard",
                interval_requests=[dict(facet="Rater", contrasts=PAIRS)])
    fit.save(tmp_path / "bridge.mfrm")
    a = m.load_project(tmp_path / "bridge.mfrm")
    assert a["result"]["identifiability"]["calibration_rank"] == pre["jmle_calibration"]
    assert a.summary().set_index("Field").at["IdentifiabilityState", "Value"] == "eta_rank_deficient"
    assert "General uncertainty withheld" in str(a)
    measured = a.tables("measures")[0][1]
    raters = measured.loc[measured.Facet.eq("Rater")]
    assert len(raters) == 4 and raters.StatusReason.eq("stat.jmle.eta_rank_deficient").all()
    assert raters[["ModelSE", "RealSE", "SE / SD", "Lower", "Upper"]].eq("").all().all()
    assert a.tables("reliability")[0][1].Use.eq("withheld").all()
    target = table(a)
    assert target.loc["between", "Status"] == "unidentified_contrast"
    assert target.loc["within", "SE"] == pytest.approx(2., abs=1e-5)
    if method == "FACETS":
        assert a.tables("facets")[0][1].Status.eq("Withheld").all()


def test_calibration_rank_uses_declared_bounds_and_constraints():
    data = _bridge()
    assert m.check_design(data, person="Work", facets=["Rater"], score="Score")["jmle_calibration"] is None
    wider = m.check_design(data, **(BRIDGE | dict(rating_max=2)))
    assert wider["jmle_calibration"] == {"omitted_persons": 0, "ratings": 10, "nullity": 0}
    assert wider["status"] == "unsupported_categories"
    anchor = [dict(Facet="Person", Level="e", Anchor=0.)]
    fixed = m.check_design(data, **BRIDGE, anchors=anchor)
    assert fixed["ok"] and fixed["jmle_calibration"]["omitted_persons"] == 0
    assert table(request(m.fit(data, **BRIDGE, anchors=anchor, reltol=1e-11))).loc["between", "CIEligible"]
    # The group means set the two origins independently, with no help from e.
    constraints = [dict(Facet="Rater", Level=r, Group=g, GroupValue=0.) for r, g in zip("ABCD", "LLRR")]
    groups = m.check_design(data, **BRIDGE, group_anchors=constraints)
    assert groups["ok"] and groups["jmle_calibration"]["nullity"] == 0
    assert groups["jmle_calibration"]["omitted_persons"] == 1
    mml = m.fit(data, **BRIDGE, method="MML", reltol=1e-11)
    assert "calibration_rank" not in mml["result"]["identifiability"]
    assert mml["qualification_at_save"]["identifiability_state"] == "not_applicable_mml"


@pytest.mark.parametrize("endpoint", [0, 1])
def test_free_rater_origin_does_not_create_a_link(endpoint, tmp_path, monkeypatch):
    data = _bridge((endpoint, endpoint))
    settings = dict(BRIDGE, noncenter_facet="Rater")
    pre = m.check_design(data, **settings)
    assert not pre["ok"] and pre["status"] == "jmle_calibration_rank_deficient"
    assert pre["jmle_calibration"] == dict(omitted_persons=1, ratings=8, nullity=1)
    a = m.fit(data, **settings, reltol=1e-11, outputs="standard",
              interval_requests=[dict(facet="Rater", contrasts=PAIRS)])
    assert a["result"]["identifiability"]["calibration_rank"] == pre["jmle_calibration"]
    assert a["result"]["config"]["jmle_separation_reason"] == jmle_boundary.SEPARATION
    # dev6 wrote a null record for centered abilities. Recheck on read.
    a["result"]["identifiability"]["calibration_rank"] = None
    a["content_fingerprint"] = project.content_fingerprint(a)
    a.save(tmp_path / "centered.mfrm")
    monkeypatch.setattr(engine, "mfrm_estimate", lambda **_: pytest.fail("unexpected refit"))
    b = m.load_project(tmp_path / "centered.mfrm")
    assert b.summary().set_index("Field").at["IdentifiabilityState", "Value"] == "eta_rank_deficient"
    assert b.tables("measures")[0][1].SEUse.eq("withheld").all()
    t = table(b)
    assert t.loc["between", "Status"] == t.loc["panels", "Status"] == "unidentified_contrast"
    assert t.loc["within", "SE"] == pytest.approx(2., abs=1e-5)
    assert project.content_fingerprint(b) == a["content_fingerprint"]


def test_separation_on_retained_rows_still_blocks_the_contrast():
    a = fit("aabbccddeeff", "ABABCDCDBCBC", [1, 0, 0, 1]*2 + [1, 0, 1, 1], noncenter_facet="Rater")
    t = table(request(a))
    assert t.loc["between", "Status"] == "no_finite_contrast_mle"
    assert t.loc["within", "Status"] == "contrast_invariant_covariance_unverified"
    assert t[NUMERIC].isna().all().all()


@pytest.mark.parametrize("positive", [[], ["Rater"]])
def test_free_rater_origin_preserves_severity_but_not_absolute_levels(positive):
    a = fit("aabbccdd", "AB"*4, [1, 0, 1, 0, 0, 1, 1, 1], positive_facets=positive,
            noncenter_facet="Rater", outputs="standard")
    assert a["result"]["identifiability"]["calibration_rank"] == dict(omitted_persons=1, ratings=6, nullity=0)
    assert a.tables("measures")[0][1].SEUse.eq("withheld").all()
    t = table(request(a, {"B-A": {"B": 1, "A": -1}}))
    assert t.Estimate.item() == pytest.approx(2*np.log(2), abs=3e-5)
    assert t.SE.item() == pytest.approx(np.sqrt(3), abs=1e-5)


@pytest.mark.parametrize("facet, levels", [("Work", "ea"), ("Rater", "AB")])
def test_absolute_constraints_prevent_a_free_shift(facet, levels):
    fixed = [dict(Facet=facet, Level=levels[0], Anchor=0.)]
    group = [dict(Facet=facet, Level=x, Group="g", GroupValue=.2) for x in levels]
    for constraints in (dict(anchors=fixed), dict(group_anchors=group)):
        settings = dict(BRIDGE, noncenter_facet="Rater", **constraints)
        pre = m.check_design(_bridge(), **settings)
        assert pre["jmle_calibration"] == dict(omitted_persons=0, ratings=10, nullity=0)
        assert m.fit(_bridge(), **settings)["result"]["identifiability"]["calibration_rank"] is None


@pytest.mark.parametrize("origin", ["Person", "Rater"])
def test_interaction_and_pcm_calibration_losing_a_link(origin):
    data = _bridge()
    repeated = pd.concat([data.assign(Task=t) for t in ("T1", "T2")], ignore_index=True)
    pre = m.check_design(repeated, person="Work", design="Rater + Task + Rater:Task",
                         score="Score", rating_min=0, rating_max=1, noncenter_facet=origin)
    assert pre["nullity"] == 0 and pre["jmle_calibration"]["nullity"] == 1
    extra = _bridge((0, 0)).iloc[:8].copy()
    extra.Work += "x"
    extra.Score = 1
    polytomous = pd.concat([data.assign(Score=2 * data.Score), extra], ignore_index=True)
    pcm = dict(BRIDGE, rating_max=2, step_facet="Rater", noncenter_facet=origin)
    pre = m.check_design(polytomous, **pcm)
    assert pre["category_support_ok"] and pre["jmle_calibration"]["nullity"] == 1
    a = m.fit(polytomous, **pcm, model="PCM", reltol=1e-11)
    reason = "stat.jmle.eta_rank_deficient" if origin == "Person" else jmle_boundary.SEPARATION
    assert a["qualification_at_save"]["screening_block_reason"] == reason
    # Each rater has counts (1, 2, 1), hence variance 1/2. Four common
    # works contribute 4*(1/2)/2 = 1 unit of information for A minus B.
    assert table(request(a)).loc["within", "SE"] == pytest.approx(1., abs=1e-5)


@pytest.mark.figures
def test_legacy_calibration_rechecked_once_per_output(tmp_path, monkeypatch):
    a = m.fit(_bridge(), **BRIDGE, reltol=1e-11, outputs="standard",
              interval_requests=[dict(facet="Rater", contrasts=PAIRS)])
    del a["result"]["identifiability"]["calibration_rank"]
    a["content_fingerprint"] = project.content_fingerprint(a)
    a.save(tmp_path / "legacy.mfrm")
    b = m.load_project(tmp_path / "legacy.mfrm")
    original = jmle_boundary.calibration_rank
    calls = []

    def counted(*args):
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(jmle_boundary, "calibration_rank", counted)
    monkeypatch.setattr(engine, "mfrm_estimate", lambda **_: pytest.fail("unexpected refit"))
    assert b.tables("measures")[0][1].SEUse.eq("withheld").all()
    assert len(calls) == 1
    assert "stat.jmle.eta_rank_deficient" in b.report()
    for kind in ("rater_severity", "wright", "facet", "fair_average", "pathway", "bubble"):
        ax = b.plot(kind).axes[0]
        assert not ax.collections and not ax.lines and not ax.patches
        assert any("Common-scale comparison withheld" in t.get_text() for t in ax.texts)
    assert any(ax.collections for ax in b.plot("interval").axes)
    assert project.content_fingerprint(b) == b["content_fingerprint"] == a["content_fingerprint"]


@pytest.mark.parametrize("origin", ["Person", "Rater"])
def test_all_binary_assignments_on_three_rater_cycle(origin):
    # Raters AB, BC, CA share one work on each edge. A mixed pair carries
    # one difference. Two different edges suffice for full location rank.
    from itertools import product

    for scores in product((0, 1), repeat=6):
        if len(set(scores)) == 1:
            continue  # The input check already rejects a constant score.
        rows = pd.DataFrame(dict(Work=list("xxyyzz"), Rater=list("ABBCCA"), Score=scores))
        check = m.check_design(rows, **BRIDGE, noncenter_facet=origin)
        edges = sum(a != b for a, b in zip(scores[::2], scores[1::2]))
        assert check["nullity"] == 0
        assert check["jmle_calibration"] == dict(omitted_persons=3 - edges, ratings=2 * edges,
                                                nullity=max(2 - edges, 0))
        assert check["ok"] == (edges >= 2)


def test_unverified_calibration_rank_does_not_release_general_intervals(monkeypatch):
    class Limited:
        available = False

    monkeypatch.setattr(jmle_boundary, "RowSpace", lambda *_: Limited())
    data = _bridge()
    check = m.check_design(data, **BRIDGE)
    assert not check["ok"] and check["status"] == "jmle_calibration_rank_unverified"
    assert check["jmle_calibration"]["nullity"] is None
    a = m.fit(data, **BRIDGE, reltol=1e-11, outputs="measures")
    assert a["qualification_at_save"]["screening_block_reason"] == jmle_boundary.CALIBRATION_UNVERIFIED
    assert a.tables("measures")[0][1]["SE / SD"].eq("").all()
