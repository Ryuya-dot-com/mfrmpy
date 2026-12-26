"""Numerical precision and withheld results for requested intervals."""
from copy import deepcopy
import json
import zipfile

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import mfrmpy as mf
from mfrmpy._core import engine, interval_precision, mml_estimated_sd_review, project

PAIR = dict(facet="Rater", difference=("R01", "R00"))
MESSAGE = "Whether the interval includes zero depends on numerical precision."
UNAVAILABLE = "The finer numerical check was unavailable."


@pytest.fixture(scope="module")
def ratings():
    # Fixed synthetic responses from validation/robustness.py, half_b, replicate 137.
    scores = (
        "102321200100320200330002003332101223333222231123000333100022"
        "101100000001000021002320310301331000101221330220321010212132"
        "330033331122000313213322213321013231220032332232002210102322"
        "333312220132231233221312330100223333110220010323323322112231"
    )
    work = np.arange(120, 240)
    first = work % 12
    second = (first + np.where(work // 12 % 10 < 5, 1, 5)) % 12
    return pd.DataFrame(dict(Person=[f"P{i}" for i in work.repeat(2)],
                             Rater=[f"R{i:02}" for i in np.column_stack((first, second)).ravel()],
                             Score=list(map(int, scores))))


@pytest.fixture(scope="module")
def fitted(ratings):
    return mf.fit(ratings, person="Person", facets=["Rater"], score="Score",
                  rating_min=0, rating_max=3, method="MML", population_sd="estimate", noncenter_facet="Person",
                  quad_points="adaptive", maxit=400)


def compare(a, *requests):
    return a.diagnose(outputs=[], interval_requests=list(requests))


def fail(*args, **kwargs):
    pytest.fail("Unexpected refit or numerical review")


def test_same_fit_warning_keeps_original_limits_and_survives_export(fitted, tmp_path, monkeypatch):
    a = compare(fitted, PAIR)
    monkeypatch.setattr(engine, "mfrm_estimate", fail)
    monkeypatch.setattr(mml_estimated_sd_review, "evaluate_estimated_sd_quadrature_check", fail)
    path = tmp_path / "sensitive.mfrm"
    a.save(path)
    b = mf.load_project(path)
    assert str(b) == str(a)
    assert "R01 − R00 = 1.488 logits · 95% interval [0.000" in str(b)
    assert MESSAGE in str(b) and "quadrature" not in str(b)
    assert MESSAGE in b.summary().set_index("Field").Value.IntervalCaution
    _, frame, note = b.tables("intervals")[0]
    row = frame.iloc[-1]
    assert row.CIEligible and not row.CoverageQualified and not row.SupportsFormalInference
    assert 0 < row.Lower < .001 and row.Upper > 2.97
    detail = "increasing quadrature from 15 to 29 points gives [-"
    assert detail in note and detail in " ".join(b.report(kind="intervals").split())
    manifest, data = b.export(tmp_path / "results", format="csv", kind="intervals")
    assert detail in pd.read_csv(manifest).Note.iloc[0]
    assert pd.read_csv(data).Lower.iloc[-1] == pytest.approx(row.Lower)


@pytest.mark.figures
def test_html_shows_directional_evidence(fitted):
    pytest.importorskip("matplotlib")
    html = compare(fitted, PAIR).report("html", plots=[])
    assert MESSAGE in html and "increasing quadrature from 15 to 29" in html


@pytest.mark.figures
def test_html_headings_follow_table_and_figure_order(fitted):
    pytest.importorskip("matplotlib")
    reverse = dict(PAIR, difference=("R00", "R01"), level=.9)
    fit = compare(fitted, PAIR, reverse)
    source = fit.report("html", plots=[dict(kind="interval", index=1),
                                      dict(kind="interval", index=0, view="levels")])
    toc = source.split("<nav>")[1].split("</nav>")[0]
    first = "Requested 95% Intervals for Rater Coefficients and the Difference R01 − R00"
    second = "Requested 90% Intervals for Rater Coefficients and the Difference R00 − R01"
    assert toc.index(first) < toc.index(second)
    assert f"Figure 1. Requested 90% Interval for the Rater Coefficient Difference (R00 − R01)" in toc
    assert f"Figure 2. {first}" in toc
    assert source.count(f"<h2>{first}</h2>") == 2
    assert source.count(f"<h2>{second}</h2>") == 1


def test_stable_comparisons_and_level_only_requests_skip_refinement(fitted, monkeypatch):
    monkeypatch.setattr(interval_precision, "_finer_covariance", fail)
    assert str(compare(fitted, dict(facet="Rater"))) == str(fitted)
    a = compare(fitted, dict(PAIR, level=.9), dict(PAIR, level=.99))
    assert "90% interval" in str(a) and "99% interval" in str(a)
    assert MESSAGE not in str(a) and UNAVAILABLE not in str(a)


def test_both_directions_and_named_contrasts_share_one_check(fitted, monkeypatch):
    calls = []
    original = interval_precision._finer_covariance

    def record(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(interval_precision, "_finer_covariance", record)
    reverse = dict(PAIR, difference=("R00", "R01"))
    named = dict(facet="Rater", contrasts={"Panel": {"R01": 1, "R00": -1}})
    a = compare(fitted, PAIR, reverse, named)
    assert str(a).count(MESSAGE) == 3 and "Rater severity · Panel" in str(a)
    assert a.tables("intervals")[1][1].iloc[-1].Upper < 0
    assert calls == [1]
    b = compare(a, dict(PAIR, level=.90))
    assert 'Showing 3 of 4 comparisons' in str(b) and 'tables("intervals")' in str(b)
    assert str(b).count(MESSAGE) == 3 and calls == [1]
    c = compare(fitted, *(dict(PAIR, level=p) for p in (.9, .99, .8, .95)))
    assert MESSAGE not in str(c) and "Check 1 more for numerical sensitivity" in str(c)
    assert calls == [1, 1]


def test_unavailable_check_and_older_projects_do_not_claim_a_switch(fitted, monkeypatch):
    def unavailable(*args):
        raise ValueError("No finer information")

    monkeypatch.setattr(interval_precision, "_finer_covariance", unavailable)
    a = compare(fitted, PAIR)
    old = deepcopy(a)
    del old["interval_analyses"][0]["precision_notices"]
    old["content_fingerprint"] = project.content_fingerprint(old)
    monkeypatch.setattr(interval_precision, "_finer_covariance", fail)
    for b in (a, old):
        assert UNAVAILABLE in str(b) and MESSAGE not in str(b)
        _, frame, note = b.tables("intervals")[0]
        assert UNAVAILABLE in note and frame.iloc[-1].CIEligible


def test_held_jmle_comparison_explains_why_without_showing_limits():
    data = pd.DataFrame(dict(Work=list("aabbccdd"), Rater=list("ABABCDCD"), Score=[1, 0, 0, 1]*2))
    a = mf.fit(data, person="Work", facets=["Rater"], score="Score", rating_min=0, rating_max=1,
               interval_requests=[dict(facet="Rater", difference=("C", "A"))])
    assert "C − A · Interval withheld." in str(a) and "do not identify" in str(a)
    assert "logits" not in str(a) and MESSAGE not in str(a)
    b = compare(a, dict(facet="Rater", contrasts={
        "within": {"A": 1, "B": -1}, "other": {"C": 1, "D": -1}, "across": {"D": 1, "B": -1}}))
    assert "1 more withheld" in str(b) and "within = " in str(b)
    assert b.summary().set_index("Field").Value.RequestedIntervals == "2 withheld, 2 exploratory"


@pytest.fixture(scope="module")
def anchored_requests():
    return mf.fit(mf.load_example(), person="Person", facets=["Rater", "Task", "Criterion"],
                  score="Score", rating_min=0, rating_max=5, method="MML", mml_engine="Direct",
                  anchors=[dict(Facet="Rater", Level="R1", Anchor=-.6)], interval_requests=[
                      dict(facet="Rater", difference=("R3", "R1"), level=.90),
                      dict(facet="Rater", difference=("R3", "R2"), level=.95),
                      dict(facet="Rater", level=.925)])


def test_unavailable_intervals_retain_saved_requests(anchored_requests, tmp_path, monkeypatch):
    path = tmp_path / "anchored.mfrm"
    anchored_requests.save(path)
    monkeypatch.setattr(engine, "mfrm_estimate", fail)
    a = mf.load_project(path)
    assert a.summary().set_index("Field").Value.RequestedIntervals == "6 withheld"
    text = a.report("text", kind="intervals")
    paths = a.export(tmp_path / "csv", format="csv", kind="intervals")
    assert not pd.read_csv(paths[0]).CIEligible.any()
    for i, (targets, pct) in enumerate([(["R3 − R1"], "90"), (["R3 − R2"], "95"),
                                       (["R1", "R2", "R3", "R4"], "92.5")]):
        _, table, note = a.tables("intervals")[i]
        for frame in (table, pd.read_csv(paths[i+1])):
            assert list(frame.Target) == targets and frame.Facet.eq("Rater").all()
            assert frame.IntervalLevel.eq(float(pct)/100).all()
            assert not frame.CIEligible.any() and not frame.CoverageQualified.any()
            assert frame.Use.eq("Withheld").all()
            assert frame.Reason.eq(a["interval_analyses"][i]["reason"]).all()
        assert "estimates the population mean" in note
        assert f"Requested level {pct}%" in note and f"Requested level {pct}%" in " ".join(text.split())
    assert "R3 − R1" in text and "R3 − R2" in text
    tex = a.export(tmp_path / "requests.tex", format="latex", kind="intervals")
    visible = [line for line in tex.read_text(encoding="utf-8").splitlines() if line.startswith("{Rater}")]
    assert len(visible) == 6
    for line, target, pct in zip(visible[:2], ["R1", "R2"], ["90", "95"], strict=True):
        assert rf"R3 \ensuremath{{-}} {target}" in line and pct + r"\%" in line
        assert "Withheld" in line and "population mean" in line


@pytest.mark.figures
def test_unavailable_word_rows_keep_target_level_and_explanation(anchored_requests, tmp_path):
    docx = pytest.importorskip("docx")
    path = anchored_requests.export(tmp_path / "requests.docx", format="docx", kind="intervals")
    tables = docx.Document(path).tables
    assert len(tables) == 3
    for table, target, pct in zip(tables[:2], ["R3 − R1", "R3 − R2"], ["90%", "95%"], strict=True):
        cells = [cell.text for cell in table.rows[1].cells]
        assert cells[:4] == ["Rater", target, pct, "Withheld"]
        assert "population mean" in cells[4]


@pytest.mark.figures
def test_all_held_plots_identify_each_request_and_mixed_rows_keep_limits(anchored_requests, tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    data = pd.DataFrame(dict(Work=list("aabbccdd"), Rater=list("ABABCDCD"), Score=[1, 0, 0, 1]*2))
    split = mf.fit(data, person="Work", facets=["Rater"], score="Score", rating_min=0, rating_max=1,
                   interval_requests=[dict(facet="Rater", difference=("C", "A"), level=.9),
                                      dict(facet="Rater", difference=("C", "A"), level=.95),
                                      dict(facet="Rater", level=.9, contrasts={
                                          "within": {"A": 1, "B": -1}, "across": {"C": 1, "A": -1}})])
    path = tmp_path / "split.mfrm"
    split.save(path)
    monkeypatch.setattr(engine, "mfrm_estimate", fail)
    saved = mf.load_project(path)
    for a, targets, reason in [(anchored_requests, ["R3 − R1", "R3 − R2"], "population mean"),
                               (saved, ["C − A", "C − A"], "do not identify")]:
        for i, pct in [(1, "95%"), (0, "90%")]:
            ax, values = a.plot("interval", index=i).axes
            assert [t.get_text() for t in ax.get_yticklabels()] == [targets[i]]
            assert "Rater" in ax.get_xlabel() and not ax.lines and not ax.collections
            assert reason in " ".join(ax.texts[0].get_text().split())
            assert values.get_title() == f"Requested level\n{pct}"
            assert values.texts[0].get_text() == "Interval withheld"
    ax, values = saved.plot("interval", index=2, presentation="explained").axes
    assert "90% exploratory interval" in values.get_title() and len(ax.containers) == 1
    assert values.texts[-1].get_text() == "Interval withheld"
    mixed = saved.tables("intervals")[2][1]
    assert mixed.CIEligible.tolist() == [True, False]
    assert mixed.iloc[1].Interval == "" and mixed.iloc[1][["Lower", "Upper"]].isna().all()
    plots = [dict(kind="interval", index=i) for i in (1, 0)]
    bundle = saved.export(tmp_path / "requests.zip", format="zip", kind="intervals", plots=plots)
    with zipfile.ZipFile(bundle) as z:
        entries = [r for r in json.loads(z.read("manifest.json"))["Files"] if r["File"].endswith(".png")]
        assert [r["Options"]["index"] for r in entries] == [1, 0]
        assert z.read(entries[0]["File"]) != z.read(entries[1]["File"])


def test_fixed_sd_pair_and_named_request_use_observed_fine_information(ratings):
    a = mf.fit(ratings, person="Person", facets=["Rater"], score="Score",
               rating_min=0, rating_max=3, method="MML", population_sd="fixed",
               population_prior_sd=2.5, quad_points="adaptive", maxit=400, interval_requests=[PAIR])
    record = a["interval_analyses"][0]["record"]
    row = record["table"][-1]
    d = np.array(record["target_jacobian"][-1])
    h = np.array(record["calculations"][1]["information"])
    fine = np.sqrt(d @ np.linalg.inv(h) @ d)
    # Deliberately select a level between the two limits to test both code paths.
    level = 2*norm.cdf(2*abs(row["Estimate"])/(row["SE"] + fine)) - 1
    named = dict(facet="Rater", contrasts={"Panel": {"R01": 1, "R00": -1}}, level=level)
    b = compare(a, dict(PAIR, level=level), named)
    assert MESSAGE not in str(a) and str(b).count(MESSAGE) == 2
    for entry in b["interval_analyses"][-2:]:
        item, = entry["precision_notices"]
        assert item["lower"] == pytest.approx(row["Estimate"] - norm.isf((1-level)/2)*fine)
        assert item["lower"] < 0 < item["upper"]


def test_archive_rejects_mismatched_precision_evidence(fitted):
    a = compare(fitted, PAIR)
    item, = a["interval_analyses"][0]["precision_notices"]
    for key, bad in [("target", "unknown"), ("orders", [15, 31]), ("lower", None)]:
        previous = item[key]
        item[key] = bad
        a["content_fingerprint"] = project.content_fingerprint(a)
        with pytest.raises(project.ProjectError, match="precision"):
            str(a)
        item[key] = previous


def test_screen_contains_every_switch_in_directional_variance():
    rng = np.random.default_rng(9712)
    for _ in range(20):
        x = rng.normal(size=(5, 5))
        h = x @ x.T + np.eye(5)
        v, root = np.linalg.inv(h), np.linalg.cholesky(h)
        fine = np.linalg.inv(h + np.diag(rng.uniform(-.01, .01, size=5)))
        change = np.linalg.norm(root.T @ (fine-v) @ root, 2)
        for d in rng.normal(size=(20, 5)):
            width, other = (1.96*np.sqrt(d @ c @ d) for c in (v, fine))
            assert interval_precision._close((width+other)/2, width, change)
            assert not interval_precision._close(2*width, width, change)


def _plot_values(fig):
    bars, = fig.axes[0].containers
    segment, = bars.lines[2][0].get_segments()
    return bars.lines[0].get_xdata()[0], *segment[:, 0]


@pytest.mark.figures
def test_pair_figure_matches_table_and_keeps_warning_without_caption(fitted, monkeypatch, tmp_path):
    pytest.importorskip("matplotlib")
    a = compare(fitted, PAIR)
    monkeypatch.setattr(engine, "mfrm_estimate", fail)
    monkeypatch.setattr(interval_precision, "_finer_covariance", fail)
    _, table, note = a.tables("intervals")[0]
    pair = table.iloc[-1]
    for mode in ("manuscript", "explained"):
        fig = a.plot("interval", presentation=mode)
        assert [t.get_text() for t in fig.axes[0].get_yticklabels()] == [pair.Target]
        np.testing.assert_allclose(_plot_values(fig), [pair.Estimate, pair.Lower, pair.Upper], atol=1e-12, rtol=0)
        assert "lower scores" in fig.axes[0].get_xlabel()
        assert " ".join(fig._mfrm_caption["notes"][0].split()) == " ".join(note.split())
        text = " ".join(t.get_text() for t in fig.axes[1].texts)
        assert "0.000" in text and "depends on precision" in text
        assert fig._supxlabel is None
        assert (fig._suptitle is None) == (mode == "manuscript")
        assert "\n" not in fig.axes[0].get_xlabel()
        assert "R01" in fig.axes[0].get_xlabel()
        fig.savefig(tmp_path / (mode + ".svg"))
    all_rows = a.plot("interval", view="levels")
    assert len(all_rows.axes[0].containers) == len(table)
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    all_rows.set_figwidth(6.5)
    canvas = FigureCanvasAgg(all_rows)
    canvas.draw()
    title = all_rows.axes[1].title
    assert "95% exploratory interval" in title.get_text()
    assert title.get_window_extent(canvas.get_renderer()).x1 <= all_rows.bbox.x1
    assert sum("depends on precision" in t.get_text() for t in all_rows.axes[1].texts) == 1
    html = a.report("html", plots=["interval"])
    figure = html.split('<figure id="figure-1">')[1].split("</figure>")[0]
    after_svg = figure.split("</svg>")[-1]
    visible, details = after_svg.split("<details><summary>Figure notes</summary>")
    assert not visible.strip()
    assert "increasing quadrature from 15 to 29" in " ".join(details.split())
    assert "depends on precision" in figure


@pytest.mark.figures
def test_reused_name_keeps_direction_and_precision_notice_after_reload(fitted, tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    a = compare(fitted, dict(facet="Rater", contrasts={"Gap": {"R00": -1, "R01": 1}}))
    b = compare(a, dict(facet="Rater", contrasts={"Gap": {"R00": 1, "R01": -1}}))
    path = tmp_path / "reversed.mfrm"
    b.save(path)
    monkeypatch.setattr(engine, "mfrm_estimate", fail)
    saved = mf.load_project(path)
    report = saved.report("html", plots=[])
    for index, direction in enumerate(("R01 − R00", "R00 − R01")):
        fig = saved.plot("interval", index=index)
        expected = f"Gap ({direction})"
        assert f"Rater Severity Contrast “{expected}”</h2>" in report
        assert expected in str(saved)
        assert fig.axes[0].get_yticklabels()[0].get_text() == expected
        assert "depends on precision" in fig.axes[1].texts[-1].get_text()
    assert a.plot("interval").axes[0].get_yticklabels()[0].get_text() == "Gap"


@pytest.mark.figures
def test_interval_view_distinguishes_named_contrasts_and_level_requests(fitted):
    pytest.importorskip("matplotlib")
    a = compare(fitted, dict(facet="Rater"),
                dict(facet="Rater", contrasts={"Mean gap": {"R00": 1, "R01": -1}}))
    assert len(a.plot("interval").axes[0].containers) == 12
    with pytest.raises(ValueError, match="difference"):
        a.plot("interval", view="difference")
    with pytest.raises(ValueError, match="Level views"):
        a.plot("interval", index=1, view="levels")
    fig = a.plot("interval", index=1, view="difference")
    assert "severity contrast" in fig.axes[0].get_xlabel()
    assert _plot_values(fig)[0] < 0
    assert "depends on precision" in fig.axes[1].texts[-1].get_text()
    for bad in (True, np.bool_(False), -1, 2, 1.0):
        with pytest.raises(ValueError, match="index"):
            a.plot("interval", index=bad)
    for choice in (dict(facet="Other"), dict(level="R01")):
        with pytest.raises(ValueError, match="index"):
            a.plot("interval", **choice)
    assert "lower" in a.plot("interval", index=np.int64(0)).axes[0].get_xlabel()


@pytest.mark.figures
def test_prior_archive_plot_does_not_imply_a_verified_change(fitted, monkeypatch):
    pytest.importorskip("matplotlib")
    old = compare(fitted, PAIR)
    del old["interval_analyses"][0]["precision_notices"]
    old["content_fingerprint"] = project.content_fingerprint(old)
    monkeypatch.setattr(interval_precision, "_finer_covariance", fail)
    fig = old.plot("interval")
    assert "Finer check unavailable" in fig.axes[1].texts[-1].get_text()
    assert MESSAGE not in " ".join(fig._mfrm_caption["notes"][0].split())


@pytest.mark.figures
def test_fixed_sd_plot_keeps_difference_and_holds_separate(ratings):
    pytest.importorskip("matplotlib")
    for grid in ("adaptive", 31):
        a = mf.fit(ratings, person="Person", facets=["Rater"], score="Score", rating_min=0,
                   rating_max=3, method="MML", population_sd="fixed", population_prior_sd=2.5,
                   quad_points=grid, maxit=400, interval_requests=[PAIR])
        row = a.tables("intervals")[0][1].iloc[-1]
        fig = a.plot("interval")
        assert [t.get_text() for t in fig.axes[0].get_yticklabels()] == [row.Target]
        if grid == "adaptive":
            assert row.CIEligible
            np.testing.assert_allclose(_plot_values(fig), [row.Estimate, row.Lower, row.Upper], atol=1e-12, rtol=0)
        else:
            assert not row.CIEligible and not fig.axes[0].containers
            assert "Interval withheld" in fig.axes[1].texts[0].get_text()


@pytest.mark.figures
def test_positive_coding_explains_direction_and_keeps_named_severity():
    pytest.importorskip("matplotlib")
    data = pd.DataFrame(dict(Work=list("aabbcc"), Rater=list("AB"*3), Score=[1, 0, 1, 0, 0, 1]))
    a = mf.fit(data, person="Work", facets=["Rater"], score="Score", rating_min=0, rating_max=1,
               positive_facets=["Rater"], reltol=1e-11,
               interval_requests=[dict(facet="Rater", difference=("B", "A")),
                                  dict(facet="Rater", contrasts={"B-A": {"B": 1, "A": -1}})])
    pair, named = (a.plot("interval", index=i) for i in (0, 1))
    assert "higher scores" in pair.axes[0].get_xlabel()
    assert "higher scores" in a.tables("intervals")[0][2]
    assert "severity contrast" in named.axes[0].get_xlabel()
    for figure, sign in ((pair, -1), (named, 1)):
        conditional, jmle = figure.axes[0].containers
        assert conditional.lines[0].get_xdata()[0] == pytest.approx(sign*np.log(2), abs=1e-5)
        assert jmle.lines[0].get_xdata()[0] == pytest.approx(sign*np.log(4), abs=1e-5)


@pytest.mark.parametrize("sd", ["fixed", "estimate"])
def test_missing_pcm_score_names_the_affected_level_and_preserves_codes(sd, tmp_path):
    from itertools import combinations

    # Synthetic panel 1 in validation/contrast_display.md. Shift scores to 1–4.
    scores = ("013032320011203233331232313113330130311121222232"
              "031111002113013321111031121222012132311001122021")
    data = pd.DataFrame(dict(Person=np.arange(48).repeat(2),
                             Rater=np.repeat(list(combinations(["R0", "R1", "R2", "R3"], 2)), 8, axis=0).ravel(),
                             Score=np.array(list(map(int, scores))) + 1))
    a = mf.fit(data, person="Person", facets=["Rater"], score="Score", rating_min=1, rating_max=4,
               model="PCM", step_facet="Rater", method="MML", noncenter_facet="Person", population_sd=sd, quad_points="adaptive",
               reltol=1e-11, maxit=400,
               interval_requests=[dict(facet="Rater", difference=("R1", "R0")),
                                  dict(facet="Rater", contrasts={"Gap": {"R1": 1, "R0": -1}})])
    path = tmp_path / "missing.mfrm"
    a.save(path)
    b = mf.load_project(path)
    gap = "Score 4 was never observed for Rater R3."
    assert str(a) == str(b) and str(b).count(gap) == 1
    assert str(b).count("Interval withheld.") == 2
    for _, table, note in b.tables("intervals"):
        assert gap in note
        assert not table.CIEligible.any()
        assert table.iloc[-1].Reason in {"category_and_endpoint_support", "stat.category.unobserved_owner_endpoint"}
    assert gap in " ".join(b.report(kind="intervals").split())
