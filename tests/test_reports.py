"""Retained predictions and portable reports, without changing the fitted model."""
import hashlib
import io
import json
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd
import pytest

import mfrmpy


@pytest.fixture(scope="module", params=[("RSM", "JMLE"), ("PCM", "JMLE"), ("RSM", "MML")])
def analysis(request):
    rng = np.random.default_rng(110)
    data = pd.DataFrame([
        (f"受験者{p:03d}", f"R{r}", f"T{t}", int(rng.choice([1, 2, 3], p=[.2, .3, .5])))
        for p in range(35) for r in range(3) for t in range(3)
    ], columns=["Person", "Rater", "Task", "Score"])
    return mfrmpy.fit(data, outputs="standard", person="Person", facets=["Rater", "Task"], score="Score",
                         rating_min=1, rating_max=3, model=request.param[0], method=request.param[1],
                         step_facet="Task" if request.param[0] == "PCM" else None,
                         positive_facets=["Rater"], maxit=100)


def test_fair_average_matches_independent_category_probabilities(analysis):
    result = analysis["result"]
    config, params = result["config"], result["params"]
    frame = analysis.tables("fair_average")[0][1]
    assert not frame.SupportsFormalInference.any()
    assert frame.FairZ.notna().all()
    for row in frame.itertuples():
        location = (result["facets"]["person"].set_index("Person").loc[row.Level, "Estimate"]
                    if row.Facet == "Person" else params["facets"][row.Facet][config["facet_levels"][row.Facet].index(row.Level)])
        other_mean = sum(config["facet_signs"][facet] * np.mean(values)
                         for facet, values in params["facets"].items() if facet != row.Facet)
        if row.Facet != "Person":
            location *= config["facet_signs"][row.Facet]
            other_mean += result["facets"]["person"].Estimate.mean()
        if config["model"] == "RSM":
            steps = params["steps"]
        elif row.Facet == "Task":
            steps = params["steps_mat"][config["facet_levels"]["Task"].index(row.Level)]
        else:
            steps = np.mean(params["steps_mat"], axis=0)
        for metric, eta in (("FairM", location + other_mean), ("FairZ", location)):
            weights = np.array([1., np.exp(eta - steps[0]), np.exp(2 * eta - sum(steps))])
            expected = np.dot([1., 2., 3.], weights / weights.sum())
            assert getattr(row, metric) == pytest.approx(expected, abs=1e-12)
    assert (frame.loc[frame.Facet.eq("Rater"), "FairM"] != frame.loc[frame.Facet.eq("Rater"), "FairZ"]).any()


@pytest.mark.installed
def test_reports_roundtrip_without_refitting_or_optional_dependencies(analysis, tmp_path, monkeypatch):
    from mfrmpy._core import engine
    path = tmp_path / "saved.mfrm"
    analysis.save(path)
    def forbidden(*args, **kwargs):
        pytest.fail("Export must reuse retained results")
    monkeypatch.setattr(engine, "mfrm_estimate", forbidden)
    monkeypatch.setattr(engine, "mfrm_diagnostics", forbidden)
    restored = mfrmpy.load_project(path)
    text = restored.report(kind="fair_average")
    assert "受験者034" in text and "FairZStatus" in text and "No fair-score SE" in " ".join(text.split())
    output = restored.export(tmp_path / "結果.out.txt", format="out", kind="fair_average")
    assert output.read_text(encoding="utf-8") == text
    bundle = restored.export(tmp_path / "結果.zip", format="zip", kind="fair_average", plots=[])
    with zipfile.ZipFile(bundle) as archive:
        assert archive.read("report.out").decode("utf-8") == text
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["AnalysisID"] == analysis["analysis_id"]
        assert {r["File"] for r in manifest["Files"]} == set(archive.namelist()) - {"manifest.json"}
        for record in manifest["Files"]:
            assert hashlib.sha256(archive.read(record["File"])).hexdigest() == record["SHA256"]
        csv_manifest = pd.read_csv(io.BytesIO(archive.read("tables/00_manifest.csv")))
        for row in csv_manifest.itertuples():
            assert hashlib.sha256(archive.read("tables/" + row.File)).hexdigest() == row.SHA256
    script = """
import importlib.abc, sys
class NoPlots(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'matplotlib', 'streamlit', 'tkinter', 'docx'}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, NoPlots())
import mfrmpy
analysis = mfrmpy.load_project(sys.argv[1])
analysis.export(sys.argv[2], format="out")
analysis.export(sys.argv[3], format="zip", plots=[])
analysis.export(sys.argv[2] + ".tex", format="latex", kind="design")
"""
    subprocess.run([sys.executable, "-I", "-c", script, str(path), str(output), str(bundle)], check=True)


def test_fair_average_calibration_hold_and_long_text(analysis, tmp_path, monkeypatch):
    held = mfrmpy.fit(analysis["input_data"], outputs="standard", **(analysis["fit_settings"] | {"maxit": 1}))
    frame = held.tables("fair_average")[0][1]
    assert frame.FairM.isna().all() and frame.FairZ.isna().all()
    assert frame.FairMStatus.eq("withheld_calibration").all()
    assert "stat.estimation.optimizer_termination_unverified" in held.report()
    from mfrmpy._reports import render_text
    label = "日本語" * 100
    table = pd.DataFrame({"ID": [label, "last\nrow"], **{f"col{i}": [i, i] for i in range(30)}})
    with pd.option_context("display.max_rows", 1, "display.max_columns", 1, "display.max_colwidth", 1):
        text = render_text(analysis, [("test", table, label)])
    assert label in text and "col29" in text and "last\\nrow" in text
    target = tmp_path / "retained.out"
    target.write_text("previous")
    with pytest.raises(ValueError):
        analysis.export(target, format="out", kind="no such table")
    assert target.read_text() == "previous"
    target = tmp_path / "retained.zip"
    target.write_bytes(b"previous")
    def fail(*args, **kwargs):
        raise RuntimeError("plot failure")
    monkeypatch.setattr(mfrmpy.Analysis, "plot", fail)
    with pytest.raises(RuntimeError, match="plot failure"):
        analysis.export(target, format="zip", plots=["fair_average"])
    assert target.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".mfrmpy-report-*"))


def test_pending_diagnostics_and_gd_report(tmp_path):
    data = pd.DataFrame([(p, r, (p + r) % 3) for p in range(20) for r in range(4)], columns=["P", "R", "Y"])
    fitted = mfrmpy.fit(data, person="P", facets=["R"], score="Y", rating_min=0, rating_max=2)
    text = fitted.report()
    assert "Computed outputs: none" in text and "Fair Average Scores" not in text
    with pytest.warns(UserWarning, match="outputs='measures'"):
        assert not fitted.tables("fair_average")
    gd = mfrmpy.fit(data, workflow="gd", gd_settings=dict(object_facet="P", random_facets=["R"], score_col="Y"))
    assert "G/D: observed_coefficients" in gd.report()
    assert "FACETS" not in gd.report()
    assert gd.export(tmp_path / "gd.zip", format="zip", plots=[]).is_file()


@pytest.mark.figures
def test_zip_figures_have_explicit_scope_and_match_fair_table(analysis, tmp_path):
    options = [{"kind": "fair_average", "facet": "Rater", "statistic": "FairZ"}]
    if analysis["result"]["config"]["model"] == "PCM":
        options.append({"kind": "category", "level": "T1"})
    path = analysis.export(tmp_path / "plots.zip", format="zip", plots=options)
    with zipfile.ZipFile(path) as archive:
        assert archive.read("plots/01_fair_average.png").startswith(b"\x89PNG\r\n\x1a\n")
        assert b"<svg" in archive.read("plots/01_fair_average.svg")
        manifest = json.loads(archive.read("manifest.json"))
        figures = [entry for entry in manifest["Files"] if entry["Type"] == "figure"]
        assert len(figures) == 2 * len(options)
        assert figures[0]["Options"] == options[0] and figures[0]["Caption"]
    fig = analysis.plot(**options[0])
    frame = analysis.tables("fair_average")[0][1].query("Facet == 'Rater'")
    np.testing.assert_allclose(fig._mfrm_hover_points[0][0].get_offsets()[:, 1], frame.FairZ)
    fig.clear()
    if analysis["result"]["config"]["model"] == "PCM":
        from mfrmpy._core.desktop_outputs import figure_choices
        analysis.export(path, format="zip", kind="fair_average")
        with zipfile.ZipFile(path) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            pngs = [entry for entry in manifest["Files"] if entry["File"].endswith(".png")]
            assert [entry["Options"] for entry in pngs] == [options for _, options in figure_choices(analysis)]


def test_report_groups_retained_tables_without_renaming_the_data(analysis):
    titles = [title for title, _, _ in analysis.tables()]
    report = analysis.report()
    assert report.index("Table 2   Data Summary") < report.index("Table 7   Facet Measurement Report")
    assert report.index("Measures and Fit") < report.index("Table 8.1   Rating Scale")
    assert "FACETS table numbers identify related topics only" in report
    assert all(title in report for title in titles)
    assert [title for title, _, _ in analysis.tables()] == titles
    selected = analysis.report(kind="fair_average")
    assert "Table 7   Facet Measurement Report" in selected and "Fair Average Scores" in selected
    assert "Table 2 " not in selected and "Table 8.1 " not in selected
    assert "受験者034" in selected and "FairZStatus" in selected
    screened = analysis.diagnose(bias_requests=[dict(facet_a="Rater", facet_b="Task")])
    bias = screened.report(kind="bias")
    assert "Table 13   Bias Report" in bias and "Bias: Rater × Task" in bias
    assert "Table 13 " not in report


@pytest.mark.figures
def test_print_defaults_and_separate_html_numbering(analysis):
    from matplotlib import colors, rcParams
    from matplotlib.text import Text

    options = {"level": "T0"} if analysis["result"]["config"]["model"] == "PCM" else {}
    before = rcParams["axes.facecolor"]
    figure = analysis.plot("category", **options)
    axes = figure.axes[0]
    assert rcParams["axes.facecolor"] == before
    assert figure.get_facecolor() == axes.get_facecolor() == colors.to_rgba("white")
    assert not any(line.get_visible() for line in axes.get_xgridlines() + axes.get_ygridlines())
    assert not axes.get_legend().get_frame_on()
    assert len({line.get_marker() for line in axes.lines}) == 3
    from matplotlib import colormaps
    viridis = {colors.to_hex(colormaps["viridis"](i)) for i in range(256)}
    assert all(colors.to_hex(line.get_color()) in viridis for line in axes.lines)
    assert all(8 <= text.get_fontsize() <= 14 for text in figure.findobj(Text) if text.get_text())
    np.testing.assert_allclose(sum(line.get_ydata() for line in axes.lines), 1, atol=1e-12)
    figures = [{"kind": "category", **options}, "fair_average"]
    report = analysis.report("html", plots=figures)
    assert '<html lang="en">' in report and "受験者034" in report
    intro, checks = report.split("<details><summary>Estimation and numerical checks</summary>")
    assert "<h1>Many-facet Rasch analysis of 315 ratings</h1>" in intro
    config = analysis["result"]["config"]
    assert {"RSM": "Rating scale model (RSM)", "PCM": "Partial credit model (PCM)"}[config["model"]] in intro
    assert {"MML": "marginal maximum likelihood (MML)",
            "JMLE": "joint maximum likelihood estimation (JMLE)"}[config["method"]] in intro
    assert "general tables are exploratory" in intro and "Run qualification:" not in intro
    assert "SupportsFormalInference=FALSE" in checks.split("</details>")[0]
    assert report.count("<strong>Table ") == len(analysis.tables())
    assert report.count("<strong>Figure ") == report.count("<svg") == 2
    contents = report.split("<nav>")[1].split("</nav>")[0]
    for kind, count in (("Table", len(analysis.tables())), ("Figure", 2)):
        for number in range(1, count + 1):
            target = f"{kind.lower()}-{number}"
            assert report.count(f'id="{target}"') == 1
            title = report.split(f'id="{target}"')[1].split("<h2>")[1].split("</h2>")[0]
            assert f'href="#{target}">{kind} {number}. {title}</a>' in contents
    assert report.index("<strong>Figure 1") < report.index("<svg") < report.index("<strong>Figure 2")
    assert '<em>Note.</em>' in report and '<table border="1"' not in report


@pytest.mark.figures
def test_short_figure_notes_keep_detailed_metadata_and_html_controls(analysis):
    info = analysis.plot("information", presentation="explained")
    sentence = "Exploratory SE for one rating with calibration held fixed."
    assert info._supxlabel.get_text() == sentence
    assert "SupportsFormalInference=FALSE" in info._mfrm_caption["notes"][0]
    bare = analysis.plot("information")
    assert bare._supxlabel is None and bare._mfrm_caption == info._mfrm_caption
    for left, right in zip(bare.axes, info.axes, strict=True):
        for a, b in zip(left.lines, right.lines, strict=True):
            np.testing.assert_equal(a.get_xydata(), b.get_xydata())
    for mode in ("manuscript", "explained"):
        html = analysis.report("html", plots=["information"], presentation=mode)
        fragment = html.split('<figure id="figure-1">')[1].split("</figure>")[0].split("</svg>")[-1]
        visible, extra = fragment.split("<details><summary>Figure notes</summary>")
        assert "SupportsFormalInference" not in visible
        assert visible.count(sentence) == int(mode == "manuscript")
        assert "SupportsFormalInference=FALSE" in extra


@pytest.mark.figures
def test_disconnected_mml_warning_stays_in_standalone_figures(tmp_path, monkeypatch):
    from itertools import combinations
    from mfrmpy._core import engine
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.text import Text
    data = mfrmpy.load_example()
    split = data[data.Person.isin(data.Person.unique()[:15]) == data.Rater.isin(["R1", "R3"])]
    fit = mfrmpy.fit(split, person="Person", score="Score", facets=["Rater", "Task", "Criterion"],
                     rating_min=0, rating_max=5, method="MML", outputs="measures",
                     population_sd="estimate", quad_points="adaptive")
    fit.save(tmp_path / "split.mfrm", include_extra_data=True)
    monkeypatch.setattr(engine, "mfrm_estimate", lambda *a, **k: pytest.fail("unexpected refit"))
    restored = mfrmpy.load_project(tmp_path / "split.mfrm")
    compared = restored.diagnose(outputs=[], interval_requests=[dict(facet="Rater", difference=("R1", "R2"))])
    assert pd.isna(compared.tables("interval")[0][1].Estimate.iloc[-1])
    assert "Interval withheld. The point estimate is also withheld." in str(compared)
    assert "Do not compare unlinked groups" in str(compared)
    intro = compared.report("html", plots=[]).split("<details>")[0]
    assert "<h1>Many-facet Rasch analysis of 480 ratings</h1>" in intro
    assert "Do not compare unlinked groups" in intro and "population distribution" in intro
    for kind in ("wright", "facet", "rater_severity", "pathway", "fit_pathway", "bubble", "fair_average"):
        fig = restored.plot(kind)
        explained = fit.plot(kind, presentation="explained")
        assert fig._mfrm_caption == explained._mfrm_caption
        assert "disconnected" in explained._supxlabel.get_text()
        warning = fig._supxlabel
        assert "Do not compare unlinked groups" in warning.get_text()
        assert "population distribution" in warning.get_text()
        canvas = FigureCanvasAgg(fig)
        canvas.draw()
        bounds = warning.get_window_extent(canvas.get_renderer())
        assert all(fig.bbox.contains(*point) for point in bounds.get_points())
        if kind == "bubble":
            ax = fig.axes[0]
            assert ax.get_legend().get_title().get_text() == "Size by rating count"
            sizes = np.concatenate([artist.get_sizes() for artist, _ in fig._mfrm_hover_points])
            points = pd.concat([rows for _, rows in fig._mfrm_hover_points])
            assert set(points.SEUse) == {"screening_only", "withheld"}
            assert set(points.N_Fit) == {120, 240}
            np.testing.assert_array_equal(sizes, np.where(points.N_Fit == 120, 65, 300))
            boxes = [Text.get_window_extent(t, canvas.get_renderer()) for t in ax.texts]
            assert len(boxes) == len(points)
            assert not any(a.overlaps(b) for a, b in combinations(boxes, 2))
        for ax, other in zip(fig.axes, explained.axes, strict=True):
            assert not bounds.overlaps(ax.get_tightbbox(canvas.get_renderer()))
            for left, right in zip(ax.collections, other.collections, strict=True):
                np.testing.assert_array_equal(left.get_offsets(), right.get_offsets())
    assert restored.plot("category")._supxlabel is None
    estimates = restored.plot("bubble", facet="Task").axes[0]
    assert estimates.get_legend().get_title().get_text() == "Size by ModelSE"
    counts = restored.plot("bubble", facet="Rater").axes[0]
    assert counts.get_legend().get_title().get_text() == "Size by rating count"


def test_figure_details_are_escaped_and_deduplicated():
    from mfrmpy._core.figure_presentation import caption_html

    warning = "Intervals withheld."
    caption = dict(title="A & B", notes=["Intervals\nwithheld.", "<extra>"])
    html = caption_html(caption, brief=warning, guide="<extra>")
    assert html.count(warning) == 1 and html.count("&lt;extra&gt;") == 1
    assert "<extra>" not in html and "A &amp; B" in html
    assert html.index(warning) < html.index("<details>")
    assert not caption_html(dict(notes=[]))


def _band_bottom(patch):
    # axhspan may draw a Polygon or Rectangle. Keep the y coordinate in logits.
    return patch.get_path().get_extents(patch.get_patch_transform()).ymin


@pytest.mark.figures
@pytest.mark.parametrize("metric", ["FairM", "FairZ"])
def test_person_fair_average_bands(analysis, metric, tmp_path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    path = tmp_path / "bands.mfrm"
    analysis.save(path)
    opened = mfrmpy.load_project(path)
    fig = opened.plot("wright", view="panels", statistic=metric)
    FigureCanvasAgg(fig).draw()
    left = fig.axes[0]
    assert len(left.patches) == 3
    cuts = np.array([_band_bottom(bar) for bar in left.patches[1:]])
    result = opened["result"]
    cfg, params = result["config"], result["params"]
    steps = params["steps"] if cfg["model"] == "RSM" else params["steps_mat"].mean(axis=0)
    shift = sum(cfg["facet_signs"][name]*v.mean() for name,v in params["facets"].items())
    for i, theta in enumerate(cuts):
        eta = theta + (shift if metric == "FairM" else 0.)
        weights = [1., np.exp(eta-steps[0]), np.exp(2*eta-sum(steps))]
        assert np.average([1,2,3], weights=weights) == pytest.approx(i+1.5, abs=1e-10)
    people = result["facets"]["person"]
    fair = opened.tables("fair_average")[0][1].query('Facet=="Person"').set_index("Level")
    np.testing.assert_array_equal(np.searchsorted(cuts, people.Estimate)+1,
                                  np.floor(fair.loc[people.Person, metric]+.5))
    # Positive rater coefficients must appear as leniency in the table and be inverted for severity.
    np.testing.assert_allclose(fig.axes[1].collections[0].get_offsets()[:,1], -params["facets"]["Rater"])
    assert metric in " ".join(fig._mfrm_caption["notes"])
    assert all(ax.get_ylim()==left.get_ylim() for ax in fig.axes)
    if cfg["model"]=="PCM":
        with pytest.raises(ValueError, match="single step"):
            opened.plot("wright", view="panels", statistic=metric, level="T0")


@pytest.mark.figures
def test_anchored_fair_average_bands_are_not_category_steps():
    df = pd.DataFrame(dict(Work=list("aabbccdd"), Rater=list("AB"*4), Score=[0,1,1,0,0,1,1,0]))
    fit = mfrmpy.fit(df, method="JMLE", person="Work", facets=["Rater"], score="Score",
                     rating_min=0, rating_max=1, outputs="measures",
                     anchors=[dict(Facet="Rater", Level=r, Anchor=1.25) for r in "AB"])
    for metric, expected in [("FairM",1.25),("FairZ",0.)]:
        fig = fit.plot("wright", view="panels", statistic=metric)
        assert _band_bottom(fig.axes[0].patches[1]) == pytest.approx(expected)
    with pytest.raises(ValueError, match="panels"):
        fit.plot("wright", statistic="FairM")
    with pytest.raises(ValueError, match="distinct"):
        fit.plot("wright", view="panels", levels=["A","A"])
    with pytest.raises(ValueError, match="available"):
        fit.plot("wright", view="panels", levels=["C"])


@pytest.mark.figures
def test_wright_tile_colours_match_person_table(analysis, tmp_path, monkeypatch):
    from matplotlib import colormaps
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from mfrmpy._core import engine

    path = tmp_path/"people.mfrm"
    analysis.save(path)
    monkeypatch.setattr(engine, "mfrm_estimate", lambda *a, **k: pytest.fail("unexpected refit"))
    saved = mfrmpy.load_project(path)
    cfg = saved["result"]["config"]
    people = saved["result"]["facets"]["person"]
    scores = saved.tables("fair_average")[0][1].query("Facet == 'Person'").set_index("Level")
    fair = scores.loc[people.Person, "FairM"].to_numpy()
    for level in (["T0","T1"] if cfg["model"] == "PCM" else [None]):
        fig = saved.plot("wright", level=level)
        FigureCanvasAgg(fig).draw()
        left = fig.axes[0]
        legend, = left.child_axes
        assert legend.get_xlabel() == ("Fair Average\nMean steps" if level else "Fair Average")
        assert legend.get_xlim() == pytest.approx((1, 3))
        assert len(left.patches) == len(people)
        for bottom in {bar.get_y() for bar in left.patches}:
            tiles = [b for b in left.patches if b.get_y() == bottom]
            top = bottom + tiles[0].get_height()
            inside = (people.Estimate > bottom) & (people.Estimate <= top)
            if bottom == min(b.get_y() for b in left.patches):
                inside |= people.Estimate.eq(bottom)
            assert [b.get_x() for b in tiles] == list(range(inside.sum()))
            expected = colormaps["viridis"]((np.sort(fair[inside])-1)/2)
            np.testing.assert_allclose([b.get_facecolor() for b in tiles], expected)


@pytest.mark.figures
def test_wright_histogram_handles_ties_missing_scores_and_large_groups(monkeypatch):
    from matplotlib.figure import Figure
    from mfrmpy._core import visual_maps as maps

    for n in (3, 83):
        people = pd.DataFrame(dict(Person=np.arange(n), Estimate=np.zeros(n)))
        edges = maps._person_bins(people.Estimate.to_numpy())
        np.testing.assert_allclose(edges, [-.25,.25])
        a = {"result":{"config":{"rating_min":0,"rating_max":5}}}
        scores = pd.DataFrame(dict(Facet="Person", Level=np.arange(n)[::-1],
                                   FairM=[np.nan, *np.linspace(4,1,n-1)]))
        monkeypatch.setattr(maps, "fair_scores", lambda _: scores)
        np.testing.assert_allclose(maps._person_fair(a, people),scores.FairM[::-1])
        ax = Figure().subplots()
        maps.person_histogram(ax, people, a, edges)
        assert "1 in grey" in ax.get_xlabel()
        if n == 3:
            assert len(ax.patches) == 3
        else:
            assert len(ax.collections[0].get_paths()) == n
        scores["FairM"] = np.nan
        ax = Figure().subplots()
        maps.person_histogram(ax, people, a, edges)
        assert not ax.child_axes and sum(p.get_width() for p in ax.patches)==n


@pytest.mark.figures
def test_wright_large_panel_adds_colour_only_after_measures(monkeypatch):
    from mfrmpy._core import engine
    r, w = np.indices((12, 10)).reshape(2, -1)
    data = pd.DataFrame(dict(Work=w, Rater=r, Score=((r+w) % 10 < 2 + 2*(r % 4)).astype(int)))
    fit = mfrmpy.fit(data, person="Work", facets=["Rater"], score="Score", rating_min=0, rating_max=1)
    monkeypatch.setattr(engine, "mfrm_estimate", lambda *a, **k: pytest.fail("unexpected refit"))
    plain = fit.plot("wright").axes[0]
    assert not plain.child_axes and sum(b.get_width() for b in plain.patches) == 10
    detailed = fit.diagnose(outputs="measures")
    left = detailed.plot("wright").axes[0]
    assert len(left.patches) == 10 and left.child_axes[0].get_xlabel() == "Fair Average"
    assert left.child_axes[0].get_xlim() == pytest.approx((0, 1))
    assert not detailed.plot("wright", view="panels").axes[0].child_axes


@pytest.mark.figures
def test_wright_map_never_counts_free_endpoint_proxies(tmp_path):
    df = pd.DataFrame(dict(Work=list("aabbccdd"), Rater=list("AB"*4), Score=[1,1,0,1,1,1,1,0]))
    args = dict(person="Work", facets=["Rater"], score="Score", rating_min=0, rating_max=1,
                method="JMLE", outputs="measures")
    for tol in (1e-5,1e-11):
        fit = mfrmpy.fit(df, **args, reltol=tol)
        fit.save(tmp_path/f"{tol}.mfrm")
        saved = mfrmpy.load_project(tmp_path/f"{tol}.mfrm")
        ax = saved.plot().axes[0]
        assert sum(b.get_width() for b in ax.patches)==2
        assert "2 withheld" in ax.get_title()
        assert ax.get_ylim()[1]<2
        left = saved.plot(view="panels").axes[0]
        assert len(left.collections[0].get_offsets())==2
    unfinished = mfrmpy.fit(df, **args, maxit=1)
    for view in (None,"panels"):
        ax = unfinished.plot(view=view).axes[0]
        assert not ax.collections and not ax.patches
        assert "Non-converged" in ax.texts[0].get_text()


@pytest.mark.figures
def test_paired_plot_retains_both_scales_without_caption():
    a = [0]*26 + [1]*14
    rows = pd.DataFrame(dict(p=list(range(40))*2, r=["A"]*40+["B"]*40,
                             s=a+[1-v for v in a]))
    x = mfrmpy.fit(rows, person="p", facets=["r"], score="s", rating_min=0, rating_max=1,
                   method="JMLE", interval_requests=[dict(facet="r", difference=["A","B"])])
    ax, values = x.plot("interval").axes
    labels = [tick.get_text() for tick in ax.get_yticklabels()]
    assert "Conditional" in labels[0] and "JMLE" in labels[1]
    assert [item.get_text() for item in values.texts] == [
        "0.619 [-0.067, 1.347]", "1.238 [0.319, 2.157]"]
