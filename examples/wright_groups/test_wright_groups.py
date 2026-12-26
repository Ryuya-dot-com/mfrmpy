"""Regression tests for the standalone grouped Wright map."""
from base64 import b64decode
from io import BytesIO
import itertools
import json
import re
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import pytest

mpl = pytest.importorskip("matplotlib")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_hex

import mfrmpy as mf
from mfrmpy._core import engine
import demo
from wright_groups import PALETTES, _distribution, _join, _pack, _palette, _spread, wright_map


@pytest.fixture(scope="module")
def writing():
    return demo.example()


@pytest.mark.parametrize("color,split", [
    (c, s) for c, s in itertools.product(("School", "Format", "Year"), (None, "School", "Format", "Year"))
    if c != s
])
def test_positions_and_layout(writing, color, split):
    fit, roster = writing
    with patch.object(engine, "mfrm_estimate", side_effect=AssertionError("unexpected refit")):
        fig = wright_map(fit, roster.sample(frac=1, random_state=21), color=color,
                         split=split, min_person_width=420)
    renderer = FigureCanvasAgg(fig).get_renderer()
    fig.draw(renderer)
    ax, = fig.axes
    points = {a.get_gid(): a.get_offsets()[0] for a in ax.collections}
    estimates = fit["result"]["facets"]["person"].Estimate
    assert len(points) == len(estimates) == 30
    np.testing.assert_array_equal([points[f"point-{i}"][1] for i in range(30)], estimates)
    assert len(set(map(tuple, points.values()))) == 30
    labels = [t for t in ax.texts if t.get_text().startswith("n = ")]
    assert sum(int(t.get_text()[4:]) for t in labels) == 30
    bounds = [t.get_window_extent(renderer) for t in ax.texts]
    for box in bounds:
        assert fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1)
    assert not any(a.overlaps(b) for a, b in itertools.combinations(bounds, 2))
    expected = np.r_[fit["result"]["params"]["steps"], fit["result"]["facets"]["others"].Estimate]
    actual = [line.get_ydata()[0] for line in ax.lines if line.get_marker() == "_"]
    np.testing.assert_array_equal(sorted(actual), sorted(expected))


def test_long_roster_missing_and_conflicting_assignments(writing):
    fit, roster = writing
    people = fit["result"]["facets"]["person"]
    long = pd.concat([roster, roster], ignore_index=True)
    grouped = _join(people, long, "Person", "School", "Format")
    assert grouped.color.tolist() == roster.School.tolist()
    assert grouped.split.tolist() == roster.Format.tolist()
    missing = roster.iloc[1:].copy()
    missing.loc[3, "School"] = None
    assert _join(people, missing, "Person", "School", None).color.eq("Missing").sum() == 2
    long.loc[0, "School"] = "South"
    with pytest.raises(ValueError, match="Conflicting"):
        _join(people, long, "Person", "School", None)
    with pytest.raises(ValueError, match="distinct"):
        _join(people, roster, "Person", "School", "School")
    with pytest.raises(ValueError, match="No roster IDs"):
        _join(people, roster.assign(Person="X" + roster.Person), "Person", "School", None)


def test_old_project_retains_values_and_labels(writing, tmp_path):
    fit, roster = writing
    path = tmp_path / "writing.mfrm"
    fit.save(path)
    before = path.read_bytes()
    reopened = mf.load_project(path)
    roster = roster.copy()
    roster["所属"] = roster.School.map({"Central": "中央", "North": "北", "South": "南"})
    fig = wright_map(reopened, roster, color="所属")
    assert {"中央", "北", "南"} <= {t.get_text() for t in fig.axes[0].texts}
    for ext in ("pdf", "svg"):
        fig.savefig(tmp_path / ("wright." + ext))
    assert before == path.read_bytes()
    assert "screening_only" in fig._mfrm_caption["notes"][0]


def test_separation_cannot_be_bypassed():
    ratings = pd.DataFrame(dict(Work=list("aabbccddee"), Rater=list("ABABCDCDBC"),
                                Score=[1, 0, 0, 1]*2 + [1, 0]))
    fit = mf.fit(ratings, outputs="standard", person="Work", facets=["Rater"], score="Score",
                 rating_min=0, rating_max=1, method="JMLE")
    fig = wright_map(fit, ratings, person="Work", color="Rater")
    assert "Score separation" in fig.axes[0].texts[0].get_text()
    assert not fig.axes[0].collections


@pytest.mark.parametrize("rule", [31, "adaptive"])
def test_disconnected_raters_keep_the_standard_warning(writing, rule, tmp_path):
    from companion import values
    data = mf.load_example()
    split = data[data.Person.isin(data.Person.unique()[:15]) == data.Rater.isin(["R1", "R3"])]
    # Doubling the rows restores all marginal counts without linking either panel.
    with pytest.warns(UserWarning, match="Repeated person-facet cells"):
        fit = mf.fit(pd.concat([split, split], ignore_index=True), person="Person",
                     facets=["Rater", "Task", "Criterion"], score="Score", rating_min=0,
                     rating_max=5, method="MML", outputs="measures", quad_points=rule)
    fit.save(tmp_path / "split.mfrm")
    with patch.object(engine, "mfrm_estimate", side_effect=AssertionError("unexpected refit")):
        fit = mf.load_project(tmp_path / "split.mfrm")
        fig = wright_map(fit, writing[1], color="School")
        assert "disconnected" in fig._supxlabel.get_text()
        for view in (fig, fit.plot("wright")):
            assert "Repeated ratings" in view.axes[0].texts[0].get_text()
            assert "disconnected" in view._supxlabel.get_text().lower()
            assert not view.axes[0].collections
        assert "Do not compare unlinked groups" in str(fit)
        summary = fit.summary().set_index("Field").Value
        assert "Repeated ratings" in summary.UncertaintyWithheld
        assert "disconnected" in summary.Caution
        scores = fit.tables("person_scores")[0][1]
        assert scores.ComparisonCaution.str.contains("Do not compare").all()
        assert scores.PosteriorSD.isna().all()
        with pytest.raises(ValueError, match="connected rating groups"):
            values(fit)


def test_grouped_map_uses_only_reportable_person_locations():
    patterns = ["1111", "0000", "1010", "0101", "1000", "0111"]
    ratings = pd.DataFrame([(f"p{i}", r, int(y)) for i, row in enumerate(patterns)
                            for r, y in zip("ABCD", row)], columns=["Person", "Rater", "Score"])
    roster = pd.DataFrame(dict(Person=[f"p{i}" for i in range(6)], Group=["A", "B"] * 3))
    fit = mf.fit(ratings, person="Person", facets=["Rater"], score="Score",
                 rating_min=0, rating_max=1, method="MML", outputs="measures", quad_points=3)
    scores = fit.tables("person_scores")[0][1].set_index("Person").EAP.dropna()
    assert set(scores.index) == {"p2", "p3"}
    fig = wright_map(fit, roster, color="Group")
    assert "4 person locations withheld" in fig._supxlabel.get_text()
    points = [c.get_offsets()[0, 1] for c in fig.axes[0].collections]
    np.testing.assert_allclose(sorted(points), sorted(scores))


def test_companion_rejects_repeats_even_in_connected_groups():
    from companion import values
    data = mf.load_example()
    with pytest.warns(UserWarning, match="Repeated person-facet cells"):
        fit = mf.fit(pd.concat([data, data], ignore_index=True), person="Person",
                     facets=["Rater", "Task", "Criterion"], score="Score", rating_min=0,
                     rating_max=5, method="MML", outputs="measures", quad_points="adaptive")
    with pytest.raises(ValueError, match="Repeated ratings"):
        values(fit)


def test_pcm_requires_retained_owner(writing):
    _, roster = writing
    fit = mf.fit(mf.load_example(), person="Person", facets=["Rater", "Task", "Criterion"],
                 score="Score", rating_min=0, rating_max=5, model="PCM", method="JMLE",
                 step_facet="Criterion", outputs="measures")
    with pytest.raises(ValueError, match="PCM"):
        wright_map(fit, roster, color="School")
    fig = wright_map(fit, roster, color="School", level="Content")
    assert "PCM · Criterion = Content" in {t.get_text() for t in fig.axes[0].texts}


def test_overcrowding_is_explicit():
    with pytest.raises(ValueError, match="coincident"):
        _pack(np.repeat(1., 10), .1)
    with pytest.raises(ValueError, match="facet labels"):
        _spread(np.repeat(1., 30), .1, 0, 2)


@pytest.mark.parametrize("scale", ["count", "density"])
@pytest.mark.parametrize("width,adjust", [(.25, 1.6), (.5, 1.), (1., .6)])
def test_distribution_units_and_bandwidth(writing, scale, width, adjust):
    fit, _ = writing
    values = fit["result"]["facets"]["person"].Estimate.to_numpy()
    with patch.object(engine, "mfrm_estimate", side_effect=AssertionError("unexpected refit")):
        fig = wright_map(fit, scale=scale, binwidth=width, adjust=adjust)
    main, hist = fig.axes
    assert main.get_ylim() == hist.get_ylim()
    assert hist.xaxis_inverted() and hist.get_xlim()[1] == 0
    assert not main.collections
    multiplier = len(values)*width
    for rect in hist.patches:
        start = rect.get_y()
        count = np.count_nonzero((values >= start) & (values < start + width))
        assert rect.get_height() == pytest.approx(width)
        assert rect.get_width() == pytest.approx(count if scale == "count" else count / multiplier)
        assert hist.get_ylim()[0] <= start < start + width <= hist.get_ylim()[1]
    area = sum(p.get_height()*p.get_width() for p in hist.patches)
    assert area == pytest.approx(multiplier if scale == "count" else 1)

    curve, = [line for line in hist.lines if line.get_gid() == "density-curve"]
    # Independent sum of univariate Gaussian densities at each plotted logit.
    h = np.std(values, ddof=1) * len(values)**(-.2) * adjust
    z = (curve.get_ydata()[:, None] - values) / h
    expected = np.exp(-.5*z*z).mean(axis=1) / (h*np.sqrt(2*np.pi))
    if scale == "count":
        expected *= multiplier
    np.testing.assert_allclose(curve.get_xdata(), expected, atol=1e-13)
    assert hist.get_xlim()[0] >= expected.max()
    assert len(main.lines) and any("point estimates" in s for s in fig._mfrm_caption["notes"])


@pytest.mark.parametrize("palette", PALETTES)
def test_palette_changes_ink_only(writing, palette):
    fit, roster = writing
    long = pd.concat([roster, roster], ignore_index=True)
    fig = wright_map(fit, long, color="School", split="Format", distribution="kde", palette=palette)
    ax, hist = fig.axes
    points = {p.get_gid(): p for p in ax.collections}
    expected = fit["result"]["facets"]["person"].Estimate
    np.testing.assert_array_equal([points[f"point-{i}"].get_offsets()[0, 1] for i in range(30)], expected)
    assert sum(p.get_width() for p in hist.patches) == len(points) == 30
    colors = _palette(palette)
    assert {to_hex(p.get_facecolor()[0]) for p in ax.collections} == set(colors[:3])
    assert all(to_hex(b.get_facecolor()) == colors[-2] for b in hist.patches)
    assert next(l for l in hist.lines if l.get_gid() == "density-curve").get_color() == colors[-1]
    renderer = FigureCanvasAgg(fig).get_renderer()
    fig.draw(renderer)
    boxes = [t.get_window_extent(renderer) for panel in fig.axes for t in panel.texts]
    assert not any(a.overlaps(b) for a, b in itertools.combinations(boxes, 2))


def test_histogram_only_and_decimal_boundaries(writing):
    fit, _ = writing
    panel = wright_map(fit, distribution="histogram").axes[1]
    assert panel.patches and not any(l.get_gid() == "density-curve" for l in panel.lines)
    assert "Histogram only" in {t.get_text() for t in panel.texts}
    values = np.array([-.3, -.2, -.15, 0, .2, .3])
    edges, counts, kernel = _distribution(values, .1, 1, "count", False)
    np.testing.assert_allclose(edges, np.arange(-3, 5)/10)
    np.testing.assert_array_equal(counts, [1, 2, 0, 1, 0, 1, 1])
    assert kernel is None


@pytest.mark.parametrize("values", [[1.2], [2., 2., 2.]])
def test_no_fabricated_density_for_constant_data(values):
    _, heights, kernel = _distribution(np.array(values), .5, 1, "count", True)
    assert kernel is None
    np.testing.assert_array_equal(heights, [len(values)])


@pytest.mark.parametrize("options,match", [
    (dict(scale="probability"), "scale"), (dict(binwidth=np.nan), "binwidth"),
    (dict(binwidth=0), "binwidth"), (dict(binwidth=1e-6), "Too many bins"),
    (dict(adjust=-1), "adjust"), (dict(adjust=np.inf), "adjust"),
    (dict(palette="missing"), "palette"), (dict(distribution="none"), "histogram"),
    (dict(color="School"), "roster"),
])
def test_invalid_options(writing, options, match):
    with pytest.raises(ValueError, match=match):
        wright_map(writing[0], **options)


@pytest.fixture(scope="module")
def companion(writing, tmp_path_factory):
    folder = tmp_path_factory.mktemp("companion")
    with patch.object(demo, "example", return_value=writing), mpl.rc_context(
        {"svg.hashsalt": "mfrmpy-wright-example", "pdf.fonttype": 42}
    ):
        demo.build(folder)
    html = (folder / "index.html").read_text(encoding="utf-8")
    return html, json.loads(html.split('type="application/json">')[1].split("</script>")[0])


def test_companion_is_standalone_and_has_a_static_english_figure(companion):
    html, payload = companion
    assert '<html lang="en">' in html and not re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", html)
    assert not re.search(r"""(?:src|href)=["'](?:https?:)?//|@import|fetch\(""", html)
    assert all(f'id="{name}"' in html for name in ["methods", "estimates", "values", "caption"])
    assert f"version {mf.__version__}" in html
    static = html.split('<div id="chart">')[1].split("</div>")[0]
    assert static == payload["views"]["School-Format"].replace(
        "</svg>", payload["distributions"]["count-0.5-1"] + "</svg>")
    assert static.count('id="point-') == len(payload["people"]) == 30
    assert 'id="hist-logit-axis"' in static
    assert 'id="density-curve"' in static
    assert html.split("</article>")[0].count('<th scope="row">') == 45


def test_csv_and_estimate_summary_match_fit(companion, writing):
    html, _ = companion
    result = writing[0]["result"]
    files = {name: pd.read_csv(BytesIO(b64decode(content, validate=True)), converters={"Logits": float})
             for name, content in re.findall(r'download="wright-(\w+).csv" href="data:text/csv;charset=utf-8;base64,([^"]+)"', html)}
    people = files["examinees"]
    assert list(people) == ["ID", "School", "Format", "Year", "Logits"]
    assert people.ID.tolist() == result["facets"]["person"].Person.tolist()
    np.testing.assert_array_equal(people.Logits, result["facets"]["person"].Estimate)
    facets = files["facets"]
    np.testing.assert_array_equal(facets.Logits, np.r_[result["facets"]["others"].Estimate,
                                                      result["params"]["steps"]])
    assert facets.Level.tail(5).tolist() == [f"{i} → {i+1}" for i in range(5)]
    assert "−2.23 to 2.20 logits" in html and "R4 has the highest" in html and "R1 the lowest" in html


def test_offline_svg_panels_share_coordinates_and_references(companion):
    _, payload = companion
    assert len(payload["views"]) == 9 and len(payload["distributions"]) == 24
    for name, replacements in payload["palettes"].items():
        assert [replacements[c] for c in demo._colors("viridis")] == demo._colors(name)
    reference = None
    for view, (key, panel) in itertools.product(payload["views"].values(),
                                                payload["distributions"].items()):
        markup = view.replace("</svg>", panel + "</svg>")
        root = ElementTree.fromstring(markup)
        ids = [e.get("id") for e in root.iter() if e.get("id")]
        assert len(ids) == len(set(ids))
        assert "hist-logit-axis" in ids
        assert set(re.findall(r'(?:href="|url\()#([^)"]+)', markup)) <= set(ids)
        assert ("density-curve" in ids) == (key.split("-")[-1] != "0")
        positions = {e.get("id"): e.find(".//{*}use").get("y") for e in root.iter()
                     if e.get("id", "").startswith("point-")}
        assert len(positions) == 30
        if reference is None:
            reference = positions
        assert positions == reference


def test_category_grid_matches_independent_score_recurrence(companion, writing):
    _, payload = companion
    grid = pd.DataFrame(payload["series"]["curves"])
    assert len(grid) == 201
    steps = writing[0]["result"]["params"]["steps"]
    assert np.allclose(np.diff(grid.Logits), .04)
    # Consecutive odds from the common rating scale, independent of the plot.
    masses = [np.ones(len(grid))]
    for step in steps:
        masses.append(masses[-1] * np.exp(grid.Logits.to_numpy() - step))
    expected = np.column_stack(masses)
    expected /= expected.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(grid[list("012345")], expected, atol=1e-14)
    np.testing.assert_allclose(expected.sum(axis=1), 1)
    for k, step in enumerate(steps):
        weights = np.r_[1, np.cumprod(np.exp(step - steps))]
        assert weights[k] == pytest.approx(weights[k+1])
    for name in ["Expected", "Information"]:
        line = writing[0].plot(name.lower()).axes[0].lines[-1]
        np.testing.assert_allclose(grid.Logits, line.get_xdata())
        np.testing.assert_allclose(grid[name], line.get_ydata(), atol=1e-13)


@pytest.mark.parametrize("statistic", ["Infit", "Outfit"])
def test_diagnostics_match_ratings_and_public_pathway(companion, writing, statistic):
    _, payload = companion
    analysis = writing[0]
    obs = analysis["diagnostics"]["obs"]
    frame = pd.DataFrame(payload["series"]["fit"])
    assert len(frame) == 40
    for row in frame.itertuples(index=False):
        ratings = obs[obs[row.Facet] == row.Level]
        assert len(ratings) == row.Ratings
        assert ratings.Score.mean() == pytest.approx(row.Mean)
        squares = (ratings.Score - ratings.Expected)**2
        assert row.Infit == pytest.approx(squares.sum() / ratings.Var.sum())
        assert row.Outfit == pytest.approx((squares / ratings.Var).mean())
    figure = analysis.plot("pathway", statistic=statistic)
    actual = [tuple(point) for c in figure.axes[0].collections for point in c.get_offsets()]
    np.testing.assert_allclose(sorted(actual), sorted(zip(frame[statistic], frame.Logits)))
    assert frame[statistic].between(.45, 1.65).all()
    assert frame.Logits.between(-2.55, 2.55).all()


def test_companion_tables_and_rater_differences(companion, writing):
    html, data = companion
    series = data["series"]
    sources = dict(re.findall(r'download="wright-(\w+).csv" href="data:text/csv;charset=utf-8;base64,([^"]+)"', html))
    for key in ["curves", "fit", "raters"]:
        frame = pd.read_csv(BytesIO(b64decode(sources[key], validate=True)))
        pd.testing.assert_frame_equal(frame, pd.DataFrame(series[key]), check_dtype=False)
    r = pd.DataFrame(series["raters"]).set_index("Level")
    assert len(r) == 4 and r.Ratings.eq(240).all()
    assert r.loc["R4", "Logits"] - r.loc["R1", "Logits"] == pytest.approx(1.156, abs=.0005)
    all_locations = writing[0]["result"]["facets"]["others"].set_index("Level")
    np.testing.assert_array_equal(all_locations.Estimate.loc[r.index], r.Logits)


def test_inline_svg_references_and_sections(companion):
    html, _ = companion
    body = html.split('<script id="example"')[0]
    ids = re.findall(r'\bid="([^"]+)"', body)
    assert len(ids) == len(set(ids))
    assert not re.search(r"__[A-Z_]+__", html)
    for page in ("wright", "category", "fit", "severity"):
        assert f'<article id="{page}">' in body and f'href="#{page}"' in body
    for name in ("category", "expected", "information", "infit", "outfit", "severity"):
        source = body.split(f'<div id="plot-{name}"')[1].split(">", 1)[1].split("</div>")[0]
        svg = ElementTree.fromstring(source)
        local = {element.get("id") for element in svg.iter() if element.get("id")}
        assert all(key.startswith(name+"-") for key in local)
        assert set(re.findall(r'(?:href="|url\()#([^)"]+)', source)) <= local


def test_missing_fit_is_not_silently_published(writing):
    from companion import maps, values
    analysis = writing[0]
    incomplete = analysis["diagnostics"]["measures"].iloc[:-1]
    with patch.object(maps, "pathway_map_values", return_value=incomplete):
        with pytest.raises(ValueError, match="40 available"):
            values(analysis)
