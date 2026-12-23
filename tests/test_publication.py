"""Manuscript tables and standalone vector figures use the public results."""
import json
import sys
from xml.etree import ElementTree
import zipfile

import numpy as np
import pandas as pd
import pytest

import mfrmpy as mf
from mfrmpy._core import engine


@pytest.mark.figures
@pytest.mark.parametrize("family", ["Noto Sans JP", "IPAexGothic", "IPAGothic"])
def test_japanese_font_selection(monkeypatch, family):
    font_manager = pytest.importorskip("matplotlib.font_manager")
    from mfrmpy._core.visual_maps import _font_family

    fonts = [font_manager.FontEntry(name="DejaVu Sans")]
    monkeypatch.setattr(font_manager.fontManager, "ttflist", fonts)
    assert _font_family() == "DejaVu Sans"
    fonts.append(font_manager.FontEntry(name=family))
    assert _font_family() == family


@pytest.mark.figures
@pytest.mark.filterwarnings("error:Glyph .*missing:UserWarning")
def test_japanese_labels_render_with_distinct_outlines(tmp_path):
    mpl = pytest.importorskip("matplotlib")
    from mfrmpy import plots
    from mfrmpy._core.visual_maps import _font_family

    if _font_family() == "DejaVu Sans":
        pytest.skip("Install a supported Japanese font to verify exported glyphs")
    data = pd.DataFrame({"所属": ["中央", "北", "南"], "Estimate": [.2, 0, -.15]})
    label = "受験者"
    fig = plots.group_effects(data, group="所属", estimate="Estimate", xlabel=label)
    fig.axes[0].xaxis.label.set_gid("japanese-label")
    with mpl.rc_context({"svg.fonttype": "path", "pdf.fonttype": 42}):
        for ext in ("png", "pdf", "svg"):
            fig.savefig(tmp_path / f"groups.{ext}")
    # A text comment can survive even when the renderer draws the same box three times.
    svg = ElementTree.parse(tmp_path / "groups.svg")
    paths = {"#" + p.get("id"): p.get("d") for p in svg.iterfind(".//{*}path[@id]")}
    uses = svg.findall(".//{*}g[@id='japanese-label']//{*}use")
    outlines = [paths[u.get("{http://www.w3.org/1999/xlink}href")] for u in uses]
    assert all(outlines) and len(set(outlines)) == len(outlines) == len(label)


@pytest.fixture(scope="module")
def analysis():
    data = pd.DataFrame([(f"Work {p}", f"R{j}", (p+j) % 3)
                         for p in range(12) for j in range(3)],
                        columns=["Work", "Judge", "Mark"])
    return mf.fit(data, person="Work", facets=["Judge"], score="Mark", rating_min=0, rating_max=2)


def test_tex_no_refit_and_safe_labels(analysis, tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected refit")
    monkeypatch.setattr(engine, "mfrm_estimate", forbidden)
    output = analysis.export(tmp_path / "design.tex", format="latex", kind="design")
    manuscript = output.read_text(encoding="utf-8")
    assert "% Table 1. Analysis Design and Retained Ratings" in manuscript
    assert "Retained ratings" in manuscript
    assert r"\textbf{Table" not in manuscript and r"\textit{Note.}" not in manuscript
    output = analysis.export(output, format="latex", kind="design", presentation="explained")
    tex = output.read_text(encoding="utf-8")
    assert r"\textbf{Table 1}" in tex and r"\textit{Analysis Design and Retained Ratings}" in tex
    assert "Retained ratings" in tex and "36" in tex and r"\textit{Note.}" in tex
    assert r"\endhead" in tex and r"\bottomrule" in tex and r"\hline" not in tex
    frame = pd.DataFrame([[r"日本語\input{file} & 50% $x_1$ # ^~", None, 0, 3, 4, 5, 6, "final"]],
                         columns=list("ABCDEFGH"))
    monkeypatch.setattr(mf.Analysis, "tables", lambda self, kind: [("A&B", frame, "Withheld %")])
    tex = analysis.export(output, format="tex").read_text(encoding="utf-8")
    assert r"\input{" not in tex and r"\textbackslash{}" in tex and r"A\&B" in tex
    assert r"\%" in tex and r"\_" in tex and "日本語" in tex and "—" in tex and "final" in tex
    assert tex.count("Panel ") == 2 and tex.count("Withheld") == 2


@pytest.fixture(scope="module")
def high_level(analysis):
    request = dict(facet="Judge", difference=("R0", "R1"), level=.99999999)
    return analysis.diagnose(outputs=[], interval_requests=[request])


def test_latex_keeps_the_requested_interval_level(high_level, tmp_path):
    path = high_level.export(tmp_path / "levels.tex", format="latex", kind="intervals")
    assert "{0.99999999}" in path.read_text(encoding="utf-8").replace(r"\allowbreak{}", "")


@pytest.mark.figures
def test_html_and_word_keep_the_requested_interval_level(high_level, tmp_path):
    pytest.importorskip("matplotlib")
    docx = pytest.importorskip("docx")
    assert "<td>0.99999999</td>" in high_level.report("html", plots=[])
    doc = docx.Document(high_level.export(tmp_path / "levels.docx", format="docx", kind="intervals"))
    assert any(cell.text == "0.99999999" for table in doc.tables for row in table.rows for cell in row.cells)


def test_invalid_selection_preserves_file(analysis, tmp_path, monkeypatch):
    target = tmp_path / "existing"
    target.write_bytes(b"old")
    with pytest.warns(UserWarning, match="outputs='measures'"), pytest.raises(ValueError, match="No retained tables"):
        analysis.export(target, format="tex", kind="measures")
    for kwargs in [dict(format="docx", presentation="bad"), dict(format="csv", presentation="explained"),
                   dict(format="docx", plots=[]),
                   dict(format="svg", plots=[]), dict(format="pdf", plots=["wright", "category"]),
                   dict(format="svg", plots=["category"], kind="wright"),
                   dict(format="svg", kind=["wright"])]:
        with pytest.raises(ValueError):
            analysis.export(target, **kwargs)
    monkeypatch.setitem(sys.modules, "docx", None)
    with pytest.raises(ImportError, match="mfrmpy.*word"):
        analysis.export(target, format="docx", kind="design")
    assert target.read_bytes() == b"old"


@pytest.mark.figures
def test_word_editable_horizontal_rules_header_notes(analysis, tmp_path):
    docx = pytest.importorskip("docx")
    output = analysis.export(tmp_path / "tables.docx", format="docx", kind=["design", "steps"])
    doc = docx.Document(output)
    assert not any(p.text for p in doc.paragraphs)
    assert doc.tables[0].cell(1, 0).text == "Retained ratings"
    assert len(doc.tables) > 2
    with zipfile.ZipFile(output) as archive:
        xml = archive.read("word/document.xml")
        assert b"w:tblCaption" in xml and b"w:tblDescription" in xml and b"RSM / JMLE" in xml
    analysis.export(output, format="docx", kind=["design", "steps"], presentation="explained")
    doc = docx.Document(output)
    assert doc.paragraphs[0].text == "Table 1" and doc.paragraphs[0].runs[0].bold
    assert doc.paragraphs[1].runs[0].italic
    assert doc.tables[0].cell(1, 0).text == "Retained ratings"
    assert doc.tables[0].cell(1, 1).text == "36"
    assert "Note." in doc.paragraphs[2].text and "RSM / JMLE" in doc.paragraphs[2].text
    assert any(p.text == "Table 2" for p in doc.paragraphs)
    assert len(doc.tables) > 2 and doc.tables[1].cell(0, 0).text == "Row"
    with zipfile.ZipFile(output) as archive:
        xml = archive.read("word/document.xml")
        assert b"w:tblHeader" in xml and b"w:bottom" in xml and b"w:top" in xml
        assert b"w:insideV" not in xml and b"w:shd" not in xml


@pytest.mark.figures
def test_standalone_vector_outputs_from_archive(analysis, tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    path = tmp_path / "before.mfrm"
    analysis.save(path)
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected refit or diagnostics")
    monkeypatch.setattr(engine, "mfrm_estimate", forbidden)
    monkeypatch.setattr(engine, "mfrm_diagnostics", forbidden)
    restored = mf.load_project(path)
    svg = restored.export(tmp_path / "plot.svg", format="svg", kind="category")
    xml = ElementTree.parse(svg)
    assert xml.getroot().tag.endswith("}svg") and xml.findall(".//{*}path")
    assert not xml.findall(".//{*}image")
    assert restored["analysis_id"] in svg.read_text(encoding="utf-8")
    pdf = restored.export(tmp_path / "plot.pdf", format="pdf",
                          plots=[{"kind": "category", "presentation": "explained"}])
    assert pdf.read_bytes().startswith(b"%PDF-") and b"/Subtype /Image" not in pdf.read_bytes()


@pytest.mark.parametrize("p, label", [
    (0., "< .001"), (.00099999, "< .001"), (.001, ".001"), (.064643, ".065"),
    (1., "1.000"), (None, "—"), ("", "—"),
])
def test_probability_display(p, label):
    from mfrmpy._publication import _probability
    assert _probability(p) == label


@pytest.mark.figures
def test_qualified_group_contrast_fits_one_table(tmp_path, monkeypatch):
    docx = pytest.importorskip("docx")
    data = mf.load_example()
    data["School"] = data.Person.isin(data.Person.unique()[:15]).map({True: "A", False: "B"})
    cols = dict(rater="Rater", group="School", cell_facet="Cell")
    data = mf.prepare_rater_dff_data(data, **cols)
    fit = mf.fit(data, person="Person", score="Score", rating_min=0, rating_max=5,
                 facets=["Task", "Criterion", "Cell"], method="MML", noncenter_facet="Cell",
                 quad_points="adaptive", reltol=1e-12, interval_requests=[dict(facet="Cell", level=.90)])
    result = fit.with_rater_dff(**cols, difference=("R1", "R2"), group_difference=("A", "B"),
                                important_difference=-.5, interval_level=.90)
    result.save(tmp_path / "group.mfrm")
    monkeypatch.setattr(engine, "mfrm_estimate", lambda *a, **k: pytest.fail("unexpected refit"))
    result = mf.load_project(tmp_path / "group.mfrm")
    kind = "Prespecified group DFF contrast"
    original = result.tables(kind)[0][1]
    r = original.iloc[0]
    assert r.Status == "model_approximation"
    opts = dict(kind=kind, presentation="explained")
    doc = docx.Document(result.export(tmp_path / "group.docx", format="docx", **opts))
    (table,) = doc.tables
    headers, cells = [[c.text for c in row.cells] for row in table.rows]
    assert headers == ["Contrast", "Estimate", "SE", "90% CI", "Wald p", "Result"]
    assert cells[:4] == [r.Target, f"{r.Estimate:.3f}", f"{r.SE:.3f}", f"[{r.Lower:.3f}, {r.Upper:.3f}]"]
    assert table.cell(0, 4).paragraphs[0].runs[-1].italic
    assert all(c.paragraphs[0].alignment == 1 for c in table.rows[0].cells)
    note = doc.paragraphs[-1].text
    assert "15 works in A and 15 works in B" in note and "-0.500" in note
    assert "two-sided Wald test" in note and "Coverage" in note
    tex = result.export(tmp_path / "group.tex", format="tex", **opts).read_text(encoding="utf-8")
    assert tex.count(r"\begin{longtable}") == 1 and r"90\% CI" in tex
    assert r"Wald \textit{p}" in tex and cells[3] in tex and cells[4] in tex
    pd.testing.assert_frame_equal(result.tables(kind)[0][1], original)


@pytest.mark.figures
def test_exploratory_tables_preserve_eligibility_and_p_precision(tmp_path, monkeypatch):
    docx = pytest.importorskip("docx")
    from mfrmpy._core import project

    fit = mf.fit(mf.load_example(), person="Person", score="Score", rating_min=0, rating_max=5,
                 facets=["Rater", "Task", "Criterion"], bias_requests=[dict(facet_a="Rater", facet_b="Task")])
    raw = fit["bias_analyses"][0]["result"]["table"]
    # Both probabilities round to .0010 in the four-decimal public table.
    raw.loc[raw.index[:3], "LR Prob."] = [.000999, .001001, .000001]
    raw.loc[raw.index[2], "Reference Status"] = "not_available"
    fit["content_fingerprint"] = project.content_fingerprint(fit)
    original = fit.tables("bias")[0][1]
    assert original.LR_Prob.tolist()[:3] == [.001, .001, ""]
    monkeypatch.setattr(engine, "mfrm_estimate", lambda *a, **k: pytest.fail("unexpected refit"))
    opts = dict(kind="bias", presentation="explained")
    doc = docx.Document(fit.export(tmp_path / "bias.docx", format="docx", **opts))
    first, second = doc.tables
    assert [p.text for p in doc.paragraphs].count("Table 1") == 1
    assert [p.text[:7] for p in doc.paragraphs if p.text.startswith("Panel")] == ["Panel A", "Panel B"]
    for left, right in zip(first.rows, second.rows, strict=True):
        assert [c.text for c in left.cells[:3]] == [c.text for c in right.cells[:3]]
    assert [row.cells[7].text for row in second.rows[1:4]] == ["< .001", ".001", "—"]
    assert second.cell(3, 6).text == "—"
    assert "without adjustment" in doc.paragraphs[-1].text and "exploratory" in doc.paragraphs[-1].text
    tex = fit.export(tmp_path / "bias.tex", format="tex", **opts).read_text(encoding="utf-8")
    assert r"\textless{} .001" in tex and r"\textit{p}" in tex
    assert tex.count(r"\textbf{Table 1}") == 1 and "Panel A" in tex and "Panel B" in tex
    pd.testing.assert_frame_equal(fit.tables("bias")[0][1], original)


@pytest.mark.figures
@pytest.mark.parametrize("positive", [False, True])
def test_heatmap_distinguishes_missing_withheld_and_rounded_zero(positive, tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    from mfrmpy._core import project

    data = mf.load_example()
    data = data.loc[~(data.Rater.eq("R1") & data.Task.eq("Task1"))].copy()
    data.loc[data.Rater.eq("R2") & data.Task.eq("Task1"), "Score"] = 5
    data["Rater"] = data.Rater.replace({"R4": "R$4_1$"})
    fit = mf.fit(data, person="Person", facets=["Rater", "Task", "Criterion"],
                 score="Score", rating_min=0, rating_max=5,
                 positive_facets=["Rater"] if positive else [],
                 bias_requests=[dict(facet_a="Rater", facet_b="Task")])
    path = tmp_path / "cells.mfrm"
    fit.save(path, include_extra_data=True)

    def forbidden(*args, **kwargs):
        pytest.fail("Rendering must use the retained calibration and diagnostics")

    monkeypatch.setattr(engine, "mfrm_estimate", forbidden)
    monkeypatch.setattr(engine, "mfrm_diagnostics", forbidden)
    result = mf.load_project(path)
    (_, cells, _), = result.tables("bias")
    lookup = cells.set_index(["Level A", "Level B"])
    assert ("R1", "Task1") not in lookup.index
    assert lookup.loc[("R2", "Task1"), "Calculation"] == "No finite estimate"
    assert lookup.loc[("R1", "Task2"), "BiasSize"] == 0
    for mode in ("manuscript", "explained"):
        fig = result.plot("bias", view="heatmap", presentation=mode)
        ax, bar = fig.axes
        xs = [tick.get_text() for tick in ax.get_xticklabels()]
        ys = [tick.get_text() for tick in ax.get_yticklabels()]
        marks = {c.get_label(): c.get_offsets().tolist() for c in ax.collections}
        assert marks == {"No ratings": [[xs.index("Task1"), ys.index("R1")]],
                         "Shift withheld": [[xs.index("Task1"), ys.index("R2")]]}
        assert [text.get_text() for text in ax.get_legend().get_texts()] == list(marks)
        assert "R$4_1$" in ys and not any(t.get_parse_math() for t in ax.get_yticklabels())
        assert ("higher scores" if positive else "lower scores") in bar.get_ylabel()
        values = ax.images[0].get_array()
        assert values.count() == 6 and ax.images[0].norm(0) == .5
        labels = {text.get_position(): text.get_text() for text in ax.texts}
        assert labels[xs.index("Task2"), ys.index("R1")] == "0.00"
        for (rater, task), row in lookup.iterrows():
            x, y = xs.index(task), ys.index(rater)
            if row.Use == "withheld":
                assert values.mask[y, x] and (x, y) not in labels
            else:
                assert float(values[y, x]) == pytest.approx(row.BiasSize, abs=.0005)
                assert labels[x, y] == f"{values[y, x]:z.2f}"
        fig.clear()
    direction = "higher scores" if positive else "lower scores"
    panels = result.plot("bias")
    task = next(ax for ax in panels.axes if ax.get_title() == "Task · Task1")
    status = {int(t.get_position()[1]): t.get_text() for t in task.texts
              if t.get_text() in ("No ratings", "Shift withheld")}
    assert {task.get_yticklabels()[i].get_text(): v for i, v in status.items()} == {
        "R1": "No ratings", "R2": "Shift withheld"}
    assert direction in task.get_xlabel()
    assert not any(t.get_parse_math() for t in task.get_yticklabels())
    ranked = result.plot("bias_ranked", top_n=2)
    assert direction in ranked.axes[0].get_xlabel()
    assert "2 of 6" in ranked._mfrm_caption["notes"][0]
    assert len(ranked.axes[0].get_yticklabels()) == 2
    panels.clear()
    ranked.clear()
    assert project.content_fingerprint(result) == result["content_fingerprint"]


@pytest.mark.figures
def test_sparse_heatmap_uses_ratings_when_diagnostic_row_is_missing(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    from mfrmpy._core import project

    data = mf.load_example()
    data = data.loc[~(data.Person.eq("E01") & data.Criterion.eq("Language"))]
    result = mf.fit(data, person="Person", score="Score", rating_min=0, rating_max=5,
                    facets=["Rater", "Task", "Criterion"],
                    bias_requests=[dict(facet_a="Rater", facet_b="Task"),
                                   dict(facet_a="Person", facet_b="Criterion")])
    # Leave a gap in the diagnostic record for a pair with observed ratings.
    bundle = result["bias_analyses"][1]["result"]
    raw = bundle["table"]
    missing = (raw.FacetA_Level.eq("E05") & raw.FacetB_Level.eq("Content")) | raw.FacetA_Level.eq("E08")
    bundle["table"] = raw.loc[~missing].iloc[::-1].copy()
    result["content_fingerprint"] = project.content_fingerprint(result)
    result.save(tmp_path / "partial.mfrm", include_extra_data=True)
    monkeypatch.setattr(engine, "mfrm_estimate", lambda *a, **kw: pytest.fail("unexpected refit"))
    restored = mf.load_project(tmp_path / "partial.mfrm")
    fig = restored.plot("bias", index=1, view="heatmap")
    ax = fig.axes[0]
    assert ax.images[0].get_array().shape == (30, 4) and not ax.texts
    xs = [label.get_text() for label in ax.get_xticklabels()]
    ys = [label.get_text() for label in ax.get_yticklabels()]
    marks = {c.get_label(): [(ys[int(y)], xs[int(x)]) for x, y in c.get_offsets()] for c in ax.collections}
    assert marks == {"No ratings": [("E01", "Language")],
                     "Shift withheld": [("E05", "Content"), *(("E08", x) for x in xs)]}
    fig.clear()
    panels = restored.plot("bias", index=1)
    for name, group, expected in [("E01", "Language", "No ratings"), ("E05", "Content", "Shift withheld"),
                                  ("E08", "Language", "Shift withheld")]:
        ax = next(ax for ax in panels.axes if ax.get_title() == "Criterion · " + group)
        y = [tick.get_text() for tick in ax.get_yticklabels()].index(name)
        assert any(t.get_text() == expected and t.get_position()[1] == y for t in ax.texts)
    panels.clear()


@pytest.mark.figures
def test_bias_selection_and_long_labels_survive_reordered_exports(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    rows = mf.load_example()
    rows["Rater"] = "英語口頭試験・第二会場の評価者 " + rows.Rater
    rows["Task"] = "地域課題について意見を述べる課題 " + rows.Task
    rows["Rater"] = rows.Rater.str.replace("R4", "R$4_1$", regex=False)
    fit = mf.fit(rows, person="Person", score="Score", rating_min=0, rating_max=5,
                 facets=["Rater", "Task", "Criterion"],
                 bias_requests=[dict(facet_a="Rater", facet_b="Criterion"),
                                dict(facet_a="Rater", facet_b="Task")])
    fit.save(tmp_path / "multiple.mfrm")
    monkeypatch.setattr(engine, "mfrm_estimate", lambda *a, **kw: pytest.fail("unexpected refit"))
    restored = mf.load_project(tmp_path / "multiple.mfrm")
    title, table, _ = restored.tables("bias")[1]
    assert title == "Bias: Rater × Task"
    plots = [dict(kind="bias_ranked", index=np.int64(1), top_n=np.int64(8)),
             dict(kind="bias", view="heatmap", index=0)]
    fig = restored.plot(**plots[0])
    labels = fig.axes[0].get_yticklabels()
    assert len(set(t.get_text() for t in labels)) == len(table) == 8
    assert not any(t.get_parse_math() for t in labels)
    for tick, (_, row) in zip(labels, table.sort_values("BiasSize").iterrows(), strict=True):
        text = tick.get_text().replace("\n", " ")
        assert text == f"{row['Level A']} × {row['Level B']} (n={row.Ratings})"
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig.set_figwidth(6.5)
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    boxes = [tick.get_window_extent(canvas.get_renderer()) for tick in labels]
    assert all(0 <= box.x0 < box.x1 <= fig.bbox.x1 for box in boxes)
    assert all(lo.y1 < hi.y0 for lo, hi in zip(boxes, boxes[1:]))
    fig.clear()
    html = restored.report("html", plots=plots)
    headings = [part.split("</h2>")[0] for part in html.split('<figure id="figure-')[1:]]
    assert len(headings) == 2 and "Rater × Task" in headings[0] and "Rater × Criterion" in headings[1]
    with zipfile.ZipFile(restored.export(tmp_path / "report.zip", format="zip", kind="bias", plots=plots)) as z:
        figures = [r for r in json.loads(z.read("manifest.json"))["Files"] if r["File"].endswith(".svg")]
    assert [r["Options"] for r in figures] == plots
    for record, plot in zip(figures, plots, strict=True):
        pair = restored.tables("bias")[plot["index"]][0].removeprefix("Bias: ")
        assert record["Caption"]["title"].startswith(pair)
    for kind in ("bias", "bias_ranked"):
        for options in [dict(index=True), dict(index=-1), dict(index=2), dict(facet="Task"), dict(level="R1")]:
            with pytest.raises(ValueError, match="index"):
                restored.plot(kind, **options)
    for n in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="top_n"):
            restored.plot("bias_ranked", top_n=n)


@pytest.mark.figures
def test_second_bias_comparison_keeps_headers_and_label_space(tmp_path):
    docx = pytest.importorskip("docx")
    result = mf.fit(mf.load_example(), person="Person", score="Score", rating_min=0, rating_max=5,
                    facets=["Rater", "Task", "Criterion"],
                    bias_requests=[dict(facet_a="Rater", facet_b="Task"),
                                   dict(facet_a="Person", facet_b="Criterion")])
    output = result.export(tmp_path / "pairs.docx", format="docx", kind="bias", presentation="explained")
    doc = docx.Document(output)
    labels = [p for p in doc.paragraphs if p.text.startswith("Table ")]
    assert [p.text for p in labels] == ["Table 1", "Table 2"]
    assert labels[1].paragraph_format.page_break_before
    scores, shifts = doc.tables[2:]
    for table in (scores, shifts):
        assert len(table.rows) == 121
        assert "w:tblHeader" in table.rows[0]._tr.xml
        assert [c.text for c in table.rows[0].cells][1:3] == ["Person", "Criterion"]
    assert shifts.columns[2].width > shifts.columns[1].width
    assert [r.cells[2].text for r in shifts.rows].count("Organization") == 30


def test_failed_calibration_has_no_shift_or_probability_panel(tmp_path):
    fit = mf.fit(mf.load_example(), person="Person", score="Score", rating_min=0, rating_max=5,
                 facets=["Rater", "Task", "Criterion"], bias_requests=[dict(facet_a="Rater", facet_b="Task")],
                 maxit=1, reltol=1e-12)
    path = fit.export(tmp_path / "held.tex", format="tex", kind="bias", presentation="explained")
    tex = path.read_text(encoding="utf-8")
    assert tex.count(r"\begin{longtable}") == 1 and "Conditional shifts withheld" in tex
    assert "optimizer termination" in tex and "—" in tex and "408.000" in tex
    assert "LR " not in tex and "screening_only" not in tex
