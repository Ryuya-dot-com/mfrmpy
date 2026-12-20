"""Manuscript tables and standalone vector figures use the public results."""
import sys
from xml.etree import ElementTree
import zipfile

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


def test_invalid_selection_preserves_file(analysis, tmp_path, monkeypatch):
    target = tmp_path / "existing"
    target.write_bytes(b"old")
    for kwargs in [dict(format="docx", presentation="bad"), dict(format="csv", presentation="explained"),
                   dict(format="docx", plots=[]), dict(format="tex", kind="measures"),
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
