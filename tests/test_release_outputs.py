"""Check publishing, standalone interpretation and preservation of the fit."""
from zipfile import ZipFile
import json

import pandas as pd
import pytest
import mfrmpy as mf
from mfrmpy._core import engine


def writing(data, **options):
    return mf.fit(data, person="Person", score="Score", facets=["Rater", "Task", "Criterion"],
                  rating_min=0, rating_max=5, outputs="standard", **options)


@pytest.fixture(scope="module")
def selected(request):
    return writing(mf.load_example(), selection=request.param,
                   interval_requests=[dict(facet="Rater", difference=("R1", "R2"))],
                   bias_requests=[dict(facet_a="Rater", facet_b="Task")])


RULES = [("planned", ""), ("score", "Score-based selection"),
         ("quota", "Fixed-quota selection"), ("unknown", "Unknown selection")]


@pytest.mark.parametrize("selected,label", RULES, indirect=["selected"])
def test_standalone_tables_keep_selection(selected, label, tmp_path, monkeypatch):
    selected.save(tmp_path / "saved.mfrm")
    monkeypatch.setattr(engine, "mfrm_estimate", lambda *a, **kw: pytest.fail("Unexpected refit"))
    loaded = mf.load_project(tmp_path / "saved.mfrm")
    point = loaded.tables("intervals")[0][1].iloc[0]
    assert point.Estimate == selected.tables("intervals")[0][1].Estimate.iloc[0]
    assert bool(point.CIEligible) == (not label)
    manifest = loaded.export(tmp_path / "tables", format="csv")[0]
    listing = pd.read_csv(manifest)
    assert listing.RatingSelection.eq(selected["rating_selection"]).all()
    for kind in ["steps", "measures", "bias", "intervals"]:
        _, frame, note = loaded.tables(kind)[0]
        pd.testing.assert_frame_equal(selected.tables(kind)[0][1], frame, check_exact=True)
        assert ("for second ratings" in note) == bool(label)
        if label:
            assert label in note and label in loaded.report("text", kind=kind)
    if label:
        assert listing.Note.str.contains(label, regex=False).all()
        for item in listing.itertuples():
            frame = pd.read_csv(manifest.parent/item.File)
            assert frame.Note.str.contains(label, regex=False).all()
        source = loaded.export(tmp_path/"bias.tex", format="latex", kind="bias").read_text(encoding="utf-8")
        assert any(label in line for line in source.splitlines() if not line.startswith("%"))


@pytest.mark.figures
@pytest.mark.parametrize("selected,label", RULES, indirect=["selected"])
def test_standalone_images_and_word(selected, label, tmp_path):
    from docx import Document
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    for mode in ("explained", "manuscript"):
        for kind in ("rater_severity", "bias", "step", "interval", "rater_network"):
            fig = selected.plot(kind, presentation=mode)
            FigureCanvasAgg(fig).draw()
            cue = fig._supxlabel.get_text() if fig._supxlabel else ""
            assert ("for second ratings" in cue) == bool(label)
            if label:
                assert label in cue and label in fig._mfrm_caption["notes"][0]
        doc = Document(selected.export(tmp_path/"report.docx", format="docx", kind="bias", presentation=mode))
        if label:
            assert any(label in p.text for p in doc.paragraphs)
    if label:
        with ZipFile(selected.export(tmp_path/"bundle.zip", format="zip", kind="measures", plots=["rater_severity"])) as z:
            manifest = json.loads(z.read("manifest.json"))
            assert manifest["RatingSelection"] == selected["rating_selection"]
            assert all(label in r["Caption"]["notes"][0] for r in manifest["Files"] if r["Type"]=="figure")


@pytest.mark.figures
@pytest.mark.parametrize("prefix", ["日本語の作文評価・第一実施校・事後研修を担当する評価者番号",
                                    "Writing panel, spring examination, after calibration, reader "])
def test_wright_names_and_points(prefix, tmp_path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    d = mf.load_example()
    names = {r: prefix + r[-1] for r in d.Rater.unique()}
    a = writing(d.assign(Rater=d.Rater.replace(names)))
    a.save(tmp_path / "long.mfrm")
    for mode in ["manuscript", "explained"]:
        fig = mf.load_project(tmp_path / "long.mfrm").plot("wright", presentation=mode)
        canvas = FigureCanvasAgg(fig)
        canvas.draw()
        ax = fig.axes[1]
        assert not ax.get_xlabel()
        marks = [t for t in ax.texts if t.xy[0] == 0]
        assert len({t.get_text() for t in marks}) == len(names)
        points = next(f for _, f in fig._mfrm_hover_points if f.Facet.eq("Rater").all())
        for mark in marks:
            label = mark.get_text()
            assert label.startswith("…") and not label.startswith("F1.")
            name, = [s for s in names.values() if s.endswith(label[1:])]
            assert points.set_index("Level").at[name, "Estimate"] == mark.xy[1]
            assert mark.get_window_extent().x1 < ax.transData.transform((1, 0))[0]


def test_long_names_with_identical_ends():
    from mfrmpy._core.visual_maps import _map_labels
    names = [f"Very long name {code} after calibration" for code in ("B91", "B22", "A21")]
    labels = _map_labels(names, 13)
    assert len(set(labels)) == 3 and all(x in s for x,s in zip(("B91","B22","A21"), labels))
    assert _map_labels(["R1","R2"], 13) == ["R1","R2"]


@pytest.mark.figures
@pytest.mark.parametrize("selected,label", [RULES[0], RULES[1]], indirect=["selected"])
def test_compact_comparison_and_print(selected, label, tmp_path):
    from docx import Document
    html = selected.report("html", plots=["interval"])
    assert 'role="img" aria-label="Figure 1.' in html
    assert 'class="wide" tabindex="0"' in html
    assert "td:nth-child(1)::before" in html and "grid-template-columns" in html
    assert "overflow-wrap: anywhere" not in html.split("@media print")[1].split("</style>")[0]
    doc = Document(selected.export(tmp_path/"compact.docx",format="docx",kind="intervals",presentation="explained"))
    table, = doc.tables
    row = [c.text for c in table.rows[1].cells]
    assert row[:2] == ["R1 − R2","-0.633"]
    if label:
        assert row[2] == row[4] == "—" and "Withheld" in row[5]
    else:
        assert row[2:] == ["0.103","0.95","[-0.834, -0.432]","Exploratory"]
    tex = selected.export(tmp_path/"compact.tex",format="tex",kind="intervals",presentation="explained").read_text(encoding="utf-8")
    assert tex.count(r"\begin{longtable}") == 1 and "-0.633" in tex
