"""Check the installed wheel against two synthetic writing designs and their exports."""
import argparse
import csv
from hashlib import sha256
from importlib.metadata import distribution
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from unittest.mock import patch
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd

import mfrmpy as mf
from mfrmpy._core import engine


COLUMNS = dict(person="Person", facets=["Rater", "Task", "Criterion"],
               score="Score", rating_min=0, rating_max=5)
PAIR = "R1 − R2"
HOLD = "stat.mml.population_assumption_linked"
KINDS = ("measures", "reliability", "intervals")
NUMBERS = ("Estimate", "SE", "Lower", "Upper")


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        assert len(reader.fieldnames) == len(set(reader.fieldnames)), path
        return list(reader)


def check_csv(folder, tables, analysis, version):
    manifest = csv_rows(folder / "00_manifest.csv")
    for title, frame, note in tables:
        entry, = [row for row in manifest if row["Title"] == title]
        path = folder / entry["File"]
        assert path.resolve().is_relative_to(folder.resolve())
        assert entry["SHA256"] == sha256(path.read_bytes()).hexdigest(), title
        assert entry["PackageVersion"] == version and entry["Note"] == note, title
        assert entry["SupportsFormalInference"] == "False"
        if "CIEligible" in frame:
            assert entry["CIEligible"] == str(frame.CIEligible.any())
            assert entry["CoverageQualified"] == str(frame.CoverageQualified.any())
        meta = dict(AnalysisID=analysis["analysis_id"], ContentFingerprint=analysis["content_fingerprint"],
                    Table=title, Note=note)
        assert all(entry[key] == meta[key] for key in ("AnalysisID", "ContentFingerprint"))
        records = csv_rows(path)
        assert len(records) == int(entry["Rows"]) == len(frame)
        for i, (values, record) in enumerate(zip(frame.itertuples(index=False, name=None), records, strict=True), 1):
            # Check the original exported precision. Missing and zero must stay distinct.
            expected = {col: "" if pd.isna(v) else str(v) for col, v in zip(frame, values, strict=True)}
            expected.update(meta)
            assert record.keys() == expected.keys(), title
            for key, value in expected.items():
                assert record[key] == value, (title, i, key, record[key], value)


def check_design_and_fit(data, linked):
    assert mf.check_design(data, **COLUMNS)["status"] == ("ok" if linked else "disconnected")
    pair = mf.check_rater_contrast(data, **COLUMNS, rater="Rater", difference=("R1", "R2"))
    assert pair["included_rows"] == len(data) == (960 if linked else 480)
    assert bool(pair["observation_estimable"]) == linked
    assert pair["status"] == ("observed" if linked else "common_location_only")
    return mf.fit(data, **COLUMNS, method="MML", outputs="measures",
                  population_sd="estimate", quad_points="adaptive",
                  interval_requests=[dict(facet="Rater", difference=("R1", "R2"))])


def check_tables(analysis, linked):
    summary = analysis.summary().set_index("Field").Value
    assert summary.RetainedRatings == ("960" if linked else "480")
    assert summary.RunQualificationState == ("estimated_sd_mml_exploratory" if linked
                                             else "disconnected_mml_cohorts")
    tables = []
    for kind in KINDS:
        table, = analysis.tables(kind)
        tables.append(table)
    measures, reliability, intervals = [t[1] for t in tables]
    assert [len(t[1]) for t in tables] == [40, 16, 5]
    assert not any(t[1].SupportsFormalInference.any() for t in tables)
    levels = intervals.set_index("Target")
    assert levels.index.is_unique
    row = levels.loc[PAIR]
    assert row.IntervalLevel == .95 and not row.CoverageQualified
    assert bool(row.CIEligible) == linked and row.Facet == "Rater"
    if linked and mf.__version__ != "0.4.0rc2":
        assert levels.AssignmentSupport.to_dict() == {
            target: "observed" if target == PAIR else "" for target in levels.index
        }
    else:
        assert "AssignmentSupport" not in levels
    if linked:
        for frame in (measures, reliability):
            assert frame.StatusReason.str.startswith("stat.mml_estimated_sd.", na=False).all()
        assert row.CIUse == "screening_only" and row.Status == "provided"
        assert abs(row.Estimate - (levels.loc["R1", "Estimate"] - levels.loc["R2", "Estimate"])) < 1e-12
        np.testing.assert_allclose([row.Estimate, row.Lower, row.Upper], [-.614, -.812, -.416],
                                   rtol=0, atol=.0005)
        assert row.Interval == f"[{row.Lower:.3f}, {row.Upper:.3f}]"
        assert f"{PAIR} = {row.Estimate:.3f} logits · 95% interval {row.Interval}" in str(analysis)
    else:
        raters = measures[measures.Facet == "Rater"]
        assert len(raters) == 4 and raters.StatusReason.eq(HOLD).all()
        assert raters.CIUse.eq("withheld").all() and raters.SEUse.eq("withheld").all()
        assert intervals[list(NUMBERS)].isna().all().all()
        assert intervals.Status.eq("withheld").all() and intervals.Reason.eq(HOLD).all()
        assert intervals.CIUse.eq("withheld").all() and row.Interval == ""
        assert f"{PAIR} · Interval withheld" in str(analysis)
    return tables


def check_panels(panels, frame, source):
    if mf.__version__ != "0.4.0rc2" and frame.Use.eq("Withheld").all():
        # No estimates survive in the disconnected design. Check every visible
        # field of its compact manuscript table against the retained rows.
        assert frame[list(NUMBERS)].isna().all().all() and frame.Reason.eq(HOLD).all()
        panel, = panels
        expected = [["Facet", "Target", "Requested level", "Interval", "Reason"]]
        expected.extend([r.Facet, r.Target, f"{r.IntervalLevel:.0%}", r.Use,
                         "No observed ratings link the groups."] for r in frame.itertuples())
        assert panel == expected, (source, panel, expected)
        return
    # Editable tables repeat Row and Facet across horizontal panels.
    expected = []
    for i, rec in enumerate(frame.to_dict("records"), 1):
        values = {key: "—" if pd.isna(value) else str(value) for key, value in rec.items()}
        for col in NUMBERS:
            values[col] = "—" if pd.isna(rec[col]) else f"{rec[col]:.3f}"
        for col in ("SharedIDs", "MatchedCells", "MatchedIDs", "SharedWorks", "MatchedWorks"):
            if col in rec and not pd.isna(rec[col]):
                assert rec[col] == int(rec[col])
                values[col] = str(int(rec[col]))
        expected.append(dict(Row=str(i), **values))
    merged = [{} for _ in expected]
    for headers, *rows in panels:
        keys = [heading.replace(" ", "") for heading in headers]
        assert keys[:2] == ["Row", "Facet"] and len(keys) == len(set(keys)), source
        for target, cells in zip(merged, rows, strict=True):
            for key, cell in zip(keys, cells, strict=True):
                assert key not in target or (key in ("Row", "Facet") and cell == target[key]), source
                target[key] = cell
    for got, want in zip(merged, expected, strict=True):
        assert got == want, (source, got, want)


def latex_panels(text):
    # Only the synthetic rater labels and JSON contrast weights occur in these cells.
    for block in text.split(r"\begin{longtable}")[1:]:
        rows = []
        for line in block.split(r"\end{longtable}")[0].splitlines():
            if line.startswith("{") and line.endswith(r"\\"):
                clean = line.replace(r"\allowbreak{}", "").replace(r"\ensuremath{-}", "−").replace(r"\%", "%")
                clean = clean.replace(r"\_", "_").replace(r"\{", "{").replace(r"\}", "}")
                rows.append([cell[1:-1] for cell in clean[:-2].strip().split(" & ")])
        yield rows


def check_reports(analysis, frame, folder):
    from docx import Document

    text = analysis.report(kind="intervals")
    row = frame.loc[frame.Target.eq(PAIR)].iloc[0]
    assert PAIR in text and row.CIUse in text and "logits" in text
    if row.CIEligible:
        assert row.Interval in text and str(row.Estimate) in text
    else:
        assert HOLD in text and "withheld" in text
    html = analysis.report("html", plots=[])
    table, = [ET.fromstring(t) for t in re.findall(r"<table\b.*?</table>", html, re.S) if PAIR in t]
    assert [c.text for c in table.findall("./thead/tr/th")] == list(frame)
    for tr, values in zip(table.findall("./tbody/tr"), frame.itertuples(index=False, name=None), strict=True):
        for cell, col, v in zip(tr, frame, values, strict=True):
            actual = cell.text or ""
            if pd.isna(v):
                if mf.__version__ == "0.4.0rc2":
                    assert actual in ("NaN", "—", ""), col
                else:
                    assert actual == "—", (col, actual)
            elif col in NUMBERS:
                assert abs(float(actual) - v) <= 5.01e-7, (col, actual, v)
            else:
                assert actual == str(v), (col, actual, v)
    doc = Document(analysis.export(folder / "intervals.docx", format="docx", kind="intervals"))
    check_panels(([[c.text for c in r.cells] for r in t.rows] for t in doc.tables), frame, "Word")
    tex = analysis.export(folder / "intervals.tex", format="latex", kind="intervals")
    check_panels(latex_panels(tex.read_text(encoding="utf-8")), frame, "LaTeX")


def check_plot(analysis, row, folder, baseline):
    from matplotlib import rc_context

    fig = analysis.plot("interval")
    ax, labels = fig.axes
    assert [t.get_text() for t in ax.get_yticklabels()] == [PAIR]
    if row.CIEligible:
        errorbar, = ax.containers
        point, _, (bars,) = errorbar.lines
        np.testing.assert_allclose(float(point.get_xdata()[0]), row.Estimate, rtol=0, atol=1e-12)
        segment, = bars.get_segments()
        np.testing.assert_allclose(segment[:, 0], [row.Lower, row.Upper], rtol=0, atol=1e-12)
        assert "Positive = lower scores for R1" in ax.get_xlabel()
        assert "95% exploratory interval" in labels.get_title()
        reading = f"{row.Estimate:.3f} {row.Interval}"
    else:
        assert not ax.collections and not ax.lines
        assert "No observed ratings link the groups." in [t.get_text() for t in ax.texts]
        if not baseline:
            assert labels.get_title() == "Requested level\n95%" and "Rater" in ax.get_xlabel()
        reading = "Interval withheld"
    assert reading in [t.get_text() for t in labels.texts]
    fig.clear()
    with rc_context({"svg.fonttype": "none"}):
        for kind in ("interval", "rater_severity"):
            svg = analysis.export(folder / f"{kind}.svg", format="svg", kind=kind)
            # Only visible SVG text counts. A warning in metadata alone cannot be read on paper.
            texts = ["".join(t.itertext()) for t in ET.parse(svg).iterfind(".//{*}text")]
            if kind == "interval":
                assert PAIR in texts and reading in texts
                if not baseline and not row.CIEligible:
                    assert "Requested level" in texts and "95%" in texts
            else:
                assert ("Disconnected rating groups. Do not compare unlinked groups." in texts) == (
                    not row.CIEligible and not baseline)
    pdf = analysis.export(folder / "comparison.pdf", format="pdf", kind="interval")
    assert pdf.read_bytes().startswith(b"%PDF-")


def check_case(data, linked, folder, *, baseline, previous):
    folder.mkdir()
    fit = check_design_and_fit(data, linked)
    # The split synthetic example keeps its original row index.
    options = {} if baseline else {"include_extra_data": True}
    fit.save(folder / "analysis.mfrm", **options)
    with patch.object(engine, "mfrm_estimate", side_effect=AssertionError("Unexpected refit")):
        reference = check_tables(fit, linked)
        paths = [folder / "analysis.mfrm"]
        if previous is not None:
            paths.append(previous / "analysis.mfrm")
        for path in paths:
            before = path.read_bytes()
            restored = mf.load_project(path)
            copy = folder / "copy.mfrm"
            restored.save(copy, **options)
            for obj in (restored, mf.load_project(copy)):
                tables = check_tables(obj, linked)
                for (title, frame, note), (name, expected, detail) in zip(tables, reference, strict=True):
                    assert title == name and note == detail
                    pd.testing.assert_frame_equal(frame, expected, check_exact=True)
            if path.parent == previous:
                # The rc2 export predates the per-comparison assignment check.
                # Its exact schema and every original value must still agree.
                legacy = list(tables)
                if linked:
                    title, frame, note = legacy[-1]
                    legacy[-1] = (title, frame.drop(columns="AssignmentSupport"), note)
                check_csv(previous / "csv", legacy, restored, "0.4.0rc2")
            target = folder / ("reopened" if path.parent == previous else "csv")
            restored.export(target, format="csv", kind=list(KINDS))
            check_csv(target, tables, restored, mf.__version__)
            frame = tables[-1][1]
            check_reports(restored, frame, target)
            check_plot(restored, frame.set_index("Target").loc[PAIR], target, baseline)
            assert path.read_bytes() == before
            origin = "rc2 archive" if path.parent == previous else "same-version archive"
            print(f"{len(data)} ratings ({origin}), 61 table rows, text, HTML, Word, "
                  "LaTeX, interval coordinates and SVG labels verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--save-rc2", type=Path, help="Create synthetic baseline projects with the frozen wheel")
    group.add_argument("--previous", type=Path, help="Also reopen projects and verify CSVs from --save-rc2")
    args = parser.parse_args()
    dist = distribution("mfrmpy")
    assert Path(mf.__file__).resolve() == Path(dist.locate_file("mfrmpy/__init__.py")).resolve()
    assert dist.version == mf.__version__
    if args.save_rc2:
        assert mf.__version__ == "0.4.0rc2"
        args.save_rc2.mkdir()
    print(mf.__version__, mf.__file__, flush=True)
    data = mf.load_example()
    split = data[data.Person.isin(data.Person.unique()[:15]) == data.Rater.isin(["R1", "R3"])]
    with TemporaryDirectory() as tmp:
        for key, sample in [("shared", data), ("split", split)]:
            folder = (args.save_rc2 or Path(tmp)) / key
            previous = args.previous / key if args.previous else None
            check_case(sample, key == "shared", folder, baseline=bool(args.save_rc2), previous=previous)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run the output audit with assertions enabled")
    main()
