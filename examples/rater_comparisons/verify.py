"""Check the comparison tables in a replay directory against the four saved projects."""
import argparse
import hashlib
from html import unescape
from math import isclose
from numbers import Real
from pathlib import Path
import re
from xml.etree import ElementTree

import mfrmpy
import pandas as pd


HERE = Path(__file__).resolve().parent


def html_tables(report):
    markup = report.read_text(encoding="utf-8")
    sections = re.findall(r"<h2>([^<]*)</h2><section>\s*(<table\b.*?</table>)\s*</section>", markup, re.S)
    result = {}
    for title, table in sections:
        root = ElementTree.fromstring(table)
        columns = [cell.text for cell in root.findall("./thead/tr/th")]
        rows = [[cell.text or "" for cell in row.findall("td")] for row in root.findall("./tbody/tr")]
        result[unescape(title)] = pd.DataFrame(rows, columns=columns)
    return result


def check_cells(expected, actual, *, rounded, location):
    pd.testing.assert_index_equal(expected.columns, actual.columns)
    assert len(expected) == len(actual), location
    for column in expected:
        for i, (value, text) in enumerate(zip(expected[column], actual[column], strict=True)):
            where = f"{location}, {column}, row {i + 1}: expected {value!r}, got {text!r}"
            if pd.isna(value):
                assert text in ("", "NaN", "None", "<NA>"), where
            elif isinstance(value, Real) and not isinstance(value, bool):
                # pandas HTML uses six decimal places or scientific notation.
                rtol, atol = (5.1e-6, 5.1e-7) if rounded else (1e-13, 1e-15)
                assert isclose(float(text), float(value), rel_tol=rtol, abs_tol=atol), where
            else:
                assert text == str(value), where



def check_ratings(project, output, school):
    raw = project["input_data"]
    pd.testing.assert_frame_equal(pd.read_csv(output / "ratings.csv"), raw.reset_index(drop=True), check_dtype=False)
    if school:
        scored = raw.loc[raw.Rater.isin(["R1", "R3"])]
        pairs = scored.pivot(index=["School", "Person", "Item"], columns="Rater", values="Score")
        shared = pairs.dropna(subset=["R1", "R3"]).reset_index()
        shared.columns.name = None
    else:
        repeated = raw.groupby("Recording").RatingYear.transform("nunique").eq(2)
        shared = raw.loc[repeated].sort_values(["Recording", "RatingYear", "Rater"])
    pd.testing.assert_frame_equal(pd.read_csv(output / "shared_ratings.csv"), shared.reset_index(drop=True),
                                  check_dtype=False)


def verify(directory):
    for case in ("school_shared", "school_missing", "annual_recordings", "annual_mode"):
        project = mfrmpy.load_project(HERE / "cases" / f"{case}.mfrm")
        family = "rater_dff" if case.startswith("school_") else "anchor_sensitivity"
        tables = mfrmpy.tables(project, kind=family)
        output = directory / case
        manifest = pd.read_csv(output / "tables" / "00_manifest.csv").set_index("Title")
        assert manifest.index.is_unique, case
        check_ratings(project, output, case.startswith("school_"))
        rendered = html_tables(output / "report.html")
        assert set(manifest.index) == {title for title, _, _ in tables}, case
        assert manifest.ContentFingerprint.eq(project["content_fingerprint"]).all(), case
        for title, frame, _ in tables:
            entry = manifest.loc[title]
            path = output / "tables" / entry.File
            assert hashlib.sha256(path.read_bytes()).hexdigest() == entry.SHA256, path
            csv = pd.read_csv(path, dtype=str, keep_default_na=False)
            check_cells(frame, csv[frame.columns], rounded=False, location=f"{case} / {title} / CSV")
            check_cells(frame, rendered[title], rounded=True, location=f"{case} / {title} / HTML")
        print(f"{case}: {len(tables)} tables match Python, CSV and HTML")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="reference or the output directory from replay.py")
    verify(parser.parse_args().directory)
