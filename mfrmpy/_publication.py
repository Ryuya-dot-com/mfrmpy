"""Editable publication tables from the same qualified rows as report()."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from io import BytesIO
import re

import numpy as np
import pandas as pd

from ._core.basic_analysis import qualification_snapshot
from ._core.figure_presentation import DEFAULT_PRESENTATION, mode
from ._reports import _plain


@dataclass
class _Panel:
    number: int
    title: str
    headers: list[str]
    rows: list[list[str]]
    numeric: list[bool]
    widths: list[float]
    note: str


def _cell(value):
    if pd.api.types.is_scalar(value) and pd.isna(value):
        return "—"
    if isinstance(value, (float, np.floating)) and np.isfinite(value):
        return format(value, ".6g")
    return _plain(value)


def _panels(tables, context) -> Iterator[_Panel]:
    # Repeat the first column and a stable row number across wide panels.
    # The first column alone can repeat (for example, a facet name).
    for number, (title, frame, note) in enumerate(tables, 1):
        ncol = len(frame.columns)
        if not ncol:
            continue
        chunks = ([list(range(ncol))] if ncol <= 6 else
                  [[0, *range(start, min(start + 4, ncol))] for start in range(1, ncol, 4)])
        for part, cols in enumerate(chunks, 1):
            data = frame.iloc[:, cols]
            headers = [re.sub(r"(?<=[a-z])(?=[A-Z])", " ", _plain(c)) for c in data.columns]
            rows = [[_cell(v) for v in row] for row in data.itertuples(index=False, name=None)]
            numeric = [pd.api.types.is_numeric_dtype(t) and not pd.api.types.is_bool_dtype(t)
                       for t in data.dtypes]
            # Use consistent decimal places for ordinary logit measures.
            # Keep small nonzero values visible and leave identifiers intact.
            for j, col in enumerate(data.columns):
                if col in ("Estimate", "Measure", "SE", "Lower", "Upper") and numeric[j]:
                    for row, v in zip(rows, data.iloc[:, j]):
                        if pd.notna(v) and np.isfinite(v) and (v == 0 or abs(v) >= 0.0005):
                            row[j] = f"{v:.3f}"
            label = _plain(title)
            if len(chunks) > 1:
                label += f" (Panel {part} of {len(chunks)})"
                headers.insert(0, "Row")
                numeric.insert(0, True)
                for i, row in enumerate(rows, 1):
                    row.insert(0, str(i))
            # Allocate extra space to long labels without starving short columns.
            weights = [min(32, max(9, len(h), max((len(r[j]) for r in rows), default=0)))
                       for j, h in enumerate(headers)]
            if len(chunks) > 1:
                weights[0] = max(5, len(str(len(rows))))
            widths = [.68 / len(weights) + .32 * w / sum(weights) for w in weights]
            if len(weights) <= 3:
                widths = [w / sum(weights) for w in weights]
            notes = [context, _plain(note) if note else ""]
            if not rows:
                notes.append("No rows were retained.")
            if any("—" in row for row in rows):
                notes.append("An em dash indicates a missing or withheld value.")
            yield _Panel(number, label, headers, rows, numeric, widths, " ".join(filter(None, notes)))


def table_bytes(analysis, kind, format, *, presentation=DEFAULT_PRESENTATION):
    explained = mode(presentation) == "explained"
    tables = analysis.tables(kind)
    if not any(len(frame.columns) for _, frame, _ in tables):
        raise ValueError("No retained tables match the selection. Check tables() or request diagnostics.")
    context = ""
    if "result" in analysis:
        cfg = analysis["result"]["config"]
        state = qualification_snapshot(analysis["result"])
        context = f"{cfg['model']} / {cfg['method']}."
        if state["calibration_hold_message"]:
            context += " " + state["calibration_hold_message"]
        elif state["screening_block_reason"]:
            context += " Screening withheld. " + str(state["screening_block_reason"])
    panels = _panels(tables, _plain(context))
    if format == "docx":
        return _word(panels, analysis["analysis_id"], explained)
    return _latex(panels, analysis["analysis_id"], explained).encode("utf-8")


def _word(panels, analysis_id, explained):
    try:
        from docx import Document
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn
        from docx.shared import Inches, Pt
        from docx.enum.text import WD_ALIGN_PARAGRAPH
    except ImportError as exc:
        raise ImportError("Word export requires python-docx. Install 'mfrmpy[word]'.") from exc

    doc = Document()
    doc.core_properties.author = "mfrmpy"
    doc.core_properties.identifier = analysis_id
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Inches(1)
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(4)
    normal.paragraph_format.line_spacing = 1.15

    for panel in panels:
        if explained:
            label = doc.add_paragraph()
            label.paragraph_format.keep_with_next = True
            label.paragraph_format.space_before = Pt(12)
            label.add_run(f"Table {panel.number}").bold = True
            title = doc.add_paragraph()
            title.paragraph_format.keep_with_next = True
            title.add_run(panel.title).italic = True
        elif doc.tables:
            # Keep adjacent Word tables separate without a visible caption.
            doc.add_paragraph().paragraph_format.space_before = Pt(6)
        table = doc.add_table(rows=0, cols=len(panel.headers))
        table.autofit = False
        for col, width in zip(table.columns, panel.widths):
            col.width = Inches(6.5 * width)
        borders = OxmlElement("w:tblBorders")
        for edge in ("top", "bottom"):
            line = OxmlElement("w:" + edge)
            line.set(qn("w:val"), "single")
            line.set(qn("w:sz"), "8")
            borders.append(line)
        props = table._tbl.tblPr
        props.insert_element_before(borders, "w:tblLayout", "w:tblLook")
        for tag, value in (("tblCaption", f"Table {panel.number}. {panel.title}"),
                           ("tblDescription", panel.note)):
            element = OxmlElement("w:" + tag)
            element.set(qn("w:val"), value)
            props.append(element)
        for i, values in enumerate([panel.headers, *panel.rows]):
            row = table.add_row()
            if i == 0:
                row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
            for j, (cell, value) in enumerate(zip(row.cells, values)):
                if i == 0:
                    rules = OxmlElement("w:tcBorders")
                    bottom = OxmlElement("w:bottom")
                    bottom.set(qn("w:val"), "single")
                    bottom.set(qn("w:sz"), "6")
                    rules.append(bottom)
                    cell._tc.get_or_add_tcPr().append(rules)
                p = cell.paragraphs[0]
                p.paragraph_format.keep_with_next = i == 0 or (explained and i == len(panel.rows))
                p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(1.5)
                p.paragraph_format.line_spacing = 1.0
                if panel.numeric[j]:
                    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                p.add_run(value).font.size = Pt(10.5)
        if explained:
            note = doc.add_paragraph()
            note.paragraph_format.space_before = Pt(5)
            note.paragraph_format.keep_together = True
            note.add_run("Note. ").italic = True
            note.add_run(panel.note)
    output = BytesIO()
    doc.save(output)
    return output.getvalue()


_TEX = str.maketrans({
    **{ch: "\\" + ch for ch in "&%$#_{}"},
    "\\": r"\textbackslash{}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    "−": r"\ensuremath{-}", "≥": r"\ensuremath{\geq}", "≤": r"\ensuremath{\leq}",
    "±": r"\ensuremath{\pm}", "×": r"\ensuremath{\times}",
})


def _tex(value, wrap=0):
    # Break only original text, never the TeX commands used to escape it.
    if not wrap:
        return value.translate(_TEX)
    return " ".join(r"\allowbreak{}".join(word[i:i + wrap].translate(_TEX)
                                          for i in range(0, len(word), wrap))
                    for word in value.split(" "))


def _latex(panels, analysis_id, explained):
    lines = ["% mfrmpy " + analysis_id, "% Requires array, booktabs and longtable.",
             r"\begingroup\small\setlength{\tabcolsep}{4pt}"]
    for panel in panels:
        n = len(panel.headers)
        columns = []
        for num, width in zip(panel.numeric, panel.widths):
            align = r"\raggedleft" if num else r"\raggedright"
            columns.append(r">{" + align + r"\arraybackslash}p{\dimexpr"
                           + f"{width:.6f}" + r"\linewidth-" + f"{8*(n-1)*width:.3f}pt" + r"\relax}")

        def row(values):
            return " & ".join("{" + _tex(v, max(4, int(w * 51))) + "}"
                              for v, w in zip(values, panel.widths)) + r" \\"

        lines.append(r"\begin{longtable}{@{}" + "".join(columns) + "@{}}")
        if explained:
            heading = rf"\textbf{{Table {panel.number}}}"
            lines.append(rf"\multicolumn{{{n}}}{{@{{}}p{{\linewidth}}@{{}}}}{{{heading}\par "
                         + r"\textit{" + _tex(panel.title) + r"}} \\[4pt]")
        else:
            for value in (f"Table {panel.number}. {panel.title}", panel.note):
                lines.append("% " + _tex(" ".join(value.splitlines())))
        lines += [r"\toprule", row(panel.headers), r"\midrule", r"\endhead",
                  r"\bottomrule", r"\endfoot"]
        lines.extend(row(r) for r in panel.rows)
        lines.append(r"\end{longtable}")
        if explained:
            lines.append(r"\noindent\textit{Note.} " + _tex(panel.note, 40) + r"\par")
    return "\n".join([*lines, r"\endgroup", ""])
