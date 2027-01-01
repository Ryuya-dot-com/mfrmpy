"""Editable publication tables from the same qualified rows as report()."""
from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from decimal import Decimal
from io import BytesIO
import re

import numpy as np
import pandas as pd

from ._core import bias_analysis, contrast_intervals, interval_reporting, measure_reporting, rater_dff
from ._core.basic_analysis import qualification_snapshot
from ._core.figure_presentation import DEFAULT_PRESENTATION, mode
from ._core.measure_reporting import PERSON_TITLE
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
    centered: bool = False
    symbols: dict[int, str] = field(default_factory=dict)
    section: str = ""
    warning: str = ""

    @property
    def caption(self):
        return f"Table {self.number}. {self.title}" + (f". {self.section}" if self.section else "")


def _cell(value, column):
    if pd.api.types.is_scalar(value) and pd.isna(value):
        return "—"
    if isinstance(value, (float, np.floating)) and np.isfinite(value):
        return str(value) if column == "IntervalLevel" else format(value, ".6g")
    return _plain(value)


_DASH = "—"
_MISSING = "An em dash indicates a missing or withheld value."


def _number(value):
    if pd.isna(value) or value == "" or not np.isfinite(value):
        return _DASH
    # Preserve small nonzero estimates and endpoints, especially near zero.
    return f"{value:z.3f}" if value == 0 or abs(value) >= .0005 else f"{value:.3g}"


def _probability(value):
    if pd.isna(value) or value == "":
        return _DASH
    value = float(value)
    if not 0 <= value <= 1:
        return _DASH
    if value < .001:
        return "< .001"
    return f"{value:.3f}".removeprefix("0")


def _dff_panel(number, row, audit):
    """Keep the prespecified difference, uncertainty and decision together."""
    level = row.CI_Level if pd.notna(row.CI_Level) else row.get("RequestedIntervalLevel")
    heading = "CI" if pd.isna(level) else f"{(Decimal(str(level)) * 100).normalize():f}% CI"
    ci = _DASH if pd.isna(row.Lower) or pd.isna(row.Upper) else f"[{_number(row.Lower)}, {_number(row.Upper)}]"
    status = {"model_approximation": "Approximate", "point_only": "Point only",
              "withheld": "Withheld"}[row.Status]
    cells = [_plain(row.Target), _number(row.Estimate), _number(row.SE), ci, _probability(row.WaldP), status]
    notes = [
        "The prespecified contrast is in severity logits. Positive estimates indicate greater relative "
        "severity for the first rater in the first group.",
        "The rating scale model used marginal maximum likelihood with a fixed population standard deviation.",
    ]
    if row.AssignmentSupport != "unverified":
        notes.append(f'The fit used {audit["included_rows"]} ratings.')
        direct = []
        for link in audit["overlap"]:
            group = _plain(link["group_level"])
            if link["kind"] == "direct":
                n = len(link["path"][0]["persons"])
                direct.append(f"{n} {'work' if n == 1 else 'works'} in {group}")
            elif link["kind"] == "indirect":
                notes.append(f"Other raters linked the pair indirectly in {group}.")
            else:
                notes.append(f"No shared-work path linked the raters in {group}.")
        if direct:
            notes.append("The raters shared " + " and ".join(direct) + ".")
        support = row.get("AssignmentSupportWithoutEndpointWorks")
        if row.AssignmentSupport == "observed" and pd.notna(support) and not support:
            notes.append("Removing works scored entirely at the minimum or maximum leaves the contrast unidentified.")
    if row.Reason:
        notes.append(_plain(row.Reason))
    if ci != _DASH:
        notes.append("The confidence interval (CI) and two-sided Wald test are model approximations. "
                     "Coverage is not guaranteed for this assignment.")
    if pd.notna(row.get("ImportantDifference")):
        reference = _number(row.ImportantDifference)
        if pd.notna(row.get("IncludesImportantDifference")):
            relation = "includes" if row.IncludesImportantDifference else "excludes"
            zero = "zero and " if row.IncludesZero and row.IncludesImportantDifference else ""
            notes.append(f"The interval {relation} {zero}the prespecified reference of {reference} logits.")
        else:
            notes.append(f"The prespecified reference was {reference} logits.")
    if _DASH in cells[1:5]:
        notes.append(_MISSING)
    return _Panel(number, "Between-Group Difference in Relative Rater Severity",
                  ["Contrast", "Estimate", "SE", heading, "Wald p", "Result"], [cells],
                  [False, True, True, True, True, False], [.28, .12, .085, .22, .105, .19],
                  " ".join(notes), centered=True, symbols={2: "SE", 4: "p"})


def _bias_panels(number, frame, entry, result):
    """Display the same qualified cells with the two identifiers on each panel."""
    config = result["config"]
    settings = entry["settings"]
    a, b = settings["facet_a"], settings["facet_b"]
    title = f"Conditional Shifts for {_plain(a)} × {_plain(b)}"
    labels = ["Row", _plain(a), _plain(b)]
    scores, shifts = [], []
    # Only format already released LR probabilities. The public table rounds
    # to four decimals, which can put values just below .001 on the boundary.
    raw = entry["result"]["table"]
    for i, (_, r) in enumerate(frame.iterrows()):
        ids = [str(i + 1), _plain(r["Level A"]), _plain(r["Level B"])]
        scores.append([*ids, _cell(r.Ratings, "Ratings"), _number(r.ObsScore),
                       _number(r.ExpScore), _number(r.ObsExpAvg)])
        prob = _DASH if r.LR_Prob == "" else _probability(raw["LR Prob."].iloc[i])
        status = "Shift only" if r.Use == "withheld" and r.BiasSize != "" else _plain(r.Calculation)
        shifts.append([*ids, _number(r.BiasSize), _number(r.SE), _number(r.Z),
                       _number(r.LR_ChiSq), prob, status])
    model = {"RSM": "rating scale", "PCM": "partial credit", "GPCM": "generalized partial credit"}[config["model"]]
    method = "joint" if config["method"] == "JMLE" else "marginal"
    calibration = f"The {model} model was fitted by {method} maximum likelihood."
    blocked = frame.Calculation.eq("Calibration withheld").all()
    score_note = (f"{calibration} Observed and expected scores are totals. "
                  "The mean residual is observed minus expected per rating.")
    if blocked:
        score_note += " Conditional shifts withheld. " + bias_analysis._bias_block_message(result, frame.StatusReason.iloc[0])
    if any(_DASH in row[4:] for row in scores):
        score_note += " " + _MISSING
    yield _Panel(number, title,
                 [*labels, "Ratings", "Observed", "Expected", "Mean residual"], scores,
                 [True, False, False, True, True, True, True], [.075, .165, .165, .12, .15, .15, .175],
                 _plain(score_note), centered=True,
                 section="" if blocked else "Panel A. Score Totals and Mean Residuals")
    if blocked:
        return
    sign = config["facet_signs"].get(a, 1 if a == "Person" else -1)
    direction = "higher" if sign > 0 else "lower"
    shift_note = (f"{calibration} A positive shift on the {_plain(a)} scale (logits) predicts {direction} scores. "
                  "Standard errors condition on the fitted calibration. "
                  "The likelihood-ratio (LR) test compares each shift with zero "
                  "(1 degree of freedom), without adjustment for multiple comparisons. "
                  "These exploratory results cannot establish the presence or absence of bias.")
    if any(_DASH in row[3:8] for row in shifts):
        shift_note += " " + _MISSING
    # Let a long label such as "Organization" borrow space from short IDs.
    lengths = [max(len(row[i]) for row in [labels, *shifts]) for i in (1, 2)]
    extra = min(.03, max(-.03, (lengths[0] - lengths[1]) * .005))
    yield _Panel(number, title,
                 [*labels, "Shift", "SE", "z", "LR χ²", "p", "Calculation"], shifts,
                 [True, False, False, True, True, True, True, True, False],
                 [.075, .13 + extra, .13 - extra, .095, .085, .09, .10, .095, .20],
                 shift_note, centered=True, symbols={4: "SE", 5: "z", 7: "p"},
                 section="Panel B. Shift Estimates and Exploratory Tests")


def _paired_panel(number, title, frame, note, analysis):
    """Keep the complete-pair comparison and its limitations on the same page."""
    r = frame.iloc[0]
    level = interval_reporting.interval_percent(r.IntervalLevel)
    status = r.ConditionalStatus
    bounds = (interval_reporting.interval_text(r.ConditionalLower, r.ConditionalUpper)
              if status in ("finite", "one_sided") else _DASH)
    use = "Exploratory" if r.SelectionHold else "Check assumptions"
    if status == "withheld":
        use = "Withheld"
    elif status == "no_discordance":
        use = "No unequal pairs"
    elif status == "one_sided":
        use = "One-sided" + (" only, exploratory" if r.SelectionHold else "")
    reason = "Exploratory" if r.CIEligible else interval_reporting.brief_hold(
        analysis, r.Reason, fallback=r.Reason)
    rows = [
        [_plain(r.Target), "Conditional", _number(r.get("ConditionalEstimate")), bounds,
         f"{r.DiscordantPairs} unequal of {r.CompletePairs} pairs", use],
        [_plain(r.Target), "JMLE", _number(r.get("Estimate")), r.Interval if r.CIEligible else "Withheld",
         f"{r.CompletePairs} pairs, {r.IncompletePairs} single", _plain(reason)],
    ]
    if r.get("ZeroDecisionDiffers"):
        includes = "conditional" if r.ConditionalLower <= 0 <= r.ConditionalUpper else "JMLE"
        note += f" Only the {includes} interval includes zero in the exploratory calculations."
    if any(_DASH in row for row in rows):
        note += " " + _MISSING
    return _Panel(number, _plain(title),
                  ["Contrast", "Method", "Logits", f"{level}% interval", "Evidence", "Use"],
                  rows, [False, False, True, False, False, False],
                  [.13, .16, .10, .21, .17, .23], _plain(note))


def _person_scores_panel(number, frame, note):
    """Display individual MML scores in one clean APA-style panel."""
    score = "RawFairM" if "RawFairM" in frame else "FairM"
    if "EAPCalibrationSD" in frame:
        interval = "EAPCalibrationLow" in frame
        rows = []
        for r in frame.itertuples(index=False):
            row = [_plain(r.Person), _cell(r.Ratings, "Ratings"), _number(r.EAP),
                   _number(r.EAPCalibrationSD), _number(getattr(r, score)),
                   _number(getattr(r, score+"CalibrationSD"))]
            if interval:
                row.append(f"[{_number(r.EAPCalibrationLow)}, {_number(r.EAPCalibrationHigh)}]")
            else:
                row.append(_number(getattr(r, score+"CalibrationShift")))
            rows.append(row)
        source = _plain(frame.iloc[0].CalibrationSource)
        method = _plain(frame.iloc[0].Calibration)
        scale = "declared points" if score == "RawFairM" else "ordinal points"
        detail = (f"External calibration from {source} ({method}). "
                  f"EAP is in logits. Ratings use {scale}. "
                  "Both SDs concern calibration only. The table excludes person uncertainty. "
                  "Use these predictions for exploration only. ")
        detail += ("The 95% interval concerns EAP at the true origin under independent normal "
                   "calibration blocks." if interval else
                   "Shift gives the change in mean predicted rating across joint perturbations.")
        if interval:
            detail += f" The absolute bias allowance is {_number(frame.iloc[0].CalibrationBiasBound)} logits."
        return _Panel(number, "Person predictions and external calibration",
                      ["Person", "Count", "EAP", "EAP SD (cal.)", "Rating", "Rating SD (cal.)",
                       "95% EAP limits (cal.)" if interval else "Rating shift (cal.)"], rows,
                      [False, True, True, True, True, True, not interval],
                      [.15, .10, .11, .12, .12, .14, .26], detail)
    rows = []
    for r in frame.itertuples(index=False):
        rows.append([
            _plain(r.Person),
            _cell(r.Ratings, "Ratings"),
            _number(r.EAP),
            _number(r.PosteriorSD),
            _number(getattr(r, score)),
            _plain(r.Use),
            _plain(r.HoldReason) if pd.notna(r.HoldReason) and str(r.HoldReason) else _DASH,
        ])
    notes = [_plain(note)] if note else []
    if len(frame):
        first = frame.iloc[0]
        pop_mode = _plain(first.get("PopulationSD", ""))
        sigma = first.get("Sigma", np.nan)
        if pop_mode:
            sigma_txt = f" (sigma = {_number(sigma)})" if pd.notna(sigma) and np.isfinite(sigma) else ""
            notes.append(f"Population SD: {pop_mode}{sigma_txt}.")
        if "ReviewPassed" in frame:
            passed = "Yes" if bool(first.ReviewPassed) else "No"
            notes.append(f"Numerical review passed: {passed}.")
        if "ComparisonCaution" in frame:
            cautions = [str(c) for c in frame["ComparisonCaution"].dropna().unique() if str(c)]
            notes.extend(_plain(c) for c in cautions)
        notes.append("Exploratory use only; no formal inference.")
    else:
        notes.append("No rows were retained.")
    if any(_DASH in row for row in rows):
        notes.append(_MISSING)
    return _Panel(
        number,
        _plain(PERSON_TITLE),
        ["Person", "Ratings", "EAP", "Posterior SD", score, "Use", "Hold reason"],
        rows,
        [False, True, True, True, True, False, False],
        [.11, .09, .10, .18, .10, .22, .20],
        " ".join(notes),
    )


def _panels(tables, context, analysis=None, *, compact=False) -> Iterator[_Panel]:
    analysis = analysis or {}
    requests = iter(contrast_intervals.entries(analysis))
    pairs = defaultdict(deque)
    for entry in analysis.get("bias_analyses", ()):
        settings = entry["settings"]
        pairs[f'Bias: {settings["facet_a"]} × {settings["facet_b"]}'].append(entry)
    # Repeat the first column and a stable row number across wide panels.
    # The first column alone can repeat (for example, a facet name).
    for number, (title, frame, note) in enumerate(tables, 1):
        settings = next(requests, {}).get("settings", {}) if title.startswith("Specified intervals: ") else {}
        if title == rater_dff.TITLE:
            yield _dff_panel(number, frame.iloc[0], analysis["rater_dff"]["audit"])
            continue
        if title == PERSON_TITLE and "Person" in frame:
            yield _person_scores_panel(number, frame, note)
            continue
        if (title.startswith("Specified intervals: ") and "ConditionalStatus" in frame
                and len(frame) == 1 and frame.iloc[0].get("Scale") == "Facet coefficient"):
            yield _paired_panel(number, title, frame, context + " " + note, analysis)
            continue
        if title in pairs:
            entry = pairs[title].popleft()
            if "Calculation" in frame:
                yield from _bias_panels(number, frame, entry, analysis["result"])
                continue
        # Keep the reason beside each requested coefficient even without a
        # caption. Preserve full panels for retained estimates and named weights.
        if (title.startswith("Specified intervals: ") and "Facet" in frame and frame.Use.eq("Withheld").all()
                and ("Estimate" not in frame or (frame.Estimate.isna().all()
                                                 and frame.Scale.eq("Facet coefficient").all()))):
            rows = [[_plain(r.Facet), _plain(r.Target), interval_reporting.interval_percent(r.IntervalLevel) + "%",
                     "Withheld", _plain(interval_reporting.brief_hold(analysis, r.Reason, fallback=r.Reason))]
                    for r in frame.itertuples()]
            yield _Panel(number, _plain(title), ["Facet", "Target", "Requested level", "Interval", "Reason"],
                         rows, [False] * 5, [.12, .18, .18, .16, .36], context + " " + _plain(note))
            continue
        if compact and settings.get("difference") and "Estimate" in frame and "ConditionalStatus" not in frame:
            # A two-level difference is fully specified by its ordered target.
            # Keep named weights and conditional comparisons on their own paths.
            rows = []
            for r in frame.itertuples():
                use = "Exploratory" if r.CIEligible else _plain(r.Use)
                if r.Reason:
                    use += " · " + _plain(interval_reporting.brief_hold(analysis, r.Reason, fallback=r.Reason))
                rows.append([_plain(r.Target), _number(r.Estimate), _number(r.SE),
                             str(r.IntervalLevel), _plain(r.Interval) if r.CIEligible else _DASH, use])
            yield _Panel(number, _plain(title), ["Target", "Logits", "SE", "Level", "Interval", "Use"],
                         rows, [False, True, True, True, False, False], [.17, .12, .10, .16, .23, .22],
                         context + " " + _plain(note) + " Full precision, weights and diagnostic fields are in the CSV export.")
            continue
        if compact:
            frame, shared = measure_reporting.common_qualifications(frame)
        else:
            shared = ""
        ncol = len(frame.columns)
        if not ncol:
            continue
        chunks = ([list(range(ncol))] if ncol <= 6 else
                  [[0, *range(start, min(start + 4, ncol))] for start in range(1, ncol, 4)])
        for part, cols in enumerate(chunks, 1):
            data = frame.iloc[:, cols]
            headers = [re.sub(r"(?<=[a-z])(?=[A-Z])", " ", _plain(c)) for c in data.columns]
            rows = [[_cell(v, col) for v, col in zip(row, data.columns, strict=True)]
                    for row in data.itertuples(index=False, name=None)]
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
            notes = [context, _plain(shared), _plain(note) if note else ""]
            if not rows:
                notes.append("No rows were retained.")
            if any("—" in row for row in rows):
                notes.append(_MISSING)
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
        if cfg["method"] == "MML":
            context += f" Noncentered facet setting = {cfg.get('noncenter_facet') or 'Person'}."
        if state["calibration_hold_message"]:
            context += " " + state["calibration_hold_message"]
        elif state["screening_block_reason"]:
            context += " Screening withheld. " + str(state["screening_block_reason"])
    panels = _panels(tables, _plain(context), analysis, compact=explained)
    notice = " ".join(filter(None, (interval_reporting.selection_notice(analysis),
                                   interval_reporting.mml_context(analysis),
                                   measure_reporting.fair_reference_note(analysis)
                                   if any("FairM" in frame for _, frame, _ in tables) else "")))
    if notice:
        # Custom panels (e.g. bias and DFF) build their own notes. The warning
        # must also be visible in manuscript output, not just in metadata.
        panels = _qualification_panels(panels, notice)
    if format == "docx":
        return _word(panels, analysis["analysis_id"], explained)
    return _latex(panels, analysis["analysis_id"], explained).encode("utf-8")


def _qualification_panels(panels, notice):
    for panel in panels:
        if notice not in panel.note:
            panel.note = notice + " " + panel.note
        panel.warning = notice
        yield panel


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

    previous = None
    for panel in panels:
        if explained and (not panel.section or previous != panel.number):
            label = doc.add_paragraph()
            label.paragraph_format.keep_with_next = True
            # Moving a caption and a long table together can drop repeated
            # headers in Writer. Start each new two-panel comparison on a page.
            if panel.section and previous is not None:
                label.paragraph_format.page_break_before = True
            label.paragraph_format.space_before = Pt(12)
            label.paragraph_format.line_spacing = 2.0
            label.paragraph_format.space_after = Pt(0)
            label.add_run(f"Table {panel.number}").bold = True
            title = doc.add_paragraph()
            title.paragraph_format.keep_with_next = True
            title.paragraph_format.line_spacing = 2.0
            title.add_run(panel.title).italic = True
        if explained and panel.section:
            section = doc.add_paragraph(panel.section)
            section.alignment = WD_ALIGN_PARAGRAPH.CENTER
            section.paragraph_format.keep_with_next = True
        elif not explained and doc.tables:
            # Keep adjacent Word tables separate without a visible caption.
            doc.add_paragraph().paragraph_format.space_before = Pt(6)
        previous = panel.number
        if panel.warning and not explained:
            doc.add_paragraph(panel.warning).paragraph_format.keep_with_next = True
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
        for tag, value in (("tblCaption", panel.caption),
                           ("tblDescription", panel.note)):
            element = OxmlElement("w:" + tag)
            element.set(qn("w:val"), value)
            props.append(element)
        for i, values in enumerate([panel.headers, *panel.rows]):
            row = table.add_row()
            row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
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
                if i == 0 or (panel.centered and panel.numeric[j]):
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                elif panel.numeric[j]:
                    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                if i == 0 and j in panel.symbols:
                    symbol = panel.symbols[j]
                    p.add_run(value.removesuffix(symbol)).font.size = Pt(10.5)
                    run = p.add_run(symbol)
                    run.italic = True
                    run.font.size = Pt(10.5)
                else:
                    p.add_run(value).font.size = Pt(10.5)
        if explained:
            note = doc.add_paragraph()
            note.paragraph_format.space_before = Pt(5)
            note.paragraph_format.keep_together = True
            note.paragraph_format.line_spacing = 2.0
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
    previous = None
    for panel in panels:
        n = len(panel.headers)
        columns = []
        for num, width in zip(panel.numeric, panel.widths):
            align = r"\raggedright"
            if num:
                align = r"\centering" if panel.centered else r"\raggedleft"
            columns.append(r">{" + align + r"\arraybackslash}p{\dimexpr"
                           + f"{width:.6f}" + r"\linewidth-" + f"{8*(n-1)*width:.3f}pt" + r"\relax}")

        def row(values, *, header=False):
            cells = []
            for j, (value, width) in enumerate(zip(values, panel.widths, strict=True)):
                wrap = max(4, int(width * 51))
                if not header and panel.numeric[j]:
                    wrap = 0
                elif panel.centered and (panel.numeric[j] or (header and len(value) < 12)):
                    wrap = 0
                cell = _tex(value, wrap)
                if not header and panel.centered and panel.numeric[j] and value == "< .001":
                    cell = r"\textless{} .001"
                if header and panel.centered:
                    if j in panel.symbols:
                        symbol = panel.symbols[j]
                        cell = _tex(value.removesuffix(symbol)) + r"\textit{" + symbol + "}"
                    elif j == 6 and value == "LR χ²":
                        cell = r"LR \(\chi^2\)"
                    cell = r"\centering " + cell + r"\par"
                cells.append("{" + cell + "}")
            return " & ".join(cells) + r" \\"

        lines.append(r"\begin{longtable}{@{}" + "".join(columns) + "@{}}")
        if explained and (not panel.section or previous != panel.number):
            heading = rf"\textbf{{Table {panel.number}}}"
            lines.append(rf"\multicolumn{{{n}}}{{@{{}}p{{\linewidth}}@{{}}}}{{{heading}\par\medskip "
                         + r"\textit{" + _tex(panel.title) + r"}} \\[4pt]")
        previous = panel.number
        if explained and panel.section:
            lines.append(rf"\multicolumn{{{n}}}{{c}}{{" + _tex(panel.section) + r"} \\[4pt]")
        if not explained:
            if panel.warning:
                lines.append(rf"\multicolumn{{{n}}}{{@{{}}p{{\linewidth}}@{{}}}}{{" + _tex(panel.warning) + r"} \\")
            for value in (panel.caption, panel.note):
                lines.append("% " + _tex(" ".join(value.splitlines())))
        lines += [r"\toprule", row(panel.headers, header=True), r"\midrule", r"\endhead",
                  r"\bottomrule", r"\endfoot"]
        lines.extend(row(r) for r in panel.rows)
        lines.append(r"\end{longtable}")
        if explained:
            lines.append(r"\noindent\textit{Note.} " + _tex(panel.note, 40) + r"\par")
    return "\n".join([*lines, r"\endgroup", ""])
