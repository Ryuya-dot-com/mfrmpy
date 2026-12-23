"""Typeset the validated simulation summaries as a report, editable tables and vector artwork."""
import argparse
from io import BytesIO
from pathlib import Path
import runpy

from matplotlib import get_data_path, rc_context
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from pypdf import PdfReader, PdfWriter, Transformation
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

# This validation script travels with the study wheel. It uses the same
# internal document writers as Analysis.export() for aggregate tables.
from mfrmpy._publication import _Panel, _latex, _word


HERE = Path(__file__).resolve().parent
report = runpy.run_path(str(HERE / "summarize_sparse_coverage.py"))
LABELS = {
    "panel_60_20": "60 raters, 20 each",
    "panel_60_30": "60 raters, 30 each",
    "panel_90_20": "90 raters, 20 each",
    "panel_90_30": "90 raters, 30 each",
    "overlap_0": "No direct overlap",
    "overlap_15": "15 shared works",
    "cut_2": "2 links",
    "cut_10": "10 links",
    "cut_lose_one": "1 link lost",
    "cut_lose_internal": "2 internal ratings lost",
    "cut_lose_both": "Both links lost",
    "effect_0": "True difference 0",
    "effect_0.5": "True difference +0.5",
}
EFFECTS = ["effect_0", "effect_0.5", "panel_60_30"]
FIG_SIZE = (6.5, 4.15)
TITLE = "Estimating a rater difference from sparse ratings"


def value(x, style=".3f"):
    return format(x, style) if pd.notna(x) else "--"


def panels(frame):
    rows = []
    for name, desc in LABELS.items():
        r = frame.loc[name]  # Numeric rows can coerce integer counts to floats.
        rows.append([desc, f"{int(r.returned)}/{int(r.withheld)}/{int(r.failed)}", f"{int(r.covered)}/{int(r.returned)}" if r.returned else "--",
                     value(r.bias, "+.3f"), value(r.rmse), value(r.median_width)])
    main = _Panel(1, "Interval Availability, Coverage and Estimation Error by Design",
                  ["Design", "R/W/F", "Covered", "Bias", "RMSE", "Width"], rows,
                  [False] + [True]*5, [.32, .15, .15, .13, .13, .12],
                  "R/W/F gives counts returned, withheld and failed in 500 attempts. Coverage uses returned intervals. "
                  "Bias is the mean estimate minus the true difference. RMSE is root mean squared error. "
                  "Width is the median interval width. All three use logits and returned intervals. "
                  "Dashes indicate that no interval was available. The true difference was +1.2 logits "
                  "except in the last two rows.")
    tests = []  # Each rate is conditional on an available interval.
    for name in EFFECTS:
        r = frame.loc[name]
        limits = f"{r.rejection_low:.1%} to {r.rejection_high:.1%}" if r.returned else "--"
        tests.append([f"{r.truth:.1f}", f"{int(r.rejections)}/{int(r.returned)}" if r.returned else "--",
                      value(r.rejection_rate, ".1%"), limits, str(int(r.positive_rejections)),
                      str(int(r.negative_rejections))])
    detection = _Panel(2, "Detection of a Difference at Three True Effect Sizes",
                       ["True gap", "Rejected", "Rate", "95% Wilson limits", "Above 0", "Below 0"], tests,
                       [True]*6, [.14, .15, .12, .30, .145, .145],
                       "The two raters shared five works among 60 raters scoring 30 works each. "
                       "Rejection means that the two-sided 95% interval excluded zero. "
                       "The rate is the false positive rate at zero and power at positive differences. "
                       "The last columns count intervals entirely above or below zero.")
    return [main, detection]


def unavailable_label(row):
    if row.failed == row.n:
        return "Failed"
    if row.withheld == row.n:
        return "Withheld"
    return "Mixed outcomes"


def figure(frame, out):
    with rc_context({"font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42,
                     "svg.hashsalt": "sparse-2026121503", "axes.linewidth": .65}):
        fig = Figure(figsize=FIG_SIZE, facecolor="white")
        label = fig.add_axes([.001, .105, .313, .815])
        left = fig.add_axes([.346, .105, .307, .815])
        right = fig.add_axes([.715, .105, .263, .815])
        ink, blue = "#202327", "#184E66"
        for ax in (label, left, right):
            ax.set_ylim(14.0, -.65)
            ax.spines[:].set_visible(False)
            ax.set_yticks([])
        label.set_axis_off()
        for ax, text in ((label, "Design"), (left, "Coverage (%)"), (right, "Median width (logits)")):
            ax.set_title(text, fontsize=9, weight="bold", color=ink, loc="left", pad=6)
            if ax is label:
                continue
            ax.spines["bottom"].set_visible(True)
            ax.tick_params(axis="x", length=3, pad=4, labelsize=8)
        left.axvline(95, color=ink, ls=(0, (3, 3)), lw=.75)
        low = frame.loc[frame.truth.eq(1.2), "coverage_low"].min() * 100
        left.set_xlim(min(89, np.floor(low - .6)), 100)
        left.set_xticks([90, 92, 95, 98, 100])
        peak = max(2.5, np.ceil(frame.median_width.max()*2)/2)
        right.set_xlim(0, peak)
        right.set_xticks(np.arange(0, peak+.001, .5))
        names = list(LABELS)[:11]
        for pos, title in ((0, "Five shared works"), (5, "Direct overlap"), (8, "Cross-panel links")):
            label.text(0, pos, title, va="center", weight="bold", fontsize=8.5, color=ink)
        for name, y in zip(names, (1, 2, 3, 4, 6, 7, 9, 10, 11, 12, 13)):
            row = frame.loc[name]
            label.text(.045, y, LABELS[name], va="center", color=ink)
            if not row.returned:
                for ax in (left, right):
                    ax.text(.5, y, unavailable_label(row), transform=ax.get_yaxis_transform(),
                            ha="center", va="center", fontsize=8, style="italic",
                            bbox={"facecolor": "white", "pad": 1, "edgecolor": "none"})
                continue
            left.hlines(y, 100*row.coverage_low, 100*row.coverage_high, color=blue, lw=1.3)
            left.plot(100*row.coverage, y, marker="o",
                      markersize=5, markeredgecolor=blue, markeredgewidth=1.1,
                      markerfacecolor=blue)
            right.hlines(y, 0, row.median_width, color=blue, lw=1)
            right.plot(row.median_width, y, marker="s", markersize=4, color=blue)
            right.text(row.median_width - .11, y, f"{row.median_width:.2f}", ha="right", va="center",
                       fontsize=8, bbox={"facecolor": "white", "pad": .7, "edgecolor": "none"})
        for fmt in ("pdf", "svg", "png"):
            metadata = {"CreationDate": None} if fmt == "pdf" else {"Date": None} if fmt == "svg" else None
            fig.savefig(out / f"intervals.{fmt}", dpi=220, metadata=metadata, format=fmt)


def document(frame, pairs, tables, out, extra=None):
    stream = BytesIO()
    fonts = Path(get_data_path()) / "fonts/ttf"
    for name, suffix in (("Study", ""), ("StudyBold", "Bol"), ("StudyItalic", "Italic")):
        pdfmetrics.registerFont(TTFont(name, str(fonts/f"STIXGeneral{suffix}.ttf")))
    pdfmetrics.registerFontFamily("Study", normal="Study", bold="StudyBold", italic="StudyItalic")
    c = Canvas(stream, pagesize=(612, 792), invariant=True, initialFontName="Study")
    c.setTitle(TITLE)
    c.setAuthor("mfrmpy")
    c.setFillColorRGB(.08, .09, .10)

    def text(y, content, font="Study", size=11):
        c.setFont(font, size)
        c.drawString(72, y, content)

    def paragraph(y, content, size=11):
        p = Paragraph(content, ParagraphStyle("body", fontName="Study", fontSize=size,
                                             leading=size*1.28, textColor="#181818"))
        _, height = p.wrap(468, 660)
        p.drawOn(c, 72, y-height)
        return y-height

    def finish_page(index):
        c.setFont("Study", 10)
        c.drawRightString(540, 752, str(index))
        c.showPage()

    text(704, TITLE, "StudyBold", 17)
    a, b = frame.loc["panel_60_30"], frame.loc["panel_90_20"]
    shift = pairs.set_index(["first", "second"]).loc["panel_90_20", "panel_60_30"]
    y = paragraph(690, f"With 1,800 ratings and five works shared by the two focal raters, the median interval "
                  f"width was {a.median_width:.3f} logits for 60 raters scoring 30 works each and "
                  f"{b.median_width:.3f} for 90 raters scoring 20 each. The mean paired change from 90 to "
                  f"60 raters was {shift.mean_width_change:+.3f} logits (Monte Carlo SE {shift.width_mcse:.3f}).")
    text(y-23, "Figure 1", "StudyBold")
    text(y-39, "Coverage and Precision of 95% Intervals for a True Rater Difference of +1.2 Logits",
         "StudyItalic")
    bottom = y - 46 - FIG_SIZE[1]*72
    y = paragraph(bottom-4, "<i>Note.</i> Each design had 500 attempts. Lines in the middle panel show "
                  "95% Wilson limits for coverage among returned intervals. The dashed line marks 95%. "
                  "The original comparisons also change the partners and their severity values. "
                  "Interpret the differences as comparisons of complete designs.", 10)
    text(y-24, "Where the missing ratings occur", "StudyBold", 12)
    linked, lost = frame.loc["cut_lose_internal"], frame.loc["cut_lose_both"]
    y = paragraph(y-32, f"Two works linked otherwise separate rater panels. Removing a second rating on each "
                  f"of two within-panel works left {int(linked.returned)}/500 intervals available. Removing the "
                  f"same number on the two linking works left {int(lost.returned)}/500. Both designs retained "
                  "1,798 ratings, including 30 per focal rater. Without a link, the comparison relies on "
                  "the assumption that the two panels score people from a common population.")
    y = paragraph(y-10, "The direct-overlap and cross-panel designs used 60 raters with 30 planned ratings "
                  "each. Changing direct overlap also changed indirect paths. The two lost-link cases began "
                  "with two links. Each link is a shared work scored by raters from different panels.", 10)
    if y < 60:
        raise ValueError("Page 1 overflow")
    finish_page(1)
    y = 722
    def write_table(y, table):
        text(y-10, f"Table {table.number}", "StudyBold")
        text(y-26, table.title, "StudyItalic")
        y -= 34
        c.setLineWidth(.8)
        c.line(72, y, 540, y)
        for i, row in enumerate([table.headers, *table.rows]):
            left = 72
            for value_, w, numeric in zip(row, table.widths, table.numeric):
                width = w*468
                c.setFont("Study", 10.5)
                if c.stringWidth(value_, "Study", 10.5) > width - 6:
                    raise ValueError(f"Column overflow at {value_}")
                if numeric:
                    c.drawRightString(left+width-3, y-11, value_)
                else:
                    c.drawString(left+3, y-11, value_)
                left += width
            y -= 15
            if i in (0, len(table.rows)):
                c.setLineWidth(.5 if i == 0 else .8)
                c.line(72, y, 540, y)
        y = paragraph(y-5, "<i>Note.</i> " + table.note, 10) - 14
        return y

    for table in tables[:2]:
        y = write_table(y, table)
    text(y-10, "Model and scope", "StudyBold", 12)
    y = paragraph(y-18, "The target was severity R01 minus R00. Scores ranged from 0 to 3, with two "
                  "planned ratings per person. The fitted rating scale model used marginal maximum likelihood "
                  "with adaptive quadrature and an estimated population SD. Abilities were normal with mean 0 "
                  "and SD 1.5. Replicates 1 to 500 shared random draws across designs. Results apply to "
                  "these pointwise contrasts under the simulated assumptions. They do not establish a minimum "
                  "workload or validate intervals for other designs.", 10.5)
    small = frame.loc["effect_0.5"]
    y = paragraph(y-10, f"With a true difference of 0.5 logits, {int(small.returned-small.rejections)} of "
                  f"{int(small.returned)} returned intervals included zero. An interval spanning zero leaves "
                  "a range of possible differences. Establishing equivalence requires a prespecified margin.", 10.5)
    if y < 60:
        raise ValueError("Page 2 overflow")
    finish_page(2)
    if extra is not None:
        checks, _, matched = extra
        text(704, "How much does the assignment matter?", "StudyBold", 17)
        y = paragraph(690, "A follow-up used 500 fresh samples per design. We held the two focal raters’ "
                      "works, partners, partner severities and scores constant across panel sizes. "
                      "Additional raters joined the opposite side of the network. Each 30-work assignment "
                      "includes all 20 works from the smaller workload.")
        y = write_table(y-14, tables[2])
        shift = matched.iloc[4]
        y = paragraph(y-5, f"At 1,800 ratings, changing from 90 raters scoring 20 works each to 60 scoring "
                      f"30 changed mean interval width by {shift.mean_width_change:+.3f} logits "
                      f"(paired Monte Carlo SE {shift.width_mcse:.3f}, {int(shift.both_returned)} pairs). "
                      "This design still changes the wider network. Increasing workload also increases "
                      "the number of people assessed.")
        text(y-25, "Independent estimation of the original samples", "StudyBold", 12)
        y = paragraph(y-34, f"mfrmr 0.4.4 refitted all {checks.n.sum():,} original data sets with a fixed "
                      "121-point grid. Python used adaptive quadrature. Both estimated the population SD. "
                      f"Both returned {checks.both_returned.sum():,} intervals and withheld {checks.r_held.sum():,} "
                      "for disconnected panels. Coverage and exclusion of zero agreed for every returned pair.")
        y = paragraph(y-9, f"The largest absolute differences were {checks.max_abs_estimate.max():.6f} "
                      f"logits for the estimate, {checks.max_abs_se.max():.6f} for the SE and "
                      f"{max(checks.max_abs_lower.max(), checks.max_abs_upper.max()):.6f} for an interval limit. "
                      "The two implementations share model assumptions. Agreement checks the calculations.")
        text(y-25, "Interpreting the simulation", "StudyBold", 12)
        y = paragraph(y-34, "With 500 returns and true coverage of 95%, the Monte Carlo SE is about "
                      "0.97 percentage points. Even then, the earlier requirement that the entire Wilson "
                      "interval lie within 92% to 98% would be met only 73.4% of the time. The figure "
                      "reports uncertainty for each design without grading its performance.")
        y = paragraph(y-11, "<i>Methods.</i> Morris, White, and Crowther (2019), doi.org/10.1002/sim.8086. "
                      "Wind and Jones (2018), doi.org/10.1177/0013164417703733. "
                      "Workloads and the historical screen were local design choices.", 10)
        if y < 60:
            raise ValueError("Page 3 overflow")
        finish_page(3)
    c.save()
    writer = PdfWriter(clone_from=PdfReader(stream))
    graphic = PdfReader(out / "intervals.pdf")
    writer.pages[0].merge_transformed_page(graphic.pages[0], Transformation().translate(72, bottom))
    writer.add_metadata({"/Title": TITLE, "/Author": "mfrmpy"})
    with (out / "report.pdf").open("xb") as f:
        writer.write(f)


def extension_panel(summary):
    rows = [[LABELS[r.name], f"{r.returned}/{r.withheld}/{r.failed}",
             f"{r.coverage:.1%}", f"{r.coverage_low:.1%} to {r.coverage_high:.1%}",
             f"{r.bias:+.3f}", f"{r.mean_width:.3f}"] for r in summary.itertuples()]
    return _Panel(3, "Matched Panel Comparisons at a True Difference of +1.2 Logits",
                  ["Design", "R/W/F", "Coverage", "95% Wilson limits", "Bias", "Mean width"],
                  rows, [False]+[True]*5, [.235, .125, .13, .225, .115, .17],
                  "R/W/F gives counts returned, withheld and failed. Coverage uses returned intervals. "
                  "Bias and mean width are in logits. Table 1 reports medians for the original study.")


def render(path, out, *, audit=False):
    summaries = report["reproduce"](path)
    frame = summaries["summary"].set_index("name")
    if list(frame.index) != list(LABELS):
        raise ValueError("The report requires the prespecified design order")
    if not frame.drop("cut_lose_both").returned.gt(0).all():
        raise ValueError("The narrative report requires an interval in each connected design. "
                         "Inspect the failure and withholding counts in the CSV summaries.")
    extra = None
    tables = panels(frame)
    if audit:
        module = runpy.run_path(str(HERE / "summarize_sparse_audit.py"))
        if path.name != "sparse_coverage.csv.gz":
            raise ValueError("The audit report requires the original study file")
        extra = module["audit"](path.parent)
        if not extra[1].returned.gt(0).all() or not extra[2].both_returned.gt(0).all():
            raise ValueError("The matched report requires paired intervals")
        tables.append(extension_panel(extra[1]))
    out.mkdir(parents=True, exist_ok=False)
    (out/"tables.docx").write_bytes(_word(tables, "sparse-2026121503"))
    (out/"tables.tex").write_text(_latex(tables, "sparse-2026121503"), encoding="utf-8")
    figure(frame, out)
    document(frame, summaries["paired"], tables, out, extra)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true", help="Include the verified R and matched studies")
    args = parser.parse_args()
    render(args.path, args.out, audit=args.audit)
