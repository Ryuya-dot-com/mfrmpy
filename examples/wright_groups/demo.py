"""Build the offline demonstration from the bundled synthetic example."""
from __future__ import annotations

import argparse
from base64 import b64encode
from html import escape
import io
import json
from pathlib import Path
import sys
from xml.dom import minidom

import matplotlib as mpl
import pandas as pd

HERE = Path(__file__).resolve().parent
if HERE.parent.name == "examples" and (HERE.parents[1] / "mfrmpy/__init__.py").is_file():
    sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
import mfrmpy as mf
from companion import build_figures
from wright_groups import PALETTES, _label_color, _palette, wright_map


def example():
    ratings = mf.load_example()
    fit = mf.fit(ratings, person="Person", facets=["Rater", "Task", "Criterion"],
                 score="Score", rating_min=0, rating_max=5, method="MML",
                 noncenter_facet="Person", population_sd="estimate", quad_points="adaptive", outputs="measures")
    # Assign labels by ID, independently of the estimates and all rating values.
    roster = pd.DataFrame({
        "Person": [f"E{i+1:02d}" for i in range(30)],
        "School": ["North", "Central", "South"] * 10,
        "Format": ["Online", "In person"] * 15,
        "Year": [f"Year {i}" for i in [1, 2, 1, 2, 2, 1, 1, 2, 2, 1] * 3],
    })
    return fit, roster


def _svg(fig):
    # Retain text for the interactive figure, including the axis units.
    svg = io.StringIO()
    with mpl.rc_context({"svg.fonttype": "none"}):
        fig.savefig(svg, format="svg", metadata={"Date": None})
    text = svg.getvalue().replace("'DejaVu Sans'", "'DejaVu Sans', Arial, sans-serif")
    return minidom.parseString(text).documentElement


def _save(fig, output, stem):
    for fmt in ("svg", "pdf", "png"):
        metadata = {"CreationDate" if fmt == "pdf" else "Date": None}
        fig.savefig(output / f"{stem}.{fmt}", metadata=metadata, dpi=180)


def _colors(name):
    shades = _palette(name)
    return [*shades, *map(_label_color, shades[:4])]


def _estimate_table(frame, caption, name):
    """Provide the plotted values even when scripts are unavailable."""
    encoded = b64encode(frame.to_csv(index=False, lineterminator="\r\n").encode()).decode("ascii")
    headings = "".join(f'<th scope="col">{escape(c)}</th>' for c in frame.columns)
    rows = []
    def display(value):
        if isinstance(value, float):
            return f"{value:.3f}".replace("-", "−")
        return escape(str(value))

    for first, *rest in frame.itertuples(index=False, name=None):
        cells = "".join(f"<td>{display(label)}</td>" for label in rest)
        rows.append(f'<tr><th scope="row">{display(first)}</th>{cells}</tr>')
    return (
        f'<div class="table-wrap" tabindex="0" role="region" aria-label="{caption}">'
        f'<table><caption>{caption} <a download="wright-{name}.csv" '
        f'href="data:text/csv;charset=utf-8;base64,{encoded}" '
        f'aria-label="Download {caption.lower()} as CSV">CSV</a></caption>'
        f'<thead><tr>{headings}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
    )


def build(output):
    output.mkdir(parents=True, exist_ok=True)
    fit, roster = example()
    # Only this synthetic example embeds IDs and values. Never add participant
    # records from an external project to an offline file for distribution.
    people = fit["result"]["facets"]["person"][["Person", "Estimate"]]
    data = people.merge(roster, on="Person", validate="one_to_one", how="left")
    assert len(people) == 30 and not data.isna().any().any()
    persons = data[["Person", "School", "Format", "Year", "Estimate"]].rename(
        columns={"Person": "ID", "Estimate": "Logits"})
    steps = fit["result"]["params"]["steps"]
    offsets = pd.DataFrame({"Facet": "Step", "Level": [f"{i} → {i+1}" for i in range(len(steps))],
                            "Estimate": steps})
    facets = pd.concat([fit["result"]["facets"]["others"], offsets], ignore_index=True)
    facets = facets.rename(columns={"Estimate": "Logits"})
    tables = (_estimate_table(persons, "Examinee measures", "examinees")
              + _estimate_table(facets, "Facet locations and step offsets", "facets"))
    raters = facets.loc[facets.Facet == "Rater"].set_index("Level").Logits

    def logits(value):
        return f"{value:.2f}".replace("-", "−")

    summary = (f"Examinee measures range from {logits(persons.Logits.min())} to "
               f"{logits(persons.Logits.max())} logits. {escape(raters.idxmax())} has the highest "
               f"estimated severity ({logits(raters.max())} logits) and {escape(raters.idxmin())} "
               f"the lowest ({logits(raters.min())} logits).")
    views, distributions = {}, {}
    base = _colors("viridis")
    palettes = {name: dict(zip(base, _colors(name))) for name in PALETTES}
    simple = wright_map(fit)
    _save(simple, output, "distribution")
    simple.clear()
    # Keep the model, shared vertical limits and all source coordinates fixed.
    def render(color="School", split="Format", **options):
        return wright_map(fit, roster, color=color, split=split, min_person_width=420, **options)

    def panel(svg):
        node, = [g for g in svg.getElementsByTagName("g") if g.getAttribute("id") == "distribution"]
        return node

    fields = ["School", "Format", "Year"]
    reference = None
    for color in fields:
        for split in [None, *fields]:
            if color == split:
                continue
            fig = render(color, split, distribution="kde")
            svg = _svg(fig)
            node = panel(svg)
            indent = node.previousSibling
            if indent and indent.nodeType == indent.TEXT_NODE and not indent.data.strip():
                node.parentNode.removeChild(indent)
            node.parentNode.removeChild(node)
            views[f"{color}-{split or 'all'}"] = svg.toxml()
            if color == "School" and split == "Format":
                _save(fig, output, "wright")
                reference = fig.axes[0].get_ylim()
            fig.clear()
    # Store only the changing histogram panel. Both browser and paper use
    # exactly the same Python density estimates and scaling.
    for scale in ("count", "density"):
        for width in (.25, .5, 1):
            for adjust in (0, .6, 1, 1.6):
                fig = render(distribution="kde" if adjust else "histogram",
                             scale=scale, adjust=adjust or 1, binwidth=width)
                assert fig.axes[0].get_ylim() == reference
                fig.axes[1].yaxis.set_gid("logit-axis")
                node = panel(_svg(fig))
                for element in node.getElementsByTagName("g"):
                    if element.hasAttribute("id") and element.getAttribute("id") != "density-curve":
                        element.setAttribute("id", "hist-" + element.getAttribute("id"))
                distributions[f"{scale}-{width}-{adjust}"] = node.toxml()
                fig.clear()
    series, plots, curves, fit_table, raters = build_figures(fit, output, _save, _svg)
    payload = json.dumps({"people": data.to_dict("records"), "views": views, "series": series,
                          "distributions": distributions, "palettes": palettes},
                         ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    initial = views["School-Format"].replace("</svg>", distributions["count-0.5-1"] + "</svg>")
    template = (HERE / "template.html").read_text(encoding="utf-8")
    for name, source in plots.items():
        template = template.replace("__" + name.upper() + "_SVG__", source)
    template = (template.replace("__COMPANION_JS__", (HERE / "companion.js").read_text(encoding="utf-8"))
                .replace("__CURVE_TABLE__", _estimate_table(curves, "Category probabilities and moments", "curves"))
                .replace("__FIT_TABLE__", _estimate_table(fit_table, "Fit mean squares by level", "fit"))
                .replace("__RATER_TABLE__", _estimate_table(raters, "Rater measures and fit", "raters")))
    html = (template.replace("__FIGURE__", initial).replace("__TABLES__", tables)
            .replace("__SUMMARY__", summary)
            .replace("__VERSION__", mf.__version__).replace("__DEMO__", payload))
    (output / "index.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Folder for the HTML, SVG, PNG and PDF")
    with mpl.rc_context({"svg.hashsalt": "mfrmpy-wright-example", "pdf.fonttype": 42}):
        build(parser.parse_args().output)
