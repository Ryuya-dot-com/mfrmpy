"""Curves and diagnostics for the synthetic writing companion.

Read the same step offsets and qualified fit pairs as the package figures.
The build uses a single fitted analysis. No model is fitted here.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator

from mfrmpy._core import output_qualification, visual_maps as maps
from wright_groups import INK, MUTED, PALETTES, _palette

FACETS = ("Person", "Rater", "Task", "Criterion")
CURVES = ("category", "expected", "information")
SCORES = [str(i) for i in range(6)]
MARKS = ("o", "D", "^", "s", "v", "P")


def colors(name):
    """Sample six shades, reserving the pale end of each scale for white paper."""
    group = _palette(name)[:4]
    extra = ["#9b3d5c", "#786213"] if name == "classic" else [
        to_hex(colormaps[name](x)) for x in (.46, .665)]
    return [group[0], group[3], group[1], extra[0], group[2], extra[1]]


def values(analysis):
    """Collect the complete, balanced 0–5 RSM example or stop the build."""
    result = analysis["result"]
    if result["config"]["model"] != "RSM" or result["config"]["method"] != "MML":
        raise ValueError("The companion text describes the MML writing example only")
    # A single run label can describe a different simultaneous hold.
    if (output_qualification.calibration_inference_hold_reason(result)
            == output_qualification.MML_DISCONNECTED_HOLD_REASON):
        raise ValueError("The companion requires connected rating groups")
    if output_qualification.repeated_cells(result):
        raise ValueError(output_qualification.REPEATED_MESSAGE)
    # Take the plotted grid from the public API, including its hold decisions.
    plot = analysis.plot("category", presentation="explained")
    lines = plot.axes[0].lines
    if [line.get_label() for line in lines] != SCORES:
        raise ValueError("The six writing categories must be available")
    grid = np.asarray(lines[0].get_xdata())
    probabilities = np.column_stack([line.get_ydata() for line in lines])
    if (len(grid) != 201 or not np.all(np.isfinite(probabilities))
            or not np.allclose(probabilities.sum(axis=1), 1)):
        raise ValueError("Incomplete category probabilities")
    score = np.arange(6)
    expected = probabilities @ score
    curves = pd.DataFrame(probabilities, columns=SCORES)
    curves.insert(0, "Logits", grid)
    curves["Expected"] = expected
    curves["Information"] = (probabilities * (score - expected[:, None])**2).sum(axis=1)

    diagnostics = analysis["diagnostics"]
    keys = ["Facet", "Level"]
    pairs = []
    for stat in ("Infit", "Outfit"):
        frame = maps.pathway_map_values(diagnostics, stat, result=result)
        if len(frame) != 40 or set(frame.FitStatus) != {"available_descriptive"}:
            raise ValueError("The complete writing example requires 40 available fit pairs")
        pairs.append(frame)
    fit = pairs[0][keys + ["Estimate", "N_Fit", "ObservedAverage", "Infit"]].merge(
        pairs[1][keys + ["Outfit"]], on=keys, validate="one_to_one")
    fit = fit.rename(columns={"Estimate": "Logits", "N_Fit": "Ratings", "ObservedAverage": "Mean"})
    fit["Ratings"] = fit.Ratings.astype(int)
    counts = fit.groupby("Facet").Ratings.agg(["size", "sum"])
    if (counts["size"].to_dict() != dict(zip(FACETS, (30, 4, 2, 4)))
            or not counts["sum"].eq(960).all() or not np.isfinite(fit.iloc[:, 2:]).all().all()):
        raise ValueError("The writing design is incomplete")
    return curves, fit, np.asarray(result["params"]["steps"])


def _axes():
    fig = Figure(figsize=(8.6, 4.55), dpi=100, facecolor="white")
    ax = fig.add_axes([.111, .153, .856, .719])
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6, labelsize=10, colors=MUTED)
    ax.spines[["right", "top"]].set_visible(False)
    for spine in ax.spines.values():
        spine.set_color("#98a9b0")
        spine.set_linewidth(.7)
    ax.grid(axis="y", linewidth=.55, color="#dce4e7")
    for label in [ax.yaxis.label, ax.xaxis.label]:
        label.set_color(INK)
        label.set_fontsize(11)
    return fig, ax


def _legend(ax, cols):
    ax.legend(frameon=False, ncols=cols, loc="lower center", bbox_to_anchor=(.5, 1.04),
              fontsize=10, labelcolor=INK, borderaxespad=0, handlelength=2.5,
              columnspacing=1.35, handletextpad=.5)


def curve_figure(curves, steps, kind="category", palette="viridis"):
    fig, ax = _axes()
    shades = colors(palette)
    x = curves.Logits.to_numpy()
    ax.set_xlim(x[0], x[-1])
    ax.set_xlabel("Net predictor (logits)", labelpad=9)
    ax.xaxis.set_major_locator(MultipleLocator(1))
    for i, step in enumerate(steps):
        ax.axvline(step, color="#9aaab3", lw=.8, ls=(0, (2, 3)), gid=f"step-{i}", zorder=1)
    if kind == "category":
        for i, name in enumerate(SCORES):
            ax.plot(x, curves[name], color=shades[i], lw=1.95, marker=MARKS[i],
                    ms=5, markevery=(9 + i, 27), ls=maps.LINE_STYLES[i],
                    label=f"Score {i}", gid=f"score-{i}")
        ax.set_ylim(0, 1)
        ax.set_ylabel("Category probability", labelpad=9)
        _legend(ax, 6)
    elif kind in ("expected", "information"):
        key = kind.title()
        label = "Expected score" if kind == "expected" else "Fisher information per rating"
        ax.plot(x, curves[key], lw=2, color=shades[2], label=label, gid="profile")
        ax.set_ylim(0, 5 if kind == "expected" else max(curves[key])*1.08)
        ax.set_ylabel(label, labelpad=9)
        ax.set_title(label, color=INK, fontsize=12, pad=13)
    else:
        raise ValueError("Choose a category, expected score or information curve")
    return fig


def fit_figure(fit, statistic="Infit", palette="viridis"):
    if statistic not in ("Infit", "Outfit"):
        raise ValueError("Choose Infit or Outfit")
    fig, ax = _axes()
    # A common scale makes switching statistics a comparison at fixed locations.
    ax.set_xlim(.45, 1.65)
    ax.set_ylim(-2.55, 2.55)
    ax.set_xlabel(statistic+" mean square", labelpad=9)
    ax.set_ylabel("Measure (logits)", labelpad=8)
    ax.xaxis.set_major_locator(MultipleLocator(.1))
    ax.axvline(1, ls=(0, (4, 3)), lw=1, color="#536a75")
    ax.axhline(0, lw=.8, color="#aabac0")
    for i, (facet, color) in enumerate(zip(FACETS, _palette(palette))):
        group = fit.loc[fit.Facet.eq(facet)]
        for j, (idx, row) in enumerate(group.iterrows()):
            artist = ax.scatter(row[statistic], row.Logits, marker=MARKS[i], color=color,
                                s=45 if i == 0 else 70, edgecolor="white", linewidth=.7,
                                label=facet if j == 0 else None, zorder=3+i)
            artist.set_gid(f"level-{idx}")
    _legend(ax, 4)
    return fig


def severity_figure(raters, palette="viridis"):
    fig, ax = _axes()
    ax.set_xlim(-.87, .87)
    ax.set_ylim(-.55, len(raters)-.45)
    ax.set_yticks(range(len(raters)), raters.Level)
    ax.xaxis.set_major_locator(MultipleLocator(.2))
    ax.set_xlabel("Rater severity (logits)", labelpad=9)
    ax.axvline(0, color="#718692", ls=(0, (4, 3)), lw=1)
    for i, (value, shade) in enumerate(zip(raters.Logits, _palette(palette))):
        ax.plot([0, value], [i, i], color=shade, lw=1.7)
        ax.scatter(value, i, color=shade, marker=MARKS[i], s=76, gid=f"rater-{i}", zorder=3)
        ax.annotate(f"{value:+.3f}".replace("-", "−"), (value, i), ha="center",
                    xytext=(0, 11), textcoords="offset points", color=INK, fontsize=10)
    for pos, label in [(0, "Less severe"), (1, "More severe")]:
        ax.text(pos, 1.07, label, transform=ax.transAxes, color=MUTED,
                ha="right" if pos else "left", fontsize=10)
    return fig


def _unique_svg(fig, name, svg):
    """Scope every Matplotlib ID and local reference to one inline diagram."""
    source = svg(fig).toxml()
    return re.sub(r'(\bid="|xlink:href="#|url\(#)([\w.-]+)',
                  lambda match: match[1]+name+"-"+match[2], source)


def _compact(fig, key):
    """Redraw the same artists at phone width, keeping the data limits fixed."""
    fig.set_size_inches(4.75, 4.05)
    ax = fig.axes[0]
    ax.set_position([.155, .17, .80, .61 if key in ("category", "infit", "outfit") else .69])
    if key == "category":
        _legend(ax, 3)
    elif key in ("infit", "outfit"):
        _legend(ax, 2)
        ax.xaxis.set_major_locator(MultipleLocator(.2))
    elif key == "severity":
        ax.xaxis.set_major_locator(MultipleLocator(.4))


def build_figures(analysis, output, save, svg):
    curves, fit, steps = values(analysis)
    raters = fit[fit.Facet.eq("Rater")].sort_values("Logits")
    plots, compact = {}, {}
    for key in (*CURVES, "infit", "outfit", "severity"):
        if key in CURVES:
            fig = curve_figure(curves, steps, key)
        elif key == "severity":
            fig = severity_figure(raters)
        else:
            fig = fit_figure(fit, key.title())
        save(fig, output, key)
        plots[key] = _unique_svg(fig, key, svg)
        _compact(fig, key)
        compact[key] = _unique_svg(fig, key, svg)
        fig.clear()
    series = {
        "curves": curves.to_dict("records"), "fit": fit.to_dict("records"),
        "raters": raters.to_dict("records"), "steps": steps.tolist(),
        "colors": {key: colors(key) for key in PALETTES}, "compact": compact,
    }
    return series, plots, curves, fit, raters
