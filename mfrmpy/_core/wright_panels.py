"""Fixed-width Wright panels. Coordinates come from retained, qualified results."""
from __future__ import annotations

import textwrap

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from . import visual_maps as maps
from .plot_selection import rater_facet
from .measure_reporting import fair_cuts

INK = "#192f3c"
TEAL = "#186965"


def _distribution(ax, counts, edges):
    positive = counts > 0
    width = edges[1] - edges[0]
    centres = (edges[1:] + edges[:-1]) / 2
    bars = ax.barh(centres[positive], counts[positive], height=width*.94, color="#345b73", zorder=2)
    ax.set_xlim(0, max(counts)*1.32)
    if positive.sum() <= 10 and np.all(np.diff(centres[positive]) > .04*np.ptp(ax.get_ylim())):
        ax.bar_label(bars, padding=3, fontsize=8, color=INK)
    ax.set_xlabel(f"Count per {width:.3g} logits", fontsize=9)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))


def _persons(ax, values, limits, metric, cuts, rating_min):
    # Pack in physical units. Dense samples switch to counts without dropping anyone.
    height = ax.get_position().height * ax.figure.get_figheight() * 72
    width = ax.get_position().width * ax.figure.get_figwidth() * 72
    dy = np.ptp(limits) * 10 / height
    if metric:
        from matplotlib.colors import LinearSegmentedColormap
        colors = LinearSegmentedColormap.from_list("expected", ["#fae8c8","#eef5ea","#cddfee"])
        edges = np.r_[limits[0], cuts, limits[1]]
        for i, (lo, hi) in enumerate(zip(edges, edges[1:])):
            color = colors(i / len(cuts))
            ax.axhspan(lo, hi, color=color, linewidth=0, zorder=0)
            if hi-lo >= dy:
                ax.text(.07, (lo+hi)/2, str(rating_min+i), ha="center", va="center", fontsize=9,
                        transform=ax.get_yaxis_transform(), color=INK, bbox=dict(fc=color, ec="none", pad=.5))
        for cut in cuts:
            ax.axhline(cut, color="#718c93", lw=.6)
    last = np.full(max(1, int(width*(.78 if metric else .95)/10)), -np.inf)
    x = np.empty(len(values))
    for i in np.argsort(values, kind="stable"):
        empty = np.flatnonzero(values[i] - last >= dy)
        if not empty.size:
            counts, edges = np.histogram(values, bins=MaxNLocator(nbins=24).tick_values(*limits))
            ax.barh((edges[1:]+edges[:-1])/2, counts, height=.92*np.diff(edges), color=TEAL)
            ax.set_xlim(counts.max()*(1.28 if metric else 1.06), 0)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
            ax.set_xlabel("Person count", fontsize=9)
            return
        last[empty[0]] = values[i]
        x[i] = width - (empty[0]+.7)*10
    ax.set_xlim(0, width)
    ax.scatter(x, values, s=69, color=TEAL, ec="white", lw=.65, zorder=3)


def _locations(ax, rows):
    x = np.arange(len(rows))
    ax.set_xlim(-.6, len(rows)-.4)
    artist = ax.scatter(x, rows.Estimate, s=21, color=INK, zorder=4)
    maps._record_points(ax.figure, artist, rows)
    for i, row in enumerate(rows.itertuples()):
        top = row.Estimate
        if row.show_interval:
            top = row.upper
            ax.errorbar(i, row.Estimate, yerr=[[row.Estimate-row.lower], [top-row.Estimate]],
                        color=INK, lw=1.2, capsize=3, fmt="none", zorder=2)
        ax.annotate(str(row.Level), (i, top), xytext=(0, 5), textcoords="offset points",
                    color=INK, ha="center", va="bottom", fontsize=9, parse_math=False,
                    bbox=dict(fc="white", ec="none", pad=.5))


def _heading(ax, name, count):
    width = ax.get_position().width * ax.figure.get_figwidth() * 72
    lines = textwrap.wrap(f"{name} · {count}", width=max(12, int(width/6.7)))
    if len(lines) > 3:
        raise ValueError("Use shorter column names or a single facet profile for these panel headings.")
    ax.set_title("\n".join(lines), fontsize=11, weight="bold", loc="left",
                 color=INK, pad=10, parse_math=False)


def panels(analysis, *, metric=None, facet=None, levels=None, offsets=None):
    r, diag = analysis["result"], analysis.get("diagnostics") or {}
    cfg = r["config"]
    persons, rows, omitted = maps.wright_rows(r, diagnostics=diag)
    cuts = fair_cuts(analysis, metric, persons) if metric else np.array([])
    panels = [(name, part, False) for name, part in rows.groupby("Facet", sort=False, observed=True)]
    if levels is not None:
        facet = facet or rater_facet(analysis)
        if facet not in cfg["facet_names"]:
            raise ValueError("Choose the facet for the selected levels with facet=.")
        if isinstance(levels, (str, bytes, dict, set)) or not hasattr(levels, "__len__") or not 1 <= len(levels) <= 4:
            raise ValueError("Select one to four distinct levels for the detail panel.")
        ids = [str(item) for item in levels]
        selected = rows[rows.Facet.eq(facet)].set_index("Level", drop=False)
        if len(set(ids)) != len(ids) or not set(ids).issubset(selected.index):
            raise ValueError(f"Choose distinct, available levels of {facet}.")
        panels.append((facet, selected.loc[ids], True))

    fig = Figure(figsize=(10.4, 7.25))
    axes = fig.subplots(1, len(panels)+1, squeeze=False, sharey=True,
                        gridspec_kw={"width_ratios":[1.3]+[1]*len(panels)})[0]
    fig.subplots_adjust(left=.075, right=.98, top=.84, bottom=.205, wspace=.13)
    annotations = []
    extent = [0., *persons.Estimate, *rows.Estimate, *cuts]
    if offsets is not None:
        extent.extend(offsets[0])
    histogram = offsets is not None and not persons.empty
    if histogram:
        person_edges = maps._person_bins(persons.Estimate.to_numpy())
        extent.extend([person_edges[0], person_edges[-1]])
    # Keep the count bins unchanged when the detail selection changes.
    edges = MaxNLocator(nbins=20, steps=[1, 2, 5, 10]).tick_values(min(extent)-.1, max(extent)+.1)
    for ax, (name, part, detail) in zip(axes[1:], panels):
        width = ax.get_position().width * fig.get_figwidth()*72
        longest = max(len(str(x)) for x in part.Level)
        dense = len(part) > 10 or (longest*6+9)*len(part) > width
        if detail and dense:
            raise ValueError("Selected labels are too wide. Select fewer levels or use the facet profile.")
        annotations.append((ax, part, dense))
        if dense:
            extent.extend([edges[0], edges[-1]])
        elif part.show_interval.any():
            extent.extend(part.loc[part.show_interval, ["lower","upper"]].to_numpy().ravel())
        _heading(ax, name, "selected" if detail else f"n = {len(part)}")
    gap = max(.5, np.ptp(extent)*.105)
    limits = min(extent)-gap, max(extent)+gap
    left = axes[0]
    left.set_ylim(*limits)
    left.set_ylabel("Location (logits)")
    left.yaxis.set_major_locator(MaxNLocator(nbins=13, steps=[1, 2, 2.5, 5, 10]))
    person = analysis.get("fit_settings", {}).get("person_col") or "Person"
    _heading(left, person, f"n = {len(persons)}" + (f" · {omitted} withheld" if omitted else ""))
    for ax in axes:
        ax.set_xticks([])
        ax.axhline(0, color="#7b8c96", lw=.9, ls=(0,(4,3)), zorder=1)
    if histogram:
        note = maps.person_histogram(left, persons, analysis, person_edges)
    else:
        _persons(left, persons.Estimate.to_numpy(), limits, metric, cuts, cfg["rating_min"])
    for ax, part, dense in annotations:
        if offsets is not None:
            for step in offsets[0]:
                ax.axhline(step, color="#656565", linestyle=":", lw=.8, zorder=1)
        if dense:
            _distribution(ax, *np.histogram(part.Estimate, bins=edges))
        else:
            _locations(ax, part)
    cues = ["Higher person measures predict higher scores. Higher facet locations predict lower scores."]
    if offsets is not None:
        cues.append(f"Dotted lines show step offsets for {offsets[1]}.")
    if metric:
        reference = "fitted means" if metric=="FairM" else "zero"
        if cfg["model"] == "PCM":
            reference += (" · equal weights" if metric == "FairM" and analysis.get("person_reference") == "equal"
                          else " · mean steps")
        cues.append(f"Fair Average ({metric}) bands show rounded expected scores with other facets at {reference}.")
    if any(not dense and part.show_interval.any() for _, part, dense in annotations):
        cues.append("Vertical lines show individual 95% screening intervals. Use a contrast to assess differences.")

    fig.suptitle("Wright map", x=.075, y=.97, ha="left", fontsize=14, fontweight="bold", color=INK)
    detail = " ".join(cues + ([note] if histogram else []))
    maps.diagnostic_note(fig, r, detail=detail, compare_locations=True, omitted_persons=omitted)
    bottom = .28 if fig._supxlabel is not None else .205
    fig.subplots_adjust(bottom=bottom + (.12 if left.child_axes else 0))
    left.text(.074, .17 if fig._supxlabel is not None else .103, "\n".join(cues),
              transform=fig.transFigure, va="top", color=INK, fontsize=9, linespacing=1.28)
    maps.style_figure(fig)
    for ax in axes:
        ax.grid(axis="y", color="#97aab0", alpha=.35, linewidth=.5)
        ax.set_axisbelow("line")
    return fig

