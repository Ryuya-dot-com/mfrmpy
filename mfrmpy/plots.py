"""Matplotlib views of rating designs and externally supplied group estimates.

No estimators are run here. The figures extra is required only when drawing.
"""
from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ._core.figure_presentation import DEFAULT_PRESENTATION, figure_note, matplotlib_figure
from ._core import visual_maps as maps

if TYPE_CHECKING:
    from matplotlib.figure import Figure

__all__ = ["rater_network", "peer_matrix", "group_effects"]


def _ids(data, columns):
    if not isinstance(data, pd.DataFrame) or not data.columns.is_unique or data.empty:
        raise ValueError("Supply a nonempty DataFrame with unique column names")
    if len(set(columns)) != len(columns) or not set(columns).issubset(data.columns):
        raise ValueError("Use distinct columns present in data")
    frame = data[columns].copy()
    for col in columns:
        raw = frame[col]
        text = raw.astype(str)
        if raw.isna().any() or text.str.strip().eq('').any() or raw.nunique() != text.nunique():
            raise ValueError(f"Missing, blank or ambiguous identifiers in {col}")
        frame[col] = text
    return frame


def _assignments(data, columns, score, group, rater):
    fields = columns + ([] if group is None else [group])
    if score is not None:
        if (not isinstance(data, pd.DataFrame) or not data.columns.is_unique
                or score not in data or score in fields):
            raise ValueError("Choose a separate score column")
        data = data.loc[data[score].notna()]
        if data.empty:
            raise ValueError("No ratings with an observed score")
    frame = _ids(data, fields)
    if group is not None and frame.groupby(rater)[group].nunique().gt(1).any():
        raise ValueError("Each rater must have one home group")
    return frame


def _units(units):
    names = [units] if isinstance(units, str) else list(units)
    if not names:
        raise ValueError("Specify at least one unit column")
    return names


def _network_counts(frame, rater, units):
    """One vote per distinct unit and unordered rater pair, regardless of repeats."""
    from collections import Counter
    pairs = Counter()
    for _, rows in frame.groupby(units, observed=True, sort=False):
        pairs.update(combinations(sorted(rows[rater].unique()), 2))
    return pairs


def _components(nodes, edges):
    adjacent = {node: set() for node in nodes}
    for a, b in edges:
        adjacent[a].add(b)
        adjacent[b].add(a)
    parts = []
    seen = set()
    for node in nodes:
        if node in seen:
            continue
        stack, part = [node], set()
        while stack:
            current = stack.pop()
            if current not in part:
                part.add(current)
                stack.extend(adjacent[current] - part)
        seen.update(part)
        parts.append(sorted(part))
    return parts


def _blocks(frame, rater, group):
    return [(key, sorted(rows[rater].unique()))
            for key, rows in frame.groupby(group, sort=False, observed=True)]


def rater_network(data: pd.DataFrame, *, rater: str, units: str | Sequence[str],
                  score: str | None = None, group: str | None = None,
                  presentation: str = DEFAULT_PRESENTATION) -> Figure:
    """Connect raters sharing the exact specified unit key. Repeats count once.

    Omit score for an assignment roster. Otherwise rows with missing scores
    are excluded. Home groups control layout and mark cross-group edges. A path
    alone does not establish model identification or precision.
    """
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    keys = _units(units)
    frame = _assignments(data, [rater, *keys], score, group, rater)
    nodes = sorted(frame[rater].unique())
    pairs = _network_counts(frame, rater, keys)
    parts = _components(nodes, pairs)
    blocks = (_blocks(frame, rater, group) if group is not None
              else [(None, part) for part in parts])
    nc = min(4, int(np.ceil(np.sqrt(1.4 * len(blocks)))), len(blocks))
    nr = (len(blocks) + nc - 1) // nc
    longest = max(map(len, nodes))
    diameter = max(2.65, .20*max(len(b) for _, b in blocks) + 1.2, .18*longest + 1.5)
    fig = Figure(figsize=(max(6, nc*diameter), nr*diameter+1), layout="constrained")
    ax = fig.subplots()
    ax.set_aspect("equal")
    ax.set_axis_off()
    positions, home = {}, {}
    # Serpentine order keeps the first and last panels close for paired designs.
    for i, (label, members) in enumerate(blocks):
        row, col = divmod(i, nc)
        x0, y0 = (col if row % 2 == 0 else nc-1-col)*3.0, -row*3.15
        if label is not None:
            ax.text(x0-1.36, y0+1.24, f"{group} {label}", fontsize=9, weight="bold",
                    color="#435469", ha="left", parse_math=False)
        for j, member in enumerate(members):
            home[member] = label
            angle = (-1 if row % 2 == 0 else 1)*np.pi/2 + j*2*np.pi/len(members)
            radius = 1 if len(members) > 1 else 0
            positions[member] = x0 + radius*np.cos(angle), y0 + radius*np.sin(angle)
    maximum = max(pairs.values(), default=1)

    def stroke(n, cross=False):
        return dict(color=maps.ACCENT if cross else maps.PRIMARY,
                    linewidth=.55 + 2.25*np.sqrt(n/maximum),
                    linestyle="--" if cross else "-", alpha=1 if cross else .66)

    for (a, b), n in sorted(pairs.items()):
        line, = ax.plot(*zip(positions[a], positions[b]), **stroke(n, home[a] != home[b]), zorder=1)
        line.set_label(f"{a} / {b} ({n})")
    for key, (x, y) in positions.items():
        ax.text(x, y, key, ha="center", va="center", fontsize=9, parse_math=False,
                color="white", zorder=3,
                bbox=dict(boxstyle="round,pad=.36", facecolor=maps.SECONDARY, edgecolor="white"))
    ax.set_xlim(-1.5, (nc-1)*3+1.5)
    ax.set_ylim(-(nr-1)*3.15-1.38, 1.5)
    counts = sorted(set(pairs.values()))
    if len(counts) > 3:
        counts = [counts[0], counts[len(counts)//2], counts[-1]]
    handles = [Line2D([], [], **stroke(n), label=str(n)) for n in counts]
    if any(home[a] != home[b] for a, b in pairs):
        handles.append(Line2D([], [], **stroke(counts[0], True), label="Across groups"))
    scope = "Assigned" if score is None else "Observed"
    unit = " × ".join(keys)
    summary = "   ·   ".join(f"{n} {noun}" + ("s" if n != 1 else "") for n, noun in
                              [(len(nodes), "rater"), (len(pairs), "pair"), (len(parts), "connected component")])
    ax.legend(handles=handles, title=f"{scope} shared units ({unit})\n{summary}",
              loc="upper center", bbox_to_anchor=(.5, 0), ncols=max(1, len(handles)), fontsize=9,
              title_fontsize=9, frameon=False)
    fig.suptitle("Rater network")
    figure_note(fig, f"{scope} shared units: {unit}. {summary}. Each edge counts distinct units "
                "shared by its endpoints. Dashed edges cross home groups. Connectivity alone "
                "does not establish model identification or precision.",
                "Line width encodes shared units. A connection alone does not guarantee precision.")
    return matplotlib_figure(maps.style_figure(fig), presentation)


def peer_matrix(data: pd.DataFrame, *, rater: str, target: str, units: str | Sequence[str],
                score: str | None = None, group: str | None = None,
                presentation: str = DEFAULT_PRESENTATION) -> Figure:
    """Show directed coverage. Rows give ratings and columns receive them.

    A cell counts distinct units within an ordered pair. Blank means no record
    of that pair, including on the diagonal. Group labels describe raters.
    """
    from matplotlib import colormaps
    from matplotlib.figure import Figure
    from matplotlib.colors import BoundaryNorm

    keys = _units(units)
    frame = _assignments(data, [rater, target, *keys], score, group, rater)
    blocks = (_blocks(frame, rater, group) if group is not None
              else [(None, sorted(frame[rater].unique()))])
    ids = [name for _, members in blocks for name in members]
    ids.extend(sorted(set(frame[target]) - set(ids)))
    counts = frame.drop_duplicates([rater, target, *keys]).groupby([rater, target]).size()
    matrix = counts.unstack(fill_value=0).reindex(index=ids, columns=ids, fill_value=0)
    size = max(5, .205*len(ids) + 1.5)
    fig = Figure(figsize=(size+1.2, size), layout="constrained")
    ax = fig.subplots()
    values = matrix.to_numpy()
    levels = np.unique(values[values > 0])
    bounds = np.r_[levels[0]-.5, (levels[1:]+levels[:-1])/2, levels[-1]+.5]
    cmap = colormaps["viridis"].resampled(max(2, len(levels))).with_extremes(bad="white")
    image = ax.imshow(np.ma.masked_equal(values, 0), cmap=cmap,
                      norm=BoundaryNorm(bounds, cmap.N), interpolation="nearest")
    rotation = 90 if len(ids) > 15 or max(map(len, ids)) > 5 else 0
    ax.set_xticks(range(len(ids)), ids, rotation=rotation)
    ax.set_yticks(range(len(ids)), ids)
    ax.set(xlabel=f"Received by · {target}", ylabel=f"Given by · {rater}")
    ax.tick_params(length=0)
    if group is not None:
        for b in np.cumsum([len(members) for _, members in blocks]):
            if b < len(ids):
                ax.axhline(b-.5, color="#82939f", lw=.65)
                ax.axvline(b-.5, color="#82939f", lw=.65)
    if len(ids) <= 15:
        for y, x in zip(*np.nonzero(values)):
            ink = "white" if image.norm(values[y, x]) < .5*cmap.N else "#102231"
            ax.text(x, y, str(values[y, x]), va="center", ha="center", color=ink, fontsize=9)
    scope = "Assigned" if score is None else "Observed"
    fig.colorbar(image, ax=ax, shrink=.51, aspect=18, ticks=levels,
                 label=f"{scope} units · {' × '.join(keys)}")
    fig.suptitle("Peer rating coverage")
    figure_note(fig, "Rows give ratings and columns receive them. Cells count distinct "
                f"{' × '.join(keys)} units per ordered pair. Blank cells contain no records. "
                "Coverage is not a score or a measure of severity.", "Blank cells have no records.")
    return matplotlib_figure(maps.style_figure(fig), presentation)


def group_effects(data: pd.DataFrame, *, group: str, estimate: str, method: str | None = None,
                  lower: str | None = None, upper: str | None = None,
                  reference: str | None = None, xlim: tuple[float, float] | None = None,
                  xlabel: str = "Group effect (logits)", presentation: str = DEFAULT_PRESENTATION) -> Figure:
    """Plot supplied group estimates and optional intervals, without fitting.

    Provide one row per group and method. The optional reference column
    supplies a known value per group, e.g. the generating effect in a simulation.
    """
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    if (lower is None) != (upper is None):
        raise ValueError("Supply both lower and upper")
    ids = [group] + ([] if method is None else [method])
    frame = _ids(data, ids)
    if frame.duplicated().any():
        raise ValueError("Supply one estimate per group and method")
    fields = [x for x in (estimate, lower, upper, reference) if x is not None]
    if len(set(ids+fields)) != len(ids+fields) or not set(fields).issubset(data.columns):
        raise ValueError("Choose distinct estimate, interval and reference columns")
    for key in fields:
        frame[key] = pd.to_numeric(data[key], errors="raise")
    if not np.isfinite(frame[fields].to_numpy(dtype=float)).all():
        raise ValueError("Supply finite estimates and complete intervals")
    if lower is not None and (frame[lower] > frame[upper]).any():
        raise ValueError("lower must not exceed upper")
    if reference is not None and frame.groupby(group)[reference].nunique().gt(1).any():
        raise ValueError("Use one reference value per group")
    if xlim is not None:
        values = frame[fields].to_numpy()
        if not (len(xlim) == 2 and np.isfinite(xlim).all() and xlim[0] < xlim[1]
                and xlim[0] <= min(0, values.min()) and xlim[1] >= max(0, values.max())):
            raise ValueError("xlim must include all values and zero")
    groups = frame[group].unique()
    y = {name: i for i, name in enumerate(groups)}
    series = list(frame.groupby(method, sort=False)) if method is not None else [(estimate, frame)]
    fig = Figure(figsize=(8, max(3.6, 1.25+len(groups)*(.29 + .12*len(series)))), layout="constrained")
    ax = fig.subplots()
    ax.axvline(0, lw=.9, color="#6a7785", linestyle="--")
    for i in range(1, len(groups), 2):
        ax.axhspan(i-.5, i+.5, color="#f3f6f7", zorder=0)
    if reference is not None:
        ref = frame.drop_duplicates(group)
        ax.scatter(ref[reference], ref[group].map(y), marker="|", s=400, linewidths=2,
                   color="#252c35", label=reference, zorder=2)
    offsets = np.linspace(-.18, .18, len(series)) if len(series) > 1 else [0]
    for i, ((name, part), offset) in enumerate(zip(series, offsets)):
        color = maps.COLORS[(0, 3, 4, 1, 2, 5)[i % 6]]
        yy = part[group].map(y) + offset
        if lower is not None:
            ax.hlines(yy, part[lower], part[upper], color=color, lw=1.55)
        ax.scatter(part[estimate], yy, color=color, s=47, marker=maps.MARKERS[i % len(maps.MARKERS)],
                   edgecolors="white", linewidths=.5, zorder=3, label=name)
    ax.set_yticks(range(len(groups)), groups)
    ax.set(ylabel=group, xlabel=xlabel, ylim=(len(groups)-.5, -.5))
    if xlim is not None:
        ax.set_xlim(xlim)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncols=min(4, len(series)+1), fontsize=9)
    fig.suptitle("Group effects")
    detail = ("Intervals use the supplied endpoints." if lower is not None
              else "Point estimates only. No interval was supplied.")
    figure_note(fig, detail + " The shared effect does not measure an individual's contribution.", detail)
    return matplotlib_figure(maps.style_figure(fig), presentation)
