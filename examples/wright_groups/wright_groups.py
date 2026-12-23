"""Attribute views of an existing mfrmpy 0.4.0rc2 Wright map.

The fitted model supplies every vertical coordinate. A separate roster only
controls the placement, colors and marker shapes of the examinees.
"""
from __future__ import annotations

import textwrap
import unicodedata
from numbers import Real

import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.colors import to_hex, to_rgb
from matplotlib.figure import Figure
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator
from scipy.stats import gaussian_kde
from mfrmpy._core import output_qualification, visual_maps
from mfrmpy._core.desktop_outputs import _steps

INK, MUTED = "#152F3D", "#465E69"
STYLES = (("#0069A5", "o"), ("#BB4F09", "D"), ("#007C65", "^"), ("#875094", "s"))
MISSING = "Missing"
PALETTES = ("viridis", "cividis", "magma", "plasma", "classic")


def _palette(name):
    """Return four group colors, then a histogram fill and a line color."""
    if name not in PALETTES:
        raise ValueError(f"Choose a palette from {PALETTES}")
    if name == "classic":
        groups = [color.lower() for color, _ in STYLES]
        bar, line = to_rgb("#3b82ad"), "#163952"
    else:
        cmap = colormaps[name]
        # Keep the yellow end away from small labels on a white background.
        groups = [to_hex(cmap(x)) for x in (.07, .34, .57, .20)]
        bar, line = cmap(.63)[:3], to_hex(cmap(.055))
    fill = to_hex(.52*np.asarray(bar) + .48)
    return [*groups, fill, line]


def _label_color(shade):
    # Darken light category colors for small text without changing the markers.
    rgb = np.array(to_rgb(shade))
    while True:
        linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055)**2.4)
        if 1.05 / (.05 + np.dot(linear, [.2126, .7152, .0722])) >= 4.55:
            return to_hex(rgb)
        rgb *= .91


def _distribution(values, binwidth, adjust, scale, smooth):
    """Equal-width bins anchored at zero and a Gaussian KDE in matching units."""
    for name, v in (("binwidth", binwidth), ("adjust", adjust)):
        if not isinstance(v, Real) or isinstance(v, bool) or not np.isfinite(v) or v <= 0:
            raise ValueError(f"{name} must be positive and finite")
    if scale not in ("count", "density"):
        raise ValueError("scale must be 'count' or 'density'")
    # Intervals are left-closed, including when a decimal boundary such as
    # 0.3 / 0.1 is represented just below the corresponding integer.
    with np.errstate(over="ignore"):
        positions = values / binwidth
    nearest = np.rint(positions)
    at_edge = np.isclose(positions, nearest, atol=1e-12, rtol=0)
    indices = np.floor(np.where(at_edge, nearest, positions))
    first, last = indices.min(), indices.max()
    if not np.isfinite([first, last]).all() or last - first >= 1000:
        raise ValueError("Too many bins. Increase binwidth.")
    edges = (first + np.arange(int(last-first)+2)) * binwidth
    mass = len(values) * binwidth
    if not np.isfinite(mass) or not np.all(np.diff(edges) > 0):
        raise ValueError("Choose a binwidth within the range of the data")
    counts = np.bincount((indices-first).astype(int))
    heights = counts if scale == "count" else counts / mass
    kernel = None
    if smooth and len(values) > 1 and np.ptp(values) > 1e-9:
        kernel = gaussian_kde(values, bw_method=len(values)**(-.2) * adjust)
    return edges, heights, kernel


def _draw_distribution(ax, values, spec, binwidth, scale, smooth, palette, height):
    edges, heights, kernel = spec
    fill, line = _palette(palette)[-2:]
    ax.set_gid("distribution")
    ax.barh(edges[:-1], heights, height=binwidth, align="edge",
            color=fill, edgecolor="white", linewidth=.8)
    maximum = max(heights)
    if kernel is not None:
        h = float(np.sqrt(kernel.covariance[0, 0]))
        grid = np.linspace(*ax.get_ylim(), 601)
        # Resolve a tightly clustered sample on a wide shared logit axis.
        if h < 5 * (grid[1] - grid[0]):
            lo = max(grid[0], values.min() - 5*h)
            hi = min(grid[-1], values.max() + 5*h)
            grid = np.union1d(grid, np.linspace(lo, hi, 601))
        curve = kernel(grid) * (len(values)*binwidth if scale == "count" else 1)
        ax.plot(curve, grid, color=line, lw=1.85, zorder=4, gid="density-curve")
        maximum = max(maximum, curve.max())
        note = f"Gaussian KDE  ·  h = {h:.2g} logits"
    else:
        note = "KDE unavailable" if smooth else "Histogram only"
    ax.set_xlim(maximum*1.08, 0)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=scale == "count", min_n_ticks=2))
    ax.tick_params(axis="x", length=0, pad=5)
    ax.axvline(0, color="#98A9B0", lw=.7, clip_on=False)
    ax.axhline(0, color="#80909C", lw=.9, linestyle=(0, (4, 3)), zorder=3)
    top = ax.transAxes
    ax.text(0, 1+50/height, "Person distribution", transform=top, fontsize=11,
            weight="bold", color=INK)
    ax.text(.5, 1+30/height, f"All persons  (n = {len(values)})", transform=top, ha="center",
            fontsize=10, weight="bold", color=INK)
    ax.plot([0, 1], [1+24/height]*2, transform=top, clip_on=False, color="#84939C", lw=.65)
    ax.text(.5, 1+9/height, note, transform=top, ha="center", color=line, size=8.5)
    unit = "Persons" if scale == "count" else "Density"
    ax.text(.5, -32/height, f"{unit}  ·  Bin width {binwidth:g}", transform=top, ha="center",
            color=MUTED, size=9)


def _join(people, roster, person, color, split):
    """Make the display unit a fitted person, even with long-form input."""
    cols = [color] if split is None else [color, split]
    if not isinstance(roster, pd.DataFrame) or not roster.columns.is_unique:
        raise ValueError("Provide a DataFrame with unique column names")
    if not all(isinstance(c, str) and c.strip() for c in [person, *cols]):
        raise ValueError("Use nonblank column names")
    if len(set([person, *cols])) != len(cols) + 1:
        raise ValueError("Choose distinct person, color and split columns")
    for key in [person, *cols]:
        if key not in roster:
            raise ValueError(f"Missing roster column: {key}")
    selected = roster[[person, *cols]].copy()
    selected.columns = ["id", "color"] + (["split"] if split else [])
    ids = selected.id.astype("string")
    if ids.isna().any() or ids.str.strip().eq("").any():
        raise ValueError("Every roster row needs a person ID")
    selected["id"] = ids
    for c in selected.columns[1:]:
        labels = selected[c].astype("string")
        if labels.eq(MISSING).any():
            raise ValueError(f"'{MISSING}' is reserved for unassigned values")
        selected[c] = labels.mask(labels.str.strip().eq(""))
    selected = selected.drop_duplicates()
    if selected.id.duplicated().any():
        raise ValueError("Conflicting attributes for the same person ID")
    keys = people.Person.astype("string")
    if keys.isna().any() or keys.duplicated().any():
        raise ValueError("Fitted person IDs must be present and unique")
    if not keys.isin(selected.id).any():
        raise ValueError("No roster IDs match the fitted people")
    rows = selected.set_index("id").reindex(keys).fillna(MISSING).reset_index(drop=True)
    rows["estimate"] = people.Estimate.to_numpy(dtype=float)
    if split is None:
        rows["split"] = "All persons"
    return rows


def _labels(series):
    return sorted(series.unique(), key=lambda x: (x == MISSING, x.casefold(), x))


def _length(text):
    # Leave extra space for CJK labels.
    return sum(10 if unicodedata.east_asian_width(c) in ("W", "F") else 5.7 for c in str(text))


def _pack(values, gap):
    """Separate collisions horizontally. Preserve the logit coordinate exactly."""
    slots = np.zeros(len(values), dtype=int)
    active = {}
    for i in np.argsort(values, kind="stable"):
        active = {x: last for x, last in active.items() if values[i] - last < gap}
        order = (0, -1, 1, -2, 2, -3, 3, -4, 4)
        free = next((x for x in order if x not in active), None)
        if free is None:
            raise ValueError("Too many coincident locations. Use the standard count map.")
        active[free] = values[i]
        slots[i] = free
    return slots


def _spread(values, gap, low, high):
    """Center adjacent label blocks around their original locations."""
    if (len(values) - 1) * gap > high - low:
        raise ValueError("Too many facet labels for this height")
    blocks = []
    for i, value in enumerate(values):
        blocks.append([value - i * gap, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            b, n = blocks.pop()
            a, m = blocks.pop()
            blocks.append([(a * m + b * n) / (m + n), n + m])
    bases = np.array([v for v, n in blocks for _ in range(n)])
    return np.clip(bases, low, high - (len(values) - 1)*gap) + np.arange(len(values))*gap


def wright_map(analysis, roster=None, *, color=None, split=None, person="Person", level=None,
               min_person_width=0, distribution=None, binwidth=.5, adjust=1.,
               scale="count", palette="viridis"):
    """Return a descriptive Matplotlib figure. Use level for the PCM step owner.

    Pass person attributes in a DataFrame keyed by ID. Repeated consistent rows
    are collapsed. Unmatched fitted IDs are shown as Missing. Color and shape
    encode the same column. The optional split creates adjacent groups. Set
    min_person_width in points to align alternate views of the same data.
    With no roster the default is a histogram and KDE. With a roster request
    distribution="kde" to add both or "histogram" for bars alone. Use
    scale="density" for unit-area bars. adjust multiplies Scott's bandwidth.
    """
    if (roster is None) != (color is None) or (split is not None and color is None):
        raise ValueError("Supply roster and color together to show person attributes")
    if distribution is None:
        distribution = "kde" if roster is None else "none"
    if distribution not in ("kde", "histogram", "none") or (roster is None and distribution == "none"):
        raise ValueError("Choose 'kde' or 'histogram', or 'none' with a roster")
    shades = _palette(palette)
    # Use the library's own validation, restrictions, PCM selection and cautions.
    original = analysis.plot("wright", level=level, presentation="explained")
    if len(original.axes) != 2:
        return original
    result = analysis["result"]
    if (output_qualification.calibration_inference_hold_reason(result)
            == output_qualification.MML_DISCONNECTED_HOLD_REASON):
        return original
    persons = result["facets"]["person"]
    estimates, others = visual_maps.wright_map_values(persons, result["facets"]["others"])
    if not len(estimates):
        return original
    people = persons.loc[estimates.index]
    values = estimates.to_numpy(dtype=float)
    rows = None if roster is None else _join(people, roster, person, color, split)
    groups, colors = ([], []) if rows is None else (_labels(rows.split), _labels(rows.color))
    if len(groups) > 4 or len([k for k in colors if k != MISSING]) > len(STYLES):
        raise ValueError("Use up to four groups and four color categories")
    styles = {k: (shades[i], STYLES[i][1]) for i, k in enumerate(colors) if k != MISSING}
    styles[MISSING] = ("#626C77", "X")
    steps, step_label = _steps(result, level)
    start = int(result["prep"]["rating_min"])
    facets = [(name, list(zip(frame.Estimate, frame.Level)))
              for name, frame in others.groupby("Facet", sort=False, observed=True)]
    facets.append(("Step offsets", [(v, f"{j} → {j + 1}") for j, v in enumerate(steps, start)]))

    all_y = np.r_[0., values, others.Estimate, steps]
    span = max(1., np.ptp(all_y))
    low, high = all_y.min() - .06 * span, all_y.max() + .06 * span
    if high-low < 1:
        low, high = (high+low)/2 - .5, (high+low)/2 + .5
    hist = distribution != "none"
    if hist:
        spec = _distribution(values, binwidth, adjust, scale, distribution == "kde")
        # Leave space for the full extreme bins. A common integer envelope
        # keeps the sample views aligned across bin widths and bandwidths.
        low = min(low, np.floor(min(spec[0][0], values.min())) - .03*span)
        high = max(high, np.ceil(max(spec[0][-1], values.max())) + .03*span)
    ticks = MaxNLocator(nbins=7, steps=[1, 2, 2.5, 5, 10]).tick_values(low, high)
    # Size lanes in points so marker spacing survives PDF and SVG export.
    height = 326. if hist else 292.
    dy = (high-low)/height
    label_size = 9
    columns = {}
    for group in groups:
        for key in colors:
            subset = rows[(rows.split == group) & (rows.color == key)]
            columns[group, key] = (subset, _pack(subset.estimate.to_numpy(), 10.5*dy))
    radius = max((max(abs(x), default=0) for _, x in columns.values()), default=0)
    group_gap = 14.
    left_width = 0
    if groups:
        lane = max(54., 23 + 21*radius, 10 + max(map(_length, colors)))
        group_width = max(lane*len(colors), max(map(_length, groups)) + 58)
        left_width = max(234, min_person_width, len(groups)*(group_width + group_gap),
                         153 + _length(split or ""), 171 + _length(color))
        group_width = left_width / len(groups) - group_gap
    widths = [max(69, _length(name) + 18,
                  34 + max((_length(label) for _, label in values), default=0))
              for name, values in facets]
    widths[-1] = max(95, widths[-1])
    widths[-1] += max(0, max(203, _length(step_label)+15)-sum(widths))
    width = left_width + sum(widths)
    # Keep active cautions, including approximations for extreme score patterns.
    notes = [original._mfrm_display_note]
    if len(values) < len(persons):
        notes.append(f"{len(persons)-len(values)} persons without finite locations omitted.")
    lines = textwrap.wrap(" ".join(notes).strip(), width=int(width/5))
    foot = 49 + 12*len(lines)
    hist_width = (161 if groups else 184) if hist else 0
    page_w, page_h = width + hist_width + 59, height + foot + 70
    fig = Figure(figsize=(page_w/72, page_h/72))
    ax = fig.add_axes([(43+hist_width)/page_w, foot/page_h, width/page_w, height/page_h])
    ax.set(xlim=(0, width), ylim=(low, high))
    ax.set_yticks([v for v in ticks if low <= v <= high])
    ax.set_xticks([])
    measure_axis = ax
    if hist:
        measure_axis = fig.add_axes([43/page_w, foot/page_h, (hist_width-15)/page_w,
                                     height/page_h], sharey=ax)
        ax.tick_params(axis="y", labelleft=False, length=0)
        _draw_distribution(measure_axis, values, spec, binwidth, scale,
                           distribution == "kde", palette, height)
    measure_axis.set_ylabel("Measure (logits)", fontsize=10, labelpad=8)
    measure_axis.tick_params(axis="y", length=0, pad=6)
    for v in ax.get_yticks():
        ax.axhline(v, lw=.5, color="#DDE4E8", zorder=0)
    if 0 not in ax.get_yticks():
        ax.axhline(0, lw=.5, color="#DDE4E8", zorder=0)
    ax.axhline(0, lw=.9, linestyle=(0, (4, 3)), color="#80909C", zorder=1)
    top = ax.get_xaxis_transform()

    def header(x, w, label, note=None):
        ax.text(x+w/2, 1+30/height, str(label), size=10, weight="bold", ha="center",
                color=INK, transform=top, parse_math=False)
        ax.plot([x, x+w], [1+24/height]*2, transform=top, clip_on=False, color="#84939C", lw=.65)
        if note:
            ax.text(x+w/2, 1+9/height, note, size=8.5, ha="center", color=MUTED, transform=top,
                    parse_math=False)

    first = f"Persons by {split}" if split else "Persons"
    if groups:
        ax.text(0, 1+50/height, first if hist else f"{first}  ·  n = {len(rows)}",
                transform=top, size=11, color=INK, weight="bold", parse_math=False)
    ax.text(left_width, 1+50/height, "Facet locations and step offsets",
            transform=top, size=11, color=INK, weight="bold", parse_math=False)
    for i, group in enumerate(groups):
        x = i * (group_width + group_gap)
        header(x, group_width, f"{group}  (n = {sum(rows.split == group)})" if split else group)
        for j, key in enumerate(colors):
            cx = x + (j+.5)*group_width/len(colors)
            shade, marker = styles[key]
            sub, offsets = columns[group, key]
            ax.text(cx, 1+9/height, key, ha="center", fontsize=label_size, color=_label_color(shade),
                    transform=top, weight="bold", parse_math=False)
            ax.text(cx, -13/height, f"n = {len(sub)}", ha="center", fontsize=8.5,
                    color=MUTED, transform=top)
            ax.axvline(cx, color="#ECF0F1", lw=.65, zorder=0)
            for idx, shift in zip(sub.index, offsets):
                artist = ax.scatter(cx + shift*10.5, rows.estimate[idx], s=53 if marker != 'D' else 40,
                                    color=shade, marker=marker, edgecolor="white", linewidth=.7, zorder=4)
                artist.set_gid(f"point-{idx}")
    if groups:
        ax.axvline(left_width - group_gap/2, color="#98A9B0", lw=.7)
        ax.text(0, -32/height, f"One point per person  ·  Grouped by {color}",
                transform=top, size=9, color=MUTED, parse_math=False)
    x = left_width
    for i, ((name, entries), w) in enumerate(zip(facets, widths)):
        is_step = i == len(facets)-1
        header(x, w-7, name, "Adjacent scores" if is_step else f"{len(entries)} levels")
        pos = x + 10
        ax.axvline(pos, lw=.6, color="#D5DEE2", zorder=0)
        entries = sorted(entries, key=lambda item: item[0])
        label_y = _spread([v for v, _ in entries], 12.5*dy, low+5*dy, high-5*dy)
        for (y, label), ty in zip(entries, label_y):
            ax.plot([pos, pos+11], [y, ty], lw=.65, color="#788C97", zorder=2)
            ax.plot(pos, y, marker="_", markersize=11 if is_step else 7,
                    markeredgewidth=1.7, color=INK, zorder=3)
            ax.text(pos+13, ty, str(label), va="center", size=label_size, color=INK,
                    bbox=dict(facecolor="white", edgecolor="none", pad=.3), parse_math=False)
        x += w
    ax.text(left_width, -32/height, step_label, transform=top, size=9, color=MUTED, parse_math=False)
    if lines:
        fig.supxlabel("\n".join(lines), fontsize=8, y=7/page_h, color=MUTED)
    visual_maps.style_figure(fig)
    for artist in fig.findobj(Text):
        if all(ord(c) < 256 or c in "→−" for c in artist.get_text()):
            artist.set_fontfamily("DejaVu Sans")
    for panel in fig.axes:
        panel.spines[:].set_visible(False)
        panel.tick_params(colors=MUTED)
    details = [original._mfrm_full_note]
    if groups:
        details.append("Groups describe existing locations on one scale. They do not test group effects.")
    if hist:
        details.append("The histogram includes all finite person estimates.")
        if spec[2] is not None:
            details.append("The curve smooths the point estimates. It does not estimate latent population variance.")
            if scale == "count":
                details.append("Density is multiplied by the number of persons and bin width.")
    fig._mfrm_caption = dict(title="Wright map", notes=details)
    return fig
