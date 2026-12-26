"""Audit single-session rating assignments before scores are available."""
from itertools import combinations

import numpy as np
import pandas as pd

from .design_rank import RowSpace, incidence_design
from .engine import _blank_or_na_mask, normalized_rating_ids
from .rater_contrast import shared_unit_path


def _positions(series):
    cells = series.astype(object)
    values = pd.to_numeric(cells, errors="coerce")
    if (cells.map(lambda x: isinstance(x, (bool, np.bool_))).any()
            or not (np.isfinite(values) & values.gt(0) & values.mod(1).eq(0)).all()
            or values.isna().any()):
        raise ValueError(f"{series.name} must contain positive integer positions")
    return values.map(int)


def _flags(series):
    values = series.astype(str).str.strip().str.lower().map(
        {"true": True, "false": False, "1": True, "0": False})
    if values.isna().any():
        raise ValueError(f"{series.name} must contain True/False or 1/0")
    return values.astype(bool)


def _ordinary_exposures(rows):
    return rows.loc[~rows.reference].groupby("unit", sort=False).cumcount().add(1)


def _contrast_checker(rows, levels, facets):
    unit = facets[0]
    matrix = incidence_design(rows, facets, levels, dict.fromkeys(facets, 1))
    space = RowSpace(matrix, len(levels[unit]), integer=True)
    offsets = dict(zip(facets, np.cumsum([0, *[len(levels[f]) for f in facets[:-1]]])))

    def check(factor, i, j):
        target = np.zeros(matrix.shape[1])
        target[offsets[factor] + i] = -1
        target[offsets[factor] + j] = 1
        return space.contains(target)
    return check


def _contrast_rows(rows, levels, unit, factors, targets):
    facets = [unit, *factors]
    check = _contrast_checker(rows, levels, facets)
    reduced_checks = {}
    results = []
    for factor in targets:
        for (i, first), (j, second) in combinations(enumerate(levels[factor]), 2):
            estimable = check(factor, i, j)
            result = dict(unit=unit, factor=factor, difference=[second, first],
                          estimable=estimable)
            reason = None
            if estimable is None:
                reason = "The reduced design exceeds the numerical rank limit."
            elif not estimable:
                reason = f"The {factor} difference cannot be separated from the other effects in this {unit} design."
                if factor == "task":
                    for pos in ("exposure", "production"):
                        if pos not in factors:
                            continue
                        if pos not in reduced_checks:
                            reduced_checks[pos] = _contrast_checker(rows, levels, [f for f in facets if f != pos])
                        if reduced_checks[pos](factor, i, j):
                            reason = f"The task difference is confounded with {pos} position."
                            break
            if factor == "window":
                path = shared_unit_path(rows, unit, factor, first, second)
                result["path"] = [dict(start=a, end=b, ids=ids) for a, b, ids in path]
                if not path and estimable is False:
                    reason = f"No chain of shared {unit} IDs connects these windows."
            result["reason"] = reason
            results.append(result)
    return results


def _audit(rows, levels, factors):
    windows = []
    ordinary = {}
    for window in levels["window"]:
        group = rows[rows.window.eq(window)]
        ordinary[window] = set(group.loc[~group.reference, "unit"])
        windows.append({
            "window": window, "presentations": len(group),
            "ordinary_units": len(ordinary[window]),
            "reference_presentations": int(group.reference.sum()),
            "reference_works": sorted(set(group.loc[group.reference, "work"])),
        })
    overlap = [{"windows": [a, b], "units": sorted(ordinary[a] & ordinary[b])}
               for a, b in combinations(ordinary, 2)]
    positions = [f for f in factors if f != "window"]
    counts = rows.groupby(positions, sort=True).size().reset_index(name="presentations")
    targets = [f for f in factors if f != "production"]
    contrasts = _contrast_rows(rows, levels, "unit", factors, targets)
    contrasts.extend(_contrast_rows(rows, levels, "work", factors, ["window"]))
    # Recount from retained presentations. A missed replay changes the
    # history of the work even if the original session order is preserved.
    replay = rows.groupby("work", sort=False).cumcount()
    repeated = replay.gt(0).any()
    if repeated:
        augmented = rows.assign(replay=replay.astype(str))
        full_levels = dict(levels, replay=sorted(augmented.replay.unique(), key=int))
        checks = {unit: _contrast_checker(augmented, full_levels, [unit, *factors, "replay"])
                  for unit in ("unit", "work")}
    for entry in contrasts:
        original = entry["estimable"]
        entry["estimable_without_replay"] = original
        if repeated and original is not False:
            factor = entry["factor"]
            j, i = (levels[factor].index(label) for label in entry["difference"])
            current = checks[entry["unit"]](factor, i, j)
            entry["estimable"] = current
            if current is None:
                entry["reason"] = "Replay-adjusted design exceeds the numerical rank limit."
            elif current is False:
                entry["reason"] = f"The {factor} difference cannot be separated from replay and the other effects."
            else:
                entry["reason"] = None
    from .._replay import reference_pairs
    return {"presentations": len(rows), "windows": windows,
            "reference_pairs": reference_pairs(rows, levels),
            "replay_counts": dict(zip(rows.presentation.astype(str), replay.tolist())), "shared_ordinary_units": overlap,
            "position_counts": counts.to_dict("records"), "contrasts": contrasts}


def schedule_ids(series):
    if _blank_or_na_mask(series).any():
        raise ValueError(f"{series.name} contains a missing ID")
    return normalized_rating_ids(series)


def check_rating_schedule(schedule, *, unit="Unit", work="Work", task="Task",
                          exposure="Exposure", window="Window", presentation="Presentation",
                          reference="Reference", production_order=None, observed=None, rater=None):
    """Audit comparisons within a single rater's session without using scores.

    A unit supplies one or more works. Each work ID always denotes the same
    submitted item. Use task=None for a design without tasks, reference=None
    for unmarked schedules, and observed= for a completion indicator.
    """
    columns = dict(unit=unit, work=work, task=task, exposure=exposure, window=window,
                   presentation=presentation, reference=reference, production=production_order,
                   observed=observed, rater=rater)
    if not isinstance(schedule, pd.DataFrame) or schedule.empty or not schedule.columns.is_unique:
        raise ValueError("Provide a nonempty schedule with unique column names")
    if any(columns[f] is None for f in ("unit", "work", "exposure", "window", "presentation")):
        raise ValueError("Specify columns for both IDs, exposure, window and presentation")
    if columns["rater"] is None and "Rater" in schedule:
        columns["rater"] = "Rater"
    columns = {role: name for role, name in columns.items() if name is not None}
    if len(set(columns.values())) != len(columns):
        raise ValueError("Use a distinct column for each schedule role")
    missing = [col for col in columns.values() if col not in schedule]
    if missing:
        raise ValueError(f"Missing schedule columns: {missing}")
    rows = schedule[list(columns.values())].copy().reset_index(drop=True)
    rows.columns = list(columns)
    factors = [f for f in ("task", "exposure", "window", "production") if f in columns]
    for role in ("unit", "work", "task", "window", "production", "rater"):
        if role in columns:
            rows[role] = schedule_ids(rows[role].rename(columns[role]))
    if "rater" in columns and rows.rater.nunique() != 1:
        raise ValueError("Provide one rater's session per audit")
    rows["presentation"] = _positions(rows.presentation)
    if rows.presentation.duplicated().any():
        raise ValueError("Presentation positions must be unique within the session")
    rows = rows.sort_values("presentation")
    rows["reference"] = _flags(rows.reference) if "reference" in columns else False
    attributes = ["unit", "reference", *[f for f in ("task", "production") if f in columns]]
    if rows.groupby("work")[attributes].nunique().gt(1).any().any():
        raise ValueError(f"Each work must have consistent {', '.join(attributes)} attributes")
    exposure_values = _positions(rows.exposure)
    expected = _ordinary_exposures(rows)
    if not exposure_values.loc[expected.index].eq(expected).all():
        raise ValueError("Ordinary exposure must count presentations of each unit in session order from one")
    rows["exposure"] = exposure_values.astype(str)
    levels = {f: sorted(rows[f].unique()) for f in ["unit", "work", *factors]}
    levels["window"] = list(rows.window.unique())
    levels["exposure"] = sorted(levels["exposure"], key=int)
    report = {"planned": _audit(rows, levels, factors)}
    if "observed" in columns:
        retained = _flags(rows["observed"])
        actual = rows.loc[retained].copy()
        exposures = _ordinary_exposures(actual)
        actual.loc[exposures.index, "exposure"] = exposures.astype(str)
        report["observed"] = _audit(actual, levels, factors)
        report["omitted_presentations"] = rows.loc[~retained, "presentation"].tolist()
    return report
