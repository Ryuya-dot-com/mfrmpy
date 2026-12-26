"""Generate one rater's planned sequence from an inventory of submitted works."""
from collections.abc import Mapping
from numbers import Integral

import numpy as np
import pandas as pd

from .presentation_order import schedule_ids


def _count(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("Window sizes and reference budgets must be nonnegative integers")
    return int(value)


def _window_counts(window_sizes, reference_budget, n_works):
    if not isinstance(window_sizes, Mapping) or not window_sizes:
        raise ValueError("window_sizes must map ordered window labels to ordinary work counts")
    windows = list(window_sizes)
    labels = schedule_ids(pd.Series(windows, name="Window"))
    if labels.duplicated().any():
        raise ValueError("Window labels must have distinct IDs")
    ordinary = [_count(window_sizes[w]) for w in windows]
    if sum(ordinary) != n_works:
        raise ValueError("Window sizes must sum to the number of ordinary works")
    if isinstance(reference_budget, Mapping):
        if set(reference_budget) - set(windows):
            raise ValueError("reference_budget contains an unknown window")
        refs = [_count(reference_budget.get(w, 0)) for w in windows]
    else:
        per_window, extra = divmod(_count(reference_budget), len(windows))
        refs = [per_window + int(i < extra) for i in range(len(windows))]
    if any(n + r == 0 for n, r in zip(ordinary, refs)):
        raise ValueError("Each requested window needs at least one presentation")
    return windows, ordinary, refs


def generate_rating_schedule(works, *, window_sizes, unit="Unit", work="Work",
                             task="Task", references=None, reference_budget=0, seed=None, rater=None):
    """Randomize ordinary works once and interleave a panel of reference works.

    window_sizes gives ordinary work counts in presentation-window order.
    reference_budget is an additional total, or counts keyed by window.
    A shuffled reference panel cycles across the requested slots. Reference
    exposure stays at one. Replay counts previous presentations of the
    same work. Input row order and seed determine the resulting DataFrame.
    Other inventory columns are retained as metadata.
    """
    roles = [unit, work] if task is None else [unit, work, task]
    if len(set(roles)) != len(roles):
        raise ValueError("Use distinct unit, work and task columns")
    generated = {"Presentation", "Window", "Exposure", "Reference", "Replay"}
    catalogs = [works] if references is None else [works, references]
    for catalog in catalogs:
        if not isinstance(catalog, pd.DataFrame) or not catalog.columns.is_unique:
            raise ValueError("Provide each inventory as a DataFrame with unique columns")
        if not set(roles).issubset(catalog.columns):
            raise ValueError(f"Each inventory must contain {roles}")
        collisions = generated.intersection(catalog.columns)
        if collisions:
            raise ValueError(f"Inventory columns reserved for the schedule: {sorted(collisions)}")
    windows, ordinary, ref_counts = _window_counts(window_sizes, reference_budget, len(works))
    n_reference = sum(ref_counts)
    if n_reference and (references is None or references.empty):
        raise ValueError("A positive reference budget requires a reference inventory")
    active = catalogs if n_reference else [works]
    if rater is None and any("Rater" in frame for frame in active):
        rater = "Rater"
    if rater is not None:
        if rater in roles or rater in generated:
            raise ValueError("Use a distinct rater column")
        labelled = [frame[rater] for frame in active if rater in frame]
        if not labelled:
            raise ValueError(f"Missing rater column: {rater}")
        values = pd.concat(labelled, ignore_index=True)
        if schedule_ids(values).nunique() != 1:
            raise ValueError("Provide the inventory for one rater's session")
        active = [frame if rater in frame else frame.assign(**{rater: values.iloc[0]})
                  for frame in active]
    inventory = pd.concat(active, ignore_index=True)
    ids = {role: schedule_ids(inventory[role]) for role in roles}
    if ids[work].duplicated().any():
        raise ValueError("Each ordinary or reference work needs a distinct work ID")

    rng = np.random.default_rng(seed)
    regular = rng.permutation(len(works))
    panel = np.empty(0, dtype=int)
    if n_reference:
        panel = np.resize(len(works) + rng.permutation(len(references)), n_reference)
    ordered = []
    labels = []
    start = ref_start = 0
    for label, n, r in zip(windows, ordinary, ref_counts):
        rows = np.concatenate([regular[start:start + n], panel[ref_start:ref_start + r]])
        ordered.extend(rng.permutation(rows))
        labels.extend([label] * len(rows))
        start += n
        ref_start += r

    indices = np.asarray(ordered, dtype=int)
    result = inventory.iloc[indices].reset_index(drop=True)
    result["Presentation"] = np.arange(1, len(result) + 1)
    result["Window"] = labels
    result["Reference"] = indices >= len(works)
    result["Exposure"] = 1
    regular_mask = ~result["Reference"]
    units = ids[unit].iloc[indices].reset_index(drop=True)[regular_mask]
    result.loc[regular_mask, "Exposure"] = units.groupby(units, sort=False).cumcount() + 1
    works_in_order = ids[work].iloc[indices].reset_index(drop=True)
    result["Replay"] = works_in_order.groupby(works_in_order, sort=False).cumcount()
    return result
