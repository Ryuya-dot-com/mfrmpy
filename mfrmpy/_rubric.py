"""One boundary for raw grades, ordinal positions and the sampling declaration."""
from collections.abc import Sequence
from numbers import Real
from typing import Literal

import numpy as np
import pandas as pd


Selection = Literal["planned", "score", "quota", "unknown"]


def _score(value):
    if value is None or value is pd.NA or (isinstance(value, (float, np.floating)) and np.isnan(value)):
        return None
    if (isinstance(value, bool) or not isinstance(value, Real) or not -2**53 < value < 2**53
            or value != int(value)):
        raise ValueError("Use integer ratings or missing values")
    return int(value)


def _values(values, name):
    if values is None:
        return ()
    if isinstance(values, np.ndarray) and values.ndim != 1:
        raise ValueError(f"Supply one-dimensional {name}")
    if isinstance(values, (str, bytes)) or not isinstance(values, (Sequence, np.ndarray, pd.Index)):
        raise ValueError(f"Supply {name} as an ordered sequence of numbers")
    if any(isinstance(v, bool) or not isinstance(v, Real) or not -2**53 < v < 2**53 for v in values):
        raise ValueError(f"Use finite numeric {name} within exact integer precision")
    return tuple(map(float, values))


def encode(data, columns, rating_levels=None, missing_codes=None, *, infer=False):
    """Only touch named scores. Never infer omitted stages or missing codes."""
    declared = data.attrs.get("mfrmpy_levels")
    if declared and rating_levels is None:
        rating_levels = declared
    levels = _values(rating_levels, "rating_levels")
    if declared and levels != declared:
        raise ValueError("rating_levels conflict with the audited rubric")
    if isinstance(missing_codes, Real):
        missing_codes = (missing_codes,)
    codes = _values(missing_codes, "missing_codes")
    if rating_levels is not None and (len(levels) < 2 or any(x >= y for x, y in zip(levels, levels[1:]))):
        raise ValueError("Supply rating_levels in strictly increasing order, including unused stages")
    mapping = {v: i for i, v in enumerate(levels)}
    if len(set(levels+codes)) != len(levels+codes):
        raise ValueError("Supply distinct missing_codes outside rating_levels")
    if not levels and not codes and not infer:
        return data, None
    out = data.copy(deep=False)
    seen = set()
    counts = dict.fromkeys(codes, 0)
    for name in columns:
        if name not in data or not data.columns.is_unique:
            raise ValueError("Supply a unique score column")
        values = []
        for i, value in enumerate(data[name]):
            if not levels and not codes:
                x = _score(value)
            elif (value is None or value is pd.NA or (isinstance(value, Real) and value != value)
                  or (isinstance(value, str) and not value.strip())):
                x = None
            else:
                try:
                    v = float(value)
                except (TypeError, ValueError, OverflowError):
                    v = float("nan")
                if (not isinstance(value, (str, Real)) or isinstance(value, bool)
                        or not -2**53 < v < 2**53):
                    raise ValueError(f"Invalid rating in {name} at row {i+1}")
                if v in counts:
                    counts[v] += 1
                    x = None
                elif levels:
                    if v not in mapping:
                        raise ValueError(f"Rating {value!r} in {name} at row {i+1} outside rating_levels")
                    x = mapping[v]
                else:
                    x = _score(v)
            values.append(x)
            if x is not None:
                seen.add(x)
        out[name] = pd.array(values, dtype="Int64")
    if infer and not levels and seen and max(seen)-min(seen)+1 != len(seen):
        raise ValueError("Nonconsecutive scores. Declare all rating_levels including unused stages "
                         "and identify missing_codes before comparing ratings.")
    return out, dict(rating_levels=levels, missing_codes=codes, missing_counts=tuple(counts.values()))


def prepare(data, column, low, high, levels, codes):
    if levels is None and codes is None:
        return data, low, high, None
    if levels is not None and (low is not None or high is not None):
        raise ValueError("Use rating_levels alone or specify integer rating_min and rating_max")
    out, scale = encode(data, [column], levels, codes)
    if scale:
        if scale["rating_levels"]:
            low, high = 0, len(scale["rating_levels"])-1
        elif low is not None and high is not None and any(low <= v <= high for v in scale["missing_codes"]):
            raise ValueError("missing_codes overlap the rating scale")
        scale["original"] = data[[column]].copy()
    return out, low, high, scale


def retained_selection(data, selection):
    audit = data.attrs.get("mfrmpy_selection") if isinstance(data, pd.DataFrame) else None
    if selection_rule(selection, False, audit=audit) == "selection_conflict":
        raise ValueError("Resolve the conflicts in the audited roster before fitting")
    return selection if selection is not None else audit


def selection_rule(selection, incomplete, ratio=1., audit=None):
    if selection is not None and (not isinstance(selection, str)
                                  or selection not in ("planned", "score", "quota", "unknown")):
        raise ValueError("Choose selection='planned', 'score', 'quota' or 'unknown'")
    if audit:
        if audit == "invalid":
            return "selection_conflict"
        if audit in ("score", "quota") and selection not in (None, audit):
            raise ValueError("selection conflicts with the audited sampling rule")
        if selection is None:
            selection = audit
    if selection == "quota":
        return "fixed_quota"
    if selection == "score" and ratio == 1:
        return "score_selection"
    if (selection == "unknown" or (selection is None and incomplete)) and ratio == 1:
        return "selection_unconfirmed"
    return None
