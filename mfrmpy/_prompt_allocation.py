"""Planned work partitions and evidence for the existing prompt analyses."""
from __future__ import annotations

from collections.abc import Mapping
from typing import NotRequired, TypedDict

import numpy as np
import pandas as pd


class PromptAllocation(TypedDict, total=False):
    """Column names for declared assignment, recording and missingness information."""

    randomized: str
    recording_guaranteed: str
    missing_reason: str


class PromptAllocationCheck(TypedDict):
    """Counts, assignment rows and ordinary prompt results by stratum and route."""

    summary: pd.DataFrame
    assignments: pd.DataFrame
    contrasts: pd.DataFrame
    links: NotRequired[pd.DataFrame]
    support: NotRequired[pd.DataFrame]
    changes: NotRequired[pd.DataFrame]


_FLAGS = ("randomized", "recording_guaranteed")


def attach(rows, data, allocation, roles, positions):
    """Attach metadata by input position before the standard assignment sort."""
    if (not isinstance(allocation, Mapping) or not allocation
            or set(allocation) - {*_FLAGS, "missing_reason"}
            or not all(isinstance(c, str) and c in data and c not in roles
                       for c in allocation.values())
            or len(set(allocation.values())) != len(allocation)):
        raise ValueError("Use distinct allocation columns for randomized, recording_guaranteed "
                         "or missing_reason")
    rows["row_position"] = np.arange(len(rows)) if positions is None else positions
    for role in _FLAGS:
        if role not in allocation:
            continue
        flag = data[allocation[role]]
        if not pd.api.types.is_bool_dtype(flag) or flag.isna().any():
            raise ValueError(f"{role} must be a boolean column without missing values")
        rows[role] = flag.to_numpy(dtype=bool)
        if rows.groupby("work")[role].nunique().gt(1).any():
            raise ValueError(f"Use one {role} flag per work")
    if "missing_reason" in allocation:
        if "score" not in rows:
            raise ValueError("missing_reason requires a score column")
        reason = data[allocation["missing_reason"]].reset_index(drop=True)
        reason = reason.mask(reason.astype("string").str.strip().eq(""))
        if (reason.notna() & rows.score.notna()).any():
            raise ValueError("Supply missing_reason only for missing marks")
        rows["missing_reason"] = reason


def _strata(rows):
    flags = [name for name in _FLAGS if name in rows]
    if not flags:
        return pd.Series("all", index=rows.index)
    labels = {"randomized": ("not_randomized", "randomized"),
              "recording_guaranteed": ("not_guaranteed", "guaranteed")}
    parts = [rows[role].map({False: labels[role][0], True: labels[role][1]}) for role in flags]
    return parts[0] if len(parts) == 1 else parts[0] + "+" + parts[1]


def _evidence(rows, works, pair):
    evidence = rows.copy()
    evidence["stratum"] = _strata(rows)
    components = works.set_index("work")
    for name in ("mean", "within"):
        evidence[name] = rows.work.map(components[name])
    evidence["direct"] = rows.rater.isin(pair).groupby(rows.work).transform("sum").eq(2)
    if "score" in rows:
        marks = rows.groupby("work").score
        target = rows.score.where(rows.rater.isin(pair)).groupby(rows.work)
        evidence["observed"] = rows.score.notna()
        evidence["two_or_more"] = marks.transform("count").ge(2)
        evidence["discordant"] = marks.transform("nunique").ge(2)
        evidence["direct_observed"] = target.transform("count").eq(2)
        evidence["direct_discordant"] = target.transform("nunique").eq(2)
        if "recording_guaranteed" in rows:
            evidence["recording_gap"] = rows.recording_guaranteed & rows.score.isna()
    return evidence


def _counts(rows):
    by_work = rows.drop_duplicates("work")
    out = dict(works=len(by_work), assignments=len(rows),
               shared_works=rows.groupby("work").size().ge(2).sum(),
               direct_works=by_work.direct.sum())
    if "score" in rows:
        out.update(observed_marks=rows.observed.sum(), missing_marks=(~rows.observed).sum(),
                   scored_by_two_or_more=by_work.two_or_more.sum(),
                   direct_observed=by_work.direct_observed.sum(),
                   direct_discordant=by_work.direct_discordant.sum(),
                   ties=(by_work.two_or_more & ~by_work.discordant).sum(),
                   discordant_works=by_work.discordant.sum())
        if "recording_gap" in rows:
            out["recording_gaps"] = rows.recording_gap.sum()
        if "missing_reason" in rows:
            out["unexplained_missing"] = (~rows.observed & rows.missing_reason.isna()).sum()
    return out


def _unavailable(frame, status):
    # Keep the questions, never carry a pooled estimate or support flag
    # over to a subset where the ordered pair cannot even be requested.
    keys = [c for c in ("scope", "target", "start", "end") if c in frame]
    return frame[keys].assign(status=status)


def compare(rows, works, pair, pooled, analyze):
    """Apply an existing analysis to whole works, keeping original centroids."""
    evidence = _evidence(rows, works, pair)
    summary, contrasts, details = [], [], {}
    for name in ("links", "support", "changes"):
        if name in pooled:
            details[name] = []
    strata = [("all", evidence)]
    if any(role in rows for role in _FLAGS):
        strata.extend(evidence.groupby("stratum", sort=True))
    for stratum, group in strata:
        group_result = None
        for route, part in (("all", group), ("direct", group[group.direct]),
                            ("indirect", group[~group.direct])):
            key = dict(stratum=stratum, route=route)
            counts = _counts(part)
            if not len(part):
                reason = "empty"
            elif not set(pair).issubset(part.rater):
                reason = "missing_rater"
            else:
                reason = None
            summary.append(dict(**key, **counts))
            if "recording_gaps" in counts:
                key["recording_gaps"] = counts["recording_gaps"]
            if reason or len(part) == len(rows):
                result = pooled
            elif len(part) == len(group) and group_result is not None:
                result = group_result
            else:
                subset = rows.loc[part.index].reset_index(drop=True)
                subset_works = works[works.work.isin(part.work)].reset_index(drop=True)
                result = analyze(subset, subset_works)
            if route == "all" and not reason:
                group_result = result
            # Estimation nests the ordinary separation table under diagnostic.
            checks = result.get("diagnostic", result)["contrasts"]
            if reason:
                checks = _unavailable(checks, reason)
            # Infer types once across the small set of checks. A held
            # subset may have no numerical information for either slope.
            contrasts.extend(dict(**row, **key) for row in checks.to_dict("records"))
            for name, tables in details.items():
                table = result[name]
                if reason:
                    if name != "changes":
                        continue
                    table = _unavailable(table, reason)
                tables.append(table.assign(**key))
    out = PromptAllocationCheck(
        summary=pd.DataFrame(summary),
        assignments=evidence.sort_values("row_position", ignore_index=True),
        contrasts=pd.DataFrame.from_records(contrasts),
    )
    for name, tables in details.items():
        out[name] = pd.concat(tables, ignore_index=True)
    return out
