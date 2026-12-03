"""Identify signed severity contrasts and locate sufficient planned ratings."""
from collections import defaultdict, deque
from functools import cached_property

import numpy as np
import pandas as pd

from ._rater_model import _RaterAllocation


def _matched_path(graph, start, end):
    queue = deque([start])
    previous = {start: None}
    while queue:
        node = queue.popleft()
        if node == end:
            rows = []
            while node != start:
                node, row = previous[node]
                rows.append(row)
            return rows[::-1]
        for neighbor, row in graph[node].items():
            if neighbor not in previous:
                previous[neighbor] = node, row
                queue.append(neighbor)
    return []


def _sufficient_rows(allocation, positions, weights):
    # General Q/A contrasts can cancel nuisance coefficients without any matched path.
    # Remove a block only when its complement still passes the same rank audit.
    keep = np.ones(len(positions), dtype=bool)
    blocks = [np.arange(len(positions))]
    while blocks:
        block = blocks.pop()
        keep[block] = False
        if keep.any() and allocation._row_space(positions[keep]).contains(weights):
            continue
        keep[block] = True
        if len(block) > 1:
            mid = len(block) // 2
            blocks.extend((block[:mid], block[mid:]))
    return positions[keep]


class PlannedAllocation(_RaterAllocation):
    @cached_property
    def _graph(self):
        graph = defaultdict(dict)
        patterns = {}
        for i, key in enumerate(self._matching_patterns(self.row_position)):
            # Negative IDs distinguish nuisance patterns from rater cells.
            pattern = patterns.setdefault(key, -len(patterns)-1)
            rater = self._rater_index[i]
            graph[rater].setdefault(pattern, i)
            graph[pattern].setdefault(rater, i)
        return graph

    def audit(self, pair, groups):
        cells = self._cells_for(pair, groups)
        if cells is None:
            return False, "missing_target", None, []
        weights = self._severity_weights(cells)
        support = self._space.contains(weights)
        if support is None:
            return None, "not_evaluated", None, []
        if not support:
            return False, "not_estimable", None, []
        paths = [_matched_path(self._graph, a, b) for a, b in zip(cells[::2], cells[1::2])]
        if all(paths):
            kind = "direct" if all(len(p) == 2 for p in paths) else "indirect"
            return True, "estimable", kind, list(dict.fromkeys(i for path in paths for i in path))
        return True, "estimable", "design_rows", _sufficient_rows(self, self.row_position, weights)


def audit_plans(plans, pairs, groups, bind):
    baseline = plans["baseline"].astype(object)
    if not any(len(frame) for frame in plans.values()):
        raise ValueError("Supply at least one planned assignment across the rosters")
    evidence_index, evidence_frames, summaries = [], [], []
    baseline_support = {}
    for name, addition in plans.items():
        # Object columns preserve ID types even when a candidate's dtype differs.
        roster = baseline if name == "baseline" else pd.concat([baseline, addition.astype(object)], ignore_index=True)
        plan = bind(roster) if len(roster) else None
        indices = []
        for pair in pairs:
            support, status, kind, witness = plan.audit(pair, groups) if plan else (False, "missing_target", None, [])
            if name == "baseline":
                baseline_support[pair] = support
            initial = baseline_support[pair]
            gain = pd.NA if support is None or initial is None else support and not initial
            summaries.append((name, *pair, *(groups or (None, None)), len(roster), len(roster)-len(baseline),
                              support, status, gain, kind, len(witness)))
            for i in witness:
                source, pos = ("baseline", i) if i < len(baseline) else ("candidate", i-len(baseline))
                evidence_index.append((name, *pair, source, pos))
            indices.extend(witness)
        evidence_frames.append(roster.iloc[indices])
    summary = pd.DataFrame(summaries, columns=["scenario", "first_rater", "second_rater", "first_group",
                           "second_group", "n_assignments", "n_added", "estimable", "status",
                           "newly_estimable", "evidence_kind", "n_evidence_rows"])
    evidence = pd.concat(evidence_frames, ignore_index=True)
    evidence.index = pd.MultiIndex.from_tuples(evidence_index, names=[
        "scenario", "first_rater", "second_rater", "source", "row_position"])
    return {"summary": summary.astype({"estimable": "boolean", "newly_estimable": "boolean"}),
            "evidence": evidence}
