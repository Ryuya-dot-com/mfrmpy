"""Find one practice example. Never feed targeted grades back into inference."""
from collections import Counter, defaultdict
from math import fsum
from typing import NotRequired, TypedDict
from unicodedata import normalize

import pandas as pd

from ._core.additional_ratings import _capacities, _eligible
from ._double import _integer, _strings
from ._paired import _number


class _Request(TypedDict):
    n: int
    capacity: NotRequired[dict[str, int]]
    eligible: NotRequired[pd.DataFrame]
    new: NotRequired[list[str]]
    observed: NotRequired[pd.DataFrame]


def _step(splits):
    return min(splits, key=lambda j: (-len({u for u, *_ in splits[j]}), j))


def _offsets(groups, probe):
    # Rank only. Average inside units and shrink toward no shift with four neutral units.
    offsets = defaultdict(lambda: defaultdict(list))
    for (unit, _, p, _), grades in groups.items():
        if p != probe or len(grades) < 2:
            continue
        total = sum(grades.values())
        for r, y in grades.items():
            offsets[r][unit].append(y - (total-y)/(len(grades)-1))
    return {r: fsum(fsum(x)/len(x) for x in units.values())/(4+len(units))
            for r, units in offsets.items()}


def _search(spec, data, work, levels, groups, owners, sources, ids, fresh, target):
    opt = spec if isinstance(spec, dict) else {"n": spec}
    if "n" not in opt or set(opt)-{"n", "capacity", "eligible", "new", "observed"}:
        raise ValueError("Use additional=n or give n with capacity, eligible, new or observed")
    n = _integer(opt["n"], "n")
    names = sorted(set(data.Rater))
    left = dict(zip(names, _capacities(opt.get("capacity"), names, n)))
    cols = [work, "Probe", "Rater"]
    permitted = None
    if "eligible" in opt:
        roster = opt["eligible"]
        _strings(roster, *cols)
        if set(roster) != set(cols):
            raise ValueError("Use only work, Probe and Rater for eligible assignments")
        permitted = set() if roster.empty else _eligible(roster, data, cols)
        known = {(w, p) for _, _, p, w in groups}
        if any((w, p) not in known or r not in left for w, p, r in permitted):
            raise ValueError("Use initial works, probes and known readers in eligible")
    new = opt.get("new", names if permitted is None else [])
    if not isinstance(new, list) or any(not isinstance(r, str) or r not in left for r in new):
        raise ValueError("Use a list of known readers for new performances")
    material = {}
    if "Material" in data and work != "Material":
        for w, value in data[[work, "Material"]].itertuples(index=False, name=None):
            label = normalize("NFC", value)
            if material.setdefault(w, label) != label:
                raise ValueError("Use one Material ID per work")
    log = opt.get("observed")
    used = 0
    if "observed" in opt:
        _strings(log, *cols)
        optional = {"Unit", "Source"}
        if material:
            optional.add("Material")
        if set(log)-optional != {*cols, "Grade"} or len(log) > n:
            raise ValueError("Use at most n observed grades with work, Probe, Rater and matching ID columns")
        used = len(log)
    remaining = n-used

    def result(status, summary, w=None, unit=None, reader=None, reserve=None):
        rows = [] if reader is None else [(w, probe, reader)]
        return dict(status=status, summary=summary, requested=n, used=used, remaining=remaining,
                    work=w, unit=unit, reserve=reserve, assignments=pd.DataFrame(rows, columns=cols))

    if target is None:
        if used:
            raise ValueError("Keep the initial grades with the original higher or lower focus")
        return result("not_applicable", "No higher or lower practice focus. No additional assignment.")
    probe, focus, sign, b = target
    own, other = (b-1, b) if sign < 0 else (b, b-1)
    scores = {w: g.copy() for (_, _, p, w), g in groups.items() if p == probe}
    units = {w: owners[w][0] for w in scores}
    for w in sorted(scores):
        if scores[w].get(focus) == own and other in scores[w].values():
            if used:
                raise ValueError("An example already exists. Keep the original initial grades separate")
            return result("available", "Stop. An exact example is already in the initial sample.", w, units[w])
    seen = {(material.get(w, w), r) for (_, _, _, w), g in groups.items() for r in g}
    used_materials = set(material.values())
    readers = set().union(*scores.values())
    new_pool = readers.intersection(new)
    load = Counter(data.Rater)
    registered = {}
    excluded = {u for u, _ in ids.values()} | {u for u, _ in owners.values()}
    reserved = set(sources.values()) | set(fresh.values())
    can_register = not ids or bool(sources and fresh)

    def allowed(w, r):
        if r not in readers or (material.get(w, w), r) in seen:
            return False
        if w not in owners:
            return r in new_pool
        return permitted is None or (w, probe, r) in permitted

    # The full log consumes the original budget. Only real grades can close a gap.
    if used:
        for row in log.to_dict("records"):
            w, r = row[work], row["Rater"]
            if material and (w not in owners or "Material" in row):
                label = row.get("Material")
                if not isinstance(label, str) or not label or label.strip() != label:
                    raise ValueError("Supply the Material ID for new work and keep existing IDs consistent")
                label = normalize("NFC", label)
                if w not in material and label in used_materials:
                    raise ValueError("Collect new material outside the initial and logged works")
                if material.setdefault(w, label) != label:
                    raise ValueError("Keep one consistent Material ID per work")
                used_materials.add(label)
            if row["Probe"] != probe or w in ids or not allowed(w, r) or not left[r]:
                raise ValueError("Observed grade is repeated, restricted, over capacity or outside the training probe")
            if w not in owners:
                unit = row.get("Unit", w)
                src = row.get("Source")
                if not can_register or not isinstance(unit, str) or not unit or unit != unit.strip():
                    raise ValueError("Use a new unit and verify both original Source registers first")
                if sources or src is not None:
                    if not isinstance(src, str) or not src or src != src.strip():
                        raise ValueError("Supply the original Source for every new performance")
                    src = normalize("NFC", src)
                if w not in registered:
                    if unit in excluded or src in reserved:
                        raise ValueError("Use a new unit and Source outside both original samples")
                    registered[w] = (unit, src)
                    excluded.add(unit)
                    if src is not None:
                        reserved.add(src)
                    scores[w], units[w] = {}, unit
                if registered[w] != (unit, src):
                    raise ValueError("Keep the same unit and Source for each new performance")
            elif w not in scores:
                raise ValueError("Use works from the original training probe")
            else:
                if "Unit" in row and (not isinstance(row["Unit"], str) or row["Unit"] != units[w]):
                    raise ValueError("Keep the initial unit for observed work")
                if "Source" in row and sources and (not isinstance(row["Source"], str)
                                                    or normalize("NFC", row["Source"]) != sources[w]):
                    raise ValueError("Keep the initial Source for observed work")
            y = _number(row["Grade"], "Grade")
            if not y.is_integer() or not 0 <= y < levels:
                raise ValueError("Use observed integer grades in the original range")
            scores[w][r] = int(y)
            left[r] -= 1
            load[r] += 1
            seen.add((material.get(w, w), r))

    for w, grades in sorted(scores.items()):
        if grades.get(focus) == own and other in grades.values():
            return result("found", "Stop. The recorded grades now match. Use this work for practice only. "
                          "This does not confirm a pattern.", w, units[w])
    if not remaining:
        return result("exhausted", "Stop. No exact example within the reading budget. Do not use check works.")

    offsets = _offsets(groups, probe)
    peers = sorted(r for r in readers if r != focus and left[r])
    choices = []
    for w, grades in scores.items():
        # If the focal reader already missed, no other reader can repair this work.
        if focus in grades and grades[focus] != own:
            continue
        centre = fsum(y-offsets.get(r, 0.) for r, y in grades.items())/len(grades)
        if focus not in grades:
            if not left[focus] or not allowed(w, focus):
                continue
            distance = abs(centre + offsets.get(focus, 0.) - own)
            if other in grades.values():
                choices.append((1, distance, load[focus], w, focus, None))
                continue
            if remaining < 2:
                continue
        for peer in peers:
            if not allowed(w, peer):
                continue
            gap = abs(centre + offsets.get(peer, 0.) - other)
            if focus in grades:
                choices.append((1, gap, load[peer], w, peer, None))
            else:
                choices.append((2, gap+distance, load[peer], w, focus, peer))

    if choices:
        _, _, _, w, r, partner = min(choices)
        unit = units[w]
        status = "rate"
        message = f"Proposed next step. Unit {unit}, work {w}, {probe}. Ask {r} for one blind rating."
    else:
        partners = [r for r in peers if r in new_pool]
        if remaining < 2 or not left[focus] or focus not in new_pool or not partners or not can_register:
            return result("hold", "Stop. No feasible assignment within the current limits. A new performance requires "
                          "a verified roster, two available readers including the focal reader and two ratings.")
        w = unit = None
        status, r = "collect", focus
        partner = min(partners, key=lambda s: (load[s], s))
        message = (f"No eligible existing work. Collect one new {probe} performance from a new person "
                   f"outside both samples. Use new material. Register it first. Ask {r} alone to score blind.")
    if partner:
        message += f" Reserve {partner}. Do not assign the second reading yet."
    if not any(g.get(focus) == own for g in scores.values()):
        message += " The focal reader has not used the needed grade here. Check scale use first."
    message += (f" Budget used {used} of {n}. Request only one now. "
                "Check that the reader has not seen this work or a related version. "
                f"Send only the masked work, probe and full rubric (0 to {levels-1}). "
                "Hide previous grades and the practice step. "
                "Add the returned grade to observed and rerun the same workshop. "
                "Practice only, never confirmation.")
    return result(status, message, w, unit, r, partner)
