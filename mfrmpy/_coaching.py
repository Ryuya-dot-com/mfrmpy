"""Independent-unit contrasts for planning a blind scoring workshop."""
from collections import defaultdict
from html import escape
from itertools import combinations
from math import exp, fsum, sqrt
from textwrap import fill
from typing import NotRequired, TypedDict
from unicodedata import normalize

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from ._double import _integer, _strings
from ._paired import _number
from ._practice_ratings import _Request, _search, _step


class _Settings(TypedDict):
    levels: int
    confirm: NotRequired[pd.DataFrame]
    additional: NotRequired[int | _Request]


class _Coaching(TypedDict):
    coaching: _Settings


_STATUS = {
    "explore": "Exploration only. Use for practice.",
    "source_missing": "Independent check on hold. Supply Source from the original roster in both tables.",
    "source_overlap": "Independent check on hold. Use different people or clusters.",
    "source_conflict": "Independent check on hold. The same source spans multiple units. Check grouping.",
    "composition_sensitive": "Practice only. Direction is sensitive to who compared which work.",
    "panel_changed": "No comparable check. The reader comparisons changed or are missing.",
    "not_replicated": "Not confirmed. The pattern may still exist.",
    "replicated": "Aggregate direction supported on independent units with valid source IDs. No individual peer effect is confirmed.",
    "insufficient": "No supported comparison or stable direction.",
}


class _Priorities(pd.DataFrame):
    """Keep the decision and its limits together, even when pandas hides columns."""

    @property
    def _constructor(self):
        return _Priorities

    def __repr__(self):
        if self.empty or not {"Area", "Status", "Action"} <= set(self.columns):
            return super().__repr__()
        parts = []
        for row in self.to_dict("records"):
            status = row["Status"]
            lines = [f"{row['Area']} | {status}", _STATUS.get(status, "")]
            if status != "insufficient":
                labels = [f"{label} {row[key]}" for key, label in
                          (("Probe", "Probe"), ("Rater", "Reader"), ("Pattern", "Pattern"))
                          if key in row and pd.notna(row[key]) and row[key] != ""]
                step = row.get("Boundary")
                if isinstance(step, (int, float)) and pd.notna(step):
                    labels.append(f"Grades {int(step)-1}/{int(step)}")
                lines.append(" | ".join(labels))
                if "Units" in row and "NewUnits" in row:
                    counts = f"Initial units {row['Units']}"
                    if status in ("replicated", "not_replicated", "composition_sensitive"):
                        counts += f" | Check units {row['NewUnits']}"
                    lines.append(counts)
                if pd.notna(row.get("StandardizedMean")):
                    lines.append(f"Check mean {row['NewMean']:+.3f} | Initial mix {row['StandardizedMean']:+.3f}"
                                 f" | Effective units {row['EffectiveUnits']:.1f} | Peer reversals {int(row['Reversals'])}. See comparisons.")
                if status == "replicated":
                    lines.append("This does not establish fault, cause or training benefit.")
            lines.append(str(row["Action"]))
            parts.append("\n".join(fill(x, 76, break_on_hyphens=False) for x in lines if x))
        return "\n\n".join(parts)

    def _repr_html_(self):
        if self.empty or not {"Area", "Status", "Action"} <= set(self.columns):
            return super()._repr_html_()
        return '<pre style="white-space:pre-wrap;overflow-wrap:anywhere">' + escape(repr(self)) + '</pre>'


class _Workshop(dict):
    def __repr__(self):
        if self.get("additional", {}).get("status", "not_applicable") == "not_applicable":
            return repr(self["priorities"])
        row = self["priorities"].iloc[0]
        b = int(row.Boundary)
        lines = [
            "Facilitator only. Do not send this report to readers.",
            f"Reader {row.Rater} tended to score {row.Pattern} than peers on {row.Probe}.",
            f"Initial comparison across {int(row.Units)} units. Practice step only {b-1}/{b}.",
            f"Original comparison | {row.Status}",
            _STATUS[row.Status],
            row.Action,
            "Other areas are separate. See priorities.",
        ]
        return "\n".join(fill(line, 76, break_on_hyphens=False) for line in lines)

    def _repr_pretty_(self, printer, cycle):
        printer.text(repr(self))

    def _repr_html_(self):
        return '<pre style="white-space:pre-wrap;overflow-wrap:anywhere">' + escape(repr(self)) + '</pre>'


def _read(data, work, levels):
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("Supply a nonempty table of grades")
    paired = "Pair" in data or "Side" in data
    unit = "Pair" if paired else "Unit" if "Unit" in data else work
    ids = [work, "Probe", "Rater"] + (["Pair", "Side"] if paired else ["Unit"] if "Unit" in data else [])
    if "Source" in data:
        ids.append("Source")
    if work in {"Unit", "Pair", "Side", "Grade", "Source"} or set(data) != {*ids, "Grade"}:
        raise ValueError("Use a work ID, Probe, Rater, Grade and optionally Unit or Pair and Side, plus Source")
    _strings(data, *ids)
    if data.duplicated([work, "Probe", "Rater"]).any():
        raise ValueError("Use one grade per work, probe and reader")
    sources = {}
    owners, groups, pairs = {}, defaultdict(dict), {}
    for row in data[[*ids, "Grade"]].itertuples(index=False, name=None):
        w, probe, reader = row[:3]
        uid = w if unit == work else row[3]
        side = row[4] if paired else ""
        if "Source" in data:
            source = normalize("NFC", row[-2])
            if sources.setdefault(w, source) != source:
                raise ValueError("Each work needs one consistent source from the original roster")
        if owners.setdefault(w, (uid, side)) != (uid, side):
            raise ValueError("A work must belong to one independent unit and side")
        if paired and (side not in ("high", "low") or pairs.setdefault((uid, probe, side), w) != w):
            raise ValueError("Use one low and one high work per pair and probe")
        grade = _number(row[-1], "Grade")
        if not grade.is_integer() or not 0 <= grade < levels:
            raise ValueError("Key all grades as consecutive integer categories starting at zero")
        groups[uid, side, probe, w][reader] = int(grade)
    if paired and len(pairs) != 2*len({(u, p) for u, p, _ in pairs}):
        raise ValueError("Supply both sides of each labelled pair in each probe")
    return unit, owners, groups, sources


def _source_check(owners, sources, other, fresh):
    # A pair can include two people. Neither may turn up in another pair.
    if not sources or not fresh:
        return "source_missing"
    if set(sources.values()) & set(fresh.values()):
        return "source_overlap"
    for units, mapping in ((owners, sources), (other, fresh)):
        cluster = {}
        for w, source in mapping.items():
            uid = units[w][0]
            if cluster.setdefault(source, uid) != uid:
                return "source_conflict"
    return None


def _mean(values):
    return fsum(values)/len(values)


def _sign(d):
    return int(d > 0)-int(d < 0)


def _contrasts(groups, levels):
    """Average comparisons inside units before screening or checking any direction."""
    values, panels, examples = defaultdict(lambda: defaultdict(list)), defaultdict(set), defaultdict(dict)
    directions = defaultdict(lambda: defaultdict(set))
    edges, order = defaultdict(lambda: defaultdict(list)), defaultdict(dict)
    sensitivity = defaultdict(list)
    local = defaultdict(lambda: defaultdict(list))

    parts = defaultdict(lambda: defaultdict(list))

    def add(key, unit, delta, readers, works, individual):
        # Each unit has mass one. Divide it across events and then comparisons.
        parts[key][unit].append(list(zip(readers, individual, strict=True)))
        values[key][unit].append(delta)
        panels[key].update(readers)
        if delta and works:
            examples[key].setdefault((unit, _sign(delta)), works)

    raw = defaultdict(lambda: defaultdict(list))
    for (u, side, p, w), grades in sorted(groups.items()):
        readers = sorted(grades)
        if side:
            for r in readers:
                order[u, r, p][side] = (grades[r], w)
        if len(readers) < 2:
            continue
        for r in readers:
            other = [s for s in readers if s != r]
            y = grades[r]
            peers = [grades[s] for s in other]
            raw[p, r][u].append((_mean([y == x for x in peers]), _mean([abs(y-x) for x in peers])))
            direction = _mean([_sign(y-x) for x in peers])
            add(("location", p, r, 0), u, direction, other, (w,), [_sign(y-x) for x in peers])
            middle = ("range", p, r, 0)
            shifts = []
            for x in peers:
                shift = _sign(abs(2*y-levels+1)-abs(2*x-levels+1))
                shifts.append(shift)
                if shift:
                    outer = y if shift > 0 else x
                    directions[middle, shift][_sign(2*outer-levels+1)].add(u)
                for b in range(min(x, y)+1, max(x, y)+1):
                    local[p, r][b].append((u, _sign(y-x), w, abs(y-x)))
            if levels > 2:
                add(middle, u, _mean(shifts), other, (w,), shifts)
            if len(other) >= 2:
                mismatch = _mean([y != x for x in peers])
                baseline = _mean([a != b for a, b in combinations(peers, 2)])
                add(("mismatch", p, r, 0), u, mismatch-baseline, list(combinations(other, 2)), (w,),
                    [((y != a)+(y != b))/2 - (a != b) for a, b in combinations(peers, 2)])
        for a, b in combinations(readers, 2):
            low, high = sorted((grades[a], grades[b]))
            edges[u, side, a, b][p].append((low, high, w))

    # Compare boundary splits for the same unit, side and actual pair of readers.
    for (u, side, a, b), scores in edges.items():
        if len(scores) < 2:
            continue
        for step in range(1, levels):
            split = {p: _mean([lo < step <= hi for lo, hi, _ in rows]) for p, rows in scores.items()}
            for p, rate in split.items():
                others = [q for q in scores if q != p]
                delta = rate-_mean([split[q] for q in others])
                works = tuple(w for lo, hi, w in scores[p] if (lo, hi) == (step-1, step))
                key = ("boundary", p, "", step)
                add(key, u, delta, [(a, b, q) for q in others], works, [rate-split[q] for q in others])
                sensitivity[key].append((u, (a,b), delta))

    # A matched high/low contrast can reveal weak elicitation even with perfect agreement.
    wins = defaultdict(dict)
    for (u, r, p), sides in order.items():
        if len(sides) == 2:
            (hi, wh), (lo, wl) = sides["high"], sides["low"]
            wins[u, r][p] = ((1+_sign(hi-lo))/2, (wl, wh))
    for (u, r), matches in wins.items():
        for p, (win, works) in matches.items():
            others = [q for q in matches if q != p]
            if others:
                delta = _mean([matches[q][0] for q in others])-win
                key = ("prompt", p, "", 0)
                add(key, u, delta, [(r, q) for q in others], works, [matches[q][0]-win for q in others])
                sensitivity[key].append((u, (r,), delta))
    return values, panels, examples, directions, local, sensitivity, raw, parts


def _mix(events):
    totals = defaultdict(lambda: defaultdict(list))
    for unit, blocks in events.items():
        for block in blocks:
            mass = 1 / (len(blocks) * len(block))
            for peer, delta in block:
                totals[peer][unit].append((mass, mass*delta))
    result = {}
    for peer, units in totals.items():
        weights = [fsum(x for x, _ in terms) for terms in units.values()]
        weight = fsum(weights)
        mean = fsum(y for terms in units.values() for _, y in terms)/weight
        result[peer] = len(units), weight/len(events), mean, dict(zip(units, weights))
    return result


def _compare_mix(key, initial, fresh, sign, areas):
    a, b = _mix(initial), _mix(fresh)
    rows = []
    influence = defaultdict(float)
    for peer in sorted(a):
        n, weight, old, _ = a[peer]
        m, new_weight, new, unit_weights = b[peer]
        for unit, value in unit_weights.items():
            influence[unit] += value * weight / (new_weight * len(fresh))
        rows.append(dict(Kind=key[0], Probe=key[1], Rater=key[2], Comparator=peer,
                         Units=n, NewUnits=m, Weight=weight, NewWeight=new_weight,
                         Mean=old, NewMean=new, Reversed=old*new < -1.e-12))
    standard = fsum(row["Weight"]*row["NewMean"] for row in rows)
    flips = sum(row["Reversed"] for row in rows)
    # At least one actual comparator must retain the target direction.
    concordant = any(sign*row["Mean"] > 1.e-12 and sign*row["NewMean"] > 1.e-12 for row in rows)
    # Each independent unit contributes within [-v_i, v_i], including all its peers.
    effective = 1 / fsum(v*v for v in influence.values())
    bound = min(1., areas * exp(-effective * max(0., sign*standard)**2 / 2))
    return rows, standard, flips, effective, bound, concordant


def _depends(entries):
    # Re-average within the remaining units. A lost comparison is a warning too.
    for omit in {r for _, panel, _ in entries for r in panel}:
        remaining = defaultdict(list)
        for u, panel, delta in entries:
            if omit not in panel:
                remaining[u].append(delta)
        if len(remaining) < 2 or fsum(_mean(v) for v in remaining.values()) <= 1.e-12:
            return True
    return False


def _evidence(items, key, sign=None):
    values, _, _, directions, *_ = items
    kind, p, r, step = key
    d = {u: _mean(v) for u, v in values.get(key, {}).items()}
    total = fsum(d.values())
    if sign is None:
        sign = -1 if kind in ("location", "range") and total < 0 else 1
    worst = max((sign*x for x in d.values()), default=0.)
    stable = len(d) > 1 and sign*total-worst > 1.e-12
    if kind == "range":
        sides = directions.get((key, sign), {})
        stable &= bool(sides.get(-1) and sides.get(1) and len(sides[-1] | sides[1]) >= 2)
    return d, sign, stable, sign*total/sqrt(max(1, len(d)))


def _p_bound(scores, sign):
    # For independent units with E[sign*D_i] <= 0, each product has expectation <= 1.
    x = np.array(list(scores.values()))*sign
    with np.errstate(divide="ignore"):
        logs = np.log1p(x[:, None]*np.array([.25, .5, .75, 1.])).sum(axis=0)
    log_e = logsumexp(logs)-np.log(len(logs))
    return exp(min(0., -log_e))


def _practice(training, groups, key, sign, b, levels):
    """Only original works. The direction check never selects the practice set."""
    kind, p, r, _ = key
    values, _, examples, _, local, *_ = training
    if kind == "location":
        # Search every comparison, including other works in the same cluster.
        matches = {(unit, w) for unit, direction, w, gap in local[p, r][b]
                   if gap == 1 and direction == sign}
        preferred = {(u, ws[0]) for (u, s), ws in examples[key].items() if s == sign}
        return [(u, (w,)) for u, w in sorted(matches, key=lambda x: (x not in preferred, x))]
    if kind == "range":
        # Both ends require an adjacent split in the selected direction.
        ends = ([], [])
        for (u, _, probe, w), grades in sorted(groups.items()):
            if probe != p or r not in grades:
                continue
            for i, edge in enumerate((0, levels-1)):
                inner = 1 if i == 0 else levels-2
                own, peer = (edge, inner) if sign > 0 else (inner, edge)
                if grades[r] == own and peer in grades.values():
                    ends[i].append((u, (w,)))
        for low in ends[0]:
            for high in ends[1]:
                if low[0] != high[0]:
                    return [low, high]
        return []
    return [(u, works) for (u, direction), works in sorted(examples[key].items())
            if direction == sign and sign*_mean(values[key][u]) > 0]


def _advice(kind, sign, b):
    if kind == "location":
        return ("lower" if sign < 0 else "higher",
                "Score the same work blind. Compare the evidence required for each grade.")
    if kind == "range":
        return ("toward_middle" if sign < 0 else "toward_ends",
                "Practise both ends of the scale. Mark evidence that separates each endpoint from its neighbour.")
    if kind == "mismatch":
        return "extra_splits", "Compare independent notes on split works and repeat blind scoring with a third reader."
    if kind == "boundary":
        return "more_crossings", (f"Compare examples on both sides of {b-1}/{b}. Specify one observable feature "
                                  "that changes the grade. Check the mix of work before editing.")
    return "weaker_ordering", ("First check labels, work mix and unintended cues. Require an observable action that "
                               "distinguishes the high and low examples. Pilot both versions on fresh pairs.")


def _coaching(data, work, n, seed, review):
    opt = review["coaching"]
    if (set(review) != {"coaching"} or not isinstance(opt, dict) or set(opt)-{"confirm", "additional"} != {"levels"}
            or _integer(n, "n", 0) != 0):
        raise ValueError("Use coaching alone with n=0, levels and optionally confirm or additional")
    _integer(seed, "seed", 0)
    levels = _integer(opt["levels"], "levels", 2)
    initial = data
    if ("additional" in opt and work != "Material" and isinstance(data, pd.DataFrame)
            and "Material" in data):
        _strings(data, "Material")
        initial = data.drop(columns="Material")
    unit, owners, groups, sources = _read(initial, work, levels)
    training = _contrasts(groups, levels)
    values, panels, examples, _, local, sensitivity, raw, parts = training
    comparisons = []
    candidates, selected = [], {}
    for key in sorted(values, key=lambda k: (k[0] == "mismatch", k)):
        kind, p, r, b = key
        d, sign, stable, score = _evidence(training, key)
        area = "reader" if r else kind
        behaviour, action = _advice(kind, sign, b)
        row = dict(Area=area, Probe=p, Rater=r, Pattern=behaviour, Boundary=b or None,
                   Units=len(d), Positive=sum(x>0 for x in d.values()), Negative=sum(x<0 for x in d.values()),
                   Mean=fsum(d.values())/len(d), Comparators=len(panels[key]), Stable=stable, Priority=score)
        if kind == "location":
            # Retain elementary screens even when no directional candidate survives.
            pairs = [tuple(map(_mean, zip(*items))) for items in raw[p, r].values()]
            row["Agreement"], row["MeanAbsGap"] = map(_mean, zip(*pairs))
        candidates.append(row)
        if stable and (area not in selected or score > selected[area][0]):
            selected[area] = (score, key, sign, row, action)

    ids, fresh = {}, {}
    check = blocked = None
    if "confirm" in opt:
        check_data = opt["confirm"]
        if initial is not data and isinstance(check_data, pd.DataFrame) and "Material" in check_data:
            # Exposure screening uses only the initial ledger. Never inspect check grades to plan practice.
            check_data = check_data.drop(columns="Material")
        name, ids, unseen, fresh = _read(check_data, work, levels)
        if name != unit or owners.keys() & ids.keys() or {u for u, _ in owners.values()} & {u for u, _ in ids.values()}:
            raise ValueError("Use the same ID roles and disjoint works and independent units for confirmation")
        blocked = _source_check(owners, sources, ids, fresh)
        if not blocked:
            check = _contrasts(unseen, levels)
    priorities, practice = [], []
    extra = {}
    if "additional" in opt:
        target = None
        if "reader" in selected:
            _, (kind, p, r, _), sign, _, _ = selected["reader"]
            if kind == "location":
                target = (p, r, sign, _step(local[p, r]))
        extra["additional"] = _search(opt["additional"], data, work, levels, groups, owners,
                                      sources, ids, fresh, target)
    for area in ("reader", "boundary", "prompt"):
        if area not in selected:
            reason = dict(reader="Collect blind co-ratings of the same works.",
                          boundary="Use the same reader pairs on comparable probes with a common scale.",
                          prompt="Have the same readers score independently labelled high/low pairs across probes.")
            message = reason[area]
            if any(c["Area"] == area for c in candidates):
                message = "No stable direction. Check support and examples before acting."
                if area in ("reader", "boundary") and not local:
                    message = "No split grades on the co-rated works. Check whether the works span the intended range."
                elif area == "reader":
                    message += " Ask a third reader to check the largest absolute gaps."
            priorities.append(dict(Area=area, Status="insufficient", Action=message))
            continue
        _, key, sign, row, action = selected[area]
        kind, p, r, b = key
        status, bound, observed, count = "explore", None, None, 0
        standard = flips = effective = mix_bound = None
        if blocked:
            status = blocked
        elif check is not None:
            d, _, stable, _ = _evidence(check, key, sign)
            count = len(d)
            if not d or panels[key] != check[1].get(key):
                status = "panel_changed"
            else:
                observed = fsum(d.values())/count
                bound = min(1., len(selected)*_p_bound(d, sign))
                status = "replicated" if stable and bound <= .05 else "not_replicated"
                detail, standard, flips, effective, mix_bound, concordant = _compare_mix(
                    key, parts[key], check[7][key], sign, len(selected))
                # No change of weights means the original bounded-unit test applies unchanged.
                if all(item["Weight"] == item["NewWeight"] for item in detail):
                    mix_bound = bound
                comparisons.extend(detail)
                if status == "replicated" and (not concordant or mix_bound > .05):
                    status = "composition_sensitive"
        dependent = None
        if not r:
            dependent = _depends(sensitivity[key])
            if check is not None and status != "panel_changed":
                dependent |= _depends(check[5][key])
            if dependent:
                action = ("Score independently before joint review. Removing one reader can erase the signal "
                          "or its support. Cross-score new work before changing the material.")
        splits = local.get((p, r), {})
        lower = higher = None
        if kind == "location" and splits:
            b = _step(splits)
            lower = sum(direction < 0 for _, direction, *_ in splits[b])
            higher = len(splits[b])-lower
        chosen = _practice(training, groups, key, sign, b, levels)
        if kind == "location" and extra:
            plan = extra["additional"]
            if plan["status"] == "found":
                chosen = [(plan["unit"], (plan["work"],))]
            action = plan["summary"]
        elif not chosen and kind in ("location", "boundary"):
            action = (f"No exact {b-1}/{b} example. Collect blind co-ratings at this step. "
                      "Do not substitute a wider gap or a check work.")
        elif not chosen and kind == "range":
            action = "Collect blind adjacent examples at both ends from different units."
        elif kind == "location":
            action += f" Practise grades {b-1}/{b}. The step itself is descriptive."
        if (status == "explore" or blocked) and not (extra and kind == "location"):
            action = "Practice only. " + action
        if status == "panel_changed":
            action = "Restore the same comparisons on fresh work. Practice only. " + action
        elif status == "composition_sensitive":
            action = "Hold conclusions. Match peer exposure on new work. Practice only. " + action
        elif status == "not_replicated":
            if len(selected)*_p_bound(dict.fromkeys(d, 1.), 1) > .05:
                action = "Too few independent units to confirm even perfect support. Use for practice only. " + action
            else:
                action = "Keep this as a practice example only. " + action
        if r and len(panels[key]) == 1:
            action = "Review both readers together. " + action
        if chosen and area == "reader" and ("mismatch", p, r, 0) not in values and not (extra and kind == "location"):
            action += " Ask a third reader to check the largest absolute gaps."
        if not r and status != "replicated" and not dependent:
            action = "Hold changes to the material. " + action
        if dependent and not chosen:
            action += " Cross-score fresh work before editing. The comparison depends on one reader."
        if chosen:
            action += " See examples privately."
        priorities.append(dict(Area=area, Probe=p, Rater=r, Pattern=row["Pattern"], Boundary=b or None,
                               ReaderSensitive=dependent, Peers=tuple(sorted(panels[key])) if r else None,
                               LowerCrossings=lower, HigherCrossings=higher,
                               Units=row["Units"], Mean=row["Mean"], Status=status, NewUnits=count,
                               NewMean=observed, StandardizedMean=standard, Reversals=flips,
                               EffectiveUnits=effective, MixBound=mix_bound, AdjustedBound=bound, Action=action))
        for u, works in chosen:
            practice.append(dict(Area=area, Probe=p, Unit=u, Works=works))
    columns = ["Area", "Probe", "Rater", "Pattern", "Boundary", "Units", "Mean", "Status",
               "NewUnits", "NewMean", "StandardizedMean", "Reversals", "EffectiveUnits", "MixBound", "AdjustedBound", "ReaderSensitive", "Peers",
               "LowerCrossings", "HigherCrossings", "Action"]
    details = ["Area","Probe","Rater","Pattern","Boundary","Units","Positive","Negative","Mean",
               "Comparators","Stable","Priority","Agreement","MeanAbsGap"]
    return _Workshop(**extra, comparisons=pd.DataFrame(comparisons), priorities=_Priorities(priorities, columns=columns),
                     evidence=pd.DataFrame(candidates, columns=details),
                     examples=pd.DataFrame(practice, columns=["Area","Probe","Unit","Works"]))


def plan_workshop(data: pd.DataFrame, *, work: str, levels: int,
                  confirm: pd.DataFrame | None = None, additional: int | _Request | None = None) -> dict:
    """Find scoring workshop priorities and examples from work, Probe, Rater and Grade.

    Use Source in both rosters for confirmation on independent units.
    Additional practice grades must stay out of the original calibration.
    """
    options = dict(levels=levels)
    if confirm is not None:
        options["confirm"] = confirm
    if additional is not None:
        options["additional"] = additional
    return _coaching(data, work, 0, 0, {"coaching": options})
