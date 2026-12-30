"""Prospective reader assignments and reconciliation, kept apart from grade-based searches."""
from collections import Counter, defaultdict
from typing import Literal, NotRequired, TypedDict
from unicodedata import normalize

import numpy as np
import pandas as pd

from ._core.additional_ratings import _capacities, _choose, _precision
from ._double import _integer, _label, _pair, _strings
from ._paired import _number
from ._review_checks import _digest


class _Plan(TypedDict):
    crossover: NotRequired[bool | Literal["spread"]]
    difference: tuple[str, str]
    practice: NotRequired[tuple[str, int, int]]
    capacity: NotRequired[dict[str, int]]
    eligible: NotRequired[pd.DataFrame]
    allocation: NotRequired[str]
    information: NotRequired[str]


def _ids(frame, *keys):
    _strings(frame, *keys)
    if any(normalize("NFC", x) != x for k in keys for x in frame[k]):
        raise ValueError("Normalize all roster identifiers to NFC before planning or matching")


def _layout(roster, work, pair, practice):
    panels = defaultdict(set)
    people = defaultdict(set)
    edges = defaultdict(list)
    for w, u, t, r in roster[[work, "Unit", "Task", "Rater"]].itertuples(index=False, name=None):
        panels[u, t, w].add(r)
        people[r].add(u)
    matches = set()
    targets = set()
    for (u, t, w), readers in panels.items():
        if len(readers) > 1:
            edges[u].append(readers)
        if set(pair) <= readers:
            matches.add((u, w))
            if practice and t == practice[0]:
                targets.add((u, w))

    def linked(omit):
        graph = defaultdict(set)
        for unit, groups in edges.items():
            if unit != omit:
                for readers in groups:
                    for r in readers:
                        graph[r].update(readers)
        seen, stack = {pair[0]}, [pair[0]]
        while stack:
            extra = graph[stack.pop()] - seen
            stack.extend(extra)
            seen.update(extra)
        return pair[1] in seen

    connected = linked(None)
    critical = sorted(u for u in edges if not linked(u)) if connected else []
    return dict(shared_units=len(people[pair[0]] & people[pair[1]]), shared_works=len(matches),
                matched_units=len({u for u, w in matches}), linked=connected, critical_units=critical,
                practice_units=len({u for u, w in targets}))


def _seal(roster, work, pair, practice, allocation, available, crossover=False):
    rows = roster[[work, "Unit", "Task", "Rater", "Stage"]].itertuples(index=False, name=None)
    return _digest([("spread" if crossover == "spread" else "crossover" if crossover else "design", work, *pair, allocation, repr(practice)),
                    *(("row", *row) for row in rows),
                    *(("permitted", w, r) for w, r in available)])


def _support(layout):
    if not layout["linked"]:
        return "No path through shared works. Arrange a common performance."
    if layout["critical_units"]:
        return "Removing one unit can break the link. Seek another independent unit."
    if not layout["shared_works"]:
        return "Indirect link only. The two readers share no work."
    return "Check independence and assignment records before estimating severity."


def _orders(roster, pair):
    tasks = sorted(set(roster.Task))
    if len(tasks) < 2:
        return (0, 0)
    people = defaultdict(set)
    for u, t, r in roster[["Unit", "Task", "Rater"]].itertuples(index=False, name=None):
        people[t, r].add(u)
    return tuple(len(people[tasks[i], pair[0]] & people[tasks[1-i], pair[1]]) for i in (0, 1))


def _cross_plan(data, work, n, seed, pair, spread):
    columns = [work, "Unit", "Task"]
    _ids(data, *columns)
    if (work in {"Rater", "Grade", "Score", "Stage"} or set(data) != set(columns)
            or data[work].duplicated().any() or data.duplicated(["Unit", "Task"]).any()
            or data.Task.nunique() != 2 or len(data) != 2*data.Unit.nunique() or len(data)<4):
        raise ValueError("Supply a unique work ID, Unit and Task only, with both tasks for every person")
    if any(normalize("NFC", x) != x for x in pair):
        raise ValueError("Use NFC-normalized reader IDs")
    rng = np.random.default_rng(seed)
    order = rng.permutation(sorted(set(data.Unit)))
    # Randomize which reader gets the odd unit. Adjacent pairs balance both orders.
    start = int(rng.integers(2))
    first = {u: (i+start)%2 for i, u in enumerate(order)}
    task = min(data.Task)
    initial = data[columns].sort_values(["Unit", "Task"]).reset_index(drop=True)
    initial["Rater"] = [pair[first[u] ^ int(t != task)] for u,t in zip(initial.Unit,initial.Task)]
    if spread:
        # Balance tasks and reader loads over successive groups of four.
        offset = int(rng.integers(2))
        tasks = sorted(set(data.Task))
        picks = [(u, tasks[(i//2+offset)%2]) for i, u in enumerate(order)]
        picks += [(u, tasks[1-(i//2+offset)%2]) for i, u in enumerate(order)]
        extra = initial.set_index(["Unit", "Task"]).loc[picks[:n]].reset_index()[list(initial)]
    else:
        extra = initial[initial.Unit.isin(order[:n//2])].copy()
    extra["Rater"] = extra.Rater.map({pair[0]:pair[1], pair[1]:pair[0]})
    roster = pd.concat([initial.assign(Stage="initial"), extra.assign(Stage="extra")], ignore_index=True)
    layout = _layout(roster, work, pair, None)
    counts = layout["orders"] = _orders(roster, pair)
    summary = (f"Use the full roster. {len(initial)} first readings and {len(extra)} of {n} extra. "
               f"Both task orders cover {counts[0]} and {counts[1]} people. "
               "Keep tasks separate and readers blind. Count disagreements after scoring.")
    if spread:
        summary = (f"Use the full roster. {len(initial)} first readings and {len(extra)} of {n} extra. "
                   f"{layout['matched_units']} people have shared work. Check same-work gaps first.")
        if layout["matched_units"] < 10:
            summary += " Fewer than ten people. Hold the same-work severity range."
    if n>len(extra) and not spread:
        summary += " Unused readings cannot complete another two-task pair."
    if min(counts)<6 and not spread:
        summary += " Too few people for a crossover interval. Add independent people."
    return dict(crossover=True, assignments=extra.reset_index(drop=True), roster=roster, difference=pair,
                practice=None, allocation="independent", requested=n, used=len(extra),
                load=dict(Counter(extra.Rater)), seed=seed, search="spread" if spread else "crossover", summary=summary,
                planned=layout, record=_seal(roster, work, pair, None, "independent", (), "spread" if spread else True))


def propose(data, work, n, seed, plan):
    if not isinstance(plan, dict) or set(plan) - _Plan.__annotations__.keys():
        raise ValueError("Specify difference and optional practice, capacity, eligible, allocation or information")
    pair = _pair(plan.get("difference"))
    if not all(map(_label, pair)) or pair[0] == pair[1]:
        raise ValueError("Specify two distinct reader IDs")
    if "crossover" in plan:
        mode = plan["crossover"]
        if (mode is not True and not (isinstance(mode, str) and mode == "spread")) or len(plan) != 2:
            raise ValueError("Use crossover=True or crossover='spread' with difference alone for two unrestricted readers")
        return _cross_plan(data, work, _integer(n, "n", 0), _integer(seed, "seed", 0), pair, mode == "spread")
    n, seed = _integer(n, "n"), _integer(seed, "seed", 0)
    columns = [work, "Unit", "Task", "Rater"]
    _ids(data, *columns)
    info = plan.get("information")
    if info is not None and (not _label(info) or info in columns or info.lower() in {"grade", "score"}):
        raise ValueError("Use a separate pre-rating information column")
    if (work in {"Grade", "Score", "Stage"} or data.empty or
            set(data) != set(columns + ([] if info is None else [info]))):
        raise ValueError("Use only the work ID, Unit, Task and Rater before scoring, plus any specified information")
    if data.duplicated([work, "Rater"]).any() or data[[work, "Unit", "Task"]].drop_duplicates()[work].duplicated().any():
        raise ValueError("Use one Unit and Task per distinct performance and one row per work and reader")
    allocation = plan.get("allocation", "unknown")
    if allocation not in ("unknown", "independent", "ability"):
        raise ValueError("Record allocation as unknown, independent or ability")
    practice = plan.get("practice")
    if practice is not None:
        if (not isinstance(practice, tuple) or len(practice) != 3 or not _label(practice[0])
                or practice[0] not in set(data.Task)):
            raise ValueError("Use practice=(task, grade for first reader, grade for second reader)")
        task, a, b = practice
        a, b = _integer(a, "first grade", 0), _integer(b, "second grade", 0)
        if abs(a-b) != 1:
            raise ValueError("Choose adjacent grades for the practice example")
        practice = task, a, b

    names = [*sorted(pair), *sorted(set(data.Rater) - set(pair))]
    if len(names) > 64 or any(normalize("NFC", r) != r for r in names):
        raise ValueError("Use up to 64 NFC-normalized reader IDs")
    caps = _capacities(plan.get("capacity"), names, n)
    permitted = None
    if "eligible" in plan:
        e = plan["eligible"]
        _ids(e, work, "Rater")
        if (set(e) != {work, "Rater"} or e.duplicated().any() or not set(e[work]) <= set(data[work])
                or not set(e.Rater) <= set(names)):
            raise ValueError("Use unique eligible pairs of known work and reader IDs")
        permitted = set(zip(e[work], e.Rater))

    weights = np.ones(len(data))
    if info is not None:
        weights = np.array([_number(v, info) for v in data[info]], dtype=float)
        if weights.min() <= 0 or weights.min() < weights.max() * 1e-4:
            raise ValueError("Use positive independent information weights within a factor of 10000")
        weights /= weights.max()
    panels, weight = defaultdict(list), {}
    for row, v in zip(data[columns].itertuples(index=False, name=None), weights):
        panels[row[:-1]].append(names.index(row[-1]))
        if weight.setdefault(row[0], v) != v:
            raise ValueError("Use one information weight per work")

    base = np.zeros((len(names), len(names)))
    identity = np.eye(len(names))
    candidates, increments, direct, targets = [], [], [], []
    matched = {u for (w, u, t), readers in panels.items() if {0, 1} <= set(readers)}
    covered = {u for (w, u, t), readers in panels.items()
               if practice and t == practice[0] and {0, 1} <= set(readers)}
    for (w, u, t), readers in sorted(panels.items()):
        k = len(readers)
        mean = identity[sorted(readers)].mean(axis=0)
        base += weight[w] * k * (np.diag(mean) - np.outer(mean, mean))
        for j, name in enumerate(names):
            if not caps[j] or j in readers or (permitted is not None and (w, name) not in permitted):
                continue
            candidates.append((w, u, t, name))
            increments.append(np.sqrt(weight[w] * k/(k+1)) * (identity[j] - mean))
            common = j in (0, 1) and 1-j in readers
            direct.append(common and u not in matched)
            targets.append(bool(practice and common and u not in covered and t == practice[0]))

    chosen, exact = [], True
    if candidates:
        people = np.unique([x[1] for x in candidates], return_inverse=True)[1]
        tasks = np.unique([x[2] for x in candidates], return_inverse=True)[1]
        readers = np.array([names.index(x[3]) for x in candidates])
        increments = np.array(increments)
        chosen, exact = _choose(base, increments, people, readers, tasks, caps,
                                min(n, len(set(people)), sum(caps)), seed,
                                opportunities=(np.array(direct), np.array(targets)))
    extra = pd.DataFrame([candidates[i] for i in chosen], columns=columns)
    roster = pd.concat([data[columns].assign(Stage="initial"), extra.assign(Stage="extra")], ignore_index=True)
    layout = _layout(roster, work, pair, practice)
    final = base.copy()
    worst = None
    if chosen:
        added = increments[chosen, :, None] * increments[chosen, None, :]
        final += added.sum(axis=0)
        worst = float(_precision(final - added).min())
    summary = f"Schedule {len(extra)} of {n} extra readings. {layout['shared_works']} shared works planned. "
    summary += _support(layout)
    if not len(extra):
        summary += " No improvement found. Check the eligible readers, capacity and budget."
    if not exact:
        summary += " Limited search. Better plans may exist."
    if practice:
        summary += f" Potential practice units: {layout['practice_units']}. Grades are still unknown."
    if allocation != "independent":
        summary += " Independent allocation has not been established."
    load = Counter(extra.Rater)
    assigned = set(zip(extra[work], extra.Rater))
    available = tuple((w, r) for w, u, t, r in candidates
                      if practice and t == practice[0] and r in pair
                      and ("capacity" not in plan or load[r] < caps[names.index(r)])
                      and (w, r) not in assigned)
    return dict(assignments=extra, roster=roster, difference=pair, practice=practice,
                practice_pool=available,
                allocation=allocation, requested=n, used=len(extra), load=dict(load),
                seed=seed, search="exhaustive" if exact else "bounded", summary=summary,
                before=float(_precision(base)), after=float(_precision(final)), worst_one_missing=worst,
                planned=layout, record=_seal(roster, work, pair, practice, allocation, available))


def reconcile(plan, scores, work, pair):
    roster = plan.get("roster")
    practice, allocation = plan.get("practice"), plan.get("allocation")
    _ids(roster, work, "Unit", "Task", "Rater", "Stage")
    if set(roster) != {work, "Unit", "Task", "Rater", "Stage"}:
        raise ValueError("Keep grades in the separate returns log")
    available = plan.get("practice_pool", ())
    cross = plan.get("crossover") is True
    spread = cross and plan.get("search") == "spread"
    if pair != plan.get("difference") or plan.get("record") != _seal(
            roster, work, pair, practice, allocation, available, "spread" if spread else cross):
        raise ValueError("Use the unchanged reader plan and original reader order")
    keys = [work, "Rater"]
    _ids(scores, *keys)
    if set(scores) != {*keys, "Grade"} or scores.duplicated(keys).any():
        raise ValueError("Supply one row per returned work and reader with Grade")
    grades = {}
    for w, r, y in scores[[*keys, "Grade"]].itertuples(index=False, name=None):
        value = _number(y, "Grade")
        if not value.is_integer() or value < 0:
            raise ValueError("Use actual nonnegative integer grades and omit missing rows")
        grades[w, r] = int(value)
    expected = set(zip(roster[work], roster.Rater))
    if grades.keys() - expected:
        raise ValueError("Unplanned reading in log. Check reader and work IDs before reconciliation")
    received = np.array([x in grades for x in zip(roster[work], roster.Rater)])
    follow = roster.loc[~received].reset_index(drop=True)
    observed = roster.loc[received]
    planned = _layout(roster, work, pair, practice)
    actual = _layout(observed, work, pair, practice)
    summary = f"{len(scores)} of {len(roster)} readings returned. {actual['shared_works']} shared works. "
    if len(follow):
        summary += "Reconcile outstanding readings before replacing any. "
    if cross:
        planned["orders"] = _orders(roster, pair)
        counts = actual["orders"] = _orders(observed, pair)
        if spread:
            summary += f"{actual['matched_units']} people have shared work. "
            summary += "Hold the range." if len(follow) or actual["matched_units"]<10 else "Check the spacing evidence."
        else:
            summary += f"Complete task orders for {counts[0]} and {counts[1]} people. "
            summary += "Hold the interval." if len(follow) or min(counts)<6 else "Check the individual criterion marks."
    else:
        summary += _support(actual)
    if allocation != "independent":
        summary += " Independent allocation has not been established."
    examples, future = [], []
    if practice:
        task, a, b = practice
        for w, u, t in observed[[work, "Unit", "Task"]].drop_duplicates().itertuples(index=False, name=None):
            if t == task and grades.get((w, pair[0])) == a and grades.get((w, pair[1])) == b:
                examples.append((w, u, t))
        if examples:
            summary += " Private practice only. Stop searching. This does not confirm a pattern."
        elif not len(follow):
            # This is a separate, score-selected search. Never change the frozen plan.
            wanted = dict(zip(pair, (a, b)))
            pool = set(available)
            options = []
            for w, u, t in observed[[work, "Unit", "Task"]].drop_duplicates().itertuples(index=False, name=None):
                if t != task or any(grades.get((w, r), y) != y for r, y in wanted.items()):
                    continue
                needed = [r for r in pair if (w, r) not in grades]
                if all((w, r) in pool for r in needed):
                    options.append((len(needed), w, u, needed))
            if options:
                count, w, u, needed = min(options)
                future = [(w, u, task, r) for r in needed]
                cost = "one blind reading" if count == 1 else "two blind readings"
                summary += (f" No exact example. For a separate practice budget, consider {cost} "
                            "on one existing work. Keep these grades out of inference.")
            else:
                summary += (" No eligible completion. Review staffing or collect a new performance "
                            "with two blind readings under a separate practice budget.")
    return dict(summary=summary, planned=planned, returned=actual, follow_up=follow,
                practice_next=pd.DataFrame(future, columns=[work, "Unit", "Task", "Rater"]),
                examples=pd.DataFrame(examples, columns=[work, "Unit", "Task"]))
