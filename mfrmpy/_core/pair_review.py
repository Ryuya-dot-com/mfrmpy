"""Evidence independent of the additive calibration. Never infer a work ID from a row count."""
from collections import defaultdict
from fractions import Fraction
from itertools import combinations
from statistics import median

from scipy.stats import binom


def check_work(work, facets, facet):
    if (not isinstance(work, (tuple, list)) or any(
            not isinstance(f, str) or f not in facets or f == facet for f in work)
            or len(set(work)) != len(work)):
        raise ValueError("work_facets must list distinct non-target facets. The person is implicit.")
    return list(work)


def median_interval(differences, level):
    """Order statistics for an iid median. Ties are retained. Reject an unbounded endpoint."""
    values = sorted(differences)
    n = len(values)
    k = int(binom.ppf((1-level)/2, n, .5))
    if k < 1 or k > n//2 or 2*binom.cdf(k-1, n, .5) > 1-level:
        return None
    return (values[k-1], values[-k])


def concentration(gaps):
    """Conditional upper tail of within-work sign concordance for one magnitude.

    Under independent additive rating-scale steps, conditional on the unordered
    grades, odds of a positive gap depend only on its magnitude. Fix the total
    positive count. Select magnitude before seeing the signs, by available pairs.
    """
    from math import comb
    strata = defaultdict(lambda: defaultdict(list))
    for work, differences in gaps.items():
        for d in differences:
            if d:
                strata[abs(d)][work].append(d > 0)
    if not strata:
        return {}
    def pairs(x):
        return x*(x-1)//2
    def weight(d):
        return sum(pairs(len(v)) for v in strata[d].values())
    gap = max(sorted(strata), key=weight)
    if not weight(gap):
        return {}
    groups = list(strata[gap].values())
    n = sum(map(len, groups))
    a = sum(sum(g) for g in groups)
    a = min(a, n-a)
    info = dict(GapSize=gap, GapCells=n)
    if n > 240 or max(map(len,groups)) > 12:
        return dict(info, DependenceCheck="size_limit")
    # Equivalent lower tail of discordant pairs. Ties in the statistic count.
    observed = sum(sum(g)*(len(g)-sum(g)) for g in groups)
    states = {(0, 0): 1}
    remaining = n
    for size in sorted(map(len,groups), reverse=True):
        remaining -= size
        new = defaultdict(int)
        for (pos, discord), count in states.items():
            for k in range(max(0,a-pos-remaining), min(size,a-pos)+1):
                t = discord + k*(size-k)
                if t <= observed:
                    new[pos+k,t] += count*comb(size,k)
        states = new
    p = sum(states.values()) / comb(n,a)
    return dict(info, DependenceP=p, DependenceCheck="flag" if p <= .05 else "no_flag")


def _counts(cells, common, people, works, pair, positions, planned, columns):
    """Intersect full keys before counting distinct people or performances."""
    a, b = pair

    def units(keys):
        return ({key[0] for key in keys},
                {(key[0], *(key[i+1] for i in positions)) for key in keys}, keys)

    requested = completed = (None, None, None)
    if planned is not None:
        expected = {a: set(), b: set()}
        for label, *key in planned[columns].itertuples(index=False, name=None):
            if label in expected:
                expected[label].add(tuple(key))
        both = expected[a] & expected[b]
        requested = tuple(map(len, units(both)))
        completed = tuple(map(len, units(both & common)))
    matched = units(common)

    def row(source, shared, i):
        return dict(First=len(source[a]), Second=len(source[b]), Shared=len(shared),
                    Matched=len(matched[i]), Planned=requested[i], Completed=completed[i])

    return {"People": row(people, people[a] & people[b], 0),
            "Works": row(works, works[a] & works[b], 1),
            "Marks": row(cells, common, 2)}


def inspect(rows, scores, facet, pair, work, unit, level=.95, *, common_steps=True,
            allocation="unknown", paired=None, counts=None, planned=None):
    """Use all fitted non-target levels for matches, a declared subset for works."""
    others = [col for col in rows if col not in ("Person", facet)]
    if allocation not in ("unknown", "independent", "ability") or (work is None and allocation != "unknown"):
        raise ValueError("Declare work_facets and use independent, ability or unknown for allocation.")
    workcols = None if work is None else check_work(work, others, facet)
    positions = [] if workcols is None else [others.index(f) for f in workcols]
    remaining = [f for f in others if workcols is None or f not in workcols]
    criterion = remaining[0] if workcols is not None and len(remaining) == 1 else next(
        (f for f in remaining if f.casefold() == "criterion"), None)
    ci = others.index(criterion) if criterion else None
    profiles = defaultdict(dict)
    cells = {name: {} for name in pair}
    works = {name: set() for name in pair}
    people = {name: set() for name in pair}
    repeated = False
    for row, value in zip(rows[["Person", facet, *others]].itertuples(index=False, name=None),
                          scores, strict=True):
        person, name, *rest = row
        if ci is not None:
            key = (person, name, *rest[:ci], *rest[ci+1:])
            profiles[rest[ci]][key] = value
        if name in cells:
            key = (person, *rest)
            repeated |= key in cells[name]
            cells[name][key] = value
            people[name].add(person)
            works[name].add((person, *(rest[i] for i in positions)))
    a, b = pair
    common = cells[a].keys() & cells[b].keys()
    if counts is not None:
        counts.update(_counts(cells, common, people, works, pair, positions, planned,
                              [facet, "Person", *others]))
    ids = people[a] & people[b]
    info = dict(SharedIDs=len(ids), MatchedCells=len(common),
                MatchedIDs=len({k[0] for k in common}), WorkKey="undeclared",
                SharedWorks=None, MatchedWorks=None)
    if workcols is not None:
        info["Allocation"] = allocation
        info["AllocationHold"] = (allocation == "ability" or
                                  (allocation == "unknown" and people[a] != people[b]))
        info.update(WorkKey=" + ".join([unit, *workcols]), SharedWorks=len(works[a] & works[b]),
                    MatchedWorks=len({(k[0], *(k[i+1] for i in positions)) for k in common}))
    info["Review"] = "no_matches" if not common else "one_matched_id" if info["MatchedIDs"] == 1 else "matched"
    # Label changes cannot add information. High agreement alone is only a prompt for inspection.
    exact, similar = [], []
    if 1 < len(profiles) <= 64 and not repeated:
        for left, right in combinations(sorted(profiles), 2):
            x, y = profiles[left], profiles[right]
            keys = x.keys() & y.keys()
            if not keys or len({k[0] for k in keys}) < 2:
                continue
            same = sum(x[k] == y[k] for k in keys)
            if same >= .9*len(keys):
                label = f"{left}/{right} ({same}/{len(keys)})"
                if same == len(x) == len(y) and len(set(x.values())) > 1:
                    exact.append(label)
                else:
                    similar.append(label)
    if exact or similar:
        info["ProfileCheck"] = f"{criterion}: " + ", ".join((exact or similar)[:4])
        if exact:
            info["Review"] = "identical_profiles"
    elif len(profiles) > 64:
        info["ProfileCheck"] = "More than 64 levels. Check profiles separately."
    if repeated:
        info["Review"] = "repeated_cells"
    if paired is not None and not repeated:
        # A copied criterion blocks inference, but known discordant IDs still count.
        for k in sorted(common):
            paired.setdefault(k[0], []).append(int(cells[b][k])-int(cells[a][k]))
    if common and workcols is not None and not repeated and not exact:
        # One contribution per independent ID, even with unequal numbers of works or criteria.
        by_work = defaultdict(list)
        for k in sorted(common):
            by_work[k[0], tuple(k[i+1] for i in positions)].append(int(cells[a][k])-int(cells[b][k]))
        if common_steps:
            info.update(concentration(by_work))
        if info.get("DependenceCheck") == "flag":
            info["Review"] = "within_work_dependence"
        by_id = defaultdict(list)
        # A rounded work mean can turn an exact tie into a directional claim.
        # Keep the integer grade sums and both averages exact through the median.
        for (person, _), gaps in by_work.items():
            by_id[person].append(Fraction(sum(gaps)) / len(gaps))
        values = [sum(v) / len(v) for v in by_id.values()]
        info["MedianScoreGap"] = float(median(values))
        limits = median_interval(values, level)
        if limits:
            info.update(MedianLower=float(limits[0]), MedianUpper=float(limits[1]))
    return info


def interval_issue(info):
    if info["Review"] in ("identical_profiles", "within_work_dependence"):
        return info["Review"]
    if info["Review"] == "repeated_cells" and info["SharedWorks"] is not None:
        return "repeated_cells"
    return None


def message(info):
    works = info["SharedWorks"]
    text = f"{info['SharedIDs']} shared IDs. "
    text += ("Work key undeclared. " if works is None else
             f"{works} shared works ({info['WorkKey']}). ")
    text += f"{info['MatchedCells']} matched cells across {info['MatchedIDs']} IDs."
    if info["Review"] == "identical_profiles":
        text += " Identical score profiles. Check the source before reporting. Do not auto-delete."
    elif info["Review"] == "within_work_dependence":
        text += " Gap signs cluster within works. Review local dependence and use independent ID units."
    elif info["Review"] == "repeated_cells":
        text += " Repeated rating keys. Identify separate attempts from the register."
    elif info["Review"] == "no_matches":
        text += " No same-condition pairs. An additive estimate is model-based."
    elif info["Review"] == "one_matched_id":
        text += " Only one ID has direct matches. Check assignment and estimator sensitivity."
    if (info["MatchedWorks"] and info["MatchedCells"] > info["MatchedWorks"]
            and info["Review"] in ("matched", "one_matched_id")):
        text += " Model limits assume conditional independence. Multiple marks on one work can be dependent."
    if info.get("AllocationHold"):
        text += " Check allocation. A common population cannot be assumed from these IDs."
    if info.get("DependenceCheck") == "size_limit":
        text += " Within-work check exceeded its size limit. Do not assume independent marks."
    if "ProfileCheck" in info:
        text += " Review profiles. " + info["ProfileCheck"]
    return text


def annotate(analysis, request, table, hold):
    pair = request.get("difference")
    if not pair or table.empty:
        return ""
    result = analysis["result"]
    data = result["prep"]["data"]
    info = inspect(data[["Person", *result["config"]["facet_names"]]], data.Score,
                   request["facet"], pair, request.get("work_facets"),
                   analysis.get("fit_settings", {}).get("person_col") or "Person", request["level"],
                   common_steps=result["config"].get("step_facet") != request["facet"],
                   allocation=request.get("allocation", "unknown"))
    if hold or analysis.get("rating_scale") or not data.Weight.eq(1).all():
        for k in ("MedianScoreGap", "MedianLower", "MedianUpper"):
            info.pop(k, None)
    note = info["Evidence"] = message(info)
    issue = interval_issue(info)
    if not issue and info.get("AllocationHold") and result["config"]["method"] == "MML":
        issue = "allocation_review"
    if issue:
        mask = table.CIEligible.copy()
        for k, value in dict(SE=float("nan"), Lower=float("nan"), Upper=float("nan"), Interval="",
                             CIUse="withheld", Status=issue, Use="Withheld",
                             Reason=issue, CIEligible=False, CoverageQualified=False,
                             SupportsFormalInference=False).items():
            if k in table:
                table.loc[mask, k] = value
    if "DependenceCheck" in info:
        note += (" DependenceP is a diagnostic conditional sign-concentration tail at one absolute gap. "
                 "It assumes common step effects across readers. A non-flag cannot verify independence.")
    if (info["MatchedWorks"] and info["MatchedCells"] > info["MatchedWorks"]
            and result["config"].get("step_facet") != request["facet"]):
        note += (" Multiple criteria on one performance do not add independent people. "
                 "For a separate matched sensitivity check, use check_rater_contrast with "
                 "work_facets and compare_methods='paired' on the original ratings.")
    if "MedianScoreGap" in info:
        note += (" MedianScoreGap is first minus second in score points. Average matches within work, then "
                 "works within ID. Order-statistic bounds require independent, identically sampled IDs "
                 "with representative matches. Missing bounds mean insufficient IDs. Not a logit interval.")
    for name, value in info.items():
        table[name] = [None] * (len(table)-1) + [value]
    return " " + note
