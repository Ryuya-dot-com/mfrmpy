"""Design and score probes for sparse many-facet comparisons, before coverage runs.

Replicate zero is a reproducible dry run. Replicates 1 onward are reserved
for simulations. Each work belongs to a distinct person. No empirical data.
"""
import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow
from scipy.special import softmax
from scipy.stats import norm

import mfrmpy


interval = runpy.run_path(str(Path(__file__).with_name("adaptive_coverage.py")))["interval"]
PAIR = ("R01", "R00")
SEED = 2026121503


@dataclass(frozen=True)
class Case:
    name: str
    family: str
    raters: int = 60
    load: int = 30
    adjacent: int = 5
    effect: float = 1.2
    change: str = "none"
    links: int = 0
    operational: int = 2
    sd: float = 1.5
    population: str = "estimate"


def scenarios():
    # Shared slots retain identical person draws and potential ratings.
    for r in (60, 90):
        for load in (20, 30):
            yield Case(f"panel_{r}_{load}", "panel", r, load)
    for load in (10, 50):
        yield Case(f"load_{load}", "load", load=load)
    for k in (0, 1, 2, 3, 6, 8, 10, 15):
        yield Case(f"overlap_{k}", "overlap", adjacent=k)
    for k in (0, 2, 4, 10):
        yield Case(f"cut_{k}", "cut", links=k)
    for change in ("lose_one", "lose_both", "lose_internal", "endpoints", "one_way"):
        yield Case(f"cut_{change}", "cut", change=change, links=2)
    for k in (5, 10, 20):
        for count in (1, 2):
            yield Case(f"common_{k}_{count}", "common", links=k, operational=count)
    for k in (0, 1, 3, 6, 8):
        yield Case(f"common_{k}_1", "common", links=k, operational=1)
    for change in ("high", "middle", "spread"):
        yield Case(f"common_{change}", "common", change=change, links=5, operational=1)
    for change in ("paired", "nested", "swap_one"):
        yield Case(f"task_{change}", "task", adjacent=15, change=change)
    for change in ("rater_gap", "global_gap", "pcm_gap", "central"):
        yield Case(f"score_{change}", "score", change=change)
    for change in ("random", "low_first", "low_unseen"):
        yield Case(f"omit_{change}", "omission", change=change)
    for change in ("unequal", "heavy_tail", "sorted"):
        yield Case(change, "population", change=change)
    for delta in (0., .5):
        yield Case(f"effect_{delta:g}", "effect", effect=delta)
    yield Case("known_sd", "population", population="fixed")
    yield Case("wide_sd", "population", sd=2.5)
    for change in ("both", "one_group", "repair"):
        for delta in (0., .5):
            yield Case(f"groups_{change}_{delta:g}", "dff", change=change, effect=delta, population="fixed")


def assignment(case):
    """Return work, rater, position and layer. All links are observed works."""
    r, d = case.raters, case.load
    if case.family == "common":
        k = case.links
        # The common works are rated by the entire panel. They are not fixed anchors.
        works = np.repeat(3000 + np.arange(k), r)
        linked = np.tile(np.arange(r), k)
        rows = [pd.DataFrame(dict(unit=works, judge=linked, position=-1, layer=-1))]
        d -= k
        if case.operational == 1:
            rows.append(pd.DataFrame(dict(unit=np.arange(d*r), judge=np.tile(np.arange(r), d),
                                          position=0, layer=np.repeat(np.arange(d), r))))
            return pd.concat(rows, ignore_index=True)
        if d % 2:
            # A final perfect matching keeps all individual workloads equal.
            rows.append(pd.DataFrame(dict(unit=2700 + np.tile(np.arange(r//2), 2),
                                          judge=np.arange(r), position=np.repeat([0, 1], r//2), layer=d//2)))
    else:
        rows = []
    a = np.tile(np.arange(r), d//2)
    layer = np.repeat(np.arange(d//2), r)
    b = (a + np.where(layer < case.adjacent, 1, 7)) % r
    if case.family == "cut":
        # Two disjoint cycles (even and odd labels). Swap second raters
        # on two works at a time to preserve the entire workload vector.
        b = (a + 2) % r
        swap = (layer < case.links//2) & (a < 2)
        b[swap] = 3 - a[swap]
    if case.family == "dff":
        group_b = layer >= 8
        b = (a + 1) % r
        if case.change != "both":
            b[group_b] = (a[group_b] + 2) % r
            if case.change == "repair":
                swap = (layer == 8) & (a < 2)
                b[swap] = 3 - a[swap]
    for pos, judge in enumerate((a, b)):
        rows.append(pd.DataFrame(dict(unit=90*layer+a, judge=judge, position=pos, layer=layer)))
    data = pd.concat(rows, ignore_index=True)
    if case.change == "unequal":
        # Move ten nonshared assignments per focal rater to two other raters.
        move = (data.position == 0) & (data.layer >= 5) & (data.judge < 2)
        data.loc[move, "judge"] += 20
    return data


def ratings(case, rep):
    if rep < 0:
        raise ValueError("Use nonnegative replicate numbers")
    data = assignment(case)
    r = case.raters
    ability_rng, score_rng, missing_rng, tail_rng = (
        np.random.default_rng(s) for s in np.random.SeedSequence([SEED, rep]).spawn(4))
    potential = ability_rng.normal(size=3020)
    if case.change == "heavy_tail":
        potential = tail_rng.standard_t(5, size=3020)*np.sqrt(3/5)
    if case.change == "sorted":
        # Assign the lower half of abilities to the first half of primary raters.
        ids = data.loc[data.position == 0, "unit"].to_numpy()
        potential[ids[np.argsort(ids % 90, kind="stable")]] = np.sort(potential[ids])
    if case.change in ("high", "middle", "spread"):
        q = {"high": np.linspace(.81, .99, 5), "middle": np.linspace(.4, .6, 5),
             "spread": np.linspace(.05, .95, 5)}[case.change]
        potential[3000:3005] = norm.ppf(q)
    i, j = data.unit.to_numpy(), data.judge.to_numpy()
    theta = case.sd*potential[i]
    severity = np.r_[-.6, .6, np.linspace(-.75, .75, r-2)]
    if case.family != "dff":
        severity[:2] = [-case.effect/2, case.effect/2]
    eta = theta-severity[j]
    if case.family == "dff":
        group_b = (data.layer >= 8).to_numpy()
        data["Group"] = np.where(group_b, "B", "A")
        eta -= case.effect*(group_b & (j == 1))
        # Two common tasks with reversed assignments across layers in each group.
        task_b = ((data.layer + data.position) % 2).to_numpy() == 1
        data["Task"] = np.where(task_b, "T2", "T1")
        eta -= np.where(task_b, .25, -.25)
    if case.family == "task":
        task_b = j % 2 == 1
        if case.change == "paired":
            task_b = data.position.to_numpy() == 1
        elif case.change == "swap_one":
            task_b[i == 0] = ~task_b[i == 0]
        data["Task"] = np.where(task_b, "B", "A")
        eta -= np.where(task_b, .4, -.4)
    logits = eta[:, None]*np.arange(4) + [0., .9, .9, 0.]
    if case.change == "central":
        logits[j == 1, 1:3] += 1.5
    u = score_rng.random((3020, 90))[i, j]
    scores = (softmax(logits, axis=1).cumsum(axis=1)[:, :3] < u[:, None]).sum(axis=1)
    change = case.change
    if change in ("rater_gap", "pcm_gap", "global_gap"):
        scores[(scores == 2) & ((j == 0) | (change == "global_gap"))] = 1
    if change in ("endpoints", "one_way"):
        cross = i < 2
        scores[cross] = 3 if change == "endpoints" else 3*(j[cross] % 2)
    data["Person"] = [f"W{v:04d}" for v in i]
    data["Rater"] = [f"R{v:02d}" for v in j]
    data["Score"] = scores.astype(float)
    second = data.position.eq(1)
    if change in ("lose_one", "lose_both", "lose_internal"):
        omit = {"lose_one": [0], "lose_both": [0, 1], "lose_internal": [4, 5]}[change]
        data.loc[second & data.unit.isin(omit), "Score"] = np.nan
    if case.family == "omission":
        # Delete exactly 20% of the second ratings. Distinguish selection
        # on the observed first score from selection on the omitted score.
        x = data.loc[second]
        tie = missing_rng.random(len(x))
        key = {"random": np.zeros(len(x)), "low_first": scores[~second], "low_unseen": scores[second]}[change]
        data.loc[x.index[np.lexsort([tie, key])[:len(x)//5]], "Score"] = np.nan
    return data.drop(columns=["unit", "judge", "layer"])


def link_stats(data):
    """Minimum whole works whose removal separates the target raters.

    Split each work vertex to give even a fully shared work capacity one.
    This is an assignment diagnostic only, with no score or task adjustment.
    """
    a, raters = pd.factorize(data.Rater)
    w, works = pd.factorize(data.Person)
    if not set(PAIR).issubset(raters):
        return 0, 0
    one, two = [raters.get_loc(x) for x in PAIR]
    direct = len(np.intersect1d(w[a == one], w[a == two]))
    m = len(works)
    v = w+len(raters)
    u = np.arange(m)+len(raters)
    size = len(raters)+2*m
    edges = (np.r_[a, u, v+m], np.r_[v, u+m, a])
    capacity = csr_matrix((np.ones(len(edges[0]), dtype=int), edges), shape=(size, size))
    return direct, maximum_flow(capacity, one, two).flow_value


def audit(case, data):
    facets = [x for x in ("Rater", "Task", "Group") if x in data]
    group = dict(group="Group", group_difference=("B", "A")) if "Group" in data else {}
    args = dict(person="Person", facets=facets, score="Score", rating_min=0,
                rating_max=3, rater="Rater", difference=PAIR, **group)
    check = mfrmpy.check_rater_contrast(data, **args)
    if case.name == "cut_0":
        # Pure design checks. No anchor is supplied to the adaptive fits.
        for labels, expected in [(("R02",), "common_location_only"),
                                 (("R02", "R03"), "anchor_dependent"),
                                 (PAIR, "fixed_by_anchors")]:
            fixed = [dict(Facet="Rater", Level=r, Anchor=0.) for r in labels]
            assert mfrmpy.check_rater_contrast(data, anchors=fixed, **args)["status"] == expected
    kept = data.dropna(subset=["Score"])
    by = kept.groupby("Rater").size()
    planned_pair, planned_cut = link_stats(data)
    pair, cut = link_stats(kept)
    endpoint = check["score_support"]
    status = dict(
        persons=data.Person.nunique(), planned=len(data), observed=len(kept),
        min_load=by.min(), max_load=by.max(), R01_load=by.R01, R00_load=by.R00,
        planned_shared=planned_pair, shared=pair, planned_cut=planned_cut, cut=cut,
        support=check["status"],
        after_endpoints=endpoint["observation_estimable_without_endpoint_works"],
        extreme_works=len(endpoint["works_at_minimum"])+len(endpoint["works_at_maximum"]),
        unused_global=4-kept.Score.nunique(),
        incomplete_raters=int(kept.groupby("Rater").Score.nunique().lt(4).sum()))
    if group:
        for school in ("A", "B"):
            status[f"shared_{school}"], status[f"cut_{school}"] = link_stats(kept[kept.Group == school])
    return status


def assess(case, data):
    """One adaptive fit per case. Keep the group contrast separate."""
    dff = case.family == "dff"
    facets = ["Rater", "Task"] if "Task" in data else ["Rater"]
    request = dict(facet="Rater", difference=PAIR, level=.95)
    options = {"noncenter_facet": "Person"}
    if dff:
        roles = dict(rater="Rater", group="Group", cell_facet="RG")
        data = mfrmpy.prepare_rater_dff_data(data, **roles)
        facets = ["Task", "RG"]
        options["noncenter_facet"] = "RG"
        request = dict(facet="RG", level=.95)
    if case.change == "pcm_gap":
        options.update(model="PCM", step_facet="Rater")
    if case.population == "fixed":
        options["population_prior_sd"] = case.sd
    fit = mfrmpy.fit(
        data, person="Person", facets=facets, score="Score", rating_min=0, rating_max=3,
        method="MML", mml_engine="Direct", population_sd=case.population,
        quad_points="adaptive", reltol=1e-11, interval_requests=[request], **options)
    if dff:
        comparison = fit.with_rater_dff(**roles, difference=PAIR, group_difference=("B", "A"))
        row, = comparison.tables("rater_dff")[0][1].to_dict("records")
        assert (row["Rater1"], row["Rater2"]) == PAIR
        assert (row["Group1"], row["Group2"]) == ("B", "A")
        estimate, se, lower, upper = [row[k] for k in ("Estimate", "SE", "Lower", "Upper")]
        status = "returned" if row["Status"] == "model_approximation" else row["Status"]
        reason = row["Reason"]
    else:
        estimate, se, lower, upper, reason = interval(fit)
        status = "withheld" if reason else "returned"
    history = fit["result"]["numerical_review"]["attempts"]
    assert all(step["Rule"] == "adaptive" for step in history)
    if status == "returned":
        assert history[-1]["Passed"] and not reason
        assert np.isfinite([estimate, se, lower, upper]).all() and se > 0 and lower < estimate < upper
    else:
        assert reason and pd.isna(lower) and pd.isna(upper)
    return dict(points=history[-1]["Points"], attempts=len(history), review_passed=history[-1]["Passed"],
                fitted_sd=fit["result"]["config"]["population_prior_sd"], result=status,
                reason=reason, estimate=estimate, se=se, lower=lower, upper=upper)


def rank_support(data):
    """Check the target in a separate design matrix with one intercept per work."""
    kept = data.dropna(subset=["Score"])
    grouped = "Group" in kept
    levels = kept.Rater + kept.Group if grouped else kept.Rater
    design = pd.get_dummies(levels, dtype=float)
    if "Task" in kept:
        design = design.join(pd.get_dummies(kept.Task, prefix="task", dtype=float))
    design -= design.groupby(kept.Person).transform("mean")
    target = pd.Series(0., index=design.columns)
    if grouped:
        target[["R01B", "R00B", "R01A", "R00A"]] = [1, -1, -1, 1]
    else:
        target[list(PAIR)] = [1, -1]
    rank = np.linalg.matrix_rank(design, tol=1e-8)
    return np.linalg.matrix_rank(np.vstack([design, target]), tol=1e-8) == rank


def verify(case, data, row):
    assert not data.duplicated(["Person", "Rater"]).any()
    assert row["planned"] == case.raters*case.load
    assert data.Rater.nunique() == case.raters
    assert row["shared"] <= row["cut"] <= min(row["R00_load"], row["R01_load"])
    assert row["cut"] <= row["planned_cut"]
    missing = {"lose_one": 1, "lose_both": 2, "lose_internal": 2}
    assert row["observed"] == row["planned"] - (180 if case.family == "omission" else missing.get(case.change, 0))
    assert rank_support(data) == (row["support"] == "observed")
    if case.change != "unequal":
        assert data.groupby("Rater").size().eq(case.load).all()
    if case.family == "cut":
        assert row["planned_cut"] == case.links
        lost = {"lose_one": 1, "lose_both": 2}.get(case.change, 0)
        assert row["cut"] == case.links-lost
        assert (row["support"] == "observed") == (row["cut"] > 0)
        if case.change == "endpoints":
            assert not row["after_endpoints"]
    elif case.family == "task":
        assert row["shared"] == 15
        assert (row["support"] == "observed") == (case.change != "nested")
    elif case.family == "dff":
        assert row["cut_A"] > 0
        assert (row["support"] == "observed") == (case.change != "one_group")
        if case.change == "repair":
            assert row["cut_B"] == 2 and row["shared_B"] == 0
    elif case.family == "common":
        assert row["shared"] == case.links + (min(case.adjacent, (case.load-case.links)//2)
                                             if case.operational == 2 else 0)
        if case.operational == 1:
            assert row["cut"] == case.links
    elif case.family == "omission":
        assert data.loc[data.position == 0, "Score"].notna().all()
    else:
        assert row["shared"] == case.adjacent


def run(rep, selected, fit):
    for case in scenarios():
        if selected and case.name not in selected:
            continue
        data = ratings(case, rep)
        row = audit(case, data)
        verify(case, data, row)
        if fit:
            row.update(assess(case, data))
        settings = asdict(case)
        if case.family in ("cut", "dff") or case.operational == 1:
            settings["adjacent"] = None
        if case.family not in ("cut", "common"):
            settings["links"] = None
        model = "PCM" if case.change == "pcm_gap" else "RSM"
        yield dict(rep=rep, **settings, model=model, **row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--rep", type=int, default=0)
    parser.add_argument("--case", action="append", choices=[c.name for c in scenarios()])
    parser.add_argument("--fit", action="store_true")
    args = parser.parse_args()
    results = pd.DataFrame(run(args.rep, args.case, args.fit))
    assert not results.name.duplicated().any()
    results.to_csv(args.out, index=False, mode="x")
    print(results.groupby(["family", "support"]).size())
