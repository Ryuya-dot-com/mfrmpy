"""Crossed ordinal effects and an optional shared latent rating per script."""
from numbers import Integral
from threading import RLock

import numpy as np
import pandas as pd
from scipy.special import softmax

from . import contrast_intervals
from .presentation_order import schedule_ids
from .._paired import _number
from .._rubric import encode, retained_selection


def _graph(plan):
    """Integrate latent grades at the performance level before taking logs."""
    import pymc as pm
    import pytensor.tensor as pt

    cfg, ids, labels = plan["settings"], plan["indices"], plan["labels"]
    h, control = cfg["hierarchy"], cfg["control"]
    k = len(cfg["rating_levels"])
    with pm.Model() as graph:
        grade = pm.Data("grade", plan["grade"])
        # The person population mean is zero. Common thresholds set the
        # location of the scale, including the mean difficulty.
        steps = pm.Normal("steps", 0., 1.5, shape=k-1)
        effects = []
        for i, (name, levels) in enumerate(labels.items()):
            n = len(levels)
            if i == 0:
                sd = cfg["population_prior_sd"]
                if cfg["population_sd"] == "estimate":
                    sd = pm.HalfNormal("sd0", sd)
                value = sd * pm.Normal("z0", shape=n)
            elif name in cfg["random"]:
                sd = pm.HalfNormal(f"sd{i}", control["facet_scale"])
                value = sd * pm.Normal(f"z{i}", shape=n)
            elif n > 1:
                z = pm.Normal(f"z{i}", 0., 1.5, shape=n)
                value = z - pt.mean(z)
            else:
                effects.append(pt.zeros(1))
                continue
            effects.append(pm.Deterministic(f"effect{i}", value))

        first = plan["first"]
        eta = effects[0][ids[0][first]]
        for i, name in enumerate(cfg["facets"], 1):
            if not h or name != h["rater"]:
                eta = eta - effects[i][ids[i][first]]
        category = np.arange(k, dtype=float)
        logits = eta[:, None] * category - pt.concatenate([pt.zeros(1), pt.cumsum(steps)])
        latent = pt.special.log_softmax(logits, axis=1)
        if h:
            j = cfg["facets"].index(h["rater"]) + 1
            rater = ids[j]
            spread = h["spread"]
            if isinstance(spread, str):
                size = len(labels[h["rater"]]) if spread == "rater" else 1
                noise = pm.Normal("log_noise", np.log(control["noise_scale"]), .35, shape=size)
                spread = pm.Deterministic("noise", pt.exp(noise))
                spread = spread[rater] if size > 1 else spread[0]
            # The normal density is normalized over available grades,
            # separately for every latent category and reader.
            center = category[None, :] - effects[j][rater, None]
            width = pt.as_tensor_variable(spread).reshape((-1, 1, 1))
            log_obs = pt.special.log_softmax(-.5*((category-center[:, :, None])/width)**2, axis=2)
            contributions = log_obs[np.arange(len(rater)), :, grade]
            padded = pt.concatenate([pt.zeros((1, k)), contributions], axis=0)
            joint = latent + padded[plan["slots"]].sum(axis=1)
            ll = pt.logsumexp(joint, axis=1)
        else:
            ll = latent[np.arange(len(first)), grade]
        pm.Potential("ratings", ll.sum())
    return graph


# PyTensor's compiler flags are process-wide. Serialize temporary changes
# across facet fits, including exceptional exits.
_compiler_lock = RLock()


def _sample(plan):
    try:
        import pymc as pm
        import pytensor
        import arviz_stats
    except ImportError as exc:
        raise ImportError("Install mfrmpy[pymc] to fit Bayesian facets") from exc
    control = plan["settings"]["control"]
    # Reassociation in Numba's fast math can change logp/gradient rounding
    # between compilation and cache reuse, changing NUTS adaptation.
    with _compiler_lock, pytensor.config.change_flags(numba__fastmath=False, floatX="float64"), _graph(plan):
        trace = pm.sample(draws=control["draws"], tune=control["tune"], chains=control["chains"],
                          cores=1, random_seed=control["seed"], target_accept=control["target_accept"],
                          nuts_sampler="pymc", progressbar=False, quiet=True,
                          compute_convergence_checks=False, blas_cores=1)
    return trace, pm.__version__


def _settings(control):
    cfg = dict(draws=1000, tune=1000, chains=4, seed=42, target_accept=.93,
               facet_scale=.8, noise_scale=.75)
    if control is not None:
        if not isinstance(control, dict) or set(control)-cfg.keys():
            raise ValueError("Use draws, tune, chains, seed, target_accept, facet_scale or noise_scale in control")
        cfg.update(control)
    for name, lower in (("draws", 20), ("tune", 20), ("chains", 2), ("seed", 0)):
        x = cfg[name]
        if isinstance(x, bool) or not isinstance(x, Integral) or x < lower:
            raise ValueError(f"Use an integer >= {lower} for {name}")
        cfg[name] = int(x)
    for name in ("target_accept", "facet_scale", "noise_scale"):
        cfg[name] = _number(cfg[name], name)
    if not (.5 < cfg["target_accept"] < 1 and min(cfg["facet_scale"], cfg["noise_scale"]) > 0):
        raise ValueError("Use positive prior scales and 0.5 < target_accept < 1")
    return cfg


def _rank(indices, sizes):
    """Full additive rank before borrowing strength from any priors."""
    from scipy import sparse
    from .design_rank import RowSpace
    n = len(indices[0])
    blocks = []
    for i, (idx, size) in enumerate(zip(indices, sizes)):
        block = sparse.csr_matrix((np.ones(n), (np.arange(n), idx)), shape=(n, size))
        blocks.append(block if i == 0 else block[:, 1:])
    x = sparse.hstack(blocks, format="csr")
    return RowSpace(x, sizes[0], integer=True).rank, x.shape[1]


def _prepare(data, options, random, hierarchy, control, rating_levels, missing_codes,
             selection, requests=None):
    """One design audit for check_design, fitting and project replay."""
    if not isinstance(data, pd.DataFrame) or data.empty or not data.columns.is_unique:
        raise ValueError("Supply a nonempty long table with unique column names")
    allowed = {"method", "model", "design", "person_col", "facet_cols", "score_col",
               "rating_min", "rating_max", "population_sd", "population_prior_sd"}
    if set(options)-allowed:
        raise ValueError(f"Unsupported Bayes settings: {sorted(set(options)-allowed)}")
    if options.get("model", "RSM") != "RSM":
        raise ValueError("Bayesian facets currently require common RSM steps")
    p, facets, score = (options.get(k) for k in ("person_col", "facet_cols", "score_col"))
    if not isinstance(facets, (list, tuple)) or not facets:
        raise ValueError("Give facets or an additive design for Bayes")
    facets = list(facets)
    random = [] if random is None else random
    if (not isinstance(random, (list, tuple)) or not all(isinstance(f, str) and f in facets for f in random)
            or len(set(random)) != len(random)):
        raise ValueError("random must list distinct facet names in the design")
    h = {}
    columns = [p, *facets, score]
    if hierarchy is not None:
        if (not isinstance(hierarchy, dict) or "performance" not in hierarchy
                or set(hierarchy)-{"performance", "rater", "criterion", "spread"}):
            raise ValueError("Supply hierarchy with performance and optionally rater, criterion and spread")
        h = dict({"rater": "Rater", "spread": "common"}, **hierarchy)
        columns.append(h["performance"])
        if h["rater"] not in facets or ("criterion" in h and h["criterion"] not in facets
                                        or h.get("criterion") == h["rater"]):
            raise ValueError("Name the rater and any distinct criterion in facets")
        if h["spread"] not in ("common", "rater"):
            h["spread"] = _number(h["spread"], "spread")
            if h["spread"] <= 0:
                raise ValueError("Use a positive known spread")
    if (not all(isinstance(c, str) and c.strip() and c in data for c in columns)
            or len(set(columns)) != len(columns)):
        raise ValueError("Use distinct person, facet, performance and score columns from the table")
    if not h and not random:
        raise ValueError("Bayes requires random facets or a hierarchy")
    if control is not None and not isinstance(control, dict):
        raise ValueError("Use a control dictionary")
    if control and "noise_scale" in control and (not h or not isinstance(h["spread"], str)):
        raise ValueError("noise_scale requires an estimated reader spread")
    pop = options.get("population_sd", "fixed")
    prior = _number(options.get("population_prior_sd", 1.), "population_prior_sd")
    if pop not in ("fixed", "estimate") or prior <= 0:
        raise ValueError("Use fixed or estimate and a positive population_prior_sd")
    lo, hi = options.get("rating_min"), options.get("rating_max")
    if rating_levels is None:
        if not all(isinstance(v, Integral) and not isinstance(v, bool) for v in (lo, hi)) or lo >= hi:
            raise ValueError("Specify increasing integer rating_min and rating_max or all rating_levels")
        rating_levels = list(range(lo, hi+1))
    elif lo is not None or hi is not None:
        raise ValueError("Use rating_levels alone or integer rating endpoints")
    coded, scale = encode(data, [score], rating_levels, missing_codes)
    used = coded[score].notna().to_numpy()
    if not used.any():
        raise ValueError("No observed scores remain")
    y = coded.loc[used, score].to_numpy(dtype=int)
    frame = data.loc[used].reset_index(drop=True)
    label_columns = [p, *facets]
    ids = {name: schedule_ids(frame[name]) for name in label_columns}
    labels = {name: sorted(v.unique().tolist()) for name, v in ids.items()}
    indices = [pd.Index(labels[name]).get_indexer(v) for name, v in ids.items()]
    sizes = list(map(len, labels.values()))
    rank, required = _rank(indices, sizes)
    problems, cautions = [], []
    if rank != required:
        problems.append("additive_design_rank_deficient" if rank is not None else "rank_unavailable")
    selection = retained_selection(data, selection)
    if selection not in (None, "planned"):
        problems.append("selection_not_planned")
    if selection is None:
        cautions.append("planned_assignment_assumed")
    if not used.all():
        cautions.append("missing_at_random_assumed")
    if len(set(y)) < 2:
        problems.append("no_grade_variation")
    if len(set(y)) < len(scale["rating_levels"]):
        cautions.append("unused_categories")
    for name in random:
        counts = ids[name].value_counts()
        if len(counts) < 2 or (counts >= 2).sum() < 2:
            problems.append(f"insufficient_replication[{name}]")
        if len(counts) < 5:
            cautions.append(f"few_levels[{name}]")
    first = np.arange(len(y))
    slots = None
    work = None
    shared = 0
    if h:
        work = schedule_ids(frame[h["performance"]])
        group_cols = [work]
        if "criterion" in h:
            group_cols.append(ids[h["criterion"]])
        for name in label_columns:
            if name not in (h["rater"], h.get("criterion")) and ids[name].groupby(work).nunique().max() > 1:
                raise ValueError("Each performance must have one person and one set of non-reader conditions")
        if pd.DataFrame([*group_cols, ids[h["rater"]]]).T.duplicated().any():
            raise ValueError("Repeated reader on one performance and criterion")
        unit, keys = pd.factorize(pd.MultiIndex.from_arrays(group_cols))
        first = np.flatnonzero(~pd.Series(unit).duplicated())
        n = np.bincount(unit)
        shared = int((n > 1).sum())
        slots = np.zeros((len(keys), n.max()), dtype=int)
        slots[unit, pd.Series(unit).groupby(unit).cumcount().to_numpy()] = np.arange(1, len(y)+1)
        nr = len(labels[h["rater"]])
        reader = indices[label_columns.index(h["rater"])]
        if not shared or nr < 2:
            problems.append("no_independent_co_ratings")
        elif _rank([unit, reader], [len(keys), nr])[0] != len(keys)+nr-1:
            problems.append("disconnected_co_ratings")
        if len(scale["rating_levels"]) == 2 and isinstance(h["spread"], str):
            problems.append("binary_requires_calibrated_spread")
        if h["spread"] == "rater" and (np.bincount(reader[n[unit] > 1], minlength=nr) < 2).any():
            problems.append("reader_spread_needs_repeated_overlap")
        if shared < 2 and isinstance(h["spread"], str):
            problems.append("insufficient_shared_performances")
        if shared < 10:
            cautions.append("few_shared_performances")
    elif pd.DataFrame(ids).duplicated().any():
        raise ValueError("Repeated person-facet cells need an explicit measurement unit")
    if pop == "estimate" and (np.bincount(indices[0][first]) >= 2).sum() < 2:
        problems.append("insufficient_person_replication")
    intervals = []
    for raw in requests or ():
        req = contrast_intervals.normalize(raw, facets, "Bayes")
        a = req["facet"]
        if pair := req.get("difference"):
            weights = [pair]
        elif "contrasts" in req:
            weights = req["contrasts"].values()
        else:
            raise ValueError("Bayes interval_requests require difference or contrasts")
        if any(set(row)-set(labels[a]) for row in weights):
            raise ValueError("Use observed levels for each contrast")
        intervals.append(req)
    settings = dict(person=p, facets=facets, score=score, rating_levels=list(scale["rating_levels"]),
                    missing_codes=list(scale["missing_codes"]), selection=selection, method="Bayes",
                    model="RSM", population_sd=pop, population_prior_sd=prior,
                    numerics="float64_no_fastmath",
                    random=list(random), hierarchy=h or None, control=_settings(control), interval_requests=intervals)
    audit = dict(Model="Hierarchical rater" if h else "Crossed facets", Ratings=len(y),
                 Missing=int((~used).sum()), Persons=sizes[0], Units=len(first), SharedUnits=shared,
                 Rank=rank, RequiredRank=required, Status="withheld" if problems else "supported",
                 Reason=", ".join(problems), Caution=", ".join(cautions))
    return dict(settings=settings, audit=audit, labels=labels, indices=indices, grade=y,
                first=first, slots=slots, work=work, rows=np.flatnonzero(used)+1)


def _differences(cfg, values):
    for req in cfg["interval_requests"]:
        name = req["facet"]
        if pair := req.get("difference"):
            terms = {f"{pair[0]} - {pair[1]}": {pair[0]: 1., pair[1]: -1.}}
        else:
            terms = req["contrasts"]
        for label, weights in terms.items():
            yield name, label, req["level"], sum(w*values[name][k] for k, w in weights.items())


def _latent_laws(plan, draws):
    """Conditional grade probabilities for each posterior draw.

    Chunk over shared units so a large roster does not need a full
    chain x draw x rating x category x category tensor.
    """
    from scipy.special import log_softmax

    cfg, first, ids = plan["settings"], plan["first"], plan["indices"]
    h = cfg["hierarchy"]
    j = cfg["facets"].index(h["rater"]) + 1
    category = np.arange(len(cfg["rating_levels"]))
    threshold = np.cumsum(draws["steps"], axis=-1)
    offset = np.concatenate((np.zeros_like(threshold[..., :1]), threshold), axis=-1)
    noise = draws.get("noise")
    for i, row in enumerate(first):
        eta = draws["effect0"][..., ids[0][row]].copy()
        for a in range(1, len(ids)):
            if a != j and f"effect{a}" in draws:
                eta -= draws[f"effect{a}"][..., ids[a][row]]
        joint = eta[..., None] * category - offset
        for number in plan["slots"][i]:
            if not number:
                break
            r = ids[j][number-1]
            center = category - draws[f"effect{j}"][..., r, None]
            width = h["spread"] if noise is None else noise[..., r if noise.shape[-1] > 1 else 0, None, None]
            lp = log_softmax(-.5*((category-center[..., None])/width)**2, axis=-1)
            joint += lp[..., plan["grade"][number-1]]
        yield softmax(joint, axis=-1)


def _quality(plan, draws):
    category = np.arange(len(plan["settings"]["rating_levels"]))
    mean, probabilities = [], []
    for prob in _latent_laws(plan, draws):
        mean.append(prob @ category)
        probabilities.append(prob.mean(axis=(0, 1)))
    return np.stack(mean, axis=-1), np.array(probabilities)


def _diagnostics(trace, derived):
    import arviz_stats as az

    post = trace.posterior.to_dataset()
    stats = trace.sample_stats.to_dataset()
    for name, values in derived.items():
        dims = ("chain", "draw") + ((name+"_level",) if values.ndim == 3 else ())
        post[name] = (dims, values)
    energy = stats.energy.values
    bfmi = np.mean(np.diff(energy, axis=1)**2, axis=1) / np.var(energy, axis=1, ddof=1)
    def extreme(ds, op):
        return float(op([op(v.values) for v in ds.data_vars.values()]))
    row = dict(Chains=energy.shape[0], Draws=energy.shape[1], Divergences=int(stats.diverging.sum()),
               DepthHits=int(stats.reached_max_treedepth.sum()), MinBFMI=float(bfmi.min()),
               MaxRhat=extreme(az.rhat(post, method="rank"), np.max),
               MinBulkESS=extreme(az.ess(post, method="bulk"), np.min),
               MinTailESS=extreme(az.ess(post, method="tail", prob=.05), np.min))
    problems = []
    if not np.isfinite(list(row.values())).all() or not all(
            np.isfinite(v.values).all() for v in post.data_vars.values()):
        problems.append("nonfinite_diagnostics")
    if row["Divergences"] or row["DepthHits"]:
        problems.append("divergence_or_depth_limit")
    if row["MaxRhat"] > 1.01:
        problems.append("high_rhat")
    if row["MinBFMI"] < .3:
        problems.append("low_bfmi")
    if min(row["MinBulkESS"], row["MinTailESS"]) < 400:
        problems.append("low_ess")
    return dict(**row, Status="withheld" if problems else "sampled", Reason=", ".join(problems))


_TITLES = {
    "design": "Bayesian Facet Design",
    "sampling": "Posterior Sampling Checks",
    "person_scores": "Posterior Person Measures",
    "measures": "Posterior Facet Measures",
    "variance": "Random Facet and Population Variation",
    "steps": "Posterior Common Steps",
    "performances": "Shared Latent Grades",
    "predictions": "Posterior Replicate Grade Probabilities",
    "intervals": "Posterior Facet Contrasts",
}
_NOTE = ("Model-dependent Bayesian estimates. Equal-tailed credible intervals are pointwise. "
         "No coverage guarantee or individual pass decision. Positive severity means stricter scoring. ")
_NOTES = {
    "design": "The additive rank and shared-rating checks are necessary screens only. Check assignment and omissions.",
    "sampling": "All monitored quantities must pass. Passing diagnostics does not establish identification.",
    "measures": "HRM severity shifts the grade center down before truncation. Spread measures conditional noise.",
    "variance": "Continuous priors give positive SDs even at a true zero. Do not test for heterogeneity by excluding zero.",
    "performances": "Probabilities refer to one latent grade shared by the readers. Expected position starts at zero.",
    "predictions": "Within-sample replication, not out-of-sample accuracy. Row numbers start at one. "
                   "A replacement is one independent level of the named random facet. HRM retains the same performance.",
}


def _summary(draws, level=.95):
    lower, upper = np.quantile(draws, [(1-level)/2, (1+level)/2])
    return dict(IntervalType="posterior_equal_tailed", Estimate=float(draws.mean()), PosteriorSD=float(draws.std(ddof=1)),
                Lower=lower, Upper=upper, Width=upper-lower, Level=level)


def _grade_columns(grades, probabilities):
    return {f"P({int(g) if g.is_integer() else g})": v for g, v in zip(grades, probabilities)}


def _tables(plan, trace, version):
    cfg, ids, labels = plan["settings"], plan["indices"], plan["labels"]
    h = cfg["hierarchy"]
    draws = {k: v.values for k, v in trace.posterior.to_dataset().data_vars.items()}
    values, units = {}, {}
    for i, (name, levels) in enumerate(labels.items()):
        units[name] = "grade positions" if h and name == h["rater"] else "logits"
        if f"effect{i}" in draws:
            values[name] = dict(zip(levels, np.moveaxis(draws[f"effect{i}"], -1, 0)))
    contrasts = list(_differences(cfg, values))
    derived = {f"contrast{i}": v for i, (*_, v) in enumerate(contrasts)}
    if h:
        expected, probs = _quality(plan, draws)
        derived["expected_position"] = expected
    audit = _diagnostics(trace, derived)
    tables = {"sampling": pd.DataFrame([{**audit, "PyMC": version, "Numerics": cfg["numerics"]}])}
    if audit["Reason"]:
        return tables
    persons, facets, variation = [], [], []
    for i, (name, levels) in enumerate(labels.items()):
        if f"sd{i}" in draws:
            sd = draws[f"sd{i}"]
            variation.append(dict(Facet=name, Unit=units[name], **_summary(sd),
                                  MeanVariance=float((sd**2).mean()), Levels=len(levels),
                                  PriorScale=cfg["control"]["facet_scale"] if i else cfg["population_prior_sd"]))
        if name not in values:
            continue
        for j, (label, draw) in enumerate(values[name].items()):
            count = int((ids[i] == j).sum())
            if not i:
                persons.append(dict(Person=label, Ratings=count, Unit="logits", **_summary(draw)))
            else:
                kind = "random" if name in cfg["random"] else "sum-zero"
                facets.append(dict(Facet=name, Label=label, Term="severity", Effect=kind,
                                   Unit=units[name], Ratings=count, **_summary(draw)))
                if h and name == h["rater"] and "noise" in draws:
                    noise = draws["noise"]
                    facets.append(dict(Facet=name, Label=label, Term="spread", Effect=h["spread"],
                                       Unit=units[name], Ratings=count,
                                       **_summary(noise[..., j if noise.shape[-1] > 1 else 0])))
    tables["person_scores"] = pd.DataFrame(persons)
    tables["measures"] = pd.DataFrame(facets)
    if variation:
        tables["variance"] = pd.DataFrame(variation)
    grades = cfg["rating_levels"]
    tables["steps"] = pd.DataFrame([dict(From=grades[i], To=grades[i+1], Unit="logits",
                                          **_summary(draws["steps"][..., i])) for i in range(len(grades)-1)])
    if contrasts:
        tables["intervals"] = pd.DataFrame([
            dict(Facet=name, Contrast=label, Unit=units[name], **_summary(draw, level),
                 PPositive=float((draw > 0).mean())) for name, label, level, draw in contrasts])
    if h:
        quality = []
        for i, row in enumerate(plan["first"]):
            item = dict(Performance=plan["work"].iat[row], Person=labels[cfg["person"]][ids[0][row]],
                        Ratings=int(np.count_nonzero(plan["slots"][i])),
                        ExpectedPosition=float(expected[..., i].mean()))
            if "criterion" in h:
                j = cfg["facets"].index(h["criterion"]) + 1
                item["Criterion"] = labels[h["criterion"]][ids[j][row]]
            quality.append({**item, **_grade_columns(grades, probs[i])})
        tables["performances"] = pd.DataFrame(quality)
    if cfg.get("predictions"):
        tables["predictions"] = _predictions(plan, draws)
    return tables


def _fit(plan):
    tables = {"design": pd.DataFrame([plan["audit"]])}
    state = plan["audit"]
    if not state["Reason"]:
        trace, version = _sample(plan)
        tables.update(_tables(plan, trace, version))
        state = tables["sampling"].iloc[0]
    return dict(settings=plan["settings"], status=state["Status"], reason=state["Reason"], tables=tables)


def _report(entry, include):
    caution = entry["tables"]["design"].iloc[0].Caution
    return [(_TITLES[k], frame.copy(), _NOTE + _NOTES.get(k, "") + (" Caution: " + caution if caution else ""))
            for k, frame in entry["tables"].items() if include(_TITLES[k])]


def _predictions(plan, draws):
    """Replicate each observed rating or replace one random level.

    One population draw per posterior draw. Within an iteration the same
    new level is shared across rows. Expose only marginal probabilities.
    """
    cfg, ids = plan["settings"], plan["indices"]
    h = cfg["hierarchy"]
    rng = np.random.default_rng([cfg["control"]["seed"], 721])
    grades = cfg["rating_levels"]
    category = np.arange(len(grades))
    rows = []

    def add(row, replacement, prob):
        probs = prob.mean(axis=(0, 1))
        rows.append(dict(Row=int(plan["rows"][row]), Person=plan["labels"][cfg["person"]][ids[0][row]],
                         Target="replacement" if replacement else "current",
                         ReplacedFacet=replacement, ExpectedPosition=float(probs @ category),
                         **_grade_columns(grades, probs)))

    def fresh(j):
        sd = draws[f"sd{j}"]
        return sd * rng.standard_normal(sd.shape)

    if h:
        j = cfg["facets"].index(h["rater"]) + 1
        new = fresh(j) if h["rater"] in cfg["random"] else None
        noise = draws.get("noise")
        if h["spread"] == "rater" and new is not None:
            new_width = cfg["control"]["noise_scale"] * np.exp(.35*rng.standard_normal(new.shape))
        for i, prob in enumerate(_latent_laws(plan, draws)):
            for number in plan["slots"][i]:
                if not number:
                    break
                row = number-1
                r = ids[j][row]
                width = h["spread"] if noise is None else noise[..., r if noise.shape[-1] > 1 else 0]
                for replacement in (["", h["rater"]] if new is not None else [""]):
                    severity = new if replacement else draws[f"effect{j}"][..., r]
                    scale = new_width if replacement and h["spread"] == "rater" else width
                    delta = category - category[:, None] + severity[..., None, None]
                    likelihood = softmax(-.5*(delta/np.asarray(scale)[..., None, None])**2, axis=-1)
                    add(row, replacement, (prob[..., None]*likelihood).sum(axis=-2))
    else:
        new = {name: fresh(i) for i, name in enumerate(cfg["facets"], 1) if name in cfg["random"]}
        steps = np.cumsum(draws["steps"], axis=-1)
        offset = np.concatenate((np.zeros_like(steps[..., :1]), steps), axis=-1)
        for row in plan["first"]:
            current = draws["effect0"][..., ids[0][row]].copy()
            for j in range(1, len(ids)):
                if f"effect{j}" in draws:
                    current -= draws[f"effect{j}"][..., ids[j][row]]
            add(row, "", softmax(current[..., None]*category-offset, axis=-1))
            for name, replacement in new.items():
                j = cfg["facets"].index(name)+1
                eta = current + draws[f"effect{j}"][..., ids[j][row]] - replacement
                add(row, name, softmax(eta[..., None]*category-offset, axis=-1))
    return pd.DataFrame(rows).sort_values("Row", kind="stable", ignore_index=True)
