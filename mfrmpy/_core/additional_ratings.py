"""Choose additional readers for one contrast using only assignment information."""
from collections import Counter, defaultdict
from itertools import combinations, islice
from math import comb

import numpy as np
import pandas as pd

from .._double import _integer
from . import engine
from ._selection import numeric_id_issue


def _precision(laplacian):
    """Minimum energy with A=1 and B=0. Unconnected targets have zero precision."""
    value = laplacian[..., 0, 0]
    if laplacian.shape[-1] == 3:
        d = laplacian[..., 2, 2]
        value = value - laplacian[..., 2, 0]**2 / np.where(d > 0, d, 1.)
    elif laplacian.shape[-1] > 3:
        free = laplacian[..., 2:, 2:]
        cross = laplacian[..., 2:, 0]
        # A disconnected component containing neither target has a free origin.
        inv = np.linalg.pinv(free, hermitian=True)
        value = value - np.einsum("...i,...ij,...j->...", cross, inv, cross)
    return np.maximum(value, 0.).round(11)


def _batches(items, size):
    it = iter(items)
    while batch := list(islice(it, size)):
        yield np.asarray(batch, dtype=int)


def _choose(base, increments, people, readers, tasks, caps, n, seed, *, opportunities=None):
    """Compare feasible sets, retaining a beam of partial plans for large searches."""
    count = len(readers)
    size = len(base)
    random = np.random.default_rng(seed).random(count)
    before = float(_precision(base))
    best, chosen = (before, 0), ()
    exact = True
    frontier = [()]
    batch_size = max(1, min(2048, 400_000 // (size * size * n)))
    for k in range(1, n+1):
        if exact and comb(count, k) <= 60_000:
            sets = combinations(range(count), k)
        else:
            # Allow extensions on either side of the retained indices.
            if exact and k > 1:
                exact = False
            # Generate in blocks rather than materializing all child matrices.
            sets = (tuple(sorted((*s, j))) for s in frontier for j in range(count) if j not in s)
        keep = []
        for plans in _batches(sets, batch_size):
            p = np.sort(people[plans], axis=1)
            ok = (np.diff(p, axis=1) != 0).all(axis=1)
            load = np.stack([(readers[plans] == j).sum(axis=1) for j in range(size)], axis=1)
            ok &= (load <= caps).all(axis=1)
            if not ok.any():
                continue
            plans, load = plans[ok], load[ok]
            directions = increments[plans]
            add = directions[..., :, None] * directions[..., None, :]
            matrices = base + add.sum(axis=1)
            full = _precision(matrices)
            # Resolve equal precision by robustness, then by spread and a seeded draw.
            worst = _precision(matrices[:, None] - add).min(axis=1)
            t = tasks[plans]
            repeat = sum((t[:, i:i+1] == t[:, :i]).sum(axis=1) for i in range(k))
            tie = random[plans].sum(axis=1)
            # While disconnected, favour partial paths touching the target components.
            guide = _precision(matrices + np.eye(size)*.01)
            priorities = []
            if opportunities is not None:
                direct, practice = opportunities
                # New independent matches first. Preserve task coverage before
                # seeking further opportunities for a specific workshop.
                distinct = 1 + (np.diff(np.sort(t, axis=1), axis=1) != 0).sum(axis=1)
                priorities = [direct[plans].sum(axis=1), distinct, practice[plans].sum(axis=1)]
            scores = np.column_stack([full, np.full(len(plans), -k), worst,
                                      np.where(full == 0, guide, 0), *priorities, -repeat,
                                      -(load**2).sum(axis=1), tie])
            order = np.lexsort(scores[:, ::-1].T)[::-1][:64]
            keep.extend((tuple(scores[i]), tuple(plans[i])) for i in order)
        if not keep:
            break
        keep = sorted(set(keep), reverse=True)
        if keep[0][0] > best:
            best, chosen = keep[0]
        frontier = [s for _, s in keep[:64]]
    return list(chosen), exact


def _eligible(frame, data, cols):
    from .rater_contrast import _planned_rows
    allowed = _planned_rows(frame, cols[0], cols[1:])
    for col, source in zip(allowed, cols):
        original = data[source]
        labels = engine.normalized_rating_ids(allowed[col])
        known = engine.normalized_rating_ids(original)
        if issue := numeric_id_issue(original, labels) or numeric_id_issue(allowed[col], known):
            raise ValueError(issue)
        combined = pd.concat([original, allowed[col]], ignore_index=True).map(
            lambda v: v.strip() if isinstance(v, str) else v)
        engine.validate_rating_id_mapping(combined, pd.concat([known, labels], ignore_index=True))
        allowed[col] = labels
    return set(allowed.itertuples(index=False, name=None))


def _capacities(cap, names, n):
    if cap is not None and (not isinstance(cap, dict) or set(cap) - set(names)):
        raise ValueError("Use a capacity mapping keyed by known rater labels")
    return [n if cap is None else _integer(cap.get(r, 0), "capacity", 0) for r in names]


def _plan(spec, data, ratings, keep, person, facets, score, rater, pair, planned, hold):
    options = spec if isinstance(spec, dict) else {"n": spec}
    if "n" not in options or set(options) - {"n", "capacity", "eligible", "seed", "information"}:
        raise ValueError("Use additional=n or give n with optional capacity, eligible, seed and information")
    n = _integer(options["n"], "n")
    seed = _integer(options.get("seed", 0), "seed", 0)
    other = [f for f in facets if f != rater]
    cols = [person, *other, rater]
    keys = ["Person", *other, rater]
    names = [*sorted(pair), *sorted(set(ratings[rater]) - set(pair))]
    caps = _capacities(options.get("capacity"), names, n)
    if ratings.duplicated(keys).any():
        raise ValueError("Repeated ratings require distinct work IDs or additional facet columns")
    if not set(pair).issubset(set(ratings[rater])):
        raise ValueError("Both target raters need recorded ratings")
    if not keep.all() and planned is None and "eligible" not in options:
        raise ValueError("Reconcile missing records first or specify eligible cells or planned_assignments")
    allowed = None
    if "eligible" in options:
        allowed = _eligible(options["eligible"], data.loc[keep], cols)
    reserved = set() if planned is None else set(planned[keys].itertuples(index=False, name=None))
    weights = np.ones(len(ratings))
    if "information" in options:
        col = options["information"]
        if not isinstance(col, str) or col in [score, *cols] or col not in data:
            raise ValueError("information must name an independent pre-rating weight column")
        raw = data.loc[keep, col]
        if raw.dtype.kind in "bcmM" or raw.map(lambda x: isinstance(x, (bool, np.bool_))).any():
            raise ValueError("Use positive real information weights")
        weights = pd.to_numeric(raw, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        if not np.isfinite(weights).all() or weights.min() <= 0 or weights.min() < weights.max()*1.e-4:
            raise ValueError("Use finite positive information weights within a factor of 10000")
        weights = weights / weights.max()
    panels, weight = defaultdict(list), {}
    for row, w in zip(ratings[keys].itertuples(index=False, name=None), weights):
        work = row[:-1]
        panels[work].append(names.index(row[-1]))
        if weight.setdefault(work, w) != w:
            raise ValueError("Use one information weight per work")
    if allowed is not None and any(row[:-1] not in panels or row[-1] not in names for row in allowed):
        raise ValueError("Eligible cells must name observed works and known raters")
    if len(names) > 64:
        raise ValueError("Additional rating plans support panels of up to 64 raters")
    identity = np.eye(len(names))
    base = np.zeros_like(identity)
    candidates, increments = [], []
    for work in sorted(panels):
        panel = sorted(panels[work])
        k = len(panel)
        mean = identity[panel].mean(axis=0)
        base += weight[work] * k * (np.diag(mean) - np.outer(mean, mean))
        for j, name in enumerate(names):
            row = (*work, name)
            if not caps[j] or j in panel or row in reserved or (allowed is not None and row not in allowed):
                continue
            delta = identity[j] - mean
            increments.append(np.sqrt(weight[work] * k/(k+1)) * delta)
            candidates.append(row)

    before = float(_precision(base))
    result = dict(requested=n, seed=seed, candidates=len(candidates), search="none",
                  assignments=pd.DataFrame(columns=cols), before=before, after=before,
                  worst_one_missing=None, used=0, load={}, fragile=False)
    if hold:
        return dict(result, status=hold, summary="Review selection and missing records before allocating.")
    if not candidates:
        return dict(result, status="no_candidates", summary="No eligible unassigned readings remain.")
    people = np.unique([row[0] for row in candidates], return_inverse=True)[1]
    tasks = {key: i for i, key in enumerate(sorted({row[1:-1] for row in candidates}))}
    readers = np.array([names.index(row[-1]) for row in candidates])
    increments = np.array(increments)
    chosen, exact = _choose(base, increments, people, readers,
                            np.array([tasks[row[1:-1]] for row in candidates]), caps,
                            min(n, len(set(people)), sum(caps)), seed)
    result["search"] = "exhaustive" if exact else "bounded"
    if not chosen:
        return dict(result, status="no_gain" if exact else "no_gain_found",
                    summary="No improvement found. Check available readers and the reading budget.")
    added = increments[chosen, :, None] * increments[chosen, None, :]
    final = base + added.sum(axis=0)
    worst = float(_precision(final - added).min())
    assignments = pd.DataFrame([candidates[i] for i in chosen], columns=cols)
    load = dict(Counter(assignments[rater]))
    # Return the original roster IDs, including integral IDs and leading zeros.
    for col, label in zip(cols, keys):
        raw = dict(zip(ratings[label], data.loc[keep, col]))
        assignments[col] = assignments[col].map(raw)
    summary = (f"Propose {len(chosen)} of {n} additional readings for {pair[0]} − {pair[1]}. "
               "Check the returned ratings before interpreting the difference.")
    if not exact:
        summary += " Limited search. A better allocation may exist."
    if not worst:
        summary += " A single missing return can break the link."
    return dict(result, status="proposed", assignments=assignments, used=len(chosen),
                load=load, summary=summary, after=float(_precision(final)),
                worst_one_missing=worst, fragile=worst == 0.)
