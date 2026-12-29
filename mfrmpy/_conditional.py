"""Conditional rating-scale likelihood with contrast-specific support."""
from collections import defaultdict
from itertools import product
from typing import Literal
from collections.abc import Sequence
from ._rubric import Selection, encode, selection_rule

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.special import softmax

from ._bridges import conditioned, shared_steps
from ._double import _columns, _confidence, _ids, _integer, _pair
from ._linked import components
from ._paired import _score
from ._profile import profile


def _strata(rows, free, maximum, groups, shapes):
    # Fix one severity per connected component and both end offsets per scale.
    strata = defaultdict(list)
    for labels, scores in rows:
        strata[labels, sum(scores)].append(scores)
    designs = {}
    cells = 0
    terms = []
    for (labels, total), observed in strata.items():
        if labels not in designs:
            count = (maximum+1)**len(labels)
            cells += count*(len(free)+len(shapes)+1)
            if count > 100_000 or cells > 5_000_000:
                raise ValueError("Too many possible rating patterns in a work")
            patterns = np.array(list(product(range(maximum+1), repeat=len(labels))))
            masks = {g: [i for i, r in enumerate(labels) if groups[r] == g] for g, _ in shapes}

            cols = [-patterns[:, labels.index(r)] if r in labels else np.zeros(len(patterns))
                    for r in free]
            cols.extend((patterns[:, masks[g]] == k).sum(1) for g, k in shapes)
            designs[labels] = patterns.sum(1), np.column_stack(cols).astype(float)
        sums, design = designs[labels]
        # product() orders the score patterns as base-(maximum+1) digits.
        idx = np.ravel_multi_index(np.asarray(observed).T, (maximum+1,)*len(labels))
        counts = np.bincount(idx, minlength=len(design))
        terms.append((design[sums == total], counts @ design, len(observed)))
    return terms


def _face(terms, size):
    """Remove alternatives whose fitted mass goes to zero on a supporting ray.

    A direction is flat on each observed outcome iff all its within-stratum
    differences vanish. Only projections invariant to every flat direction
    have finite, uniquely defined coordinates on the resulting face.
    """
    removed = 0
    while True:
        directions = np.vstack([n*x-y for x, y, n in terms])
        directions /= np.maximum(1., np.abs(directions).max(axis=1, keepdims=True))
        ray = linprog(directions.sum(0), A_ub=directions, b_ub=np.zeros(len(directions)),
                      bounds=(-1, 1), method="highs",
                      options={"primal_feasibility_tolerance": 1e-9,
                               "dual_feasibility_tolerance": 1e-9})
        if not ray.success:
            raise ArithmeticError("support_unresolved")
        if ray.fun >= -1e-8:
            break
        keep = directions @ ray.x >= -1e-8
        if keep.all():
            raise ArithmeticError("support_unresolved")
        removed += int((~keep).sum())
        subsets = np.split(keep, np.cumsum([len(x) for x, _, _ in terms])[:-1])
        terms = [(x[k], y, n) for (x, y, n), k in zip(terms, subsets)]
        if any(not len(x) for x, _, _ in terms):
            raise ArithmeticError("support_unresolved")
    span = np.vstack([x-x[0] for x, _, _ in terms])
    _, s, vt = np.linalg.svd(span, full_matrices=False)
    rank = int(np.sum(s > np.finfo(float).eps*max(span.shape)*s[0]))
    basis = vt[:rank].T if rank < size else np.eye(size)
    visible = np.linalg.norm(np.eye(size)-basis@basis.T, axis=1) < 1e-9
    if not visible[0]:
        raise ArithmeticError("separation" if removed else "rank_deficient")
    reduced = [(x@basis, y@basis, n) for x, y, n in terms if len(x) > 1]
    return reduced, basis, visible, removed


def _fit(terms, size, level):
    terms, basis, visible, removed = _face(terms, size)
    rank = basis.shape[1]

    def likelihood(theta):
        loss, score, info = 0., np.zeros(rank), np.zeros((rank, rank))
        for design, observed, n in terms:
            logits = design @ theta
            probs = softmax(logits)
            mean = probs @ design
            centered = design-mean
            info += n*(centered.T*probs) @ centered
            score += n*mean-observed
            loss += n*np.logaddexp.reduce(logits) - observed @ theta
        return loss, score, info

    limit = np.full(rank, 25.)
    result, points = profile(likelihood, np.zeros(rank), (-limit, limit), basis[0], level, refine=True)
    theta = [float(x) if ok else None for x, ok in zip(basis@points[0], visible)]
    return dict(result, rank=rank, parameters=size, removed_patterns=removed), theta


def conditional_rater_contrast(data: pd.DataFrame, *, work: str, difference: tuple[str, str],
                                rating_max: int | None = None, rating_levels: Sequence[float] | None = None,
                                missing_codes: float | Sequence[float] | None = None, selection: Selection | None = None,
                                additional_raters: tuple[str, ...] = (),
                                level: float = .95, method: Literal["auto", "profile", "rater_totals", "shared_steps"] = "auto",
                                interval: Literal["auto", "exact", "likelihood_ratio"] = "auto",
                                step_groups: dict[str, str] | None = None) -> dict:
    """Estimate first minus second severity conditional on each work total.

    Binary auto conditions on auxiliary totals. For ordinal scores,
    rater_totals also fixes each unordered score set. Profile uses
    fixed rater effects. For ordinal scores shared_steps conditions on
    pooled category counts instead of unordered work scores, requiring
    ignorable retention across all patterns of the same total. Conditional
    totals use exact tails when feasible. Profile uses LR limits only.
    Profile needs increasing information per fitted rater.
    For ordinal ratings, share category offsets across
    all supplied panels unless an explicit rater-to-scale map is provided.
    Require independent works, ignorable assignments and a common logit unit.
    """
    pair = _pair(difference)
    if not isinstance(additional_raters, (list, tuple)):
        raise ValueError("Specify additional rater columns as a sequence")
    columns = (*pair, *additional_raters)
    _columns(data, work, *columns)
    _ids(data, work)
    level = _confidence(level)
    data, scale = encode(data, columns, rating_levels, missing_codes)
    if scale and scale["rating_levels"]:
        if rating_max is not None:
            raise ValueError("Supply either rating_max or rating_levels")
        rating_max = len(scale["rating_levels"])-1
    maximum = _integer(rating_max, "rating_max")
    if scale and not scale["rating_levels"] and any(0 <= x <= maximum for x in scale["missing_codes"]):
        raise ValueError("missing_codes overlap the rating scale")
    if method not in ("auto", "profile", "rater_totals", "shared_steps"):
        raise ValueError("Choose auto, profile, rater_totals or shared_steps")
    if step_groups is not None and (maximum == 1 or not isinstance(step_groups, dict)
                                    or set(step_groups) != set(columns)
                                    or not all(isinstance(s, str) and s.strip() == s and s
                                               for s in step_groups.values())):
        raise ValueError("For ordinal ratings map every rater to one named step group")
    groups = ["shared" if step_groups is None else step_groups[c] for c in columns]
    pooled = method == "shared_steps"
    condition = method == "rater_totals" or (maximum == 1 and method == "auto")
    if interval not in ("auto", "exact", "likelihood_ratio"):
        raise ValueError("Choose auto, exact or likelihood_ratio intervals")
    if interval == "exact" and not (condition or pooled):
        raise ValueError("Exact intervals require conditioning on auxiliary totals")
    if pooled and (maximum == 1 or len(set(groups)) != 1):
        raise ValueError("Use shared_steps for ordinal ratings on a single scale")
    if condition and len(set(groups)) > 1:
        raise ValueError("Conditioning on unordered scores requires shared category offsets")
    rows = []
    for values in data[list(columns)].itertuples(index=False, name=None):
        scores = tuple(map(_score, values))
        labels = tuple(i for i, s in enumerate(scores) if s is not None)
        observed = tuple(scores[i] for i in labels)
        if any(s < 0 or s > maximum for s in observed):
            raise ValueError("Ratings must be in the declared range")
        if len(labels) < 2:
            continue
        if condition and maximum > 1:
            if min(observed) == max(observed):
                continue
            low = min(observed)
            observed = tuple(s-low for s in observed)
        if 0 < sum(observed) < maximum*len(labels):
            rows.append((labels, observed))

    origins = components(labels for labels, _ in rows)
    out = dict(difference=pair, level=level, linked_works=0, estimate=None, lower=None, upper=None,
               method="rater_totals" if condition else "shared_steps" if pooled else "conditional_profile")
    hold = selection_rule(selection, len(columns) == 2 and data[list(columns)].isna().any().any(),
                          audit=data.attrs.get("mfrmpy_selection"))
    if hold:
        return dict(out, status=hold, used_works=0, excluded_works=len(rows),
                    uninformative_works=len(data)-len(rows))
    if origins.get(1) != 0:
        return dict(out, status="disconnected", used_works=0, excluded_works=len(rows),
                    uninformative_works=len(data)-len(rows))
    linked = [row for row in rows if origins[row[0][0]] == 0]
    out["linked_works"] = len(linked)
    # Other components can inform common offsets, never a common origin.
    if not condition and not pooled and maximum > 1:
        scale_ids = components(tuple(groups[r] for r in labels) for labels, _ in rows)
        used = [row for row in rows if scale_ids[groups[row[0][0]]] == scale_ids[groups[0]]]
    else:
        used = linked
    out.update(used_works=len(used), excluded_works=len(rows)-len(used),
               uninformative_works=len(data)-len(rows))
    if condition or pooled:
        fit = (shared_steps(used, maximum, level, interval) if pooled
               else conditioned(used, level, interval))
        if condition and maximum > 1 and fit["status"] == "fixed_total":
            fit["alternative_if_ignorable"] = "shared_steps"
        if fit["status"] == "estimated":
            fit.update(severities={pair[0]: fit["estimate"], pair[1]: 0.}, category_offsets=[0., 0.] if maximum == 1 else None)
        return {**out, **fit}

    raters = sorted({i for labels, _ in used for i in labels})
    anchors = {1} | {origins[r] for r in raters if origins[r] != 0}
    free = [r for r in raters if r not in anchors]
    names = sorted({groups[r] for r in raters})
    if (maximum+1)**2 > 100_000:
        raise ValueError("Too many possible rating patterns in a work")
    shapes = list(product(names, range(1, maximum)))
    terms = _strata(used, free, maximum, groups, shapes)
    out.update(interval_method="likelihood_ratio", reference_raters=[columns[r] for r in sorted(anchors)],
               origin_by_rater={columns[r]: columns[origins[r] or 1] for r in raters},
               step_groups={columns[r]: groups[r] for r in raters},
               profiled_raters=len(free)-1,
               requires_increasing_rater_information=bool(len(free)-1))
    try:
        result, theta = _fit(terms, len(free)+len(shapes), level)
    except np.linalg.LinAlgError:
        return dict(out, status="weak_information")
    except ArithmeticError as exc:
        return dict(out, status=str(exc))
    locations = {columns[r]: 0. for r in anchors}
    locations.update({columns[r]: x for r, x in zip(free, theta)})
    offsets = {g: [0., *theta[len(free)+i*(maximum-1):len(free)+(i+1)*(maximum-1)], 0.]
               for i, g in enumerate(names)}
    return dict(out, status="estimated", **result, severities=locations, offsets_by_group=offsets,
                category_offsets=offsets[names[0]] if len(names) == 1 else None)
