"""Design checks and paired estimates of feature-dependent relative severity."""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
from typing import Literal, NotRequired, TypedDict

import numpy as np
import pandas as pd
from scipy import sparse

from ._core.basic_analysis import _is_int
from ._core.design_rank import RowSpace
from ._core.engine import normalized_rating_ids
from ._core.rater_contrast import _finite, _pair
from ._prompt_allocation import (
    PromptAllocation, PromptAllocationCheck, attach as _attach, compare as _compare,
)
from ._prompt_likelihood import diagnose as _diagnose, slope_estimable as _slope_estimable

__all__ = ["check_prompt_contrast", "PromptContrastCheck",
           "check_prompt_separation", "PromptSeparationCheck",
           "estimate_prompt_contrast", "PromptContrastEstimate",
           "PromptAllocation", "PromptAllocationCheck"]


class PromptContrastCheck(TypedDict):
    """Design evidence for an ordered rater pair. No model has been fitted."""

    difference: tuple[str, str]
    mean_source: str
    prompts: pd.DataFrame
    links: pd.DataFrame
    contrasts: pd.DataFrame
    deletions: pd.DataFrame
    allocation: NotRequired[PromptAllocationCheck]


def _numbers(values, *, scores=False):
    if scores and values.isna().all():
        return np.full(len(values), np.nan)
    if (not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values)
            or pd.api.types.is_complex_dtype(values)):
        raise ValueError(f"{values.name!r} must be numeric")
    a = values.to_numpy(dtype=float, na_value=np.nan)
    if scores:
        valid = a[~np.isnan(a)]
        if not np.isfinite(valid).all() or (valid != np.floor(valid)).any():
            raise ValueError("Scores must be finite integer codes or missing")
    elif not np.isfinite(a).all():
        raise ValueError(f"{values.name!r} must be finite for every assignment")
    return a


def _prepare(data, work, prompt, rater, feature, prompt_mean, score, *,
             allocation=None, holdout=None, positions=None):
    names = [work, prompt, rater, feature]
    if prompt_mean is not None:
        names.append(prompt_mean)
    if score is not None:
        names.append(score)
    if (not isinstance(data, pd.DataFrame) or data.empty or not data.columns.is_unique
            or not all(isinstance(n, str) and n in data for n in names)
            or len(set(names)) != len(names)):
        raise ValueError(f"Supply a nonempty DataFrame with distinct columns {names}")
    raw = data[names].reset_index(drop=True)
    rows = pd.DataFrame()
    for name, role in [(work, "work"), (prompt, "prompt"), (rater, "rater")]:
        if raw[name].isna().any():
            raise ValueError(f"Missing {role} ID")
        rows[role] = normalized_rating_ids(raw[name])
        if rows[role].eq("").any():
            raise ValueError(f"Blank {role} ID")
    if rows.duplicated(["work", "rater"]).any():
        raise ValueError("Supply at most one assignment per work and rater")
    rows["x"] = _numbers(raw[feature])
    if rows.groupby("work")[["prompt", "x"]].nunique().gt(1).any().any():
        raise ValueError("Each work must have one prompt and one feature value")
    if prompt_mean is not None:
        rows["mean"] = _numbers(raw[prompt_mean])
        if rows.groupby("prompt")["mean"].nunique().gt(1).any():
            raise ValueError("Supply one prompt mean per prompt")
    if score is not None:
        rows["score"] = _numbers(raw[score], scores=True)
    if allocation is not None:
        _attach(rows, data, allocation, [*names, holdout], positions)
    rows = rows.sort_values(["work", "rater"], ignore_index=True)
    works = rows.drop_duplicates("work").reset_index(drop=True).copy()
    with np.errstate(over="ignore", invalid="ignore"):
        if prompt_mean is None:
            # Mean offsets keep a constant prompt exactly constant (even for 0.1).
            first = works.groupby("prompt")["x"].transform("first")
            offset = works.x - first
            delta = offset.groupby(works.prompt).transform("mean")
            works["mean"] = first + delta
            works["within"] = offset - delta
            # Preserve fractional means before adding a potentially large origin.
            works["_between"] = (first - first.iloc[0]) + delta
        else:
            works["within"] = works.x - works["mean"]
            works["_between"] = works["mean"]
    if not np.isfinite(works[["mean", "within", "_between"]].to_numpy()).all():
        raise ValueError("Nonfinite feature components. Rescale the feature and prompt means.")
    return rows, works


def _run(data, work, prompt, rater, feature, prompt_mean, score, difference, allocation,
         evaluate, *, holdout=None, positions=None):
    rows, works = _prepare(data, work, prompt, rater, feature, prompt_mean, score,
                           allocation=allocation, holdout=holdout, positions=positions)
    pair = _pair(difference, set(rows.rater), "difference")
    source = "supplied" if prompt_mean is not None else "planned_works"

    def analyze(part, units):
        return evaluate(part, units, pair, source)

    result = analyze(rows, works)
    if allocation is not None:
        result["allocation"] = _compare(rows, works, pair, result, analyze)
    return result


def _panels(rows, observed):
    """Keep original work positions even when an entire panel drops out."""
    names = rows.rater.to_numpy()
    scores = rows.score.to_numpy() if observed else None
    for index, group in enumerate(rows.groupby("work", sort=False).indices.values()):
        if scores is not None:
            group = group[np.isfinite(scores[group])]
        if len(group) < 2:
            continue
        marks = None if scores is None else scores[group]
        if marks is not None and (marks == marks[0]).all():
            continue
        yield index, names[group], marks


def _components(works, indices, *, with_scale=False):
    # An affine change of either feature preserves the two slope questions.
    x = works[["_between", "within"]].to_numpy(dtype=float)[indices]
    span = np.zeros(2)
    if len(x):
        # Subtract before dividing: rounding a large common offset can create
        # an extra singular direction even for exactly proportional columns.
        with np.errstate(over="ignore", invalid="ignore"):
            x -= x[0]
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite feature range. Rescale the feature and prompt means.")
        span = np.max(np.abs(x), axis=0)
        x = np.divide(x, span, out=np.zeros_like(x), where=span > 8 * np.finfo(float).eps * span.max())
    return (x, span) if with_scale else x


def _pair_matrix(x, left, right, size):
    # Eliminate the unrestricted work location with same-work rater differences.
    values = np.column_stack([np.ones(len(x)), x])
    columns = np.column_stack([left, right])[:, :, None] * 3 + np.arange(3)
    return sparse.csr_matrix((np.hstack([values, -values]).ravel(), columns.ravel(),
                              np.arange(len(x) + 1) * 6), shape=(len(x), size * 3))


def _targets(pair, raters):
    targets = np.zeros((2, 3 * len(raters)))
    for sign, name in zip((1., -1.), pair):
        targets[:, 3 * raters[name] + 1:3 * raters[name] + 3] = sign * np.eye(2)
    return targets


def _connected(edges, pair, omitted):
    graph = defaultdict(set)
    for (a, b), prompts in edges.items():
        if len(prompts) > 1 or omitted not in prompts:
            graph[a].add(b)
            graph[b].add(a)
    seen = {pair[0]}
    todo = list(seen)
    while todo:
        for other in graph[todo.pop()] - seen:
            if other == pair[1]:
                return True
            todo.append(other)
            seen.add(other)
    return False


def _audit(rows, works, pair, scope, prompts, links, contrasts, deletions):
    raters = {name: i for i, name in enumerate(sorted(rows.rater.unique()))}
    prompt_ids = works.prompt.to_numpy()
    edges = defaultdict(Counter)
    assigned = defaultdict(set)
    left, right, indices = [], [], []
    for index, panel, marks in _panels(rows, scope == "discordant"):
        key = prompt_ids[index]
        for name in panel:
            assigned[name].add(key)
        for i, j in combinations(range(len(panel)), 2):
            if marks is None or marks[i] != marks[j]:
                edges[panel[i], panel[j]][key] += 1
        # Retain a spanning tree of actual comparisons for rank. When a rater
        # ties the first, link them to a rater with a different mark instead.
        pivot = 0 if marks is None else np.flatnonzero(marks != marks[0])[0]
        for i in range(1, len(panel)):
            anchor = pivot if marks is not None and marks[i] == marks[0] else 0
            indices.append(index)
            left.append(raters[panel[anchor]])
            right.append(raters[panel[i]])
    for (a, b), counts in sorted(edges.items()):
        links.append(dict(scope=scope, rater_1=a, rater_2=b, works=sum(counts.values()),
                          prompts=len(counts)))
    shared = assigned[pair[0]] & assigned[pair[1]]
    direct = edges.get(tuple(sorted(pair)), Counter())
    indices, left, right = (np.asarray(a, dtype=int) for a in (indices, left, right))
    by_prompt = prompt_ids[indices]
    targets = _targets(pair, raters)

    def evaluate(omitted):
        keep = by_prompt != omitted
        common = len(shared) - int(omitted in shared)
        n_direct = sum(direct.values()) - direct[omitted]
        connected = _connected(edges, pair, omitted)
        if connected:
            x = _components(works, indices[keep])
            space = RowSpace(_pair_matrix(x, left[keep], right[keep], len(raters)))
        for target, weight in zip(("between", "within"), targets):
            estimable = _slope_estimable(space, weight) if connected else False
            if not keep.any():
                status = "no_comparisons"
            elif not connected:
                status = "disconnected"
            elif estimable is None:
                status = "not_evaluated"
            elif not estimable:
                status = "not_estimable"
            elif target == "between" and not common:
                status = "no_common_prompt"
            else:
                status = "supported"
            yield dict(scope=scope, target=target, direct_works=n_direct, common_prompts=common,
                       link="direct" if n_direct else "indirect" if connected else "none",
                       estimable=estimable, status=status)

    checks = [dict(omitted_prompt=p, **result) for p in prompts for result in evaluate(p)]
    deletions.extend(checks)
    for result in evaluate(None):
        subset = [d for d in checks if d["target"] == result["target"]]
        critical = tuple(d["omitted_prompt"] for d in subset
                         if result["estimable"] and d["estimable"] is False)
        stable = result["status"] == "supported" and all(d["status"] == "supported" for d in subset)
        contrasts.append(dict(**result, critical_prompts=critical, all_deletions_supported=stable))


def check_prompt_contrast(
    data: pd.DataFrame, *, work: str, prompt: str, rater: str, feature: str,
    difference: tuple[str, str] | list[str], prompt_mean: str | None = None,
    score: str | None = None, allocation: PromptAllocation | None = None,
) -> PromptContrastCheck:
    """Check support for between- and within-prompt changes in rater severity.

    Supply one row per planned work and rater. Work IDs must be globally unique
    across prompts. Each work has one scalar feature. A supplied prompt mean
    must be constant within each prompt. Otherwise average distinct planned
    works, including those without marks. Keep these means fixed for both scopes.

    The model gives each rater an intercept and separate slopes on the prompt
    mean and the work deviation. Check the first rater's slope minus the second
    rater's for each component, including after omitting each prompt. With
    score supplied, also check pairs with two observed unequal marks.

    The returned tables describe design support only. They do not qualify
    estimates, intervals, latent prompt means or generalization to new prompts.
    Optional allocation maps randomized and recording_guaranteed to boolean
    work-level columns and missing_reason to a per-assignment column. The
    additional allocation tables repeat the checks by flag combination and
    with and without works assigned to both target raters. Keep means fixed.
    See the library guide for status codes and interpretation.
    """
    return _run(data, work, prompt, rater, feature, prompt_mean, score, difference, allocation,
                _design_check)


def _design_check(rows, works, pair, source):
    groups = works.groupby("prompt")
    summary = groups.agg(works=("work", "size"), mean=("mean", "first"))
    sizes = rows.groupby("work").size()
    summary["shared_works"] = works.work.map(sizes).ge(2).groupby(works.prompt).sum()
    for name, label in zip(pair, ("first_works", "second_works")):
        summary[label] = rows.rater.eq(name).groupby(rows.prompt).sum()
    both = rows.rater.isin(pair).groupby(rows.work).sum().eq(2)
    summary["direct_works"] = works.work.map(both).groupby(works.prompt).sum()
    scopes = ["planned"]
    if "score" in rows:
        marks = rows.groupby("work")["score"]
        summary["scored_by_two_or_more"] = works.work.map(marks.count()).ge(2).groupby(works.prompt).sum()
        summary["discordant_works"] = works.work.map(marks.nunique()).ge(2).groupby(works.prompt).sum()
        scopes.append("discordant")
    links, contrasts, deletions = [], [], []
    for scope in scopes:
        _audit(rows, works, pair, scope, summary.index, links, contrasts, deletions)
    return PromptContrastCheck(
        difference=pair, mean_source=source,
        prompts=summary.reset_index(),
        links=pd.DataFrame(links, columns=["scope", "rater_1", "rater_2", "works", "prompts"]),
        contrasts=pd.DataFrame(contrasts), deletions=pd.DataFrame(deletions),
    )


_Steps = Literal["common", "rater", "rater_feature"]


class PromptSeparationCheck(TypedDict):
    """Joint separation, per-target checks and the disposition of each planned work."""

    difference: tuple[str, str]
    mean_source: str
    separation: str
    common_prompts: int
    contrasts: pd.DataFrame
    works: pd.DataFrame
    steps: NotRequired[Literal["rater", "rater_feature"]]
    rating_min: NotRequired[int]
    rating_max: NotRequired[int]
    allocation: NotRequired[PromptAllocationCheck]


def _paired_works(rows, works, steps):
    if rows.groupby("work").size().max() > 2:
        raise ValueError("Supply at most two planned raters per work for the conditional likelihood")
    pairs = works[["work", "prompt", "mean", "within", "rater"]].rename(
        columns={"rater": "rater_1"}).copy()
    second = rows[rows.duplicated("work")].set_index("work")
    pairs["rater_2"] = works.work.map(second.rater)
    other = works.work.map(second.score)
    pairs["gap"] = other - works.score
    if steps != "common":
        pairs["low"] = np.minimum(works.score, other)
        pairs["high"] = np.maximum(works.score, other)
    pairs["status"] = np.select(
        [pairs.rater_2.isna(), pairs.gap.isna(), pairs.gap.eq(0)],
        ["unpaired", "missing", "tie"], default="undetermined")
    return pairs


def _step_design(linked, left, right, bounds=None):
    """Cumulative rater-step contrasts per unit of absolute score difference."""
    # Stable step offsets can use observed endpoints. For varying steps
    # the same choice would redefine the slope in every observed subset.
    low, high = linked.low.to_numpy(), linked.high.to_numpy()
    levels, codes = np.unique(np.r_[low, high], return_inverse=True)
    lo, hi = np.split(codes, 2)
    endpoints = np.column_stack([hi, lo, hi, lo])
    if bounds is None:
        interior = (endpoints > 0) & (endpoints < len(levels) - 1)
    else:
        interior = (levels[endpoints] > bounds[0]) & (levels[endpoints] < bounds[1])
    # Keep both possible assignments of each unordered pair. Compress
    # unused rater-by-code columns without expanding gaps into unit steps.
    who = np.column_stack([left, left, right, right])
    keys = who[interior] * len(levels) + endpoints[interior]
    columns, index = np.unique(keys, return_inverse=True)
    weight = np.array([1., -1., -1., 1.]) / (high - low)[:, None]
    return sparse.csr_matrix((weight[interior], (np.nonzero(interior)[0], index)),
                             shape=(len(linked), len(columns)))


def _rubric(rows, steps, rating_min, rating_max):
    if not isinstance(steps, str) or steps not in ("common", "rater", "rater_feature"):
        raise ValueError('steps must be "common", "rater" or "rater_feature"')
    if steps != "rater_feature" and rating_min is None and rating_max is None:
        return None
    if not (_is_int(rating_min) and _is_int(rating_max) and rating_min < rating_max):
        raise ValueError("Specify both integer rubric endpoints with rating_min < rating_max")
    bounds = int(rating_min), int(rating_max)
    if max(map(abs, bounds)) >= 2**53:
        raise ValueError("Use rubric endpoints strictly between -2**53 and 2**53")
    if not rows.score.dropna().between(*bounds).all():
        raise ValueError("Observed scores fall outside the supplied rating range")
    return bounds


def _step_diagnostic(common, linked, left, right, x, targets, spans, steps, bounds):
    """Extend the same conditional likelihood and locate the first loss of rank."""
    extra = _step_design(linked, left, right, bounds if steps == "rater_feature" else None)
    stable = sparse.hstack([common, extra], format="csr")
    design = stable
    if steps == "rater_feature":
        design = sparse.hstack([stable, extra.multiply(x[:, :1]), extra.multiply(x[:, 1:])],
                               format="csr")
    targets = np.pad(targets, ((0, 0), (0, design.shape[1] - common.shape[1])))
    result = _diagnose(design, linked.gap.to_numpy(), targets, spans)
    if any(row["status"] == "not_estimable" for row in result.targets):
        base = RowSpace(common)
        fixed = RowSpace(stable) if steps == "rater_feature" else None
        for row, target in zip(result.targets, targets):
            if row["status"] != "not_estimable":
                continue
            if fixed is not None and _slope_estimable(fixed, target[:stable.shape[1]]):
                row["status"] = "step_feature_confounded"
            elif _slope_estimable(base, target[:common.shape[1]]):
                row["status"] = "step_confounded"
    return result, targets


def check_prompt_separation(
    data: pd.DataFrame, *, work: str, prompt: str, rater: str, feature: str,
    difference: tuple[str, str] | list[str], score: str, prompt_mean: str | None = None,
    allocation: PromptAllocation | None = None, steps: _Steps = "common",
    rating_min: int | None = None, rating_max: int | None = None,
) -> PromptSeparationCheck:
    """Check finite slope contrasts for paired ratings on a shared scale.

    Use the same assignment rows and feature definitions as check_prompt_contrast.
    Supply integer marks or missing values and at most two raters per work.
    The conditional likelihood uses the order of the two marks given the
    unordered pair. Each work contributes at most once. Use steps="rater"
    to allow stable rater-specific category steps. A step_confounded
    contrast loses identification under this more general model.
    For steps="rater_feature", declare rating_min and rating_max. This
    allows step deviations centered over the rubric to depend on both
    feature components. A new loss of identification at this stage gives
    step_feature_confounded.

    The joint separation class and each slope's status are distinct. A
    finite_limit is invariant to separation in the limiting conditional
    model, even though a joint finite MLE does not exist. Direction refers
    to possible movement along separating rays for the requested first
    minus second rater. No point estimate or confidence interval is returned.
    Use allocation as in check_prompt_contrast for separate subset checks.
    """
    if score is None:
        raise ValueError("Supply a score column for the conditional likelihood")
    return _run(data, work, prompt, rater, feature, prompt_mean, score, difference, allocation,
                lambda *args: _paired_analysis(*args, steps=steps, rating_min=rating_min,
                                               rating_max=rating_max)[0])


def _paired_analysis(rows, works, pair, source, *, steps="common", rating_min=None, rating_max=None):
    bounds = _rubric(rows, steps, rating_min, rating_max)
    pairs = _paired_works(rows, works, steps)
    use = pairs.status.eq("undetermined")
    linked = pairs.loc[use]
    raters = {name: i for i, name in enumerate(sorted(rows.rater.unique()))}
    left = linked.rater_1.map(raters).to_numpy(dtype=int)
    right = linked.rater_2.map(raters).to_numpy(dtype=int)
    x, scale = _components(works, np.flatnonzero(use), with_scale=True)
    design = _pair_matrix(x, left, right, len(raters))
    spans = np.ptp(x, axis=0) if len(x) else np.zeros(2)
    targets = _targets(pair, raters)
    if steps == "common":
        result = _diagnose(design, linked.gap.to_numpy(), targets, spans)
    else:
        result, targets = _step_diagnostic(design, linked, left, right, x, targets,
                                           spans, steps, bounds)
    edges = defaultdict(set)
    prompts = defaultdict(set)
    for a, b, p in zip(linked.rater_1, linked.rater_2, linked.prompt):
        edges[a, b].add(p)
        prompts[a].add(p)
        prompts[b].add(p)
    shared = len(prompts[pair[0]] & prompts[pair[1]])
    if len(linked) and not _connected(edges, pair, None):
        for target in result.targets:
            target.update(estimable=False, status="disconnected")
    between = result.targets[0]
    if not shared and between["status"] in ("finite", "finite_limit"):
        between["status"] = "no_common_prompt"
    if result.retained is not None:
        pairs.loc[use, "status"] = np.where(result.retained, "retained", "separated")
    check = PromptSeparationCheck(
        difference=pair, mean_source=source,
        separation=result.separation, common_prompts=shared, contrasts=pd.DataFrame(result.targets),
        works=pairs,
    )
    if steps != "common":
        check["steps"] = steps
    if bounds is not None:
        check["rating_min"], check["rating_max"] = bounds
    # Keep the normalization with the fit. Only an ordinary finite target
    # may be converted back to feature units by the public estimator.
    scaled_slopes = {}
    for row, target, unit in zip(result.targets, targets, scale):
        if row["status"] == "finite":
            scaled_slopes[row["target"]] = (target @ result.fit.beta, unit)
    return check, scaled_slopes


class PromptContrastEstimate(TypedDict):
    """Requested changes, the supporting paired analysis and the scope of the means."""

    feature: str
    mean_scope: str
    held_out_works: tuple[str, ...]
    diagnostic: PromptSeparationCheck
    support: pd.DataFrame
    changes: pd.DataFrame
    allocation: NotRequired[PromptAllocationCheck]


def _training_works(data, work, holdout, roles):
    if holdout is None:
        return data, (), None
    if (not isinstance(data, pd.DataFrame) or not data.columns.is_unique
            or not isinstance(holdout, str) or holdout not in data or holdout in roles
            or not isinstance(work, str) or work not in data or data[work].isna().any()
            or not pd.api.types.is_bool_dtype(data[holdout]) or data[holdout].isna().any()):
        raise ValueError("Supply work IDs and a distinct boolean holdout column without missing values")
    ids = normalized_rating_ids(data[work])
    omit = data[holdout].to_numpy(dtype=bool)
    held = set(ids[omit])
    if "" in held or held.intersection(ids[~omit]) or omit.all():
        raise ValueError("Use one holdout flag per nonblank work ID and retain training works")
    return data.loc[~omit], tuple(sorted(held)), np.flatnonzero(~omit)


def _endpoints(values, label):
    if not isinstance(values, (tuple, list)) or len(values) != 2:
        raise ValueError(f"{label} requires two endpoints")
    start, end = (_finite(v, label) for v in values)
    if start == end:
        raise ValueError(f"{label} requires distinct endpoints")
    return start, end


def _support(linked, pair):
    rows = []
    for name in pair:
        part = linked[linked.rater_1.eq(name) | linked.rater_2.eq(name)]
        rows.append(dict(rater=name, works=len(part), prompts=part.prompt.nunique(),
                         between_min=part["mean"].min(), between_max=part["mean"].max(),
                         within_min=part.within.min(), within_max=part.within.max()))
    return pd.DataFrame(rows)


def estimate_prompt_contrast(
    data: pd.DataFrame, *, work: str, prompt: str, rater: str, feature: str,
    difference: tuple[str, str] | list[str], score: str, prompt_mean: str | None = None,
    between: tuple[float, float] | list[float] | None = None,
    within: tuple[float, float] | list[float] | None = None, holdout: str | None = None,
    allocation: PromptAllocation | None = None, steps: _Steps = "common",
    rating_min: int | None = None, rating_max: int | None = None,
) -> PromptContrastEstimate:
    """Estimate changes in first-minus-second rater severity in logits.

    Use the assumptions and assignment rows of check_prompt_separation.
    Specify (start, end) for the prompt mean, the deviation from that mean,
    or both. Vary one component at a time. Positive change means the first
    rater becomes relatively stricter. The order likelihood conditions out
    work quality, so this procedure cannot estimate a latent regression.

    A true boolean holdout flag excludes the entire work before both
    averaging and fitting. The origin of supplied means cannot be verified.
    Only ordinary finite solutions with both endpoints in each requested
    rater's discordant range yield slopes and changes. This marginal check
    does not guarantee joint support. See diagnostic for both slope checks
    and all training works. No standard errors or intervals are returned.

    Use allocation as in check_prompt_contrast for changes by assignment
    and recording conditions. Each subset uses the same training means
    and requested endpoints, with its own support and finite-solution checks.
    Use steps="rater" to adjust for feature-invariant differences in
    category steps in every subset. Only changes in severity are reported.
    With steps="rater_feature", specify the full rubric via rating_min
    and rating_max. Severity is the mean over all rubric transitions
    while centered step deviations can vary linearly with both components.
    """
    requests = {key: _endpoints(values, key)
                for key, values in (("between", between), ("within", within)) if values is not None}
    if not requests:
        raise ValueError("Specify between or within endpoints")
    if score is None:
        raise ValueError("Supply a score column for the conditional likelihood")
    roles = (work, prompt, rater, feature, score, prompt_mean)
    train, held, positions = _training_works(data, work, holdout, roles)
    scope = "all_planned" if holdout is None else "training_only"
    if prompt_mean is not None:
        scope = "supplied_unverified"

    def estimate(rows, works, pair, source):
        check, scaled_slopes = _paired_analysis(rows, works, pair, source, steps=steps,
                                                rating_min=rating_min, rating_max=rating_max)
        support, changes = _changes(check, scaled_slopes, requests)
        return PromptContrastEstimate(feature=feature, mean_scope=scope, held_out_works=held,
                                      diagnostic=check, support=support, changes=changes)

    return _run(train, work, prompt, rater, feature, prompt_mean, score, difference, allocation,
                estimate, holdout=holdout, positions=positions)


def _changes(check, scaled_slopes, requests):
    works = check["works"]
    linked = works[works.gap.notna() & works.gap.ne(0)]
    support = _support(linked, check["difference"])
    statuses = check["contrasts"].set_index("target").status
    changes = []
    for key, (start, end) in requests.items():
        low, high = support[key + "_min"], support[key + "_max"]
        inside = bool((low <= min(start, end)).all() and (high >= max(start, end)).all())
        status = statuses[key]
        slope = change = np.nan
        if status == "finite":
            if not inside:
                status = "outside_range"
            else:
                coefficient, unit = scaled_slopes[key]
                try:
                    with np.errstate(over="raise", invalid="raise", divide="raise", under="raise"):
                        slope = coefficient / unit
                        change = slope * np.subtract(end, start)
                except FloatingPointError:
                    status = "numerical_failure"
                    slope = change = np.nan
        changes.append(dict(target=key, start=start, end=end, in_range=inside,
                            status=status, slope=slope, change_logit=change))
    return support, pd.DataFrame(changes)
