"""Severity intervals for paired ratings."""
from dataclasses import dataclass
import math
from numbers import Real
from typing import Literal
from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

from ._rubric import Selection, _score, encode, selection_rule


@dataclass(frozen=True)
class PairedInterval:
    """One severity contrast in logits. Complete and discordant count direct pairs."""
    difference: tuple[str, str]
    level: float
    retention_ratio: float
    works: int
    complete: int
    discordant: int
    estimate: float | None
    lower: float | None
    upper: float | None
    additional_raters: tuple[str, ...] = ()
    linked_works: int | None = None
    support_size: int | None = None
    cluster: str | None = None
    clusters: int | None = None
    informative_clusters: int | None = None
    method: Literal["conditional", "marginal"] = "conditional"

    hold_reason: str | None = None
    rating_levels: tuple[float, ...] = ()

    @property
    def status(self) -> str:
        if self.hold_reason:
            return self.hold_reason
        if self.additional_raters:
            if not self.linked_works:
                return "disconnected"
            if self.support_size == 1:
                return "fixed_total"
        elif self.complete == 0:
            return "no_complete_pairs"
        elif self.discordant == 0:
            return "all_tied"
        elif self.method == "marginal" and self.lower is None:
            return "incompatible"
        if self.lower == -math.inf or self.upper == math.inf:
            return "unbounded"
        return "bounded"

    def __str__(self) -> str:
        a, b = self.difference
        label = f"{a} − {b} severity (logits)"
        support = f"{self.complete}/{self.works} complete pairs, {self.discordant} unequal."
        if self.hold_reason:
            return (f"{label} · Withheld ({self.hold_reason}). {support} "
                    "Review assignment and losses on the full roster before interpreting the difference.")
        if self.cluster is not None:
            support += f" {self.informative_clusters}/{self.clusters} clusters with unequal pairs ({self.cluster})."
        if self.additional_raters:
            if self.status == "disconnected":
                return f"{label} · Interval unavailable. No connection through unequal scores."
            support = f"{self.linked_works} linked works, {self.complete} direct pairs."
            if self.status == "fixed_total":
                return (f"{label} · Interval unavailable. Holding other rater totals fixed "
                        f"leaves no variation.\n{support}")
        if self.status == "incompatible":
            return f"{label} · No common difference satisfies both limits.\n{support}"
        if self.lower is None:
            reason = "No complete pairs." if not self.complete else "All complete pairs are tied."
            return f"{label} · Interval unavailable. {reason}\n{support}"
        def fmt(x):
            if math.isinf(x):
                return "∞" if x > 0 else "−∞"
            return f"{x:.3f}" if abs(x) >= .0005 or x == 0 else f"{x:.3g}"
        point = "" if self.estimate is None else f" = {self.estimate:.3f}"
        brackets = ("(" if self.lower == -math.inf else "[", ")" if self.upper == math.inf else "]")
        percent = np.format_float_positional(100*self.level, trim="-")
        limits = f"{percent}% interval {brackets[0]}{fmt(self.lower)}, {fmt(self.upper)}{brackets[1]}"
        if self.additional_raters:
            note = "Assumes equal retention across score assignments."
        elif self.method == "marginal":
            ratio = np.format_float_positional(self.retention_ratio, trim="-")
            note = f"Marginal sensitivity analysis, retention ratio bound {ratio}."
        elif self.cluster is not None:
            note = "Assumes the direction of disagreement does not affect retention."
        elif self.retention_ratio > 1:
            note = f"Retention ratio bound {np.format_float_positional(self.retention_ratio, trim='-')}."
        else:
            note = "Assumes equal retention when the scores are exchanged."
        return f"{label}{point} · {limits}\n{support} {note}".rstrip()

    def __repr__(self) -> str:
        return str(self)


def _estimate(gaps, target, total, ratio, bound):
    estimate = None
    if ratio == 1 and 0 < target < total:
        d = np.asarray(gaps, dtype=float)
        estimate = 0. if 2*target == total else float(
            brentq(lambda delta: d @ expit(delta*d)-target, -bound, bound, xtol=1e-13))
    return estimate


def _limits(gaps, target, level, ratio, groups=None):
    """Invert inclusive tails in the finite support, without normal approximation."""
    total = sum(gaps)
    if total > 4096:
        raise ValueError("Exact calculation supports a sum of absolute score gaps up to 4096")
    if not total:
        return None, None, None
    shift = math.log(ratio)
    tail = (1-level)/2
    # At the negative bracket E[T]/t is below tail for t >= 1.
    bound = shift + math.log(total/tail) + 2
    if groups is not None and len(groups) < len(gaps):
        from . import _clustered
        estimate = _estimate(gaps, target, total, ratio, bound)
        return estimate, *_clustered.limits(groups, target, level, bound)

    # Log coefficients of the polynomial product (1 + ratio * x**gap).
    # The index is the sum of gaps where A gives the lower rating.
    log_weights = np.array([0.])
    for d in gaps:
        out = np.full(log_weights.size+d, -np.inf)
        out[:-d] = log_weights
        out[d:] = np.logaddexp(out[d:], log_weights+shift)
        log_weights = out
    support = np.flatnonzero(np.isfinite(log_weights))
    weights = log_weights[support]
    log_odds = math.log(tail)-math.log1p(-tail)

    def lower(t):
        if t == 0:
            return -math.inf
        cut = np.searchsorted(support, t)
        def equation(delta):
            w = weights + delta*support
            return np.logaddexp.reduce(w[cut:])-np.logaddexp.reduce(w[:cut])-log_odds
        return float(brentq(equation, -bound, bound, xtol=1e-13))

    estimate = _estimate(gaps, target, total, ratio, bound)
    # Reverse both orientations for the upper endpoint, including the shift.
    return estimate, lower(target), -lower(total-target)


def _number(value, name):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not -float(np.finfo(float).max) <= value <= float(np.finfo(float).max)):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _panel(data, work, difference, additional, level):
    from . import _linked

    rows = []
    complete = discordant = 0
    # Assign indices 0 and 1 to the requested pair, including when they
    # never score a work together. Preserve the input labels in the result.
    columns = [*difference, *sorted(additional)]
    for values in data[columns].itertuples(index=False, name=None):
        scores = tuple(map(_score, values))
        if scores[0] is not None and scores[1] is not None:
            complete += 1
            discordant += int(scores[0] != scores[1])
        labels = tuple(i for i,s in enumerate(scores) if s is not None)
        if len(labels) < 2:
            continue
        minimum = min(scores[i] for i in labels)
        shifted = tuple(scores[i]-minimum for i in labels)
        if any(shifted):
            rows.append((labels, shifted))
    linked = _linked._component(rows)
    counts = {}
    estimate = lower = upper = None
    if linked:
        target, counts = _linked.distribution(linked)
        estimate, lower, upper = _linked.limits(target, counts, level)
    return PairedInterval(tuple(difference), level, 1., len(data), complete, discordant,
                          estimate, lower, upper, tuple(additional), len(linked), len(counts))


def _cluster_ids(ids):
    """Reject ambiguous spellings that could split or merge independent units."""
    if ids.isna().any():
        raise ValueError("Each work needs a nonmissing cluster ID")
    labels = {}
    codes = {}
    result = []
    for value in ids:
        label = str(value).strip()
        if not label or not pd.api.types.is_scalar(value):
            raise ValueError("Use nonblank scalar cluster IDs")
        code = codes.setdefault(value, len(codes))
        if labels.setdefault(label, code) != code or len(labels) != len(codes):
            raise ValueError("Use consistent cluster IDs without ambiguous labels")
        result.append(code)
    return result, len(codes)


def paired_rater_interval(data: pd.DataFrame, *, work: str, difference: tuple[str, str] | list[str],
                          rating_levels: Sequence[float] | None = None,
                          missing_codes: float | Sequence[float] | None = None,
                          selection: Selection | None = None,
                          level: float = .95, retention_ratio: float = 1.,
                          additional_raters: tuple[str, ...] | list[str] = (),
                          cluster: str | None = None,
                          method: Literal["conditional", "marginal"] = "conditional") -> PairedInterval:
    """Compare two raters on works with common rating-scale steps.

    Supply one row per work and two integer score columns in subtraction order.
    Higher scores indicate better work. Positive severity means the first rater
    scores more strictly. Incomplete rows and ties contribute no signs.

    Declare all ordered rating_levels for decimal or skipped stages and
    missing_codes for nonresponse. For incomplete pairs, selection="planned"
    affirms exchange-symmetric assignment and retention. For score-dependent
    retention use selection="score" and a justified sensitivity bound.
    Unknown selection and fixed score quotas do not justify ordinary limits.

    The ratio bounds the probability of retaining both scores relative to the
    probability under the exchanged scores, in either direction. A bound of
    one assumes exchange-symmetric retention. Larger bounds give sensitivity
    limits only. Without cluster, selection must be independent across works
    conditional on the scores and work characteristics.

    By default works are independent. For repeated works, name an independent
    unit in cluster. This allows dependence within units given all retained
    unordered pairs and missingness in the unit. Each conditional probability
    of A scoring lower must still be expit(severity difference times gap).
    This default conditional method requires retention_ratio=1 with cluster.

    With method="marginal", supply cluster and one row per planned work,
    including fully missing rows. The ratio then applies separately to each
    work, allowing dependent omissions within a cluster. Only sensitivity
    limits are returned. Error control is over repetitions of the full
    roster. See the guide for assumptions and return conditions.

    With additional_raters, condition jointly on each work's unordered
    observed scores and the additional raters' totals. This allows indirect
    connections and requires exchange-symmetric retention (ratio one).
    A partially scored work can contribute if it has two unequal ratings.
    """
    if (not isinstance(difference, (tuple, list)) or len(difference) != 2
            or not all(isinstance(x, str) and x.strip() for x in (work, *difference))
            or len({work, *difference}) != 3):
        raise ValueError("Specify a work ID column and two distinct rater columns in difference")
    if (not isinstance(additional_raters, (list, tuple))
            or not all(isinstance(x, str) and x.strip() for x in additional_raters)
            or len({work, *difference, *additional_raters}) != 3+len(additional_raters)):
        raise ValueError("Use a list or tuple of distinct additional rater columns")
    if (not isinstance(data, pd.DataFrame) or data.empty or isinstance(data.columns, pd.MultiIndex)
            or not data.columns.is_unique
            or not all(c in data for c in (work, *difference, *additional_raters))):
        raise ValueError("Supply a nonempty table with unique column names and the requested columns")
    level = _number(level, "level")
    ratio = _number(retention_ratio, "retention_ratio")
    if not 0 < level < 1 or ratio < 1:
        raise ValueError("Use 0 < level < 1 and retention_ratio >= 1")
    ids = data[work]
    labels = ids.map(lambda value: str(value).strip())
    if (ids.isna().any() or labels.eq("").any() or labels.duplicated().any()
            or ids.duplicated().any()):
        raise ValueError("Each work needs a unique, nonmissing ID")
    if not isinstance(method, str) or method not in ("conditional", "marginal"):
        raise ValueError("Use method='conditional' or method='marginal'")
    marginal = method == "marginal"
    if marginal and cluster is None:
        raise ValueError("method='marginal' requires a cluster column and all planned works")
    codes = count = None
    if cluster is not None:
        if (not isinstance(cluster, str) or not cluster.strip() or cluster not in data
                or cluster in (work, *difference)):
            raise ValueError("Specify a separate cluster ID column")
        if additional_raters:
            raise ValueError("cluster requires two raters")
        if ratio != 1 and not marginal:
            raise ValueError("For cluster with selective retention use method='marginal' "
                             "and include all planned works")
        codes, count = _cluster_ids(data[cluster])
    audit = data.attrs.get("mfrmpy_selection")
    data, scale = encode(data, (*difference, *additional_raters), rating_levels, missing_codes, infer=True)
    levels = scale["rating_levels"]
    if additional_raters:
        if ratio != 1:
            raise ValueError("Additional raters require retention_ratio=1 and symmetric retention")
        from dataclasses import replace
        hold = selection_rule(selection, False, audit=audit)
        if hold:
            direct = data[list(difference)].dropna()
            return PairedInterval(tuple(difference), level, ratio, len(data), len(direct),
                                  int(direct.iloc[:, 0].ne(direct.iloc[:, 1]).sum()),
                                  None, None, None, tuple(additional_raters), hold_reason=hold, rating_levels=levels)
        return replace(_panel(data, work, difference, additional_raters, level), rating_levels=levels)
    gaps = []
    target = complete = 0
    left, right = difference
    groups = {}
    for i, (a, b) in enumerate(zip(data[left], data[right], strict=True)):
        x, y = _score(a), _score(b)
        if x is not None and y is not None:
            complete += 1
            if x != y:
                gap = abs(x-y)
                gaps.append(gap)
                if codes is not None:
                    groups.setdefault(codes[i], []).append(y-x if marginal else gap)
                target += max(0, y-x)
    hold = selection_rule(selection, complete < len(data) and bool(gaps), ratio, audit)
    if not hold and ratio < data.attrs.get("mfrmpy_ratio", 1.):
        hold = "insufficient_retention_bound"
    if hold:
        estimate = lo = hi = None
    elif marginal and groups:
        from . import _marginal
        if sum(gaps) > 4096:
            raise ValueError("Calculation supports a sum of absolute score gaps up to 4096")
        estimate = None
        lo, hi = _marginal.limits(groups, codes, level, ratio)
    else:
        blocks = list(groups.values()) if codes is not None else None
        estimate, lo, hi = _limits(sorted(gaps), target, level, ratio, blocks)
    return PairedInterval((left, right), level, ratio, len(data), complete, len(gaps),
                          estimate, lo, hi, cluster=cluster, clusters=count,
                          informative_clusters=len(groups) if codes is not None else None,
                          method=method, hold_reason=hold, rating_levels=levels)
