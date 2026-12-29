"""Finite-sample allowances for external evidence on a one-task comparison."""
import math
from typing import Literal, NotRequired, TypedDict

import numpy as np
import pandas as pd
from scipy.special import gammaincinv, kl_div

from ._core._selection import numeric_id_issue
from ._core.presentation_order import schedule_ids
from ._double import _columns, _confidence, _ids, _pair
from ._paired import _number


class _ExternalVariance(TypedDict):
    source: str
    data: pd.DataFrame
    work: str
    group: str
    groups: tuple[str, str]
    value: str
    method: Literal["normal", "bounded"]
    assume_transportable: Literal[True]
    bounds: NotRequired[tuple[float, float]]
    allowance: NotRequired[float]
    min_slope: NotRequired[float]


class _TaskCalibration(TypedDict):
    source: str
    level: float
    difficulty: tuple[float, float]
    step: tuple[float, float]


def _upper(variance, n, alpha, width=None):
    """One-sided upper limit on the variance of independent observations."""
    if width is None:
        return variance*(n-1)/(2*gammaincinv((n-1)/2, alpha))
    # S^2 is the average over random matchings of mean squared pair
    # differences / 2. By Jensen its lower tail obeys the same Chernoff
    # bound as floor(n/2) independent bounded pairs. Var <= width^2/4.
    scale = width**2/2
    q = np.minimum(variance/scale, 0.5)
    left, right = q, np.full_like(q, .5)
    cutoff = -math.log(alpha)/(n//2)
    for _ in range(50):
        mid = (left+right)/2
        inside = kl_div(q, mid)+kl_div(1-q, 1-mid) <= cutoff
        left, right = np.where(inside, mid, left), np.where(inside, right, mid)
    return (right+1e-14)*scale


def _source(request):
    name = request.get("source")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Give a nonblank external calibration source")
    return name.strip()


def _variance(request, alpha, names, receiving):
    required = {"source", "data", "work", "group", "groups", "value", "method", "assume_transportable"}
    method = request.get("method")
    if method == "bounded":
        required.add("bounds")
    if (method not in ("normal", "bounded") or request.get("assume_transportable") is not True
            or set(request)-{"allowance", "min_slope"} != required):
        raise ValueError("Give external data, source, work, group, groups, value, method (normal or bounded "
                         "with bounds) and explicitly confirm assume_transportable=True")
    frame = request["data"]
    work, group, value = (request[k] for k in ("work", "group", "value"))
    _columns(frame, work, group, value)
    ids = _ids(frame, work)
    if receiving is not None:
        original, labels = receiving
        if (set(ids).intersection(labels) or numeric_id_issue(original, ids)
                or numeric_id_issue(frame[work], labels)):
            raise ValueError("External and main sampling IDs overlap or are ambiguous")
    groups = _pair(request["groups"])
    labels = schedule_ids(frame[group])
    if (not all(isinstance(x, str) and x.strip() == x and x for x in groups)
            or len(set(groups)) != 2 or set(labels) != set(groups)
            or names is not None and set(names) != set(groups)):
        raise ValueError("Match both external groups to the comparison")
    bounds = width = None
    if method == "bounded":
        bounds = tuple(_number(z, "external bound") for z in _pair(request["bounds"]))
        width = bounds[1]-bounds[0]
        if not 0 < width < 1.e150 or width**2/2 == 0:
            raise ValueError("Use increasing external measurement bounds in logits")
    slope = _number(request.get("min_slope", 1.), "min_slope")
    if not 0 < slope <= 1 or slope*slope == 0:
        raise ValueError("Use a justified external min_slope in (0, 1]")
    extra = _number(request.get("allowance", 0.), "allowance")
    if extra < 0:
        raise ValueError("Use a nonnegative allowance for variance drift")
    rows = {}
    order = names or groups
    for name in order:
        x = np.array([_number(z, "external measurement") for z in frame.loc[labels == name, value]])
        if len(x) < 2 or bounds and (x.min() < bounds[0] or x.max() > bounds[1]):
            raise ValueError("Use at least two external measurements per group within the declared bounds")
        v = float(np.var(x, ddof=1))
        if width is None and not v > 0:
            raise ValueError("Zero external variance. Review rounding or use justified measurement bounds")
        observed = float(_upper(v, len(x), alpha/2, width))
        upper = observed/(slope*slope) + extra
        if not np.isfinite(upper):
            raise ValueError("Nonfinite external variance limit")
        rows[name] = dict(n=len(x), variance=v, measurement_upper=observed, upper=upper)
    return dict(source=_source(request), method=method, groups=order, estimates=rows,
                bounds=bounds, min_slope=slope, allowance=extra, alpha_per_group=alpha/2, unit="squared logits")


def external(tasks, level, variance, region, *, names=None, receiving=None):
    """Reserve error probability before seeing the receiving ratings."""
    sample = isinstance(variance, dict)
    if not sample and region is None:
        return variance, {}
    if len(tasks) != 1:
        raise ValueError("External uncertainty currently requires one task")
    remaining = 1-level
    info = {}
    if region is not None:
        if not isinstance(region, dict) or set(region) != {"source", "level", "difficulty", "step"}:
            raise ValueError("Give simultaneous difficulty and step limits, source and level")
        confidence = _confidence(region["level"])
        remaining -= 1-confidence
        if remaining <= 0:
            raise ValueError("Reserve positive error probability for the main comparison")
        task = dict(source=_source(region), level=confidence)
        pad = 0.
        for key, center, factor in zip(("difficulty", "step"), tasks[0], (.5, .25)):
            a, b = (_number(z, key) for z in _pair(region[key]))
            if not -12 <= a <= center <= b <= 12:
                raise ValueError("Task calibration intervals must contain the specified values within [-12, 12]")
            task[key] = (a, b)
            # Derivatives of E[f] are covariances with -Y and I(Y=1).
            # For span(f)=1 the absolute slopes are at most 2/4 and 1/4.
            pad += factor*max(center-a, b-center)
        info.update(task_calibration=task, calibration_pad=min(1., pad))
    if sample:
        remaining /= 2
        audit = _variance(variance, remaining, names, receiving)
        info.update(variance_calibration=audit)
        variance = tuple(row["upper"] for row in audit["estimates"].values())
    sampling = 1-remaining
    if not 0 < sampling < 1:
        raise ValueError("Insufficient error probability for the main comparison")
    info.update(sampling_level=sampling)
    return variance, info
