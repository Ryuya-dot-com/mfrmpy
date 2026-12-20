"""Retrospective random-walk smoothing conditional on calibrated RSM works."""
from collections.abc import Mapping
from numbers import Real

import numpy as np
import pandas as pd
from scipy.special import log_softmax, logsumexp, softmax

TITLE = "Rater drift on calibrated works"
NOTE = ("Positive severity is stricter. Equal-tailed posterior credible intervals condition on "
        "fixed work locations, common steps, a zero-mean initial prior and Gaussian innovations. "
        "Smoothing uses later as well as earlier scores. PStricter is the posterior probability "
        "of a positive change since the preceding occasion. Missing occasions are model-based. "
        "These are pointwise estimates, not tests of drift.")


def _number(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError("Drift settings require finite numbers")
    return float(value)


def _label(value):
    if not isinstance(value, (str, Real)) or isinstance(value, bool) or not str(value).strip():
        raise ValueError("Rater, work and occasion labels must be nonblank strings or numbers")
    if not isinstance(value, str):
        _number(value)
    return str(value)


def _prepare(data, *, rater, work, occasion, score, occasions, calibrations, steps,
             innovation_sd, initial_sd=1., rating_min=1, level=.95):
    columns = [rater, work, occasion, score]
    if (not data.columns.is_unique or not all(isinstance(c, str) and c in data for c in columns)
            or len(set(columns)) != 4):
        raise ValueError("Select four distinct columns for rater, work, occasion and score")
    if not isinstance(occasions, (list, tuple)) or len(occasions) < 2:
        raise ValueError("Supply at least two ordered occasions")
    periods = list(map(_label, occasions))
    if len(set(periods)) != len(periods):
        raise ValueError("Supply unique ordered occasions")
    if not isinstance(calibrations, Mapping) or not calibrations:
        raise ValueError("Supply fixed work calibrations")
    locations = {_label(k): _number(v) for k, v in calibrations.items()}
    if len(locations) != len(calibrations):
        raise ValueError("Ambiguous work calibrations")
    if not isinstance(steps, (list, tuple, np.ndarray)) or not len(steps):
        raise ValueError("Supply at least one common step")
    steps = list(map(_number, steps))
    innovation_sd, initial_sd, level, minimum = map(_number, (innovation_sd, initial_sd, level, rating_min))
    if min(innovation_sd, initial_sd) <= 0 or not 0 < level < 1 or not minimum.is_integer():
        raise ValueError("Use positive SDs, a level between 0 and 1 and an integer rating_min")
    df = data.loc[data[score].notna(), columns].copy()
    if df.empty:
        raise ValueError("At least one observed rating is required")
    for col in columns[:3]:
        labels = df[col].astype(object).map(_label)
        if labels.nunique() != df[col].nunique():
            raise ValueError("Ambiguous rater, work or occasion labels")
        df[col] = labels
    if not df[work].isin(locations).all() or not df[occasion].isin(periods).all():
        raise ValueError("All observed ratings need a calibrated work and a declared occasion")
    if df.duplicated(columns[:3]).any():
        raise ValueError("Duplicate rater, work and occasion")
    values = df[score].astype(object).map(_number) - minimum
    if not values.isin(range(len(steps) + 1)).all():
        raise ValueError("Observed scores must be integers within the supplied rating scale")
    df[score] = values
    settings = dict(rater=rater, work=work, occasion=occasion, score=score, occasions=periods,
                    calibrations=locations, steps=steps, rating_min=int(minimum),
                    innovation_sd=innovation_sd, initial_sd=initial_sd, level=level)
    return df, settings


def _moments(grid, mass, level):
    mean = mass @ grid
    sd = np.sqrt(mass @ (grid - mean) ** 2)
    # Interpolate within each cell, including half the central cell on either side of zero.
    dx = grid[1] - grid[0]
    cdf = mass.cumsum()
    cdf /= cdf[-1]
    cut = np.array([(1 - level) / 2, (1 + level) / 2])
    if cut[1] == 1.:
        raise ValueError("The requested credible level is too close to 1")
    idx = np.searchsorted(cdf, cut)
    ends = grid[idx] + dx * (.5 - (cdf[idx] - cut) / mass[idx])
    return mean, sd, *ends


def _forward(panel, settings, radius, points):
    """One likelihood update per occasion, including empty prediction steps."""
    x = np.linspace(-radius, radius, points)
    transition = -.5 * ((x[:, None] - x) / settings["innovation_sd"]) ** 2
    step_sum = np.r_[0., np.cumsum(settings["steps"])]
    k = np.arange(len(step_sum))
    log_obs = np.zeros((len(panel), points))
    for i, scores in enumerate(panel):
        for work, score in scores.items():
            eta = settings["calibrations"][work] - x
            log_obs[i] += log_softmax(eta[:, None] * k - step_sum, axis=1)[:, int(score)]
    forward = np.empty_like(log_obs)
    forward[0] = log_softmax(log_obs[0] - .5 * (x / settings["initial_sd"]) ** 2)
    for i in range(1, len(panel)):
        forward[i] = log_softmax(log_obs[i] + logsumexp(forward[i-1, :, None] + transition, axis=0))

    return x, log_obs, transition, forward


def _smooth(panel, settings, radius, points):
    """Forward and backward log messages on a uniform grid with open boundaries."""
    x, log_obs, transition, forward = _forward(panel, settings, radius, points)
    dx = x[1] - x[0]
    # Joint adjacent posterior, binned by current minus previous severity.
    idx = np.arange(points)
    diagonals = (idx - idx[:, None] + points - 1).ravel()
    delta = dx * np.arange(1 - points, points)
    backward = np.zeros(points)
    estimates = np.full((len(panel), 9), np.nan)
    edge = np.abs(x) > .95 * radius
    tail = np.exp(forward[:, edge]).sum(axis=1).max()
    for i in reversed(range(len(panel))):
        mass = softmax(forward[i] + backward)
        tail = max(tail, mass[edge].sum())
        estimates[i, :4] = _moments(x, mass, settings["level"])
        if i:
            message = transition + (log_obs[i] + backward)
            joint = softmax(forward[i-1, :, None] + message, axis=None)
            change = np.bincount(diagonals, weights=joint.ravel())
            estimates[i, 4:8] = _moments(delta, change, settings["level"])
            estimates[i, 8] = change[points:].sum() + .5 * change[points-1]
            backward = log_softmax(logsumexp(message, axis=1))
    return estimates, tail


def _grids(panel, settings):
    initial, tau = settings["initial_sd"], settings["innovation_sd"]
    radius = max(10., 7 * np.hypot(initial, tau * np.sqrt(len(panel)-1)))
    for points in (401, 801, 1601):
        dx = 2 * radius / (points - 1)
        if not np.isfinite(dx) or dx > min(tau, initial) / 2:
            continue
        yield radius, points, dx


def _checked(panel, settings):
    previous = None
    for radius, points, dx in _grids(panel, settings):
        values, tail = _smooth(panel, settings, radius, points)
        if not tail < 1e-8:
            raise ValueError("Drift posterior reached the edge of the numerical grid")
        if previous is not None:
            error = np.max(np.abs(values[1:] - previous[1:]))
            error = max(error, np.max(np.abs(values[0, :4] - previous[0, :4])))
            if (error <= .005 and dx <= min(values[:, 1].min(), values[1:, 5].min()) / 3
                    and np.isfinite(values[:, :4]).all() and np.isfinite(values[1:]).all()):
                return values, points, error
        previous = values
    raise ValueError("Drift grid resolution is insufficient for these priors or ratings")


def _inputs(data, settings):
    if not isinstance(settings, dict):
        raise ValueError("Supply drift_settings with calibrated works and ordered occasions")
    try:
        return _prepare(data, **settings)
    except TypeError as exc:
        raise ValueError(f"Invalid drift_settings. {exc}") from exc


def _panels(df, cfg):
    for rater, group in df.groupby(cfg["rater"], observed=True, sort=False):
        by_time = {t: dict(zip(g[cfg["work"]], g[cfg["score"]]))
                   for t, g in group.groupby(cfg["occasion"], observed=True)}
        yield rater, [by_time.get(t, {}) for t in cfg["occasions"]]


def fit(data, settings):
    df, cfg = _inputs(data, settings)
    rows = []
    for rater, panel in _panels(df, cfg):
        observed = np.flatnonzero([bool(p) for p in panel])
        values, points, error = _checked(panel, cfg)
        for i, (t, scores) in enumerate(zip(cfg["occasions"], panel)):
            status = ("observed" if scores else "interpolated"
                      if observed[0] < i < observed[-1] else "extrapolated")
            shared = len(scores.keys() & panel[i-1].keys()) if i else 0
            support = ("baseline" if not i else "model_only" if not scores or not panel[i-1]
                       else "shared_works" if shared else "calibrated_only")
            rows.append([rater, t, len(scores), shared, status, support, *values[i], cfg["level"],
                         cfg["initial_sd"], cfg["innovation_sd"], points, error])
    table = pd.DataFrame(rows, columns=[
        "Rater", "Occasion", "Ratings", "SharedWorks", "Status", "ChangeSupport",
        "Severity", "PosteriorSD", "Lower", "Upper", "Change", "ChangeSD", "ChangeLower",
        "ChangeUpper", "PStricter", "Level", "InitialSD", "InnovationSD", "GridPoints", "GridMaxChange"])
    return dict(settings=cfg, table=table)
