"""One-step score predictions for calibrated rating-scale works."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import softmax

from ._core import drift as _model

__all__ = ["predict_next"]


def _forecast(panel, cfg, works):
    """Check filtered and predictive state distributions and all score probabilities."""
    steps = np.r_[0., np.cumsum(cfg["steps"])]
    k = np.arange(len(steps))
    previous = None
    for radius, points, dx in _model._grids(panel, cfg):
        x, _, _, log_mass = _model._forward(panel, cfg, radius, points)
        mass = np.exp(log_mass)
        if not mass[:, np.abs(x) > .95 * radius].sum(axis=1).max() < 1e-8:
            raise ValueError("Drift forecast reached the edge of the numerical grid")
        states = np.array([_model._moments(x, p, cfg["level"]) for p in mass])
        probabilities = []
        for work in works:
            eta = cfg["calibrations"][work] - x
            conditional = softmax(eta[:, None] * k - steps, axis=1)
            probabilities.append(mass[-1] @ conditional)
        probabilities = np.array(probabilities)
        values = np.r_[states.ravel(), probabilities.ravel()]
        if previous is not None:
            error = np.max(np.abs(values - previous))
            if (error <= .005 and dx <= states[:, 1].min() / 3 and np.isfinite(values).all()
                    and np.allclose(probabilities.sum(axis=1), 1, atol=1e-12, rtol=0)):
                return states[-2], states[-1], probabilities, points, error
        previous = values
    raise ValueError("Drift grid resolution is insufficient for these priors or ratings")


def predict_next(history: pd.DataFrame, *, drift_settings: dict[str, Any],
                 target: str | int | float, works: Sequence[str | int | float]) -> pd.DataFrame:
    """Predict one occasion from raw prior ratings on a fixed calibration scale.

    Use the same settings as fit(workflow="drift"). Include target and every
    intervening occasion in the ordered, equally spaced occasions. Supplying
    any score at or after target is an error. Unscored rows are ignored.
    Each call filters the full supplied history once. Pass the original rows
    plus new scores for the next call, never a previous estimate as a score.

    Returns a row per historical rater, requested work and possible score.
    Probability and ExpectedScore integrate over predictive severity.
    ForecastLower and ForecastUpper are equal-tailed limits for severity,
    conditional on the given work locations, common steps and prior scales.
    An empty origin advances the chain without a likelihood update.
    """
    if not isinstance(history, pd.DataFrame):
        raise ValueError("Supply a history DataFrame")
    data, cfg = _model._inputs(history, drift_settings)
    target = _model._label(target)
    periods = cfg["occasions"]
    if target not in periods[1:]:
        raise ValueError("Choose a target after the first declared occasion")
    end = periods.index(target)
    if not data[cfg["occasion"]].isin(periods[:end]).all():
        raise ValueError("History must contain scores strictly before the target")
    if isinstance(works, (str, bytes)) or not isinstance(works, Sequence) or not works:
        raise ValueError("Supply a nonempty sequence of work identifiers")
    names = [_model._label(w) for w in works]
    if len(set(names)) != len(names) or not set(names).issubset(cfg["calibrations"]):
        raise ValueError("Supply distinct calibrated works")
    scores = cfg["rating_min"] + np.arange(len(cfg["steps"]) + 1)
    rows = []
    for rater, observations in _model._panels(data, cfg):
        panel = observations[:end + 1]
        filtered, future, probs, points, error = _forecast(panel, cfg, names)
        last = max(i for i, ratings in enumerate(panel) if ratings)
        common = dict(Rater=rater, Origin=periods[end-1], Occasion=target,
                      LastObserved=periods[last], OriginRatings=len(panel[-2]),
                      HistoryRatings=sum(map(len, panel)), FilteredSeverity=filtered[0],
                      FilteredSD=filtered[1], ForecastSeverity=future[0], ForecastSD=future[1],
                      ForecastLower=future[2], ForecastUpper=future[3], Level=cfg["level"],
                      InitialSD=cfg["initial_sd"], InnovationSD=cfg["innovation_sd"],
                      GridPoints=points, GridMaxChange=error)
        for work, dist in zip(names, probs, strict=True):
            expected = float(dist @ scores)
            rows.extend(dict(Work=work, Score=score, Probability=p, ExpectedScore=expected, **common)
                        for score, p in zip(scores, dist, strict=True))
    return pd.DataFrame(rows)
