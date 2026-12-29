"""Types for public requests and retained analysis envelopes.

Analysis remains a dictionary for backwards compatibility. Nested estimator
records are private; use tables() for supported output schemas.
"""
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, NotRequired, TypedDict
import pandas as pd

from . import Analysis as Analysis
from ._rubric import Selection


class IntervalRequest(TypedDict):
    facet: str
    difference: NotRequired[Sequence[str] | None]
    work_facets: NotRequired[Sequence[str]]
    allocation: NotRequired[Literal["independent", "ability", "unknown"]]
    contrasts: NotRequired[Mapping[str, Mapping[str, float]]]
    level: NotRequired[float]


class _AdditionalRatings(TypedDict):
    n: int
    capacity: NotRequired[dict[str, int]]
    eligible: NotRequired[pd.DataFrame]
    information: NotRequired[str]
    seed: NotRequired[int]


class _RatingHierarchy(TypedDict):
    performance: str
    rater: NotRequired[str]
    criterion: NotRequired[str]
    spread: NotRequired[Literal["common", "rater"] | float]


class _BayesControl(TypedDict, total=False):
    chains: int
    draws: int
    tune: int
    seed: int
    target_accept: float
    facet_scale: float
    noise_scale: float


class DesignSettings(TypedDict, total=False):
    """Keyword arguments for check_design, including the long column aliases."""

    interval_requests: Sequence[IntervalRequest] | None

    rating_levels: Sequence[float] | None
    missing_codes: float | Sequence[float] | None
    selection: Selection | None
    random: Sequence[str] | None
    hierarchy: _RatingHierarchy | None
    population_sd: Literal["fixed", "estimate"]
    model: Literal["RSM", "PCM"] | None
    workflow: Literal["mfrm", "gd"]
    person_col: str | None
    facet_cols: Sequence[str] | None
    design: str | None
    score_col: str | None
    rating_min: int | None
    rating_max: int | None
    step_facet: str | None
    noncenter_facet: str
    positive_facets: Sequence[str] | None
    anchors: list[dict[str, Any]] | None
    group_anchors: list[dict[str, Any]] | None
    gd_settings: Mapping[str, Any] | None
    person: str | None
    facets: Sequence[str] | None
    score: str | None


class FitSettings(TypedDict, total=False):
    person: str
    person_col: str
    facets: Sequence[str]
    facet_cols: Sequence[str]
    design: str
    facet_interactions: Sequence[Sequence[str]] | None
    dummy_facets: Sequence[str] | None
    score: str
    score_col: str
    rating_min: int
    rating_max: int
    model: Literal['RSM', 'PCM']
    method: Literal['JMLE', 'MML', 'FACETS', 'Bayes']
    facets_xtreme: float | None
    step_facet: str | None
    maxit: int
    reltol: float
    quad_points: int | Literal["auto", "adaptive"] | None
    population_prior_sd: float
    population_sd: Literal['fixed', 'estimate']
    population_mean: Literal['auto', 'fixed_zero', 'estimate']
    mml_engine: Literal['EM', 'Direct', 'Hybrid'] | None
    noncenter_facet: str
    positive_facets: Sequence[str] | None
    anchors: list[dict[str, Any]] | None
    group_anchors: list[dict[str, Any]] | None
    compute_pca: bool
    keep_original: Literal[True]
    umean: float
    uscale: float


class _AnchorCalibration(TypedDict):
    kind: Literal["independent"]
    source: str
    work_ids: list[str] | tuple[str, ...]
    blocks: NotRequired[pd.DataFrame]
    covariance: NotRequired[pd.DataFrame]
    draws: NotRequired[pd.DataFrame]
    bias_bound: NotRequired[float]


class AnalysisSettings(FitSettings, total=False):
    random: Sequence[str] | None
    hierarchy: _RatingHierarchy | None
    control: _BayesControl | None
    anchor_calibration: _AnchorCalibration | None
    rating_levels: Sequence[float] | None
    missing_codes: float | Sequence[float] | None
    selection: Selection | None
    workflow: Literal['mfrm', 'gd', 'drift']
    drift_settings: dict[str, Any] | None
    interval_requests: Sequence[IntervalRequest] | None
    bias_requests: Sequence[dict[str, Any]] | None
    joint_settings: dict[str, Any] | None
    gd_settings: dict[str, Any] | None
    progress: Callable[[str], None] | None
