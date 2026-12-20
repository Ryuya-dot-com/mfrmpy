"""Types for public requests and retained analysis envelopes.

Analysis remains a dictionary for backwards compatibility. Nested estimator
records are private; use tables() for supported output schemas.
"""
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, NotRequired, TypedDict
from . import Analysis as Analysis


class IntervalRequest(TypedDict):
    facet: str
    difference: NotRequired[Sequence[str] | None]
    contrasts: NotRequired[Mapping[str, Mapping[str, float]]]
    level: NotRequired[float]


class DesignSettings(TypedDict, total=False):
    """Keyword arguments for check_design, including the long column aliases."""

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
    method: Literal['JMLE', 'MML', 'FACETS']
    facets_xtreme: float | None
    step_facet: str | None
    maxit: int
    reltol: float
    quad_points: int | Literal["auto", "adaptive"] | None
    population_prior_sd: float
    estimate_population_sd: bool
    population_sd: Literal['fixed', 'estimate']
    population_mean: Literal['auto', 'fixed_zero', 'estimate']
    mml_engine: Literal['EM', 'Direct', 'Hybrid'] | None
    mml_engine_defaulted: bool
    quad_points_defaulted: bool
    noncenter_facet: str
    positive_facets: Sequence[str] | None
    anchors: list[dict[str, Any]] | None
    group_anchors: list[dict[str, Any]] | None
    compute_pca: bool
    keep_original: Literal[True]
    umean: float
    uscale: float


class AnalysisSettings(FitSettings, total=False):
    workflow: Literal['mfrm', 'gd', 'drift']
    drift_settings: dict[str, Any] | None
    interval_requests: Sequence[IntervalRequest] | None
    bias_requests: Sequence[dict[str, Any]] | None
    joint_settings: dict[str, Any] | None
    gd_settings: dict[str, Any] | None
    progress: Callable[[str], None] | None
