from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import NotRequired, TypedDict, Any, Literal, TypeVar, Unpack, overload
import numpy as np
from numpy.typing import ArrayLike
import pandas as pd
from .types import AnalysisSettings, DesignSettings, IntervalRequest, _AdditionalRatings
from ._core.project import ProjectError as ProjectError
from ._rating_design import RatingDesign as RatingDesign
from ._sensitivity import compare_assumptions as compare_assumptions
from ._paired import paired_rater_interval as paired_rater_interval
from ._double import allocate_double_ratings as allocate_double_ratings
from ._double import audit_double_ratings as audit_double_ratings
from ._double import paired_task_contrast as paired_task_contrast
from ._calibrated import calibrated_group_contrast as calibrated_group_contrast
from ._calibrated import plan_calibrated_contrast as plan_calibrated_contrast
from ._planning import plan_group_contrast as plan_group_contrast
from ._conditional import conditional_rater_contrast as conditional_rater_contrast
from ._parallel import parallel_group_contrast as parallel_group_contrast
from ._replay import plan_replay as plan_replay
from ._overlap import plan_overlap as plan_overlap
from ._step_ties import check_reader_step_ties as check_reader_step_ties
from ._reader_experiment import prepare_second_criterion as prepare_second_criterion
from ._reader_experiment import compare_reader_experiment as compare_reader_experiment
from ._within_ties import check_within_reader_ties as check_within_reader_ties
from ._protocols import compare_criterion_ties as compare_criterion_ties
from ._scoring_experiment import plan_scoring_experiment as plan_scoring_experiment
from ._scoring_experiment import compare_scoring_experiment as compare_scoring_experiment
from ._comparison import compare_raters as compare_raters
from ._rubric_review import review_rubric as review_rubric
from ._coaching import plan_workshop as plan_workshop
from ._resampling import bootstrap_residual_pca as bootstrap_residual_pca

__version__: str
_Path = str | PathLike[str]
_Window = TypeVar("_Window", bound=Hashable)
_Kind = str | Iterable[str] | None

class Analysis(dict[str, Any]):
    def diagnose(self, *, outputs: str | Sequence[str] = ..., interval_requests: Sequence[IntervalRequest] | None = ..., bias_requests: Sequence[dict[str, Any]] | None = ..., joint_settings: dict[str, Any] | None = ..., gd_settings: dict[str, Any] | None = ..., progress: Callable[[str], None] | None = ...) -> Analysis: ...
    def with_rater_dff(self, *, rater: str, group: str, difference: Sequence[str], group_difference: Sequence[str], cell_facet: str, planned_assignments: pd.DataFrame | None = ..., important_difference: float | None = ..., interval_level: float | None = ..., min_ratings: int | None = ...) -> Analysis: ...
    def with_anchor_sensitivity(self, *, rater: str, difference: Sequence[str], scenarios: dict[str, dict[str, Any]], intervals: bool = ..., important_difference: float | None = ..., occasion: str | None = ...) -> Analysis: ...
    def jmle_bias_check(self, *, refit_repeated: bool = ...) -> pd.DataFrame: ...
    def category_design(self, *, levels: dict[str, str], theta: float = ..., joint: bool = ...) -> dict[str, Any]: ...
    def summary(self) -> pd.DataFrame: ...
    def tables(self, kind: _Kind = ...) -> list[tuple[str, pd.DataFrame, str]]: ...
    def plot(self, kind: str | None = ..., *, level: Any = ..., index: int = ..., facet: str | None = ..., statistic: str | None = ..., presentation: str = ..., gd_swap: bool = ..., top_n: int = ..., view: Literal['levels','difference','support','restoration','pc1','circle','panels','heatmap','network'] | None = ..., style: Literal['forest','halfeye'] = ..., levels: Sequence[str] | None = ...) -> Any: ...
    def save(self, path: _Path, *, compress: bool = ..., include_extra_data: bool = ...) -> None: ...
    @overload
    def report(self, format: Literal["text"] = ..., *, kind: _Kind = ...) -> str: ...
    @overload
    def report(self, format: Literal["html"], *, plots: Sequence[str | dict[str, Any]] | None = ..., pathway_facet: str | None = ..., pathway_statistic: str | None = ..., facet: str | None = ..., statistic: str | None = ..., presentation: str | None = ..., language: str | None = ..., gd_swap: bool | None = ...) -> str: ...
    @overload
    def export(self, path: _Path, *, format: Literal["csv"], kind: _Kind = ...) -> list[Path]: ...
    @overload
    def export(self, path: _Path, *, format: Literal["out"], kind: _Kind = ...) -> Path: ...
    @overload
    def export(self, path: _Path, *, format: Literal["docx", "latex", "tex"], kind: _Kind = ..., presentation: Literal["manuscript", "explained"] | None = ...) -> Path: ...
    @overload
    def export(self, path: _Path, *, format: Literal["svg", "pdf"], kind: str | None = ..., plots: Sequence[str | dict[str, Any]] | None = ...) -> Path: ...
    @overload
    def export(self, path: _Path, *, format: Literal["zip"], kind: _Kind = ..., plots: Sequence[str | dict[str, Any]] | None = ...) -> Path: ...

def fit(data: pd.DataFrame, *, outputs: str | Sequence[str] = ..., **settings: Unpack[AnalysisSettings]) -> Analysis: ...
def load_project(path: _Path) -> Analysis: ...
def read_ratings(path: str | PathLike[str], *, usecols: Sequence[str] | None = ...) -> pd.DataFrame: ...
def load_example() -> pd.DataFrame: ...
def check_design(data: pd.DataFrame, **settings: Unpack[DesignSettings]) -> dict[str, Any]: ...
class _ReferenceCheck(TypedDict):
    independent_reference: pd.DataFrame
    max_width: NotRequired[float]
    primary_reader: NotRequired[str]
    reader_groups: NotRequired[tuple[Sequence[str], Sequence[str]]]
    person_order: NotRequired[Sequence[str]]

class _LocalSpacing(TypedDict):
    pilot: pd.DataFrame
    pilot_reader: NotRequired[str]
    distance: NotRequired[tuple[float, float]]
    width: NotRequired[float]
    external: NotRequired[tuple[float, float]]
    tolerance: NotRequired[float]
    drift: NotRequired[float]

def check_rater_contrast(data: pd.DataFrame, *, person: str, facets: Sequence[str], score: str, rater: str, difference: Sequence[str], group: str | None = ..., group_difference: Sequence[str] | None = ..., rating_min: int | None = ..., rating_max: int | None = ..., rating_levels: Sequence[float] | None = ..., missing_codes: float | Sequence[float] | None = ..., selection: Literal['planned', 'score', 'quota', 'unknown'] | None = ..., positive_facets: Sequence[str] | None = ..., noncenter_facet: str = ..., anchors: list[dict[str, Any]] | None = ..., group_anchors: list[dict[str, Any]] | None = ..., planned_assignments: pd.DataFrame | None = ..., shared_work_locations: bool = ..., assignment_score: str | None = ..., work_facets: Sequence[str] | None = ..., allocation: Literal["unknown", "independent", "ability"] = ..., compare_methods: bool | Literal["paired", "crossover"] | dict[str, float | tuple[float, float] | _LocalSpacing | None] | _ReferenceCheck = ..., parallel_tasks: bool = ..., additional: int | _AdditionalRatings | None = ...) -> dict[str, Any]: ...
def prepare_rater_dff_data(data: pd.DataFrame, *, rater: str, group: str, cell_facet: str) -> pd.DataFrame: ...
def generate_rating_schedule(works: pd.DataFrame, *, window_sizes: Mapping[_Window, int], unit: str = ..., work: str = ..., task: str | None = ..., references: pd.DataFrame | None = ..., reference_budget: int | Mapping[_Window, int] = ..., seed: int | None = ..., rater: str | None = ...) -> pd.DataFrame: ...
def check_rating_schedule(schedule: pd.DataFrame, *, unit: str = ..., work: str = ..., task: str | None = ..., exposure: str = ..., window: str = ..., presentation: str = ..., reference: str | None = ..., production_order: str | None = ..., observed: str | None = ..., rater: str | None = ...) -> dict[str, Any]: ...
def compare_rating_schedules(candidates: Mapping[str, Callable[[int], pd.DataFrame]], *, target: str, reference_budget: int, simulate: Callable[[pd.DataFrame, str, np.random.Generator, int, bool], Mapping[str, ArrayLike]], scale_origin: str, seed: int, templates: int = ..., sessions_per_template: int = ..., quantile: float = ..., unit: str = ..., work: str = ..., task: str | None = ..., reference: str | None = ..., rater: str | None = ...) -> pd.DataFrame: ...
