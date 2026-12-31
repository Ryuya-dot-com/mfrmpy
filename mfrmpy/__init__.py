"""Many-facet Rasch models and observed-score G/D studies.

Start with check_design(data, **settings), then fit(data, **settings).
Print the analysis for a short interpretation and use tables() for details.
Use load_project() to reopen saved results without refitting.

For double scoring use allocate_double_ratings() before scoring and
audit_double_ratings() on the original roster and returned scores.
"""
__version__ = "0.5.0.dev68"

from importlib.resources import files as _files
from pathlib import Path as _Path

import pandas as _pd

from ._analysis import Analysis
from ._core import desktop_analysis as _desktop, project as _project
from ._core.desktop_analysis import check_design
from ._core.presentation_order import check_rating_schedule
from ._core.rating_schedule import generate_rating_schedule
from ._core.schedule_comparison import compare_rating_schedules
from ._core.project import ProjectError
from ._core.rater_contrast import check_rater_contrast
from ._core.rater_dff import prepare_rater_dff_data
from ._rating_design import RatingDesign
from ._sensitivity import compare_assumptions
from ._paired import paired_rater_interval
from .types import AnalysisSettings as _AnalysisSettings
from ._double import allocate_double_ratings, audit_double_ratings, paired_task_contrast
from ._calibrated import calibrated_group_contrast, plan_calibrated_contrast
from ._planning import plan_group_contrast
from ._conditional import conditional_rater_contrast
from ._parallel import parallel_group_contrast
from ._replay import plan_replay
from ._overlap import plan_overlap
from ._step_ties import check_reader_step_ties
from ._reader_experiment import prepare_second_criterion
from ._reader_experiment import compare_reader_experiment
from ._within_ties import check_within_reader_ties
from ._protocols import compare_criterion_ties
from ._scoring_experiment import plan_scoring_experiment
from ._scoring_experiment import compare_scoring_experiment
from ._comparison import compare_raters
from ._rubric_review import review_rubric
from ._coaching import plan_workshop
from ._resampling import bootstrap_residual_pca

__all__ = [
    "__version__", "Analysis", "RatingDesign", "ProjectError",
    "fit", "read_ratings", "load_project", "load_example", "check_design", "check_rater_contrast", "compare_raters", "compare_criterion_ties", "check_reader_step_ties", "prepare_second_criterion", "compare_reader_experiment", "check_within_reader_ties", "plan_scoring_experiment", "compare_scoring_experiment", "plan_overlap", "review_rubric", "plan_workshop",
    "prepare_rater_dff_data", "generate_rating_schedule", "check_rating_schedule",
    "compare_rating_schedules", "compare_assumptions", "paired_rater_interval",
    "allocate_double_ratings", "audit_double_ratings", "paired_task_contrast",
    "calibrated_group_contrast", "plan_calibrated_contrast",
    "parallel_group_contrast", "plan_group_contrast", "conditional_rater_contrast",
    "plan_replay",
    "bootstrap_residual_pca",
]


def fit(data, *, outputs=(), **settings) -> Analysis:
    """Fit an MFRM, an observed-score G/D study or a calibrated rater drift model.

    Reuse the columns and interval_requests checked by check_design().
    Print the result and keep the restrictions with each estimate.
    Supply person, facets (or design), score and the complete rating
    scale using rating_min and rating_max or ordered rating_levels.
    Identify missing_codes explicitly. Declare selection when second
    ratings depend on a sampling or retention rule.

    The default is RSM with JMLE and fixed person parameters. Choose MML
    only with a defensible population model. Bayes requires the pymc extra.
    The guide covers PCM, anchors, interaction terms and estimator settings.

    A default fit omits observation diagnostics. Request outputs="standard"
    or just one calculation, e.g. outputs="reliability". Use diagnose()
    on the fitted result to add diagnostics later without a new base fit.
    Use workflow="gd" for observed-score G/D studies or workflow="drift"
    for externally calibrated longitudinal ratings.
    """
    for key in settings:
        # Retain legacy validation for saved flags without advertising them as fit options.
        if key not in _AnalysisSettings.__annotations__ and key not in {
            "estimate_population_sd", "mml_engine_defaulted", "quad_points_defaulted",
        }:
            raise TypeError(f"fit() got an unexpected keyword argument {key!r}")
    if isinstance(outputs, str) and outputs == "standard":
        outputs = None
    return Analysis(_desktop.run_analysis(data, outputs=outputs, **settings))


def load_project(path) -> Analysis:
    """Validate and reopen an existing .mfrm analysis without refitting."""
    return Analysis(_project.load_project(path))


def load_example():
    """Return a fresh copy of the synthetic 0–5 writing ratings as a DataFrame."""
    resource = _files(__package__).joinpath("data", "writing.csv")
    if not resource.is_file():
        resource = _Path(__file__).resolve().parents[1] / "examples" / "desktop_writing.csv"
    with resource.open("r", encoding="utf-8") as handle:
        return _pd.read_csv(handle)


def read_ratings(path, *, usecols=None):
    """Read a rectangular UTF-8 CSV as text, checking original headers before projection.

    Preserve leading zeros, blanks and literal NA. Reconcile the study, roster,
    score coding and missing values separately before calling check_design.
    """
    import csv
    from collections.abc import Sequence

    with _Path(path).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, strict=True)
        try:
            names = next(reader, [])
            if not names or any(not k.strip() or k != k.strip() for k in names):
                raise ValueError("Use nonblank CSV headers without surrounding whitespace.")
            if len(set(names)) != len(names):
                raise ValueError("Duplicate CSV headers. Identify the intended columns before analysis.")
            columns = names if usecols is None else usecols
            if not isinstance(columns, Sequence) or isinstance(columns, (str, bytes)):
                raise ValueError("Select columns using a sequence of column names.")
            columns = list(columns)
            if (not columns or any(not isinstance(c, str) or c not in names for c in columns)
                    or len(set(columns)) != len(columns)):
                raise ValueError("Select distinct column names present in the CSV header.")
            indices = [names.index(c) for c in columns]
            rows = []
            for row in reader:
                if len(row) != len(names):
                    raise ValueError(f"Wrong number of fields at CSV line {reader.line_num}.")
                rows.append([row[i] for i in indices])
        except csv.Error as exc:
            raise ValueError(f"Invalid CSV near line {reader.line_num}.") from exc
    if not rows:
        raise ValueError("No rating records after the header.")
    return _pd.DataFrame(rows, columns=columns, dtype=str)
