"""Many-facet Rasch models and observed-score G/D studies.

Use fit() or load_project() to obtain an Analysis. Inspect or export results
through its methods. Retained raw values do not override reporting limits.
"""
__version__ = "0.5.0.dev16"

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
from ._resampling import bootstrap_residual_pca

__all__ = [
    "__version__", "Analysis", "RatingDesign", "ProjectError",
    "fit", "load_project", "load_example", "check_design", "check_rater_contrast",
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

    For an ordinary rating scale, give person, facets (or design), score,
    rating_min and rating_max. The defaults are model="RSM", method="JMLE",
    maxit=400 and reltol=1e-6. JMLE with interval_requests at fit time and
    automatic or adaptive MML quadrature default to reltol=1e-11. Explicit
    tolerances take precedence. Nonblank scores must be numeric. Check
    original scores before marking missing values. Use functools.partial(fit, **options) to
    reuse your choices locally. Override a keyword on any single call.
    Inspect the retained settings with result.summary().

    By default MFRM fits stop before observation diagnostics. Specify
    outputs="standard" for measures, agreement and scorefile, or request
    individual outputs such as outputs=["measures", "pca"]. Use
    result.diagnose() to add them later. A standalone workflow="gd"
    takes gd_settings and calculates the G/D study directly. With
    workflow="drift", supply drift_settings for retrospective smoothing
    of rater severity on externally calibrated works.

    Select method="MML" for a population model or "JMLE" (default) for
    fixed person parameters. method="FACETS" selects JMLE plus a separate
    FACETS-style person score table with facets_xtreme=0.3. Only unanchored
    additive designs with Person noncentered are supported for this option.
    Use result.tables("facets") for the conditional measures in logits.
    Scoring uses the same tolerance as JMLE. Set reltol
    separately. An adjustment must be in (0, 1) and below half the score
    range of each extreme record.

    With JMLE, use ``facet_interactions=[("Rater", "Group")]`` to fit a
    two-way interaction in the model. Use ``dummy_facets=["Group"]`` to
    fix the Group main effect at zero. The facet design may instead be specified
    once with ``design="Rater + Task + Rater:Group"`` (an optional leading
    ``~`` is accepted), which resolves to the same facet selection,
    in-model interactions and dummy facets as the explicit arguments. For
    MML, ``population_sd="estimate"`` estimates the person population SD
    instead of fixing it at ``population_prior_sd`` (the default
    ``population_sd="fixed"``), in the EM, Direct and Hybrid engines. With
    ``population_sd="estimate"``, an unspecified ``mml_engine`` defaults to
    Hybrid and unspecified ``quad_points`` to 61. Explicit engine and
    quadrature choices take precedence. For ordinary
    unanchored MML, ``quad_points="auto"`` checks successively finer rules
    and refits when needed. Use quad_points="adaptive" for per-person
    mode and curvature adaptation with the same review. Inspect ``result.tables("quadrature")`` for the
    attempts. This option defaults to Direct and reltol=1e-11.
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
