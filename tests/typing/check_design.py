# pyright: reportUnnecessaryTypeIgnoreComment=error
"""Check the installed wheel with mypy --warn-unused-ignores and Pyright."""
from typing import Any, TypedDict

import mfrmpy as mf
from mfrmpy.types import AnalysisSettings, DesignSettings


class Columns(TypedDict):
    person: str
    facets: list[str]
    score: str
    rating_min: int
    rating_max: int


def examples(drift_settings: dict[str, Any]) -> None:
    data = mf.load_example()
    mf.check_design(data, person="Person", facets=["Task", "Rater"], score="Score")
    mf.check_design(data, person_col="Person", facet_cols=("Rater",), score_col="Score")
    mf.check_design(data, workflow="gd", gd_settings={"object_facet": "Person"})
    mf.check_design(data, person="Person", design="~ Rater + Task", score="Score")
    columns: Columns = {
        "person": "Person", "facets": ["Rater"], "score": "Score",
        "rating_min": 0, "rating_max": 5,
    }
    mf.check_design(data, **columns)
    mf.check_design(data, **columns, step_facet="Rater")
    mf.fit(data, **columns, method="JMLE")
    settings: AnalysisSettings = {"workflow": "drift", "drift_settings": drift_settings}
    mf.fit(data, **settings)
    options: DesignSettings = {"person": "Person", "design": "~ Rater + Task", "score": "Score"}
    mf.check_design(data, **options)
    dynamic: dict[str, Any] = {"score": "Score"}
    mf.check_design(data, **dynamic)

    # Each suppression must be necessary. A permissive stub fails this check.
    mf.check_design(data, scroe="Score")  # type: ignore[call-arg]
    mf.check_design(data, method="MML")  # type: ignore[call-arg]
    mf.check_design(data, workflow="drift")  # type: ignore[arg-type]
    invalid: DesignSettings = {"scroe": "Score"}  # type: ignore[typeddict-unknown-key]
    mf.fit(data, methd="JMLE")  # type: ignore[call-arg]
    mf.fit(data, estimate_population_sd=True)  # type: ignore[call-arg]
    mf.fit(data, mml_engine_defaulted=True)  # type: ignore[call-arg]
    mf.fit(data, quad_points_defaulted=True)  # type: ignore[call-arg]
    mf.fit(data, _joint_requested=True)  # type: ignore[call-arg]
    bad_fit: AnalysisSettings = {"drift_setting": {}}  # type: ignore[typeddict-unknown-key]
