"""Explicit research options. These functions do not certify people or readers."""
from collections.abc import Sequence
from typing import Literal

import pandas as pd

from ._core.rater_contrast import check_rater_contrast


def compare_with_reference(data: pd.DataFrame, reference: pd.DataFrame, *,
                           person: str, facets: Sequence[str], score: str, rater: str,
                           difference: Sequence[str], work_facets: Sequence[str],
                           rating_min: int, rating_max: int,
                           allocation: Literal["independent", "unknown", "ability"] = "unknown",
                           selection: Literal["planned", "score", "quota", "unknown"] | None = None,
                           primary_reader: str | None = None,
                           reader_groups: tuple[Sequence[str], Sequence[str]] | None = None,
                           person_order: Sequence[str] | None = None,
                           max_width: float | None = None,
                           planned_assignments: pd.DataFrame | None = None) -> dict:
    """Experimental blind comparison. Positive native logits mean a stricter first reader.

    Specify the primary reader before seeing marks. To add an independent
    span check, give disjoint selection and confirmation teams covering the
    reference panel and a fixed order of all people to resolve tied means.
    This assumes independent reference errors, not just distinct IDs.
    """
    options = dict(independent_reference=reference, primary_reader=primary_reader,
                   reader_groups=reader_groups, person_order=person_order)
    if max_width is not None:
        options["max_width"] = max_width
    result = check_rater_contrast(data, person=person, facets=facets, score=score, rater=rater,
        difference=difference, work_facets=work_facets, rating_min=rating_min, rating_max=rating_max,
        selection=selection, allocation=allocation, planned_assignments=planned_assignments,
        compare_methods=options)
    return result["reference"]


def compare_with_pilot(data: pd.DataFrame, pilot: pd.DataFrame, *, pilot_reader: str,
                       person: str, facets: Sequence[str], score: str, rater: str,
                       difference: Sequence[str], work_facets: Sequence[str],
                       rating_min: int, rating_max: int,
                       allocation: Literal["independent", "unknown", "ability"] = "unknown",
                       selection: Literal["planned", "score", "quota", "unknown"] | None = None,
                       distance: tuple[float, float] | None = None, width: float | None = None,
                       external: tuple[float, float] | None = None, tolerance: float | None = None,
                       drift: float = 0., planned_assignments: pd.DataFrame | None = None) -> dict:
    """Experimental spacing calibration on separate people with a designated pilot reader.

    Use only externally supported location bounds. Positive severity means
    the first reader is stricter. The external band never shortens the interval.
    """
    options = dict(pilot=pilot, pilot_reader=pilot_reader, drift=drift)
    for key, value in (("distance", distance), ("width", width), ("external", external), ("tolerance", tolerance)):
        if value is not None:
            options[key] = value
    result = check_rater_contrast(data, person=person, facets=facets, score=score, rater=rater,
        difference=difference, work_facets=work_facets, rating_min=rating_min, rating_max=rating_max,
        selection=selection, allocation=allocation, planned_assignments=planned_assignments,
        compare_methods={"step_spacing": options})
    return result["same_work"]
