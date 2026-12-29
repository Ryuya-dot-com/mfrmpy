"""A relative severity change between schools on a shared rubric."""
from pathlib import Path

import pandas as pd
import mfrmpy as mf
from _report import save, show

data = pd.read_csv(Path(__file__).with_name("schools.csv"), dtype=str, keep_default_na=False)
contrast = dict(rater="Rater", difference=("R3", "R1"), group="School", group_difference=("B", "A"))
support = mf.check_rater_contrast(
    data, person="Person", facets=["Item", "Rater", "School"], score="Score",
    rating_min=1, rating_max=5, noncenter_facet="School", positive_facets=["School"], **contrast,
)
show("Assignment support", support["status"])
if support["status"] != "observed":
    raise SystemExit("Stop. Review shared ratings in both schools.")
prepared = mf.prepare_rater_dff_data(data, rater="Rater", group="School", cell_facet="SchoolRater")
model = mf.fit(prepared, person="Person", facets=["Item", "SchoolRater"], score="Score",
               rating_min=1, rating_max=5, method="MML", model="RSM", population_prior_sd=1.,
               quad_points=61, noncenter_facet="SchoolRater",
               interval_requests=[dict(facet="SchoolRater")])
analysis = model.with_rater_dff(**contrast, cell_facet="SchoolRater",
                                important_difference=.5, interval_level=.95)
restored = save(analysis)
show(*restored.tables("rater_dff")[0])
