"""A prespecified difference between two interaction terms."""
import mfrmpy as mf
from _report import save, show

fit = mf.fit(mf.load_example(), person="Person", facets=["Rater", "Task", "Criterion"],
             score="Score", rating_min=0, rating_max=5, model="PCM",
             step_facet="Criterion", method="MML", population_prior_sd=1.0,
             joint_settings={"facet_a": "Rater", "facet_b": "Task",
                             "difference": [["R3", "Task1"], ["R1", "Task1"]]})
result = save(fit)
show(*result.tables("joint")[0])
