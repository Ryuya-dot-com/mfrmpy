"""Centered rubric steps within each criterion."""
import mfrmpy as mf
from _report import save, show

fit = mf.fit(mf.load_example(), person="Person", facets=["Rater", "Task", "Criterion"],
             score="Score", rating_min=0, rating_max=5, model="PCM",
             step_facet="Criterion", method="JMLE")
result = save(fit)
show(*result.tables("steps")[0])
