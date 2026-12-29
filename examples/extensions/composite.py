from _report import save, show
import pandas as pd
import mfrmpy

ratings = pd.DataFrame([
    {"Person": str(p), "Rater": str(r), "Task": str(t),
     "Score": 0.4*p + 0.3*r + 0.2*t + 0.1*((p+r+t) % 3)}
    for p in range(8) for r in range(3) for t in range(2)
])
multi_ratings = ratings.assign(
    Content=ratings["Score"],
    Language=0.7*ratings["Score"] + 0.2*ratings["Rater"].astype(int),
)
multi = mfrmpy.fit(
    multi_ratings[["Person", "Rater", "Task", "Content", "Language"]],
    workflow="gd",
    gd_settings={
        "object_facet": "Person",
        "random_facets": ["Rater", "Task"],
        "score_cols": ["Content", "Language"],
        "composite_weights": {"Content": 0.6, "Language": 0.4},
        "selected_plan": {"Rater": 4, "Task": 2},
        "target_population": "Comparable persons, raters and tasks",
    },
)
result = save(multi)
for name in ("gd_observed", "gd_selected", "gd_component_diagnostics"):
    title, table, note = result.tables(name)[0]
    show(title, table, note)
