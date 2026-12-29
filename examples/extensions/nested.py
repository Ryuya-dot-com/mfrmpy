from _report import save, show
import numpy as np
import pandas as pd
import mfrmpy

rng = np.random.default_rng(761)
person_effect = rng.normal(size=20)
task_effect = rng.normal(size=4)
rater_effect = rng.normal(size=(4, 3))
nested = pd.DataFrame([
    {"Person": p, "Task": t, "Rater": r,
     "Score": person_effect[p] + task_effect[t] + rater_effect[t, r] + rng.normal()}
    for p in range(20) for t in range(4) for r in range(2 + t % 2)
    if (p + t + r) % 9 != 0
])
nested.loc[1, "Score"] = np.nan
cfg = {
    "object_facet": "Person", "random_facets": ["Rater", "Task"],
    "score_col": "Score", "method": "minque0", "missing": "omit",
    "nesting": {"Rater": "Task"},
    "selected_plan": {"Rater": 3, "Task": 4},  # 3 raters per task, 4 tasks
    "target_population": "Comparable persons, tasks and task-specific raters",
}

check = mfrmpy.check_design(nested, workflow="gd", gd_settings=cfg)
show(check["summary"])
if check["ok"]:
    result = save(mfrmpy.fit(nested, workflow="gd", gd_settings=cfg))
    for name in ("gd_selected", "gd_estimation", "gd_component_support", "gd_excluded_rows"):
        title, table, note = result.tables(name)[0]
        show(title, table, note)
