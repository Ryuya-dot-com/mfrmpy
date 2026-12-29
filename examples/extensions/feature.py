from _report import show
import pandas as pd
from mfrmpy.explanatory import check_prompt_separation, estimate_prompt_contrast

rows = []
# Within-prompt feature, lower mark, number of positive and negative gaps.
for x, low, positive, negative in [(-1, 0, 3, 9), (-1, 1, 3, 1),
                                    (1, 0, 1, 3), (1, 1, 9, 3)]:
    for j in range(positive + negative):
        marks = (low, low + 1) if j < positive else (low + 1, low)
        work = len(rows) // 2
        for who, mark in zip("AB", marks):
            rows.append((work, "P", who, x, 0, mark))
data = pd.DataFrame(rows, columns=["Work", "Task", "Rater", "X", "M", "Mark"])
options = dict(work="Work", prompt="Task", rater="Rater", feature="X",
               prompt_mean="M", score="Mark", difference=("A", "B"))
lower = data.groupby("Work").Mark.transform("min")
aligned = data.loc[lower == (data.X + 1) / 2]

show("Each change is the change in the A minus B severity gap from X=-1 to X=+1. "
     "Common and rater-specific refer to category steps. Point estimates only.")
for name, rows in [("All works", data), ("Feature aligned with boundary", aligned)]:
    for steps in ("common", "rater"):
        check = check_prompt_separation(rows, **options, steps=steps)
        fit = estimate_prompt_contrast(rows, **options, within=(-1, 1), steps=steps)
        show(name, steps, check["contrasts"][["target", "status"]], fit["changes"])
