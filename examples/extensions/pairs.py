from _report import show
import pandas as pd
import mfrmpy as mf

ratings = pd.DataFrame({
    "Work": range(1, 13),
    "A": [0, 0, 1, 1, 0, 0, 1, 0, 1, None, None, 2],
    "B": [2, 1, 2, 2, 1, 0, 3, 2, 1, 1, 0, 1],
})
pair = dict(work="Work", difference=("A", "B"), selection="planned")
show(mf.paired_rater_interval(ratings, **pair))
show(mf.paired_rater_interval(ratings, **pair, retention_ratio=3))
