from _report import save, show
import pandas as pd
import mfrmpy

ratings = pd.DataFrame({
    "Rater": ["R1"] * 4, "Year": ["A", "A", "C", "C"],
    "Work": ["W1", "W2", "W1", "W2"], "Score": [4, 5, 2, 2],
})
settings = dict(
    rater="Rater", work="Work", occasion="Year", score="Score",
    occasions=["A", "B", "C"], calibrations={"W1": -0.5, "W2": 0.5},
    steps=[-1, -0.35, 0.35, 1], rating_min=1,
    initial_sd=1, innovation_sd=0.5, level=0.95,
)
result = mfrmpy.fit(ratings, workflow="drift", drift_settings=settings)
result = save(result)
show(result.tables("drift")[0][1])
from mfrmpy.drift import predict_next

history = ratings.loc[ratings["Year"].isin(["A", "B"])]
prediction = predict_next(
    history, drift_settings=settings, target="C", works=["W1", "W2"],
)
show(prediction[["Rater", "Occasion", "Work", "Score", "Probability", "ExpectedScore"]])
import numpy as np

keys = ["Rater", "Occasion", "Work"]
prob = prediction.pivot(index=keys, columns="Score", values="Probability")
scale = np.arange(1, 6)
actual = ratings.loc[ratings["Year"] == "C"].rename(columns={"Year": "Occasion"})
y = actual.set_index(keys)["Score"].reindex(prob.index)
if not prob.columns.equals(pd.Index(scale)) or prob.isna().any().any():
    raise ValueError("Expected probabilities for every category from 1 to 5")
if not y.isin(scale).all():
    raise ValueError("Check the held-out scores and the full 1–5 rubric")

error = prob.to_numpy() - (scale == y.to_numpy()[:, None])
scores = pd.DataFrame({
    "Brier": (error ** 2).sum(axis=1),
    "NormalizedRPS": (error.cumsum(axis=1)[:, :-1] ** 2).mean(axis=1),
}, index=prob.index)
show("C forecast uses earlier ratings only. Smaller scores are better within each metric.",
     scores.assign(Actual=y, Forecast=prob.to_numpy() @ scale).reset_index())
