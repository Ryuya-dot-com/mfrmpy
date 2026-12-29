"""Two readers share each script. Predict the mark assigned by a new reader."""
from _ratings import data, design, fit_example, hierarchy

if __name__ == "__main__":
    from _report import show
    result = fit_example(data, dict(design, hierarchy=hierarchy), outputs="predictions",
                         interval_requests=[dict(facet="Rater", difference=("R3", "R0"))])
    if result is not None:
        predictions = result.tables("predictions")[0][1]
        show(result.tables("intervals")[0][1], "First latent grade",
             result.tables("performances")[0][1].head(1),
             "First rating replicated", predictions.loc[predictions.Row.eq(1)])
