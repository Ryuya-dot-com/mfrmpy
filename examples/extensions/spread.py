"""Counterfactual design. Each row represents a distinct performance."""
from _ratings import data, design, fit_example

if __name__ == "__main__":
    # Only appropriate if the collection protocol establishes separate performances.
    fit_example(data[["Student", "Task", "Rater", "Score"]], design)
