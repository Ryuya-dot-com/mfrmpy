"""Audit a two-school severity contrast; --sample adds Bayesian estimates."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from mfrmpy import RatingDesign


def measurement(*, item_drift=(), step_drift=()):
    items = ["I1", "I2", "I3", "I4"]
    scores = range(1, 6)
    q = pd.DataFrame({"ability": np.ones(len(items))}, index=pd.Index(items, name="Item"))
    index = pd.MultiIndex.from_product([items, scores], names=["Item", "Score"])
    if item_drift or step_drift:
        index = pd.MultiIndex.from_product([items, ["A", "B"], scores], names=["Item", "School", "Score"])
    # Four shared steps; item I1 supplies the reference difficulty.
    a = pd.DataFrame(index=index)
    category = index.get_level_values("Score")
    for step in scores[1:]:
        a[f"step_{step}"] = -(category >= step).astype(int)
    for item in items[1:]:
        a[item] = -(category - 1) * (index.get_level_values("Item") == item)
    if item_drift or step_drift:
        school_b = index.get_level_values("School") == "B"
        for item in item_drift:
            a[f"B_{item}"] = -(category - 1) * (index.get_level_values("Item") == item) * school_b
        for step in step_drift:
            a[f"B_step_{step}"] = a[f"step_{step}"] * school_b
    return RatingDesign(q_matrix=q, a_matrix=a)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = pd.read_csv(Path(__file__).with_name("school_ratings.csv"))
    design = measurement()
    results = []
    for name in ["shared", "missing"]:
        data = rows.copy()
        if name == "missing":
            data.loc[~data.retained, "Score"] = np.nan
        model = design.rater_model(data, person="Person", score="Score", rater="Rater",
                                   group="School", units={"ability": ("School", "Person")})
        target = model.contrast(("R3", "R1"), group_difference=("B", "A"))
        shared = data.iloc[target.direct_rows()].groupby("School").Person.nunique()
        trace = None
        diag = {}
        if args.sample:
            import arviz_stats as azs
            import pymc as pm

            with model.pymc_model():
                trace = pm.sample(chains=4, cores=1, tune=1000, draws=1000, target_accept=.9,
                                  random_seed=20261203, nuts_sampler="pymc", progressbar=False)
            posterior = trace.posterior.to_dataset()
            diag = dict(divergences=int(trace.sample_stats["diverging"].sum()),
                        max_rhat=max(float(v.max()) for v in azs.rhat(posterior).data_vars.values()),
                        min_ess_bulk=min(float(v.min()) for v in azs.ess(posterior).data_vars.values()),
                        min_ess_tail=min(float(v.min()) for v in azs.ess(posterior, method="tail", prob=.05).data_vars.values()))
        results.append(dict(case=name, direct_works_A=shared.get("A", 0), direct_works_B=shared.get("B", 0),
                            **target.report(trace), **diag))
    table = pd.DataFrame(results)
    print(table.to_string(index=False))
    if args.output:
        table.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
