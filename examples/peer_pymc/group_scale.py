"""Which assumptions link the ability distributions of two schools?"""
import argparse
from pathlib import Path

import pandas as pd

from schools import measurement


def cases(rows):
    items = ("I1", "I2", "I3", "I4")
    steps = (2, 3, 4, 5)
    scenarios = [
        ("common_rubric", (), (), (), rows),
        ("invariant_R1", ("R1",), (), (), rows),
        ("all_item_locations_vary", ("R1",), items, (), rows),
        ("all_step_locations_vary", ("R1",), (), steps, rows),
        ("partial_invariance", ("R1",), items[1:], steps[1:], rows),
        ("missing_B_overlap", ("R1",), (), (), rows.loc[rows.retained]),
        ("invariant_R3", ("R3",), (), (), rows),
    ]
    for name, anchors, item_drift, step_drift, data in scenarios:
        design = measurement(item_drift=item_drift, step_drift=step_drift)
        model = design.rater_model(data, person="Person", score="Score", rater="Rater", group="School",
                                   units={"ability": ("School", "Person")})
        yield name, model.group_scale(reference="A", invariant_raters=anchors, origin="reference")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true", help="sample common rubric and alternative rater anchors")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    ratings = pd.read_csv(Path(__file__).with_name("school_ratings.csv"))
    tables = []
    for name, spec in cases(ratings):
        trace = None
        diagnostics = {}
        if args.sample and name in {"common_rubric", "invariant_R1", "invariant_R3", "missing_B_overlap"}:
            import arviz_stats as azs
            import pymc as pm

            with spec.pymc_model():
                trace = pm.sample(draws=1500, tune=1200, chains=4, cores=1, random_seed=20261203,
                                  target_accept=.92, nuts_sampler="pymc", progressbar=False)
            post = trace.posterior.to_dataset().drop_vars("population_mean")  # includes the constant reference
            diagnostics = dict(divergences=int(trace.sample_stats["diverging"].sum()),
                               max_rhat=max(float(v.max()) for v in azs.rhat(post).data_vars.values()),
                               min_ess_bulk=min(float(v.min()) for v in azs.ess(post).data_vars.values()),
                               min_ess_tail=min(float(v.min()) for v in azs.ess(post, method="tail", prob=.05).data_vars.values()))
        table = spec.report("B", difference=("R3", "R1"), trace=trace)
        tables.append(table.assign(case=name, **diagnostics))
    table = pd.concat(tables, ignore_index=True)
    print(table.to_string(index=False))
    if args.output:
        table.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
