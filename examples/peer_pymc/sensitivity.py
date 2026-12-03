"""Replay two sensitivity examples from archived posterior summaries, without PyMC."""
import argparse
from pathlib import Path

import pandas as pd

from mfrmpy import compare_assumptions
from group_scale import cases
from peer_design import peer_model


HERE = Path(__file__).parent


def comparisons():
    schools = pd.read_csv(HERE / "school_ratings.csv")
    candidates = dict(cases(schools))
    scales = {name: candidates[name] for name in ("invariant_R1", "invariant_R3", "common_rubric")}
    school_target = dict(group_difference=("B", "A"), baseline="invariant_R1")
    yield "school_means", schools, scales, dict(target="population_mean_difference", **school_target)
    yield "school_raters", schools, scales, dict(target="severity_difference", difference=("R3", "R1"), **school_target)

    peers = pd.read_csv(HERE / "peer_ratings.csv")
    varying = peer_model(peers, vary_content=True)
    models = {"shared_script": peer_model(peers), "deviation_HN0.5": varying, "deviation_HN1.0": varying}
    for label, rater in [("between_panels", "A2"), ("within_panel", "B2")]:
        yield label, peers, models, dict(target="severity_difference", difference=(rater, "A1"), baseline="shared_script")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write one comparison and its source ratings per example")
    args = parser.parse_args()
    saved = pd.read_csv(HERE / "sensitivity_results.csv")
    if args.output:
        args.output.mkdir(exist_ok=True, parents=True)
    for example, ratings, models, target in comparisons():
        result = compare_assumptions(ratings, models, saved=saved.loc[saved.example.eq(example)], **target)
        table = result["summary"]
        print(example)
        print(table[["scenario", "support", "n_direct_ratings", "mean", "low95", "high95",
                     "mean_change"]].to_string(index=False, float_format=lambda x: f"{x:+.3f}"))
        if args.output:
            table.to_csv(args.output / f"{example}.csv", index=False)
            refs = result["ratings"]
            source = ratings.iloc[refs.row_position].reset_index(drop=True)
            pd.concat([refs, source], axis=1).to_csv(args.output / f"{example}_ratings.csv", index=False)


if __name__ == "__main__":
    main()
