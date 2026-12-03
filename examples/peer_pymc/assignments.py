"""Compare two one-rating additions to the 40-person classroom roster."""
import argparse
from pathlib import Path

import pandas as pd

from peer_design import peer_specification


def classroom_plans():
    roster = pd.read_csv(Path(__file__).with_name("peer_ratings.csv")).drop(columns="Score")
    content = roster.loc[roster.Speaker.eq("C3") & roster.Item.eq("Content") & roster.Rater.eq("A1")]
    additions = {"repeat_A1": content, "invite_A2": content.assign(Rater="A2")}
    design, settings = peer_specification(vary_content=True)
    return design.compare_assignments(roster, additions, differences=[("A2", "A1"), ("B2", "A1"),
                                                                      ("A3", "A1")], **settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write the summary and supporting assignments as CSV")
    args = parser.parse_args()
    result = classroom_plans()
    print(result["summary"][["scenario", "first_rater", "second_rater", "n_added", "status",
                             "newly_estimable"]].to_string(index=False))
    print(result["evidence"].xs(("invite_A2", "A2", "A1"), level=[0, 1, 2]).to_string())
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        result["summary"].to_csv(args.output / "assignment_summary.csv", index=False)
        result["evidence"].to_csv(args.output / "assignment_evidence.csv")


if __name__ == "__main__":
    main()
