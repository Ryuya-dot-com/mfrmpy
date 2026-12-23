"""Reopen the four saved mfrmpy comparisons and trace their supporting ratings."""

import argparse
import json
from pathlib import Path

import mfrmpy
import pandas as pd


HERE = Path(__file__).resolve().parent
CASES = {
    "school_shared": "rater_dff",
    "school_missing": "rater_dff",
    "annual_recordings": "anchor_sensitivity",
    "annual_mode": "anchor_sensitivity",
}


def shared_school_scores(ratings, overlap):
    works = [(row.Group, work) for row in overlap.itertuples() for work in json.loads(row.WorkIDs)]
    keys = pd.DataFrame(works, columns=["School", "Person"]).drop_duplicates()
    matched = ratings.loc[ratings.Rater.isin(["R1", "R3"])].merge(
        keys, on=["School", "Person"], validate="many_to_one"
    )
    pairs = matched.pivot(index=["School", "Person", "Item"], columns="Rater", values="Score")
    return pairs.dropna(subset=["R1", "R3"]).reset_index()


def replay(case, directory):
    analysis = mfrmpy.load_project(HERE / "cases" / f"{case}.mfrm")
    family = CASES[case]
    # The offline companion also runs with its bundled 0.3.x wheel.
    records = analysis.tables(family) if hasattr(analysis, "tables") else mfrmpy.tables(analysis, family)
    tables = {title: frame for title, frame, _ in records}
    ratings = analysis["input_data"]
    if family == "rater_dff":
        result = tables["Prespecified group DFF contrast"]
        labels = ["Target", "AssignmentSupport"]
        shared = shared_school_scores(ratings, tables["Group DFF shared works"])
    else:
        result = tables["Anchor sensitivity intervals"]
        labels = ["Scenario", "Basis"]
        overlap = tables["Anchor sensitivity occasion overlap"]
        works = json.loads(overlap.WorkIDs.item())
        shared = ratings.loc[ratings.Recording.isin(works)].sort_values(["Recording", "RatingYear", "Rater"])

    print(f"\n{case} ({len(ratings)} ratings)")
    print(result[labels + ["Estimate", "SE", "Lower", "Upper", "Status", "Reason"]].to_string(index=False))
    directory.mkdir(parents=True, exist_ok=True)
    ratings.to_csv(directory / "ratings.csv", index=False)
    shared.to_csv(directory / "shared_ratings.csv", index=False)
    if hasattr(analysis, "export"):
        analysis.export(directory / "tables", format="csv", kind=family)
        html = analysis.report("html")
    else:
        mfrmpy.export_csv(analysis, directory / "tables", kind=family)
        html = mfrmpy.report_html(analysis)
    (directory / "report.html").write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, help="default: all four examples")
    parser.add_argument("--output", type=Path, default=Path("results"), help="destination for CSV and HTML")
    args = parser.parse_args()
    output = args.output.resolve()
    for name in ([args.case] if args.case else CASES):
        replay(name, output / name)


if __name__ == "__main__":
    main()
