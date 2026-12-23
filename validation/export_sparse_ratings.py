"""Transfer the original ordinal ratings to R without transporting fitted values."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import runpy

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
study = runpy.run_path(str(HERE / "sparse_coverage.py"))


def export(out):
    source = HERE / "evidence/sparse_coverage.csv.gz"
    if sha256(source.read_bytes()).hexdigest() != "3bf8c5d379e7d649266cb18fb52502f72cd6cacb28949d61d5d83248cf2ad14b":
        raise ValueError("Original attempt records changed")
    ref = pd.read_csv(source)
    study["check_keys"](ref)
    with out.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["name", "rep", "persons", "raters", "scores"])
        for row in ref.itertuples():
            case = study["CASES"][row.name]
            data = study["STUDY"]["ratings"](case, row.rep)
            scores = data.Score.to_numpy()
            if (np.isfinite(scores).sum() != row.observed or
                    not np.isin(scores[~np.isnan(scores)], np.arange(4)).all()):
                raise ValueError("Invalid score transfer")
            # Fixed widths preserve identifiers, ties and the positions of missing scores.
            writer.writerow([row.name, row.rep, "".join(data.Person.str[1:]),
                             "".join(data.Rater.str[1:]),
                             "".join(data.Score.fillna(9).astype(int).astype(str))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    export(parser.parse_args().out)
