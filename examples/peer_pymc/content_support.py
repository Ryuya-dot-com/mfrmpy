"""Check severity contrasts without population priors, given the classroom allocation."""
import argparse
from pathlib import Path

import pandas as pd

from peer_design import peer_model


def check_support(rows):
    results = []
    for varying in (False, True):
        for scope, data in [("content", rows.loc[rows.Item.eq("Content")]), ("all", rows)]:
            model = peer_model(data, vary_content=varying)
            for actor in ["A2", "B2"]:
                audit = model.contrast((actor, "A1")).report()
                results.append(dict(varying_content=varying, scope=scope, n=audit["n_ratings"],
                                    contrast=f"{actor}-A1", estimable=audit["estimable"]))
    return pd.DataFrame(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ratings", type=Path)
    args = parser.parse_args()
    print(check_support(pd.read_csv(args.ratings)).to_string(index=False))
