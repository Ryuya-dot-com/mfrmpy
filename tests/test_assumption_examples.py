from pathlib import Path

import numpy as np
import pandas as pd

from mfrmpy import compare_assumptions


def test_archived_examples_match_original_posteriors_and_ratings(monkeypatch):
    examples = Path(__file__).resolve().parents[1] / "examples" / "peer_pymc"
    monkeypatch.syspath_prepend(str(examples))
    from sensitivity import comparisons

    saved = pd.read_csv(examples / "sensitivity_results.csv")
    schools = pd.read_csv(examples / "group_scale_results.csv").set_index(["case", "target"])
    peers = pd.read_csv(examples / "parameters.csv").set_index(["model", "lkj_eta", "parameter"])
    peer_cases = {"shared_script": "ordinal", "deviation_HN0.5": "ordinal_content_hn0.5",
                  "deviation_HN1.0": "ordinal_content_hn1.0"}
    for name, frame, cases, args in comparisons():
        data = frame.sample(frac=1, random_state=31)
        archive = saved.loc[saved.example.eq(name)]
        result = compare_assumptions(data, cases, **args, saved=archive)
        summary = result["summary"].set_index("scenario")
        assert summary.n_ratings.tolist() == [480] * 3
        for case, row in summary.iterrows():
            if name.startswith("school"):
                target = "relative_severity_difference" if name == "school_raters" else args["target"]
                original = schools.loc[(case, target)]
            else:
                target = "severity_" + "_minus_".join(args["difference"])
                original = peers.loc[(peer_cases[case], 1., target)]
            fields = ["mean", "low95", "high95"]
            np.testing.assert_allclose(row[fields].to_numpy(float), original[fields].to_numpy(float),
                                       rtol=0, atol=1e-14)
        if name == "between_panels":
            assert summary.n_direct_ratings.tolist() == [6, 0, 0]
            assert summary.support.tolist() == ["observed", "assumption_dependent", "assumption_dependent"]
            refs = result["ratings"]
            direct = data.iloc[refs.loc[refs.direct_match, "row_position"]]
            assert set(zip(direct.Script, direct.Rater)) == {(s, r) for s in "BCD" for r in ("A1", "A2")}
            assert set(direct.Item) == {"Content"}
        elif name == "within_panel":
            assert summary.n_direct_ratings.tolist() == [18] * 3
        elif name == "school_raters":
            assert summary.n_direct_ratings.tolist() == [160] * 3
        else:
            assert summary.support.tolist() == ["linked", "linked", "unlinked"]
            assert result["ratings"].direct_match.isna().all()
