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
            assert summary.fixed_scale_support.tolist() == ["observed", "assumption_dependent", "assumption_dependent"]
            assert summary.support.eq("scale_unverified").all()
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


def test_two_school_checks_use_original_categories_and_matched_items(monkeypatch):
    import pytest

    folder = Path(__file__).resolve().parents[1] / "examples" / "peer_pymc"
    monkeypatch.syspath_prepend(str(folder))
    import workflow as wf

    rows = pd.read_csv(folder / "school_ratings.csv")
    shuffled = rows.sample(frac=1, random_state=42)
    model, contrast = wf.design(shuffled)
    pairs = wf.paired_rows(shuffled, model, contrast)
    assert pairs.groupby(level="School").size().to_dict() == {"A": 40, "B": 40}
    observed = wf.discrepancies(np.array(model.scores)[model.y], model.scores, pairs)
    assert observed["A mean R1 minus R3 score"] == pytest.approx(.65)
    assert observed["B mean R1 minus R3 score"] == pytest.approx(1.3)
    assert observed["B minus A matched score gap"] == pytest.approx(.65)
    assert observed["Proportion scoring 1"] == pytest.approx((rows.Score == 1).mean())
    assert observed["B share differing by at least 2"] == pytest.approx(.375)
    for stage in ["prior", "posterior"]:
        table = pd.read_csv(folder / "checked" / f"{stage}.csv")
        for name in wf.PRIORS:
            part = table.loc[table.scenario.eq(name)].set_index("statistic")
            assert part.index.is_unique and set(part.index) == set(observed)
            np.testing.assert_allclose(part.observed, [observed[k] for k in part.index])
            assert ((part.observed < part.low95) | (part.observed > part.high95)).equals(part.outside)
    model, _ = wf.design(rows)
    saved = pd.read_csv(folder / "checked" / "sensitivity.csv")
    restored = compare_assumptions(rows, dict.fromkeys(wf.PRIORS, model), target="severity_difference",
                                   **wf.TARGET, saved=saved)["summary"]
    assert restored.n_direct_ratings.tolist() == [160] * 3
    np.testing.assert_allclose(restored.mean_change, saved.mean_change, atol=1e-12)
    assert saved.hold.isna().all() and saved.divergences.eq(0).all()
    assert saved.low95.lt(0).all() and saved.high95.gt(0).all()
    with pytest.raises(ValueError, match="shared ratings"):
        wf.design(rows.loc[rows.retained])


def test_workflow_rejects_swapped_scenario_files(monkeypatch, tmp_path):
    import pytest

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples" / "peer_pymc"))
    import workflow as wf

    for name in wf.PRIORS:
        (tmp_path / name).mkdir()
        for key in ("prior", "prior_predictive", "constant_data", "observed_data"):
            (tmp_path / name / f"{key}.nc").write_bytes(name.encode())
    wf.save_inventory(tmp_path, "prior")
    wf.check_inventory(tmp_path, "prior")
    (tmp_path / "wide" / "prior_predictive.nc").write_bytes(b"baseline")
    with pytest.raises(ValueError, match="scenario mismatch"):
        wf.check_inventory(tmp_path, "prior")
