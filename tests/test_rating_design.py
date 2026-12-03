import itertools

import numpy as np
import pandas as pd
import pytest

from mfrmpy import RatingDesign


def matrices():
    q = pd.DataFrame([[1, 0], [0, 1], [1, .5]], index=pd.Index(["C", "L", "Mix"], name="Item"),
                     columns=["content", "language"])
    index = pd.MultiIndex.from_product([q.index, ["R1", "R2"], [1, 2, 3]], names=["Item", "Rater", "Score"])
    a = pd.DataFrame([(2 - k, -(k - 1) * (r == "R2"), int(k == 2)) for _, r, k in index],
                     index=index, columns=["difficulty", "severity", "width"])
    return q, a


def make_design(q=None, a=None):
    original_q, original_a = matrices()
    return RatingDesign(q_matrix=original_q if q is None else q, a_matrix=original_a if a is None else a)


def test_named_design_probabilities_and_tam_axes():
    q, a = matrices()
    design = make_design(q.iloc[::-1], a.sample(frac=1, random_state=3))
    # One extra constant 'difficulty' per category cancels in the normalization.
    params = {"severity": np.log(2), "width": np.log(3), "difficulty": np.log(2)}
    theta = {"language": 2 * np.log(2), "content": np.log(2)}
    p = design.probabilities(coefficients=params, theta=theta)
    np.testing.assert_allclose(p.loc[("Mix", "R1")], np.array([1, 6, 4]) / 11)
    np.testing.assert_allclose(p.loc[("Mix", "R2")], np.array([1, 3, 1]) / 5)
    assert p.columns.to_list() == [1, 2, 3]
    data = pd.DataFrame(dict(Essay=["A", "B", "A", "B", "A", "A"],
                             Item=["Mix", "L", "Mix", "Mix", "Mix", "C"],
                             Rater=["R1", "R2", "R1", "R1", "R1", "R2"],
                             Score=[3, 1, np.nan, 2, 2, 3]))
    bundle = design.tam_inputs(data, person="Essay", score="Score")
    j = bundle["profiles"].query("Item == 'Mix' and Rater == 'R1'").index
    np.testing.assert_equal(bundle["resp"][:, j], [[2, 1], [1, np.nan]])
    np.testing.assert_equal(bundle["occurrence"][j], [1, 2])
    np.testing.assert_equal(bundle["A"][j[0]], bundle["A"][j[1]])
    np.testing.assert_equal(bundle["B"][j[1]], [[0, 0], [1, .5], [2, 1]])
    # A person still contributes two ratings if another person has a different repeat count.
    assert np.isfinite(bundle["resp"]).sum() == 5
    assert bundle["pid"] == ["A", "B"]
    assert p.index.names == ["Item", "Rater"]


def test_structural_audit_matches_direct_rank_for_cross_loadings():
    q, a = matrices()
    design = make_design(q, a)
    # For each possible subset of a small allocation, compare against the full
    # matrix with one pair of ability columns per essay and category-0 logits removed.
    pool = [("A", "C", "R1"), ("A", "C", "R2"), ("A", "Mix", "R2"),
            ("B", "Mix", "R1"), ("B", "L", "R2"), ("B", "C", "R2")]
    for size in range(1, len(pool) + 1):
        for sample in itertools.combinations(pool, size):
            ratings = pd.DataFrame(sample, columns=["Essay", "Item", "Rater"])
            rows = []
            for person, item, rater in sample:
                for k in [1, 2]:
                    row = np.zeros(7)
                    start = 0 if person == "A" else 2
                    row[start:start + 2] = k * q.loc[item]
                    row[4:] = a.loc[(item, rater, k + 1)] - a.loc[(item, rater, 1)]
                    rows.append(row)
            weights = np.array([0, 0, 0, 0, 0, 1, 0])
            expected = np.linalg.matrix_rank(rows) == np.linalg.matrix_rank([*rows, weights])
            out = design.check_contrast(ratings, person="Essay", weights={"severity": 1})
            assert out["estimable"] == expected
            assert out["basis"] == "planned"


def test_missing_shared_rating_changes_contrast_support():
    design = make_design()
    pairs = pd.DataFrame({"Essay": ["e", "e"], "Item": ["C", "C"], "Rater": ["R1", "R2"],
                          "Score": [2, np.nan]})
    args = dict(person="Essay", weights={"severity": 1})
    assert design.check_contrast(pairs, **args)["estimable"]
    result = design.check_contrast(pairs, score="Score", **args)
    assert result["estimable"] is False and result["n_ratings"] == 1
    assert result["basis"] == "observed"


def test_event_inputs_preserve_roles_repeats_and_source_positions():
    design = make_design()
    df = pd.DataFrame(dict(Author=["R1", "absent", "R2", "R1"], Rater=["R2","R1","R1","R2"],
                           Script=["same", None, "same", "same"], Item=["Mix"]*4,
                           Score=[3, np.nan, 1, 2]), index=[5, 8, 5, 5])
    e = design.event_inputs(df, person="Author", score="Score",
                            shared_ids=[("Author", "Rater")], context=["Script"])
    np.testing.assert_equal(e["row_position"], [0, 2, 3])
    np.testing.assert_equal(e["y"], [2, 0, 1])
    assert e["levels"]["Rater"] == e["levels"]["Author"] == ("R1", "R2")
    assert e["levels"]["Script"] == ("same",)
    np.testing.assert_equal(e["index"]["Rater"], [1, 0, 1])
    np.testing.assert_equal(e["index"]["Author"], [0, 1, 0])
    recovered = e["profiles"].iloc[e["profile"]].reset_index(drop=True)
    pd.testing.assert_frame_equal(recovered, df.iloc[e["row_position"]][["Item","Rater"]].reset_index(drop=True))
    np.testing.assert_equal(e["B"][e["profile"][0]], [[0, 0], [1, .5], [2, 1]])
    e["A"][:] = 0
    assert np.any(design.event_inputs(df, person="Author", score="Score")["A"])
    # Input IDs that collide only across roles must not silently merge.
    with pytest.raises(ValueError, match="Ambiguous"):
        design.event_inputs(df.assign(Author=1, Peer="1"), person="Author", score="Score",
                            shared_ids=[("Author", "Peer")])
    for kwargs in (dict(context=["Score"]), dict(context=["NoSuch"]), dict(context="Script"),
                   dict(shared_ids=[("Author", "Rater"), ("Author", "Script")])):
        with pytest.raises(ValueError):
            design.event_inputs(df, person="Author", score="Score", **kwargs)


def test_invalid_designs_and_ratings():
    q, a = matrices()
    for invalid in (a.iloc[1:], pd.concat([a, a.iloc[[0]]]), a.astype(complex), a * np.nan):
        with pytest.raises(ValueError):
            make_design(a=invalid)
    for invalid in (q.rename_axis("wrong"), q.iloc[1:], q.set_axis(["C", "C", "L"]), q * np.inf):
        with pytest.raises(ValueError):
            make_design(q=invalid)
    with pytest.raises(ValueError, match="consecutive"):
        make_design(a=a.rename(index={2: 9}, level="Score"))
    design = make_design()
    df = pd.DataFrame(dict(Essay=["e"], Item=["C"], Rater=["R1"], Score=[3]))
    for bad in [df.assign(Item="other"), df.assign(Score=1.2), df.assign(Score=True), df.assign(Essay=" ")]:
        with pytest.raises(ValueError):
            design.tam_inputs(bad, person="Essay", score="Score")
    with pytest.raises(ValueError, match="Ambiguous"):
        design.tam_inputs(pd.concat([df.assign(Essay=1), df.assign(Essay="1")]), person="Essay", score="Score")
    for weights in ({}, {"width": 0}, {"wrong": 1}, {"width": np.inf}):
        with pytest.raises(ValueError):
            design.check_contrast(df, person="Essay", weights=weights)
    with pytest.raises(ValueError, match="theta"):
        design.probabilities(theta={"content": 0}, coefficients=dict.fromkeys(a.columns, 0))


def test_single_item_axis_and_nonunit_loadings():
    q = pd.DataFrame({"trait": [-1.]}, index=pd.Index(["i"], name="Item"))
    a = pd.DataFrame({"difficulty": [5, 3]}, index=pd.MultiIndex.from_tuples(
        [("i", 2), ("i", 3)], names=["Item", "Score"]))
    design = make_design(q, a)
    p = design.probabilities(theta={"trait": np.log(2)}, coefficients={"difficulty": 0})
    np.testing.assert_allclose(p.iloc[0], [2 / 3, 1 / 3])
    d = pd.DataFrame(dict(Person=[1], Item=["i"], Score=[2]))
    assert not design.check_contrast(d, person="Person", weights={"difficulty": 1})["estimable"]


def test_contrast_audit_respects_coefficient_units():
    q, a = matrices()
    d = pd.DataFrame(dict(Essay=["e", "e"], Item=["C", "C"], Rater=["R1", "R2"]))
    a["width"] *= 1e18
    design = make_design(q, a)
    assert design.check_contrast(d, person="Essay", weights={"severity": 1})["estimable"]
    # At a single rater, a severity difference remains unsupported.
    assert not design.check_contrast(d.iloc[:1], person="Essay", weights={"severity": 1})["estimable"]
