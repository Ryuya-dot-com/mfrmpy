"""Public checks for planned and observed prompt-specific slope contrasts."""
import numpy as np
import pandas as pd
import pytest

from mfrmpy.explanatory import check_prompt_contrast


def panel():
    # P0 and P2 are the only prompts to which both A and B contribute.
    records = []
    for p, m in enumerate([-1, -1, 1, 1]):
        for a in ["AB", "B", "AB", "A"][p]:
            for delta in [-1, 1]:
                key = f"{p}/{a}/{delta}"
                for r in (a, "C"):
                    records.append([f"P{p}", key, r, m, m + delta, int(r == "C")])
    return pd.DataFrame(records, columns=["Prompt", "Work", "Rater", "M", "X", "Mark"])


def audit(data, **kwargs):
    options = dict(work="Work", prompt="Prompt", rater="Rater", difference=("A", "B"),
                   feature="X", prompt_mean="M", score="Mark")
    return check_prompt_contrast(data, **(options | kwargs))


def summary(result):
    return result["contrasts"].set_index(["scope", "target"])


def test_indirect_design_loses_just_between():
    data = panel()
    result = audit(data)
    assert result["difference"] == ("A", "B") and result["mean_source"] == "supplied"
    assert len(result["deletions"]) == 16
    planned = summary(result).loc["planned"]
    assert (planned.status == "supported").all()
    assert (planned.direct_works == 0).all() and (planned.link == "indirect").all()
    assert (planned.common_prompts == 2).all()
    assert planned.loc["between", "critical_prompts"] == ("P0", "P2")
    assert not planned.loc["between", "all_deletions_supported"]
    assert planned.loc["within", "all_deletions_supported"]
    table = result["deletions"].query("omitted_prompt == 'P0' and scope == 'planned'")
    assert table.status.tolist() == ["not_estimable", "supported"]
    assert result["links"].works.tolist() == [6, 6, 6, 6]
    assert result["prompts"].first_works.tolist() == [2, 0, 2, 2]
    assert result["prompts"].second_works.tolist() == [2, 2, 2, 0]
    assert not result["prompts"].direct_works.any()


def test_distinct_works_centering_and_multi_rater_overlap():
    df = pd.DataFrame(
        [("a", "A", 0., 0), ("a", "B", 0., 0), ("a", "C", 0., 1),
         ("b", "A", 1., 2), ("b", "B", 1., None), ("c", "A", 5., None)],
        columns=["Work", "Rater", "X", "Mark"]).assign(Prompt="作文")
    result = audit(df, prompt_mean=None)
    assert result["mean_source"] == "planned_works"
    assert result["prompts"].iloc[0].to_dict() == dict(
        prompt="作文", works=3, mean=2., shared_works=2, scored_by_two_or_more=1,
        discordant_works=1, first_works=3, second_works=2, direct_works=2)
    c = summary(result)
    assert c.loc[("planned", "within"), "direct_works"] == 2
    assert c.loc[("planned", "within"), "estimable"]
    assert not c.loc[("planned", "between"), "estimable"]
    assert c.loc[("discordant", "within"), "link"] == "indirect"
    assert c.loc[("discordant", "within"), "direct_works"] == 0
    assert (result["deletions"].status == "no_comparisons").all()


def test_shared_prompts_and_numeric_proxy_do_not_prove_between_support():
    df = panel()
    df = df[(df.Work.str.contains("/A/")) == (df.M > 0)].copy()
    df["X"] = df.X + df.Prompt.map({"P0": -.2, "P1": .2, "P2": -.1, "P3": .1})
    oracle = summary(audit(df)).loc["planned"]
    proxy = summary(audit(df, prompt_mean=None)).loc["planned"]
    assert oracle.loc["between", "status"] == "not_estimable"
    assert proxy.loc["between", "estimable"]
    assert proxy.loc["between", "status"] == "no_common_prompt"
    assert not proxy.loc["between", "all_deletions_supported"]
    assert (proxy.common_prompts == 0).all() and (proxy.link == "indirect").all()
    assert proxy.loc["within", "status"] == "supported"


def test_constant_decimal_within_each_prompt_has_no_within_support():
    rows = [(str(i), f"{i}/{j}", r, m) for i, m in enumerate([.1, .2, .4])
            for j in range(3) for r in ("A", "B")]
    df = pd.DataFrame(rows, columns=["Prompt", "Work", "Rater", "X"])
    result = audit(df, prompt_mean=None, score=None)
    c = summary(result).loc["planned"]
    assert c.loc["between", "all_deletions_supported"]
    assert c.loc["within", "status"] == "not_estimable"
    assert result["prompts"]["mean"].tolist() == [.1, .2, .4]


def test_assignments_do_not_disappear_when_scores_are_tied_or_missing():
    data = panel()
    data.loc[data.Prompt == "P0", "Mark"] = 0
    data.loc[(data.Prompt == "P2") & (data.Rater == "B"), "Mark"] = np.nan
    marked = audit(data)
    planned = audit(data.drop(columns="Mark"), score=None)
    pd.testing.assert_frame_equal(summary(marked).loc["planned"], summary(planned).loc["planned"])
    c = summary(marked).loc["discordant"]
    assert c.loc["between", "status"] == "not_estimable"
    assert c.loc["within", "status"] == "supported"
    for value in (0, None, pd.NA):
        assert (summary(audit(data.assign(Mark=value))).loc["discordant"].status == "no_comparisons").all()


def test_disconnected_and_single_ratings():
    parts = panel()
    parts.loc[(parts.Rater == "C") & parts.Work.str.contains("/B/"), "Rater"] = "D"
    assert (audit(parts)["contrasts"].status == "disconnected").all()
    singles = parts[parts.Rater.isin(["A", "B"])]
    assert (audit(singles)["contrasts"].status == "no_comparisons").all()
    assert audit(singles)["links"].empty


def test_row_order_scale_direction_and_repeated_input_index():
    df = panel()
    expected = audit(df)
    changed = df.sample(frac=1, random_state=11)
    changed.index = [0] * len(df)
    changed[["M", "X"]] = 5 - changed[["M", "X"]] * 12
    original = changed.copy()
    obtained = audit(changed, difference=["B", "A"])
    for key in ["links", "deletions", "contrasts"]:
        pd.testing.assert_frame_equal(obtained[key], expected[key])
    pd.testing.assert_frame_equal(changed, original)


@pytest.mark.parametrize("bad, message", [
    ({"difference": ("A", "A")}, "distinct"),
    ({"difference": ("A", "D")}, "observed"),
    ({"difference": "AB"}, "ordered pair"),
    ({"prompt_mean": "X"}, "distinct columns"),
    ({"rater": "unknown"}, "distinct columns"),
])
def test_invalid_roles(bad, message):
    with pytest.raises(ValueError, match=message):
        audit(panel(), **bad)


@pytest.mark.parametrize("column, value, message", [
    ("Prompt", "elsewhere", "one prompt"), ("Rater", "", "Blank"),
    ("Work", None, "Missing"), ("X", 0., "one feature"),
    ("M", 0., "one prompt mean"), ("X", np.inf, "finite"),
    ("M", np.nan, "finite"), ("Mark", 1.5, "integer"), ("Mark", np.inf, "integer"),
])
def test_invalid_values(column, value, message):
    data = panel()
    if column in ("M", "X", "Mark"):
        data[column] = data[column].astype(float)
    data.loc[0, column] = value
    with pytest.raises(ValueError, match=message):
        audit(data)


def test_duplicate_and_ambiguous_labels():
    data = panel()
    with pytest.raises(ValueError, match="one assignment"):
        audit(pd.concat([data, data.iloc[:1]]))
    data.loc[0, "Work"] = " " + data.loc[0, "Work"]
    with pytest.raises(ValueError, match="Ambiguous"):
        audit(data)


def test_common_anchor_counts_all_links_but_uses_only_independent_rows(monkeypatch):
    import mfrmpy.explanatory as api

    seen = []
    original = api.RowSpace

    def record(matrix):
        seen.append(matrix.shape)
        return original(matrix)

    monkeypatch.setattr(api, "RowSpace", record)
    df = pd.DataFrame(dict(Rater=list("ABCDEFGHIJKLMNOPQRSTUVWX"), Mark=[0]*12 + [1]*12))
    result = audit(df.assign(Work="common", Prompt="P", M=0., X=0.))
    assert seen == [(23, 72), (23, 72)]
    assert result["links"].groupby("scope").size().to_dict() == {"planned": 276, "discordant": 144}
    assert summary(result).loc[("discordant", "between"), "link"] == "indirect"


def test_unavailable_rank_does_not_become_evidence(monkeypatch):
    import mfrmpy.explanatory as api

    original = api.RowSpace
    monkeypatch.setattr(api, "RowSpace", lambda m: original(m, max_dense_cells=0))
    out = audit(panel())
    for key in ("contrasts", "deletions"):
        assert out[key].estimable.isna().all()
        assert (out[key].status == "not_evaluated").all()
    assert not out["contrasts"].all_deletions_supported.any()
