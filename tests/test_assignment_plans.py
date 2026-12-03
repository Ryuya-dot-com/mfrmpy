from io import StringIO
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mfrmpy import RatingDesign


def design(items=("i",)):
    q = pd.DataFrame({"ability": np.arange(1, len(items)+1)}, index=pd.Index(items, name="item"))
    index = pd.MultiIndex.from_product([items, [1, 2]], names=["item", "score"])
    a = pd.DataFrame({"last_item": [float(i == items[-1] and k == 2) for i, k in index]}, index=index)
    return RatingDesign(q_matrix=q, a_matrix=a)


def test_classroom_allocations_match_independent_connected_components_and_csv(monkeypatch):
    examples = Path(__file__).resolve().parents[1] / "examples" / "peer_pymc"
    monkeypatch.syspath_prepend(str(examples))
    from assignments import classroom_plans

    result = classroom_plans()
    expected = pd.read_csv(examples / "assignment_summary.csv")
    pd.testing.assert_frame_equal(pd.read_csv(StringIO(result["summary"].to_csv(index=False))), expected)
    records = result["evidence"].reset_index()
    pd.testing.assert_frame_equal(records, pd.read_csv(examples / "assignment_evidence.csv"), check_dtype=False)
    roster = pd.read_csv(examples / "peer_ratings.csv")
    for case, summary in result["summary"].groupby("scenario"):
        # With free performance-specific content, all within-panel performances
        # are local. Adding A2 to panel 1 joins precisely panels 1 and 8.
        panel = roster.groupby("Rater").Panel.first().to_dict()
        if case == "invite_A2":
            panel = {r: 1 if p == panel["A2"] else p for r, p in panel.items()}
        assert list(summary.estimable) == [panel[a] == panel[b]
                                          for a, b in zip(summary.first_rater, summary.second_rater)]
    pair = records.loc[records.first_rater.eq("A2")]
    assert set(zip(pair.scenario, pair.Rater, pair.Speaker, pair.Item)) == {
        ("invite_A2", r, "C3", "Content") for r in ("A2", "A1")}
    assert pair.loc[pair.source.eq("candidate"), "row_position"].tolist() == [0]
    assert roster.iloc[pair.loc[pair.source.eq("baseline"), "row_position"]].Rater.tolist() == ["A1"]


def test_independent_candidates_missing_cells_indirect_group_contrast_and_provenance():
    rows = pd.DataFrame([("A","w1","R1"), ("A","w1","R2"), ("A","w2","R2"), ("A","w2","R3"),
                         ("B","w1","R1")], columns=["school","work","judge"]).assign(item="i")
    rows.index = [7] * len(rows)
    addition = rows.iloc[[-1]].assign(judge="R3")
    other = addition.assign(work="w2")
    kw = dict(person="work", rater="judge", group="school", group_difference=("B", "A"),
              units={"ability": ("school", "work")}, differences=[("R3","R1")])
    result = design().compare_assignments(rows.assign(score=np.nan), {"join": addition, "other": other}, **kw)
    summary = result["summary"]
    assert summary.status.tolist() == ["missing_target", "estimable", "not_estimable"]
    assert summary.newly_estimable.tolist() == [False, True, False]
    assert summary.evidence_kind.iloc[1] == "indirect"
    evidence = result["evidence"].reset_index()
    assert len(evidence) == 6 and set(evidence.judge) == {"R1", "R2", "R3"}
    for row in evidence.itertuples():
        source = rows if row.source == "baseline" else addition
        assert row.judge == source.iloc[row.row_position].judge
    # A numeric ID and its text spelling in mutually exclusive additions never meet.
    new = rows.iloc[0:1].assign(work=123)
    design().compare_assignments(rows, {"number": new, "text": new.assign(work="123")}, **kw)


def test_unequal_loadings_preserve_rater_contrast_in_every_row_order():
    q = pd.DataFrame({"ability": [.05, 1.]}, index=pd.Index(["weak", "regular"], name="item"))
    index = pd.MultiIndex.from_product([q.index, [0, 1]], names=["item", "score"])
    a = pd.DataFrame({"step": [0., .4, 0., .7]}, index=index)
    d = RatingDesign(q_matrix=q, a_matrix=a)
    rows = pd.DataFrame(dict(work=["w"] * 3, item=["weak", "regular", "regular"],
                             judge=["A", "A", "B"], score=[0, 1, 0]))
    kw = dict(person="work", rater="judge", units={"ability": "work"})
    # Both judges rate the same regular item. Moving B to a separate work
    # removes the only shared unit and confounds its ability with B's severity.
    for data, expected in [(rows, True), (rows.assign(work=["w", "w", "v"]), False)]:
        for order in permutations(range(len(data))):
            sample = data.iloc[list(order)]
            plan = d.compare_assignments(sample, {}, differences=[("A", "B")], **kw)
            assert bool(plan["summary"].estimable.item()) is expected
            contrast = d.rater_model(sample, score="score", **kw).contrast(("A", "B"))
            assert contrast.report()["estimable"] is expected


def test_rank_evidence_without_a_matched_work_item_pair():
    # 2*eta(work,j,R1) - eta(work,i,R1) - eta(work,k,R2) = severity_R2 - severity_R1.
    d = design(("i","j","k"))
    rows = pd.DataFrame([("w","i","R1"), ("w","j","R1"), ("w","k","R2"), ("x","i","R3")],
                        columns=["work","item","judge"])
    kw = dict(person="work", rater="judge", units={"ability":"work"}, differences=[("R2","R1")])
    fixed = {"last_item": 0.}
    assert not d.compare_assignments(rows, {}, **kw)["summary"].estimable.item()
    result = d.compare_assignments(rows, {}, fixed=fixed, **kw)
    assert result["summary"].evidence_kind.item() == "design_rows"
    positions = result["evidence"].index.get_level_values("row_position").tolist()
    assert positions == [0, 1, 2]
    observed = d.rater_model(rows.iloc[positions].assign(score=1), person="work", rater="judge",
                             score="score", units=kw["units"], fixed=fixed)
    assert observed.contrast(("R2","R1")).report()["estimable"]


def test_empty_baseline_validation_scores_and_rank_limit(monkeypatch):
    data = pd.DataFrame({"work":["w","w"], "item":["i","i"], "judge":["a","b"], "score":[None,"unused"]})
    kw = dict(person="work", rater="judge", units={"ability":"work"}, differences=[("a","b")])
    d = design()
    assert d.compare_assignments(data.iloc[:0], {"new":data}, **kw)["summary"].status.tolist() == [
        "missing_target", "estimable"]
    for kwargs in (dict(differences=[("a","a")]), dict(differences=[("a","b")]*2),
                   dict(group_difference=("A","B"))):
        with pytest.raises(ValueError):
            d.compare_assignments(data, {}, **{**kw, **kwargs})
    with pytest.raises(ValueError, match="baseline"):
        d.compare_assignments(data, {"baseline":data}, **kw)
    with pytest.raises(ValueError):
        d.compare_assignments(data, {"bad":data.drop(columns="work")}, **kw)
    from mfrmpy import _rater_model
    from mfrmpy._core.design_rank import RowSpace
    monkeypatch.setattr(_rater_model, "RowSpace", lambda m, n: RowSpace(m, n, max_dense_cells=0))
    audit = d.compare_assignments(data, {}, **kw)
    assert audit["summary"].status.item() == "not_evaluated"
    assert pd.isna(audit["summary"].estimable.item()) and audit["evidence"].empty
