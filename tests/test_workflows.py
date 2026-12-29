"""The same inputs follow a comparison from preflight to a saved analysis."""
import pandas as pd
import pytest

import mfrmpy as mf

COLUMNS = dict(person="Person", facets=["Rater", "Task", "Criterion"], score="Score",
               rating_min=0, rating_max=5)
PAIR = dict(facet="Rater", difference=("R1", "R2"))


def test_shared_preflight_preserves_support_and_does_not_fit(monkeypatch):
    data = mf.load_example()
    from mfrmpy._core import engine
    monkeypatch.setattr(engine, "mfrm_estimate", lambda *a, **kw: pytest.fail("unexpected fit"))
    assert "comparisons" not in mf.check_design(data, **COLUMNS)
    confounded = data[data.Task.eq("Task1") == data.Rater.isin(["R1", "R3"])]
    for ratings, ok in [(data, True), (confounded, False)]:
        source = mf.check_rater_contrast(ratings, **COLUMNS, rater="Rater", difference=PAIR["difference"])
        check = mf.check_design(ratings, **COLUMNS, interval_requests=[PAIR])
        item, = check["comparisons"]
        assert all(item[key] == value for key, value in source.items())
        assert check["ok"] == item["ready"] == ok
        assert "30 shared IDs" in check["summary"]
        if not ok:
            assert item["status"]=="unsupported" and "confounding" in check["summary"]
    pairs = [dict(facet="Rater", difference=p) for p in
             [("R1", "R3"), ("R2", "R4"), ("R4", "R2"), ("R1", "R2")]]
    batch = mf.check_design(confounded, **COLUMNS, interval_requests=pairs)
    assert not batch["design_ok"] and "4 of 4 pairs need review" in batch["summary"]
    assert batch["comparisons"][-1]["status"] == "unsupported"
    invalid = mf.check_design(data.assign(Score="bad"), **COLUMNS, interval_requests=[PAIR])
    assert not invalid["ok"] and invalid["status"]=="invalid_input" and invalid["comparisons"]==[]


def test_custom_rubric_missingness_and_selection():
    data = mf.load_example().rename(columns={"Person":"ID", "Rater":"Judge"})
    data.Score = data.Score * 10
    data.loc[0,"Score"] = 99
    args = dict(person="ID", design="Judge + Task + Criterion", score="Score", missing_codes=99,
                rating_levels=[0,10,20,30,40,50], selection="unknown")
    pairs = [dict(facet="Judge",difference=p) for p in [("R1","R2"),("R3","R1")]]
    z = mf.check_design(data, **args, interval_requests=pairs)
    assert z["design_ok"] and not z["ok"] and z["status"]=="comparison_review"
    assert [t["difference"] for t in z["comparisons"]]==[["R1","R2"],["R3","R1"]]
    assert z["rating_scale"]["missing_counts"] == (1,)
    pd.testing.assert_frame_equal(z["rating_scale"]["original"], data[["Score"]])
    for t in z["comparisons"]:
        assert t["included_rows"]==959 and t["score_support"]["rating_max"]==5
        assert not t["ready"] and "selection" in t["advice"]


def test_check_requested_pairs_rejects_unhandled_models():
    data = mf.load_example()
    for kw in [dict(random=["Rater"]),dict(workflow="gd"),dict(hierarchy={"performance":"Script"})]:
        with pytest.raises(ValueError,match="additive"):
            mf.check_design(data,**COLUMNS,**kw,interval_requests=[PAIR])
    with pytest.raises(ValueError,match="difference pair"):
        mf.check_design(data,**COLUMNS,interval_requests=[dict(facet="Rater")])
    with pytest.raises(ValueError,match="trimmed"):
        mf.check_design(data,**COLUMNS,interval_requests=[dict(facet="Rater",difference=(" R1","R2"))])


def test_table_names_reuse_outputs_roundtrip(tmp_path):
    data = mf.load_example()
    outputs = ["fair_average","reliability","person_scores","agreement_summary","pairwise_agreement"]
    small = data[data.Person.isin(data.Person.unique()[:8])]
    a = mf.fit(small, **COLUMNS, method="MML", outputs=outputs)
    b = mf.fit(small, **COLUMNS, method="MML", outputs=["measures","agreement"])
    assert set(a["computed_outputs"])=={"measures","agreement"}
    a.save(tmp_path/"report.mfrm")
    reopened = mf.load_project(tmp_path/"report.mfrm")
    assert reopened.diagnose(outputs=outputs) is reopened
    for name in outputs:
        tables = reopened.tables(name)
        assert tables
        for (title,x,note),(original,y,source_note) in zip(tables,b.tables(name),strict=True):
            assert (title,note)==(original,source_note)
            pd.testing.assert_frame_equal(x,y)


def test_blind_log_reconciliation():
    works=pd.DataFrame({"Script":["a","b","c","d"],"Private":[1,2,3,4]})
    plan=mf.allocate_double_ratings(works,work="Script",n=4,seed=42)
    log=pd.DataFrame(dict(Script=["d","c","a"],A=[4,3,2],B=[3,4,99],keep=[True,False,True]))
    audit=mf.audit_double_ratings(plan,log,work="Script",difference=("A","B"),retained="keep",
                                  selection="planned",missing_codes=99,rating_levels=[1,2,3,4])
    assert audit["follow_up"]==[dict(work="a",status="incomplete",missing=["B"]),
                                dict(work="b",status="unrecorded",missing=["A","B"])]
    assert "1/4" in audit["summary"] and "withheld" in audit["summary"]
    assert audit["hold_reason"]=="selection_unconfirmed" and len(audit["pairs"])==4


def test_review_before_fitting_does_not_export_person_lists():
    data = mf.load_example()
    first = data.Person.isin(data.Person.unique()[:15])
    between = data.Rater.eq("R3")
    indirect = data.loc[between | (first == data.Rater.eq("R1"))].copy()
    indirect.Person = "private-" + indirect.Person.astype(str)
    indirect["Memo"] = "confidential"
    check = mf.check_design(indirect, **COLUMNS, interval_requests=[PAIR])
    assert check["ok"] and check["save_input_issues"]
    assert "connected indirectly via R1 → R3 → R2" in check["summary"]
    assert "Default project saving is blocked" in check["summary"]
    for text in ["private-", "Memo", "confidential"]:
        assert text not in check["summary"]
    split = data.loc[first == data.Rater.isin(["R1", "R3"])].reset_index(drop=True)
    check = mf.check_design(split, **COLUMNS, interval_requests=[PAIR])
    assert not check["ok"] and not check["save_input_issues"]
    assert "Withhold the difference" in check["summary"]
    assert "same work across groups" in check["summary"]


def test_planning_summary_matches_selected_design(tmp_path):
    data = pd.DataFrame([
        {"Person": str(p), "Rater": str(r), "Task": str(t),
         "Score": 0.4*p + 0.3*r + 0.2*t + 0.1*((p+r+t) % 3)}
        for p in range(8) for r in range(3) for t in range(2)
    ])
    cfg = dict(object_facet="Person", random_facets=["Rater", "Task"], score_col="Score",
               selected_plan={"Rater": 4, "Task": 2})
    args = dict(workflow="gd", gd_settings=cfg)
    check = mf.check_design(data.assign(Memo="private"), **args)
    assert check["ok"] and "saving is blocked" in check["summary"]
    fit = mf.fit(data, **args)
    text = str(fit)
    assert "Observed (Rater 3, Task 2) · G = 0.9971, Phi = 0.9575" in text
    assert "Projected (Rater 4, Task 2) · G = 0.9978, Phi = 0.9653" in text
    assert "No change was measured" in text
    assert "Negative variance estimates" in text
    fit.save(tmp_path/"plan.mfrm")
    assert text == str(mf.load_project(tmp_path/"plan.mfrm"))
    missing = str(mf.fit(data.iloc[1:], **args))
    assert "missing_cells" in missing and "zero scores" in missing and "Projected" not in missing
    del cfg["selected_plan"]
    assert "Projected" not in str(mf.fit(data, **args))


def test_shared_ids_are_not_necessarily_same_condition_matches():
    # A and B both rate every work. Only two work/criterion cells coincide.
    data = pd.DataFrame([
        ("01", "A", "C", 2), ("01", "B", "C", 1), ("01", "A", "L", 0),
        ("01", "B", "L", 2), ("02", "A", "C", 2), ("02", "B", "L", 1),
        ("03", "A", "L", 1), ("03", "B", "C", 0), ("03", "B", "L", None),
        ("04", "A", "C", 1), ("04", "A", "C", 2), ("04", "B", "L", 2),
    ], columns=["Work", "Rater", "Trait", "Mark"])
    columns = dict(person="Work", facets=["Rater", "Trait"], score="Mark")
    for first, second in (("A", "B"), ("B", "A")):
        pair = dict(facet="Rater", difference=(first, second))
        with pytest.warns(UserWarning, match="Repeated person-facet"):
            full = mf.check_design(data, **columns, interval_requests=[pair])
        info = full["comparisons"][0]["assignment"][0]
        assert (info["shared_persons"], info["matched_persons"], info["matched_cells"]) == (4, 1, 2)
        assert "distinct combinations = 2, IDs with matches = 1" in full["summary"]
        with pytest.warns(UserWarning, match="Repeated person-facet"):
            split = mf.check_design(data.iloc[4:], **columns, interval_requests=[pair])
        assert "No same-condition pairs" in split["summary"]
        assert split["comparisons"][0]["assignment"][0]["matched_cells"] == 0


def test_reuse_model_settings_and_keep_work_units():
    ratings = mf.load_example().rename(columns={"Person": "Work"})
    columns = dict(COLUMNS, person="Work", interval_requests=[PAIR])
    pcm = dict(columns, step_facet="Criterion")
    for options, model in [(columns, "RSM"), (pcm, "PCM")]:
        checked = mf.check_design(ratings, model=model, **options)
        assert checked["ok"] and checked["summary"] == mf.check_design(ratings, **options)["summary"]
    assert "30 Work IDs" in str(mf.fit(ratings, model="PCM", **pcm))
    for invalid in [dict(columns, model="PCM"), dict(pcm, model="RSM"),
                    dict(columns, model="other"), dict(pcm, model="PCM", step_facet="missing")]:
        with pytest.raises(ValueError, match="model|step facet"):
            mf.check_design(ratings, **invalid)
    with pytest.raises(ValueError, match="MFRM"):
        mf.check_design(ratings, workflow="gd", model="RSM")


def test_short_records_and_single_reader_counts_differ():
    ratings = pd.DataFrame([("a", "A", 1), ("a", "B", 2), ("b", "C", 1), ("c", "A", 2),
                            ("c", "B", 1), ("c", "C", 2)], columns=["Work", "Reader", "Score"])
    checked = mf.check_design(ratings, person="Work", facets=["Reader"], score="Score",
                              interval_requests=[dict(facet="Reader", difference=("A", "B"))])
    assert "2 of 3 Work IDs have at most two ratings" in checked["summary"]
    assert "1 of 3 Work IDs occur with only one Reader level" in checked["summary"]


def test_scope_reminder_for_a_two_level_subset():
    data = mf.load_example()
    args = dict(COLUMNS, interval_requests=[PAIR])
    for df, reduced in [(data, False), (data[data.Rater.isin(PAIR["difference"])], True)]:
        check = mf.check_design(df, **args)
        assert check["ok"]
        assert ("Only the two requested Rater levels" in check["summary"]) == reduced
        assert ("Check the intended roster" in str(mf.fit(df, **args))) == reduced
