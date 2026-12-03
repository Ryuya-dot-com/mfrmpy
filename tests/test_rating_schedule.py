import json

import numpy as np
import pandas as pd
import pytest

from mfrmpy import check_presentation_order, check_rating_schedule, generate_rating_schedule


def essays():
    return pd.DataFrame({"Student": [1, 1, 2, 3, 3], "Submission": ["a", "b", "c", "d", "e"],
                         "Prompt": ["argument", "narrative", "argument", "narrative", "argument"],
                         "Pages": [2, 3, 2, 4, 1]})


ROLES = dict(unit="Student", work="Submission", task="Prompt")


def test_written_works_generate_and_audit_with_unequal_loads():
    works = essays()
    works["Marker"] = "m1"
    before = works.copy()
    refs = pd.DataFrame({"Student": [90, 91], "Submission": ["x", "y"],
                         "Prompt": ["argument", "narrative"], "Pages": [3, 2]})
    options = dict(window_sizes={"start": 2, "middle": 2, "end": 1}, references=refs,
                   reference_budget={"start": 1, "middle": 2, "end": 1}, seed=17, rater="Marker", **ROLES)
    schedule = generate_rating_schedule(works, **options)
    pd.testing.assert_frame_equal(schedule, generate_rating_schedule(works, **options))
    pd.testing.assert_frame_equal(works, before)
    actual = schedule.loc[~schedule.Reference, works.columns].sort_values("Submission").reset_index(drop=True)
    pd.testing.assert_frame_equal(actual, works)
    assert schedule.Presentation.tolist() == list(range(1, 10))
    assert schedule.Exposure[~schedule.Reference].tolist() == (
        schedule[~schedule.Reference].groupby("Student").cumcount() + 1).tolist()
    assert schedule.Marker.eq("m1").all()
    log = schedule.assign(Done=~(schedule.Reference & schedule.Window.eq("end")))
    report = check_rating_schedule(log, observed="Done", rater="Marker", **ROLES)
    json.dumps(report, allow_nan=False)
    assert [w["reference_presentations"] for w in report["planned"]["windows"]] == [1, 2, 1]
    assert all("reference_works" in w for w in report["planned"]["windows"])
    def end_versus_start(part):
        return next(c for c in part["contrasts"] if c["unit"] == "work"
                    and c["difference"] == ["end", "start"] and c["factor"] == "window")
    path = end_versus_start(report["planned"])
    assert path["estimable"] and len(path["path"]) == 2
    assert end_versus_start(report["observed"])["estimable"] is False


def test_task_free_numeric_windows_and_odd_total_reference_budget():
    works = pd.DataFrame({"Unit": ["p1", "p1", "p2"], "Work": ["w1", "w2", "w3"]})
    refs = pd.DataFrame({"Unit": ["p3"], "Work": ["benchmark"]})
    plan = generate_rating_schedule(works, task=None, window_sizes={1: 1, 2: 0, 3: 2},
                                    references=refs, reference_budget=5, seed=2)
    report = check_rating_schedule(plan, task=None)["planned"]
    assert [w["reference_presentations"] for w in report["windows"]] == [2, 2, 1]
    assert "Task" not in plan and all(c["factor"] != "task" for c in report["contrasts"])
    assert all("task" not in row for row in report["position_counts"])
    assert report["presentations"] == 8


def test_no_reference_media_specific_and_generic_views_agree():
    works = essays().rename(columns={"Student": "Speaker", "Submission": "Recording", "Prompt": "Task"})
    plan = generate_rating_schedule(works, unit="Speaker", work="Recording",
                                    window_sizes={"X": 2, "Y": 3}, seed=4)
    assert not plan.Reference.any()
    audio = check_presentation_order(plan)["planned"]
    generic = check_rating_schedule(plan, unit="Speaker", work="Recording")["planned"]
    assert audio["task_positions"] == generic["position_counts"]
    for old, new in zip(audio["contrasts"], generic["contrasts"], strict=True):
        assert ("unit" if old["unit"] == "speaker" else "work") == new["unit"]
        for key in ("factor", "difference", "estimable", "path"):
            assert old.get(key) == new.get(key)


@pytest.mark.parametrize(("options", "error"), [
    ({"window_sizes": {"A": 4}}, "sum"),
    ({"window_sizes": {"A": 5, "B": 0}}, "at least one"),
    ({"window_sizes": {"A": True}}, "integers"),
    ({"window_sizes": {"A": 5, " ": 1}}, "missing ID"),
    ({"reference_budget": 1}, "reference inventory"),
    ({"reference_budget": {"unknown": 1}}, "unknown window"),
    ({"reference_budget": -1}, "nonnegative"),
    ({"reference_budget": 1, "references": essays().iloc[:1]}, "distinct work"),
])
def test_invalid_plans(options, error):
    options = {"window_sizes": {"A": 5}, **options}
    with pytest.raises(ValueError, match=error):
        generate_rating_schedule(essays(), **ROLES, **options)


def test_inventory_errors_keep_ids_and_output_columns_unambiguous():
    with pytest.raises(ValueError, match="reserved"):
        generate_rating_schedule(essays().assign(Window="x"), **ROLES, window_sizes={"x": 5})
    with pytest.raises(ValueError, match="missing ID"):
        generate_rating_schedule(essays().assign(Student=np.nan), **ROLES, window_sizes={"x": 5})
    with pytest.raises(ValueError, match="one rater"):
        generate_rating_schedule(essays().assign(Rater=["r", "r", "s", "s", "s"]), **ROLES, window_sizes={"x": 5})
