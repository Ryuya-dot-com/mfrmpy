import json
from itertools import permutations

import pandas as pd
import pytest

import mfrmpy


AUDIO = dict(unit="Speaker", work="Recording")


def schedule():
    rows = []
    windows = ["early", "middle", "late"]
    for group, phases in enumerate([(0, 0, 2), (0, 1, 2), (1, 1, 1)]):
        for j, order in enumerate(permutations("ABC")):
            speaker = f"s{group}-{j}"
            for position, (task, phase) in enumerate(zip(order, phases), 1):
                rows.append((speaker, speaker + task, task, position, phase, False))
    for clip, phases in [("r1", (0, 1)), ("r2", (1, 2))]:
        rows.extend((clip, clip, "A", 1, phase, True) for phase in phases)
    frame = pd.DataFrame(sorted(rows, key=lambda row: row[4]), columns=[
        "Speaker", "Recording", "Task", "Exposure", "Window", "Reference"])
    frame["Window"] = frame.Window.map(dict(enumerate(windows)))
    frame["Presentation"] = range(1, len(frame) + 1)
    return frame


def contrast(report, unit, factor, pair):
    return next(row for row in report["contrasts"] if row["unit"] == unit
                and row["factor"] == factor and row["difference"] == pair)


def test_scoreless_audit_traces_direct_and_indirect_links_and_missing_playback():
    frame = schedule()
    frame["Played"] = ~(frame.Reference & frame.Window.eq("late"))
    shuffled = frame.sample(frac=1, random_state=12)
    original = shuffled.copy()
    report = mfrmpy.check_rating_schedule(shuffled, **AUDIO, observed="Played")
    pd.testing.assert_frame_equal(shuffled, original)
    json.dumps(report, allow_nan=False)
    planned, played = report["planned"], report["observed"]
    assert report["omitted_presentations"] == frame.loc[~frame.Played, "Presentation"].tolist()
    assert [r["reference_works"] for r in planned["windows"]] == [["r1"], ["r1", "r2"], ["r2"]]
    assert [r["reference_presentations"] for r in played["windows"]] == [1, 2, 0]
    direct = next(r for r in planned["shared_ordinary_units"] if r["windows"] == ["early", "late"])
    assert set(direct["units"]) == {f"s{g}-{i}" for g in range(2) for i in range(6)}
    pair = ["late", "early"]
    link = contrast(planned, "work", "window", pair)
    assert not link["estimable"] and "replay" in link["reason"]
    assert link["estimable_without_replay"] and link["path"] == [
        dict(start="early", end="middle", ids=["r1"]),
        dict(start="middle", end="late", ids=["r2"])]
    missing = contrast(played, "work", "window", pair)
    assert missing["estimable"] is False and not missing["path"] and "No chain" in missing["reason"]
    assert contrast(played, "unit", "window", pair)["estimable"]


def test_task_differences_and_production_or_playback_confounding():
    frame = schedule()
    pair = ["C", "A"]
    def check(frame, **options):
        return contrast(mfrmpy.check_rating_schedule(frame, **AUDIO, **options)["planned"], "unit", "task", pair)
    assert check(frame)["estimable"]
    frame["Take"] = frame.Task.map(dict(A=1, B=2, C=3))
    fixed = check(frame, production_order="Take")
    assert fixed["estimable"] is False and "production position" in fixed["reason"]
    frame["Task"] = frame.Exposure.map({1: "A", 2: "B", 3: "C"})
    playback = check(frame)
    assert playback["estimable"] is False and "exposure position" in playback["reason"]


def test_scoreless_results_match_observation_row_space_with_scores():
    frame = schedule()
    frame["Replay"] = frame.groupby("Recording").cumcount()
    frame["Score"] = frame.Presentation.mod(5) + 1
    report = mfrmpy.check_rating_schedule(frame, **AUDIO)["planned"]
    for unit, factor, pair in [("Speaker", "Task", ["C", "A"]),
                                ("Recording", "Window", ["late", "early"])]:
        scored = mfrmpy.check_rater_contrast(frame, person=unit, facets=["Task", "Exposure", "Window", "Replay"],
                                             score="Score", rater=factor, difference=pair,
                                             rating_min=1, rating_max=5)
        assert contrast(report, ("unit" if unit == "Speaker" else "work"), factor.lower(), pair)["estimable"] == scored["observation_estimable"]


def test_played_recounts_exposure_preserves_empty_windows_and_absent_targets():
    frame = schedule().query("Speaker == 's0-0'").drop(columns="Reference")
    frame["Heard"] = ["False", "True", "False"]
    result = mfrmpy.check_rating_schedule(frame, **AUDIO, reference=None, observed="Heard")["observed"]
    assert result["position_counts"] == [dict(task="B", exposure="1", presentations=1)]
    assert [w["presentations"] for w in result["windows"]] == [1, 0]
    assert contrast(result, "unit", "task", ["C", "A"])["estimable"] is False
    result = mfrmpy.check_rating_schedule(frame.assign(Heard=False), **AUDIO, reference=None, observed="Heard")
    assert result["observed"]["presentations"] == 0
    assert all(r["estimable"] is False for r in result["observed"]["contrasts"])


@pytest.mark.parametrize(("column", "values", "error"), [
    ("Recording", "duplicate", "consistent"), ("Rater", ["a", "b"], "one rater"),
    ("Reference", "unknown", "True/False"), ("Presentation", 1, "unique"),
    ("Presentation", 0.5, "integer"), ("Speaker", " ", "missing ID"),
    ("Exposure", 2, "count presentations")])
def test_invalid_schedules(column, values, error):
    frame = schedule().iloc[:2].copy()
    frame[column] = values
    with pytest.raises(ValueError, match=error):
        mfrmpy.check_rating_schedule(frame, **AUDIO)


@pytest.mark.parametrize("storage", ["category", "pyarrow"])
def test_positions_support_pandas_extension_types(storage):
    rows = schedule().iloc[:1].copy()
    converted = (rows.astype("category") if storage == "category"
                 else rows.convert_dtypes(dtype_backend="pyarrow"))
    assert mfrmpy.check_rating_schedule(converted, **AUDIO) == mfrmpy.check_rating_schedule(rows, **AUDIO)


def test_custom_columns_and_rater():
    renamed = schedule().rename(columns=str.lower).assign(judge="jr")
    actual = mfrmpy.check_rating_schedule(renamed, unit="speaker", work="recording",
        task="task", exposure="exposure", window="window", presentation="presentation",
        reference="reference", rater="judge")
    assert actual == mfrmpy.check_rating_schedule(schedule(), **AUDIO)
