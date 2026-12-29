"""Run the actual first Python block with just the core dependencies."""
from importlib.metadata import metadata
from importlib.util import find_spec
from pathlib import Path
import re

import pandas as pd
import pytest
import mfrmpy as mf


@pytest.fixture
def readme():
    source = Path(__file__).resolve().parents[1] / "README.md"
    return (source.read_text(encoding="utf-8") if source.is_file()
            else metadata("mfrmpy")["Description"])


@pytest.fixture
def quick_start(readme):
    section = readme.split("## Quick start\n", 1)[1]
    return re.search(r"^```python\n(.*?)^```", section, re.M | re.S)[1]


def test_quick_start(tmp_path, monkeypatch, capsys, readme, quick_start):
    monkeypatch.chdir(tmp_path)
    env = {}
    exec(quick_start, env)
    section = readme.split("## Quick start\n", 1)[1]
    expected_output = re.search(r"^```text\n(.*?)^```", section, re.M | re.S)[1]
    assert capsys.readouterr().out == expected_output
    assert env["check"]["ok"] and len(env["data"]) == 960
    _, table, _ = env["analysis"].tables("interval")[0]
    pair = table.set_index("Target").loc["R1 − R2"]
    assert float(pair.Estimate) == pytest.approx(-0.614, abs=0.002)
    assert pair.CIUse == "screening_only"
    if find_spec("matplotlib") is None:
        result = env["analysis"]
        assert "figures extra" in result.summary().set_index("Field").Value.PlotRequirement
        with pytest.raises(ModuleNotFoundError, match="figures extra"):
            result.plot("interval")


def test_csv_preserves_confounded_tasks_and_literal_rater(tmp_path, monkeypatch, readme, quick_start):
    monkeypatch.chdir(tmp_path)
    data = mf.load_example()
    subset = data.loc[data.Task.eq("Task1") == data.Rater.isin(["R1", "R3"])].copy()
    subset["Task"] = subset.Task.replace({"Task1": "01", "Task2": "1"})
    subset["Rater"] = subset.Rater.replace({"R4": "NA"})
    subset.to_csv("ratings.csv", index=False)
    load = re.search(r'`(mf.read_ratings\("ratings.csv".*?\))`', readme)[1]
    ratings = eval(load, {"mf": mf})
    assert set(ratings.Task) == {"01", "1"} and "NA" in set(ratings.Rater)
    columns = dict(person="Person", facets=["Rater", "Task", "Criterion"],
                   score="Score", rating_min=0, rating_max=5)
    check = mf.check_design(ratings, **columns)
    assert not check["ok"] and check["status"] == "rank_deficient"
    support = mf.check_rater_contrast(ratings, **columns, rater="Rater", difference=("R1", "R2"))
    assert support["status"] == "unsupported"
    fit = mf.fit(ratings, **columns, method="MML", population_sd="estimate", quad_points="adaptive",
                 interval_requests=[dict(facet="Rater", difference=("R1", "R2"))])
    pair = fit.tables("interval")[0][1].set_index("Target").loc["R1 − R2"]
    assert pair.Status == "withheld" and pd.isna(pair.Estimate) and not pair.Interval

    # Running the documented first analysis on this file must stop before fitting.
    monkeypatch.setattr(mf, "load_example", lambda: ratings)
    monkeypatch.setattr(mf, "fit", lambda *args, **kwargs: pytest.fail("Invalid design reached fit"))
    with pytest.raises(ValueError, match="Review the design check"):
        exec(quick_start, {})
