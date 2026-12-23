"""Run the actual first Python block with just the core dependencies."""
from importlib.metadata import metadata
from pathlib import Path
import re

import pytest


def test_quick_start(tmp_path, monkeypatch):
    source = Path(__file__).resolve().parents[1] / "README.md"
    text = (source.read_text(encoding="utf-8") if source.is_file()
            else metadata("mfrmpy")["Description"])
    code = re.search(r"^```python\n(.*?)^```", text.split("## Quick start\n", 1)[1], re.M | re.S)
    monkeypatch.chdir(tmp_path)
    env = {}
    exec(code[1], env)
    assert env["check"]["ok"] and len(env["data"]) == 960
    estimates = env["raters"].set_index("Level")
    assert set(estimates.index) == {"R1", "R2", "R3", "R4"}
    assert float(estimates.loc["R4", "Estimate"]) == pytest.approx(0.467, abs=0.002)
    assert estimates["CIUse"].eq("screening_only").all()
