"""A decision may be reused within one report, never across input changes."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mfrmpy._core import basic_analysis, numerical_qualification, output_qualification as q, project


def test_saved_qualification_preserves_separate_gates(monkeypatch):
    # Formal inference is withheld for fixed-SD MML. Screening additionally
    # requires numerical evidence. These two messages must not be interchanged.
    result = dict(config={"method": "MML"}, opt=SimpleNamespace(success=True))
    calls = []
    audit = q.audit_boundary_and_support

    def count(*args, **kwargs):
        calls.append(args[0])
        return audit(*args, **kwargs)

    monkeypatch.setattr(q, "audit_boundary_and_support", count)
    saved = basic_analysis.qualification_snapshot(result)
    assert len(calls) == 2
    assert saved["calibration_hold_reason"] == q.FIXED_SD_MML_INFERENCE_HOLD_REASON
    assert saved["calibration_hold_message"] == q.calibration_inference_hold_message(result)
    assert saved["screening_block_reason"] == numerical_qualification.REASON
    assert "No numerical evidence" in q.run_qualification_state(result)["screening_block_message"]
    result["opt"].success = False
    retry = basic_analysis.qualification_snapshot(result)
    assert not retry["optimizer_terminated"]
    assert retry["screening_block_reason"] == q.OPTIMIZER_TERMINATION_HOLD_REASON
    assert retry["calibration_hold_message"] == q.calibration_inference_hold_message(result)
    assert retry["calibration_hold_message"] != saved["calibration_hold_message"]


@pytest.mark.parametrize("config,status", [
    ({"method": "JMLE"}, "eta_rank_deficient"),
    ({"method": "JMLE"}, "audit_size_limit"),
    ({"method": "JMLE", "jmle_facet_boundary_review": True}, ""),
    ({"method": "MML", "estimate_population_sd": True, "mml_engine": "joint"}, ""),
    ({"method": "JMLE"}, ""),
])
def test_run_decisions_match_independent_queries(config, status):
    result = dict(config=config, opt=SimpleNamespace(success=True),
                  identifiability={"status": status})
    state = q.run_qualification_state(result)
    assert state["formal_hold_reason"] == q.calibration_inference_hold_reason(result)
    assert state["formal_hold_message"] == q.calibration_inference_hold_message(result)
    assert state["screening_block_reason"] == q.general_uncertainty_block_reason(result)
    assert state["screening_block_message"] == q.calibration_screening_block_message(result)


def test_stream_matches_typed_json_with_positional_columns():
    frame = pd.DataFrame({
        "level": pd.Categorical(["α", "β", None], ordered=True),
        "score": pd.array([1, None, 3], dtype="Int64"),
        "time": pd.date_range("2026-01-01", periods=3, tz="Asia/Tokyo"),
        "weight": [np.nan, -0.0, np.inf],
        "user": pd.array(["a", "a", None], dtype="string[pyarrow]"),
    })
    frame.index = pd.MultiIndex.from_tuples([(2, "X"), (2, "X"), (1, "Y")], names=["p", "g"])
    frame.columns = pd.MultiIndex.from_tuples(
        [("a", "b"), ("a", "b"), ("a", "c"), ("b", "a"), ("b", "c")])
    frame.attrs = {"source": ["元データ", 1]}
    for data in (frame, frame.iloc[:0], frame.iloc[:, :0], frame.iloc[:, ::-1]):
        assert b"".join(project._encoded_chunks(data)) == project._json_bytes(project._encode(data))
    before = project.content_fingerprint({"table": frame})
    frame.iloc[0, 1] = 2
    after = project.content_fingerprint({"table": frame})
    assert before != after
    frame.attrs["source"][1] = 2
    assert after != project.content_fingerprint({"table": frame})
