"""Compatibility with the original v2 typed content fingerprint."""
from enum import IntEnum, StrEnum

import numpy as np
import pandas as pd

from mfrmpy._core.engine import stable_json_fingerprint


def test_builtin_fingerprint_matches_previous_candidate():
    sample = {
        "評定": [None, True, False, 0, -2, 1.25, -0., float("nan"), float("inf"), -float("inf")],
        "x": (b"abc", "1"),
    }
    assert stable_json_fingerprint(sample, 64) == (
        "9fc264ebe3a8965e9faf9fd8a0a263f2068990c35f5bdfb893a6a8b7300c7ff2"
    )


def test_equal_values_keep_distinct_types_and_signed_zero():
    class Score(IntEnum):
        ONE = 1

    class Label(StrEnum):
        ONE = "1"

    values = (True, 1, 1., "1", Score.ONE, Label.ONE, np.float64(1), np.int64(1),
              np.str_("1"), 0., -0., None, pd.NA, pd.NaT)
    assert len({stable_json_fingerprint(v, 64) for v in values}) == len(values)
