"""Run installed tests and revisit skipped cases once report extras are available."""
import json
from pathlib import Path
import sys

import pytest


class Deferred:
    def __init__(self):
        self.targets = set()

    def pytest_runtest_logreport(self, report):
        if not report.skipped:
            return
        # The separate PyMC job step exercises this whole module on Python 3.12+.
        if (report.nodeid.startswith("tests/test_rater_model.py::")
                and "could not import 'pymc'" in str(report.longrepr)):
            return
        self.targets.add(report.nodeid)

    # An optional import at module scope can skip a file before tests are collected.
    pytest_collectreport = pytest_runtest_logreport


if __name__ == "__main__":
    pending = Path("deferred.json")
    if sys.argv[1:] == ["--retry"]:
        targets = json.loads(pending.read_text(encoding="utf-8"))
        # These pass without Matplotlib, but take an extra branch when installed.
        targets.extend([
            "tests/test_adaptive.py::test_adaptive_likelihood_scores_and_information",
            "tests/test_quadrature.py::test_auto_refines_and_reopens_without_refitting",
        ])
        sys.exit(pytest.main(["-v", "-rs", "--installed", "--fail-on-skip", *targets]))
    else:
        deferred = Deferred()
        status = pytest.main(["tests", "-q", "-rs", "-m", "not figures", "--installed"],
                             plugins=[deferred])
        pending.write_text(json.dumps(sorted(deferred.targets)), encoding="utf-8")
        sys.exit(status)
