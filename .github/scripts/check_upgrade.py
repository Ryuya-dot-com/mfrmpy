"""Exercise a real 0.3.0 archive before and after upgrading the installed package."""
import argparse
import json
from pathlib import Path

import mfrmpy as mf


def identity(a):
    effects = a["result"]["params"]["facets"]["Rater"]
    levels = a["result"]["config"]["facet_levels"]["Rater"]
    assert len(levels) == len(effects) == 4
    return dict(analysis_id=a["analysis_id"], raters=dict(zip(levels, map(float, effects))))


def run(folder, stage):
    original = folder / "writing-030.mfrm"
    reference = folder / "writing-030.json"
    if stage == "save":
        assert mf.__version__ == "0.3.0"
        folder.mkdir()
        a = mf.analyze(mf.load_example(), person="Person", facets=["Rater", "Task", "Criterion"],
                       score="Score", rating_min=0, rating_max=5, method="JMLE", outputs="measures")
        mf.save_project(original, a)
        reference.write_text(json.dumps(identity(a), allow_nan=False), encoding="utf-8")
    else:
        from mfrmpy._core import engine

        def forbid(*args, **kwargs):
            raise AssertionError("Migration attempted to refit the model")

        engine.mfrm_estimate = forbid
        before = original.read_bytes()
        expected = json.loads(reference.read_text(encoding="utf-8"))
        reopened = mf.load_project(original)
        assert identity(reopened) == expected
        copy = folder / "reopened.mfrm"
        reopened.save(copy)
        assert identity(mf.load_project(copy)) == expected
        assert original.read_bytes() == before
    print(mf.__version__, mf.__file__, stage, "OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("save", "reopen"))
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    run(args.folder, args.stage)
