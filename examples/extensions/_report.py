"""Keep a separate record for each practice run."""
from pathlib import Path
import sys
import tempfile

import mfrmpy as mf

if len(sys.argv) != 1:
    raise SystemExit("Unexpected arguments. Copy one whole command from the guide, "
                     "for example python extensions/years.py from the kit root. "
                     "The exercise name goes before .py. No analysis ran.")

folder = Path(tempfile.mkdtemp(prefix=Path(sys.argv[0]).stem + "-", dir="."))
print("Output folder:", folder)


def show(*values):
    with (folder / "report.txt").open("a", encoding="utf-8") as file:
        for value in values:
            line = value.to_string(index=False) if hasattr(value, "columns") else str(value)
            print(line)
            print(line, file=file)


def save(analysis, name="analysis"):
    path = folder / f"{name}.mfrm"
    analysis.save(path)
    restored = mf.load_project(path)
    show(name, restored)
    return restored


show("mfrmpy " + mf.__version__)
