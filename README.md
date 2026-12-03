# mfrmpy

Many-facet Rasch analysis (RSM / PCM with JMLE or fixed-population-SD MML) and observed-score generalizability / decision (G/D) studies in Python. Version 0.3.0 supports explicit MINQUE(0) for supported missing, unbalanced and nested designs; see the [scope and example](https://github.com/Ryuya-dot-com/mfrmpy/blob/main/docs/python_library.md#missing-unbalanced-and-nested-designs).

Version 0.3.0 adds single-rater schedule generation, design checks and simulated comparisons of the ability to detect a specified shift. [Python guide](https://github.com/Ryuya-dot-com/mfrmpy/blob/main/docs/python_library.md)

This is the Python package repository. Report library problems in [mfrmpy issues](https://github.com/Ryuya-dot-com/mfrmpy/issues). The Web and Desktop repository maintains the applications and shares their calculation engine with this package.

- **PyPI releases:** [mfrmpy](https://pypi.org/project/mfrmpy/)
- **Package documentation:** [docs/python_library.md](https://github.com/Ryuya-dot-com/mfrmpy/blob/main/docs/python_library.md)
- **Statistical scope and interpretation boundaries:** [docs/analysis_scope.md](https://github.com/Ryuya-dot-com/mfrmpy/blob/main/docs/analysis_scope.md)
- [作文の採点で学ぶ Q・A 行列（日本語・実行例付き）](https://github.com/Ryuya-dot-com/mfrmpy/blob/main/examples/qa_essay/README.md)
- [Save a fit before computing diagnostics](https://github.com/Ryuya-dot-com/mfrmpy/blob/main/docs/python_library.md#save-the-fit-before-diagnostics)
- **Changelog:** [CHANGELOG.md](https://github.com/Ryuya-dot-com/mfrmpy/blob/main/CHANGELOG.md)
- **Web & Desktop applications:** [MFRM_Python_Application](https://github.com/Ryuya-dot-com/MFRM_Python_Application)

## Reopen four saved rater comparisons

The Japanese companion contains two school comparisons and two annual comparisons, their synthetic ratings, and the verified 0.3.0.dev9 wheel. Open the included offline HTML immediately, or use the reader to reproduce the tables and trace the ratings behind each estimate or withheld result. [Download the examples (ZIP)](https://github.com/Ryuya-dot-com/mfrmpy/raw/refs/heads/main/examples/rater-comparisons-0.3.0.dev9.zip) · [Japanese walkthrough](https://github.com/Ryuya-dot-com/mfrmpy/blob/main/examples/rater_comparisons/README.md)

## Installation

```bash
python -m pip install mfrmpy
# Optional Matplotlib figures and offline HTML reports:
python -m pip install "mfrmpy[figures]"
```

## Quick start

```python
import mfrmpy

data = mfrmpy.load_example()
preflight = mfrmpy.check_design(
    data,
    person="Person",
    facets=["Rater", "Task", "Criterion"],
    score="Score",
    rating_min=0,
    rating_max=5,
)
print(preflight["summary"])

analysis = mfrmpy.analyze(
    data,
    person="Person",
    facets=["Rater", "Task", "Criterion"],
    score="Score",
    rating_min=0,
    rating_max=5,
    model="RSM",
    method="MML",
)

print(mfrmpy.summary(analysis))
for title, frame, note in mfrmpy.tables(analysis, kind=("measures", "steps")):
    print(title)
    print(frame.head())

mfrmpy.export_out(analysis, "writing.out")  # readable UTF-8 report
mfrmpy.export_csv(analysis, "results_csv")
# With the figures extra: text + CSV + PNG/SVG in one ZIP.
mfrmpy.export_bundle(analysis, "writing_results.zip", plots=["rater_severity", "fair_average"])
# Optional archive for resuming analysis:
mfrmpy.save_project("writing.mfrm", analysis)
restored = mfrmpy.load_project("writing.mfrm")  # zero refitting
```

## License

MIT License — see [LICENSE](https://github.com/Ryuya-dot-com/mfrmpy/blob/main/LICENSE) and [LICENSE_NOTICE.md](https://github.com/Ryuya-dot-com/mfrmpy/blob/main/LICENSE_NOTICE.md).
