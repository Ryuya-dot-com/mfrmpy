# mfrmpy

Fit many-facet Rasch models and run generalizability and decision studies in Python.
Start with the synthetic writing ratings below, then
[analyze published fluency ratings from OSF](https://github.com/Ryuya-dot-com/mfrmpy/blob/main/docs/python_library.md#analyze-published-fluency-ratings-from-osf).

## Installation

Use Python 3.11 or newer. Run this command in your terminal for the 0.3.0 examples.

```bash
python -m pip install "mfrmpy==0.3.0"
```

## Quick start

Which raters tended to give lower scores after accounting for the writer,
task and scoring criterion? Run this block in Python. It uses 960 synthetic
ratings of 30 writers. No downloads or optional plotting packages are needed
after installation.

```python
import mfrmpy as mf

data = mf.load_example()
columns = dict(person="Person", facets=["Rater", "Task", "Criterion"],
               score="Score", rating_min=0, rating_max=5)
check = mf.check_design(data, **columns)
print(check["summary"])
if not check["ok"]:
    raise ValueError("Review the design check before fitting.")

analysis = mf.analyze(data, **columns, model="RSM", method="JMLE")
title, measures, note = mf.tables(analysis, kind="measures")[0]
raters = measures.loc[measures["Facet"].eq("Rater"), ["Level", "Estimate", "CIUse"]]
print(raters.to_string(index=False))
print(note)
```

With the default coding, larger rater coefficients mean stricter scoring.
R4 has the highest coefficient (about +0.467 logits) and R1 the lowest
(about −0.726). These estimates are exploratory. Individual intervals
cannot establish a difference between two raters. With few ratings per
writer, JMLE can exaggerate differences. [Check the scope of the analysis](https://github.com/Ryuya-dot-com/mfrmpy/blob/main/docs/analysis_scope.md).

## Use your own ratings

Use one row per rating. [Read all ID columns as text and validate scores](https://github.com/Ryuya-dot-com/mfrmpy/blob/main/docs/python_library.md#first-analysis)
before replacing the example. Check the full rubric range and compare
the observed assignments with your roster. In 0.3.0 an unreadable score
can be excluded like a blank, even when the connectivity check passes.

## Save or export

Choose unused filenames. A project preserves the input table, including
unused columns. Remove unnecessary personal details before fitting.
Reports may also contain IDs.

```python
mf.save_project("writing.mfrm", analysis)
restored = mf.load_project("writing.mfrm")
mf.export_out(restored, "writing.out")
mf.export_csv(restored, "results_csv")
```

### Optional figures

For a ZIP with figures, first install the extra in the same environment
with `python -m pip install "mfrmpy[figures]==0.3.0"`. Then run this separately.

```python
mf.export_bundle(analysis, "writing_results.zip", plots=["rater_severity", "fair_average"])
```

## Learn more

- [Python guide](https://github.com/Ryuya-dot-com/mfrmpy/blob/main/docs/python_library.md) and [saving the fit before diagnostics](https://github.com/Ryuya-dot-com/mfrmpy/blob/main/docs/python_library.md#save-the-fit-before-diagnostics)
- [Generalizability studies with missing, unbalanced or nested ratings](https://github.com/Ryuya-dot-com/mfrmpy/blob/main/docs/python_library.md#missing-unbalanced-and-nested-designs)
- [作文の採点で学ぶ Q・A 行列](https://github.com/Ryuya-dot-com/mfrmpy/blob/main/examples/qa_essay/README.md)
- [Release notes](https://github.com/Ryuya-dot-com/mfrmpy/blob/main/CHANGELOG.md), [PyPI](https://pypi.org/project/mfrmpy/), [library issues](https://github.com/Ryuya-dot-com/mfrmpy/issues) and [Web and Desktop applications](https://github.com/Ryuya-dot-com/MFRM_Python_Application)

## Reopen four saved rater comparisons

The Japanese companion contains two school comparisons and two annual comparisons, their synthetic ratings, and the verified 0.3.0.dev9 wheel. Open the included offline HTML immediately, or use the reader to reproduce the tables and trace the ratings behind each estimate or withheld result. [Download the examples (ZIP)](https://github.com/Ryuya-dot-com/mfrmpy/raw/refs/heads/main/examples/rater-comparisons-0.3.0.dev9.zip) · [Japanese walkthrough](https://github.com/Ryuya-dot-com/mfrmpy/blob/main/examples/rater_comparisons/README.md)

## License

MIT License — see [LICENSE](https://github.com/Ryuya-dot-com/mfrmpy/blob/main/LICENSE) and [LICENSE_NOTICE.md](https://github.com/Ryuya-dot-com/mfrmpy/blob/main/LICENSE_NOTICE.md).
