# mfrmpy

Many-facet Rasch models and observed-score generalizability and decision studies in Python.

These examples use **0.4.1.dev26**, a local development build. Use Python
3.12–3.14 for all features, or 3.11 for the core library and reports.

[Start with 960 synthetic ratings](#quick-start) or
[analyze published fluency ratings from OSF](docs/python_library.md#analyze-published-fluency-ratings-from-osf).
Already fitted a model? [Inspect or save the result](#inspect-or-save-the-result).

## Installation

| What you need | Extra | Dependencies |
|---|---|---|
| Analysis, CSV, text, LaTeX and saved projects | Core install | NumPy ≥1.26, pandas ≥2.2.3, SciPy ≥1.10, PyArrow ≥16.0 |
| Figures, SVG, PDF and HTML reports | `figures` | Matplotlib ≥3.8 |
| Editable Word tables | `word` | python-docx ≥1.1 |
| Bayesian rater models | `pymc` | Python ≥3.12, PyMC ≥6.4, arviz-stats ≥1.3 |
| Running tests from source | `test` | pytest ≥8, plus the extras under test |

For the quick start, run `python -m pip install .` from the source directory.
For figures and editable Word tables, install with `python -m pip install ".[figures,word]"`.
If you already have the locally built wheel, run these commands beside it in a fresh environment.

```bash
python -m pip install ./mfrmpy-0.4.1.dev26-py3-none-any.whl
python -I -c "import mfrmpy as mf; print(mf.__version__, mf.__file__)"
```

This installs everything needed for the first analysis and the OSF example.
For optional output formats, use
`python -m pip install "./mfrmpy-0.4.1.dev26-py3-none-any.whl[figures,word]"`.
Add `pymc` inside the brackets for Bayesian models.
R, PyTorch, Stan and Microsoft Word are not required to run these examples.
Check the [scope of the candidate](docs/python_library.md#release-candidate-scope)
and [migration table for 0.3.x scripts](CHANGELOG.md#migrating-from-03x).

## Quick start

How did R1 and R2 differ in scoring severity? The synthetic data contain
960 ratings of 30 writers on a 0–5 scale. The rating scale model (RSM)
uses marginal maximum likelihood (MML) to estimate the standard deviation
of a common writer population. Read the pair in order. **R1 minus R2**
is positive when R1 is stricter and negative when R2 is stricter.

```python
import mfrmpy as mf

data = mf.load_example()
rater, pair = "Rater", ("R1", "R2")
columns = dict(
    person="Person", facets=[rater, "Task", "Criterion"],
    score="Score", rating_min=0, rating_max=5,
)
check = mf.check_design(data, **columns)
print(check["summary"])

analysis = mf.fit(
    data, **columns,
    method="MML", population_sd="estimate", quad_points="adaptive",
    interval_requests=[dict(facet=rater, difference=pair)],
)
print(analysis)
```

```text
All facets are connected (960 valid ratings, 100.0% cell density).
RSM · MML · 30 persons · 960 ratings
Rater (4), Task (2), Criterion (4)
Rater coefficient · R1 − R2 = -0.614 logits · 95% interval [-0.812, -0.416]
Exploratory use only
```

Here R1 was less strict by an estimated 0.614 logits. With the default
coding, a higher rater coefficient predicts a lower score for the same
work. Use the interval for exploration only.

For **JMLE with fixed person parameters**, omit the line starting with
`method="MML"`. On these same ratings the JMLE difference is −0.633 logits
with an exploratory 95% interval of [−0.834, −0.432]. Choose the model for
your [rating design](#choosing-a-model) before interpreting the results.

For a CSV, replace `mf.load_example()` with
`pd.read_csv("ratings.csv", dtype=str, keep_default_na=False)` after
`import pandas as pd`. Match the ID columns, `rater`, `pair` and `columns`
to your file. Check `pd.crosstab(data[rater], data["Task"])` against your roster.
Two raters can have identical counts and still have scored disjoint sets of work.
Text input keeps task IDs `01` and `1` distinct and preserves literal `NA`.
Correct unreadable scores or mark verified missing values explicitly.
Use the full score range of the rubric, even if some scores
never occur. [Check the design](docs/python_library.md#first-analysis) before
interpreting a difference. To see whether the pair shares ratings directly
or through another rater, [inspect the links with `check_rater_contrast()`](docs/python_library.md#which-ratings-support-a-rater-comparison).
If the interval is withheld,
`analysis.tables("interval")` includes the reason.
If the groups are disconnected, the estimated locations may depend on the
assumed population distribution alone. Read the [figure warnings](docs/python_library.md#reading-disconnected-rating-groups)
before comparing raters.

## Inspect or save the result

If you have a saved project, run `import mfrmpy as mf`, then
`analysis = mf.load_project("writing.mfrm")`. Set `rater` to the original
rater column name, for example `rater = "Rater"`. Check the run status and look for `AvailableTables`
and `AvailablePlots`. You can also call `analysis.tables()` for all current tables.

```python
print(analysis.summary().to_string(index=False))
```

Read `FitStatus` and `Use` first. A completed fit can support exploratory
comparisons while formal tests remain unsupported. Read `RequestedIntervals`
before reporting the difference. The optimizer
can finish successfully while the comparison remains withheld. If that
happens, check `IntervalHoldReason` and whether `IntervalPointEstimate`
is retained. Keep `IntervalCaution` with any result that has one.

For this comparison, **use `"interval"` for both the table and the plot**.
Both `interval` and `intervals` work for either output.
`AvailablePlots` lists supported figures. If `PlotRequirement` appears, install
the figures extra or keep working with the tables.
Each table comes with its title, a pandas DataFrame and a note.
Keep the status, reason and permitted use with the numbers.

```python
for title, frame, note in analysis.tables("interval"):
    print(title)
    print(frame.filter(items=["Target", "Estimate", "Interval", "Use", "Status", "Reason", "CIUse"]).to_string(index=False))
    print(note)
```

With the `figures` extra,
you can use the returned Matplotlib figure directly in a notebook.

```python
figure = analysis.plot("interval")
figure
```

To add measures listed under `PendingOutputs`, you can save now and
continue later. Reopening the file and adding measures reuse the fitted
model. A project keeps the entire input table, including unused columns.
Remove unnecessary personal details before fitting. Choose an unused filename. If you already loaded a saved project,
skip the save and reload lines and use `restored = analysis`.

```python
analysis.save("writing.mfrm")
restored = mf.load_project("writing.mfrm")
details = restored.diagnose(outputs="measures")
for title, frame, note in details.tables("measures"):
    print(title)
    print(frame.head())
    print(note)
```

To see what each rater would give under reference conditions, read
[Fair Average](docs/python_library.md#fair-average-and-dff-what-is-available)
from the same `details` result. `FairM` holds the other facets at their
fitted mean locations. `FairZ` holds them at zero. Both predict rating
points. Neither measures fairness. Use the rater column name from your data.

```python
for title, fair, note in details.tables("fair_average"):
    print(fair.loc[fair.Facet.eq(rater)].to_string(index=False))
    print(note)
```

Compare the same column across raters. A higher expected rating means more generous
scoring under the same reference conditions. A higher default rater
coefficient means stricter scoring. Keep a withheld difference withheld
even when both raters have predicted scores. For a particular task,
[check conditional bias](docs/python_library.md#check-a-rater-on-a-particular-task).
A positive `ObsExpAvg` means the observed score for that combination exceeded
its model prediction. It cannot establish that the rater was lenient overall.

### Export files

Export `analysis` for the original fit or `details` to include the added
diagnostics. For example, the CSV export below includes Fair Average.
The first path returned is the table index. Each `File` is relative to
the folder containing that index. Read the index before another export
to the same folder replaces it. Use separate folders to keep both indexes.

```python
import pandas as pd

files = details.export("results_csv", format="csv")
index = pd.read_csv(files[0])
print(index[["Title", "File"]].to_string(index=False))
for entry in index.loc[index["Title"] == "Fair Average Scores"].itertuples():
    fair = pd.read_csv(files[0].parent / entry.File, dtype={"Level": str},
                       keep_default_na=False, na_values=[""])
    print(fair.head())
    print(entry.Note)
```

#### Other formats

```python
analysis.export("writing.out", format="out")
analysis.export("design.tex", format="latex", kind="design")
```

With the optional figures and Word packages installed, the same result can
be exported as a [vector figure or editable table](docs/python_library.md#editable-tables-and-vector-figures).

```python
analysis.export("comparison.pdf", format="pdf", kind="interval")
analysis.export("design.docx", format="docx", kind="design")
details.export("writing_results.zip", format="zip", plots=["rater_severity", "fair_average"])
```

## More examples

To reuse the same rubric, [set your own defaults for one project](docs/python_library.md#reuse-your-own-fit-settings).
For expected ratings or a future score, [choose the quantity to report](docs/python_library.md#which-score-do-you-need).
[Read a Wright map with Fair Average bands or a large rater panel](docs/python_library.md#read-fair-average-bands-and-inspect-a-large-rater-panel).
For Bayesian ratings, [check prior predictions and sensitivity](docs/python_library.md#check-priors-replicated-ratings-and-sensitivity-in-two-schools).
For cross-software checks, [compare a severity interval in TAM and ConQuest](docs/python_library.md#compare-the-same-severity-interval-in-tam-and-conquest).
For planning or a custom model, [choose a starting point](docs/python_library.md#where-to-start).

The full repository also includes an [offline writing assessment](examples/wright_groups/README.md).
To generate it from this checkout, install the `figures` extra and run the
following command from the repository root. Choose a new output directory.

```sh
python examples/wright_groups/demo.py writing-figures
```

Open `writing-figures/index.html` to explore the same 960 ratings. The
separate wheel instructions in the example refer to the earlier standalone
archive. The command above uses the package source in this checkout.

## Choosing a model

The default is JMLE with fixed person parameters. With few ratings per
person, JMLE can overstate differences. `method="FACETS"` adds a separate
extreme-person table using the main Xtreme convention. It retains the JMLE
stopping tolerance. See [choosing an estimator](docs/python_library.md#choosing-an-estimator)
and [estimation and standard errors](docs/analysis_scope.md#estimation-and-standard-errors).

For a difference between panel means, specify the
[contrast weights](docs/python_library.md#which-jmle-contrasts-can-be-reported).
The summary flags MML comparisons when numerical precision affects whether
the interval includes zero.

## Published release

`python -m pip install mfrmpy` installs the [published version](https://pypi.org/project/mfrmpy/).
Version 0.3.0 includes [MINQUE(0) for supported missing, unbalanced and nested designs](https://github.com/Ryuya-dot-com/mfrmpy/blob/main/docs/python_library.md#missing-unbalanced-and-nested-designs)
and [single-rater schedule checks and simulations](https://github.com/Ryuya-dot-com/mfrmpy/blob/main/docs/python_library.md).

This is the Python package repository. Report library problems in [mfrmpy issues](https://github.com/Ryuya-dot-com/mfrmpy/issues). The Web and Desktop repository maintains the applications and shares their calculation engine with this package.

The repository retains older application code for reproducing results.
Some templates label the documents they generate as private and prohibit
recruitment. These notices apply to the generated study materials. The
templates are outside the Python wheel and source distribution.

- **PyPI releases:** [mfrmpy](https://pypi.org/project/mfrmpy/)
- **Package documentation:** [docs/python_library.md](https://github.com/Ryuya-dot-com/mfrmpy/blob/main/docs/python_library.md)
- **Statistical scope and interpretation boundaries:** [docs/analysis_scope.md](https://github.com/Ryuya-dot-com/mfrmpy/blob/main/docs/analysis_scope.md)
- [作文の採点で学ぶ Q・A 行列（日本語・実行例付き）](https://github.com/Ryuya-dot-com/mfrmpy/blob/main/examples/qa_essay/README.md)
- [Save a fit before computing diagnostics](https://github.com/Ryuya-dot-com/mfrmpy/blob/main/docs/python_library.md#save-the-fit-before-diagnostics)
- **Changelog:** [CHANGELOG.md](https://github.com/Ryuya-dot-com/mfrmpy/blob/main/CHANGELOG.md)
- **Web & Desktop applications:** [MFRM_Python_Application](https://github.com/Ryuya-dot-com/MFRM_Python_Application)

## Reopen four saved rater comparisons

The Japanese companion contains two school comparisons and two annual comparisons, their synthetic ratings, and the verified 0.3.0.dev9 wheel. Open the included offline HTML immediately, or use the reader to reproduce the tables and trace the ratings behind each estimate or withheld result. [Download the examples (ZIP)](https://github.com/Ryuya-dot-com/mfrmpy/raw/refs/heads/main/examples/rater-comparisons-0.3.0.dev9.zip) · [Japanese walkthrough](https://github.com/Ryuya-dot-com/mfrmpy/blob/main/examples/rater_comparisons/README.md)

## License

See the [MIT license](LICENSE) and [responsible use notice](LICENSE_NOTICE.md).
