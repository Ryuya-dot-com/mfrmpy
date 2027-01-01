# mfrmpy

Fit many-facet Rasch models and run generalizability and decision studies in Python.
Use the [960 synthetic ratings](#quick-start) to compare two raters, or
[analyze published fluency ratings from OSF](docs/python_library.md#analyze-published-fluency-ratings-from-osf).
Both examples use the core library.

**Updating from 0.4.1?** The default unanchored MML constraint changed.
Refitting can reverse the direction of a rater difference. Opening a saved
project preserves its calibration. [Check the old setting and migration example](CHANGELOG.md#upgrading-from-041)
before refitting.

[Check what a rater difference or Fair Average represents](docs/python_library.md#compare-references-and-verify-second-readings).
Inspect the population constraints, compare PCM reference weights, or
check a second-reading ledger before interpreting an interval.

**Does showing a grade affect the next one?** [Separate reader steps, rubric changes and display effects](docs/python_library.md#separate-reader-steps-and-display-effects).

**More ties than expected?** [Check the same works and compare criterion steps](docs/python_library.md#check-ties-and-separate-criterion-steps).

**Only a few marks per person?** [Choose the estimator before fitting](docs/python_library.md#short-person-records).
For a severity difference, consider estimated-SD MML when one normal
population is credible. With short planned records and independent marks,
you can instead condition on each person's total. A JMLE sensitivity check
shows how much the point changes under a first-order adjustment.

**Planning common scoring?** [Exchange assignments at fixed cost](docs/python_library.md#exchange-assignments-at-fixed-cost)
with `plan_overlap`. When a reader carries a common shift across criteria,
[model a reader impression](docs/python_library.md#model-a-reader-impression)
only if the normal shift assumption is credible.
For several tasks, [separate person, work and reader-by-work variation](docs/python_library.md#several-works-per-person).
If assignments are incomplete, [audit missing marks against the original plan](docs/python_library.md#missing-marks-and-unequal-panels).
When readers return, [separate persistent and temporary responses](docs/python_library.md#persistent-and-temporary-impressions).
To study two interventions, [randomize the rubric and display of a prior mark](docs/python_library.md#randomize-rubric-and-display).
For a randomized comparison of scoring procedures, [check criterion ties at the same total](docs/python_library.md#compare-criterion-ties).

If a rubric records several marks on each performance, [check the difference
by independent person](docs/python_library.md#multiple-criteria-on-the-same-work)
with `check_rater_contrast(..., compare_methods="paired")` in the local preview.
If reader errors may be shared on one work, [plan a two-task comparison](docs/python_library.md#when-readers-share-errors-on-one-work)
before scoring. If task performance may vary markedly by person,
[check a pilot and compare readers on shared work](docs/python_library.md#when-task-performance-varies-by-person).

**Starting with a research dataset?** [Choose the records and the unit of
analysis](docs/python_library.md#start-with-the-original-records) before
copying an example. Two experiments can have identical counts. Keep the
experiment or day and the ordered comparison beside the estimates.
Keep the full eligible roster in the analysis. Request the two levels to
compare with `interval_requests`. Filtering the data to that pair changes
the evidence and can change the estimate.

| Your task | Start here |
|---|---|
| Compare raters on existing ratings | [Choose one comparison](#which-reader-gave-higher-scores) or [inspect a full fit](#quick-start) |
| Compare raters in your CSV files | [Keep a separate result or reason to stop for each file](docs/python_library.md#from-csv-to-a-report) |
| Compare present and future scoring plans | [Read observed and projected G and Phi](docs/python_library.md#g-study-and-d-study-without-an-mfrm-fit) |
| Allocate a fixed budget across readers | [Use a score-free roster and reconcile the returns](docs/python_library.md#assign-readers-before-scoring) |
| Plan or reconcile second ratings | [Choose works before scoring and check missing entries](docs/python_library.md#plan-and-audit-independent-double-ratings) |
| Plan a scoring workshop | [Read the decision and find matching practice examples](docs/python_library.md#choose-a-scoring-workshop-focus) |
| Choose a model for a new question | [Run an extension and read the limits](docs/python_library.md#choose-an-extension-by-question) |
| Read an existing result | [Reopen it, check restrictions and select a table](#inspect-or-save-the-result) |

## Which reader gave higher scores?

Start with the observed difference on the same work. Keep the full roster.
Use the integer scale endpoints and define one essay by person and task.

```python
import mfrmpy as mf

ratings = mf.load_example()
pair_settings = dict(
    person="Person", facets=["Rater", "Task", "Criterion"], score="Score",
    rating_min=0, rating_max=5, rater="Rater", difference=("R1", "R2"),
    work_facets=["Task"],
)
print(mf.compare_raters(ratings, **pair_settings))
```

R1 scored higher by a median of 0.5 points per writer. For severity under
a common normal writer population and conditionally independent reader
errors, request the full model explicitly.

```python
answer = mf.compare_raters(ratings, **pair_settings, target="severity",
                           reader_errors="independent")
print(answer)
print(answer.coverage)
print(answer.evidence[["Role", "Unit", "Estimate", "SE", "Lower", "Upper", "Use"]])
```

Positive values in this comparison mean higher scores by R1. The MML
estimate is **+0.614 logits** in this direction (SE 0.101, exploratory
95% interval [0.416, 0.812]). The native severity coefficient in
`fit()` is **−0.614**. Both say that R1 appears less severe.
[Choose the question before seeing estimates](docs/python_library.md#choose-one-reader-question).
Use [rubric review](docs/python_library.md#review-prompts-and-rubric-boundaries)
or [workshop planning](docs/python_library.md#choose-a-scoring-workshop-focus)
for training. Experimental reference and pilot analyses require separate designs.

If a second grade was requested only after a low first mark, set
`selection="score"`. The median then describes just the observed matches.
The comparison holds population bounds and severity. To check what was
actually returned, pass the original score-free `planned_assignments` and
[read the matching counts](docs/python_library.md#what-was-actually-paired).

## Development preview

[Check a fit after relabelling readers](docs/python_library.md#check-a-fit-after-relabelling-readers).
The JMLE search treats centred levels symmetrically. A saved fixed-SD MML
interval needs a fresh numerical check at the stored estimates after upgrading.

This checkout is `0.5.0.dev70`. [Install the local preview](docs/python_library.md#choose-dependencies-for-your-analysis)
in a fresh environment. A folder containing only a wheel needs the filename.
Use `python -m pip install .` only inside the source directory with `pyproject.toml`.
The [guide](docs/python_library.md#where-to-start) covers other designs,
including hierarchical raters, calibration and G/D studies. See the
[changes and migration notes](CHANGELOG.md) before updating a project.

## Installation

This preview is for evaluation. Install the downloaded development wheel in
a separate environment using the [preview instructions](docs/python_library.md#choose-dependencies-for-your-analysis).
To update a test environment, preserve the original projects and pass
`--upgrade` to pip with the local wheel. Confirm `mf.__version__` before
running the preview examples. [Review the MML change](CHANGELOG.md#upgrading-from-041)
before comparing runs.


Use Python 3.11–3.14. **For the stable release only**, follow the
[0.4.1 quick start](https://github.com/Ryuya-dot-com/mfrmpy/blob/v0.4.1/README.md#quick-start).
In a [fresh virtual environment](https://github.com/Ryuya-dot-com/mfrmpy/blob/v0.4.1/docs/python_library.md#choose-dependencies-for-your-analysis),
install [mfrmpy 0.4.1 from GitHub](https://github.com/Ryuya-dot-com/mfrmpy/releases/tag/v0.4.1) and check the version in your terminal.

```bash
python -m pip install "https://github.com/Ryuya-dot-com/mfrmpy/releases/download/v0.4.1/mfrmpy-0.4.1-py3-none-any.whl"
python -I -c "import mfrmpy as mf; print(mf.__version__)"
```

Confirm that the version is `0.4.1`. If you tried a preview with the
same version number, use a new environment so pip installs the release.
Run the examples outside the source directory.

Upgrading from 0.3.x? Use `mf.fit()` and the methods on its result.
See the [migration examples](https://github.com/Ryuya-dot-com/mfrmpy/blob/v0.4.1/CHANGELOG.md#migrating-from-03x).

[Use a blind reference reader](docs/python_library.md#check-benchmark-groups-with-blind-ratings) to compare readers and check the spread of benchmark work.

[Check whether threshold spacing transfers](docs/python_library.md#calibrate-threshold-spacing-locally) before interpreting an exploratory reader difference.

## Quick start

Use the local preview `0.5.0.dev70` for the work key, matched score summary
and CSV reader below. For version 0.4.1 follow the
[stable quick start](https://github.com/Ryuya-dot-com/mfrmpy/blob/v0.4.1/README.md#quick-start).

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
pairs = [dict(facet=rater, difference=pair, work_facets=["Task"])]
check = mf.check_design(data, **columns, interval_requests=pairs)
print(check["summary"])
if not check["ok"]:
    raise ValueError("Review the design check before fitting.")

analysis = mf.fit(
    data, **columns,
    method="MML", population_sd="estimate", quad_points="adaptive",
    interval_requests=pairs,
)
print(analysis)
```

```text
All facets are connected (960 valid ratings, 100.0% cell density). Rater R1 − R2 · direct · 30 shared IDs. Check the fitted interval and its permitted use. 60 shared works (Person + Task). 240 matched cells across 30 IDs. Model limits assume conditional independence. Multiple marks on one work can be dependent.
RSM · MML · 30 persons · 960 ratings · mfrmpy 0.5.0.dev70
Rater (4), Task (2), Criterion (4)
MML location setting · Normal population, mean fixed at 0, SD estimated. noncenter_facet=Rater (automatic). The Rater sum is free. Other facet sums are zero.
Ratings per person · 32 for every person. Check the normal population assumption and how ratings were assigned.
30 shared IDs. 60 shared works (Person + Task). 240 matched cells across 30 IDs. Model limits assume conditional independence. Multiple marks on one work can be dependent.
R1 scored higher on matched work. Median paired score gap per ID, first minus second: 0.5 [0.25, 0.875] points. Check independent sampling of IDs.
Rater coefficient · R1 − R2 = -0.614 logits · 95% interval [-0.812, -0.416]
At otherwise equal settings, the point estimate predicts higher ratings for the first level. SE 0.101 logits.
Exploratory use only
```

Here each writer produced one essay per task. The matched median is a
separate raw-score comparison across writers. Its direction is opposite to
the usual severity convention. Keep the work key only for this design.
Both raters scored the same 30 writers. This checks the assignment link.
It cannot establish how precisely the difference is estimated. Here R1
was less strict by an estimated 0.614 logits. With the default
coding, a higher rater coefficient predicts a lower score for the same
work. Use the interval for exploration only.

For **JMLE with fixed person parameters**, omit the line starting with
`method="MML"`. On these same ratings the JMLE difference is −0.633 logits
with an exploratory 95% interval of [−0.834, −0.432]. Choose the model for
your [rating design](#choosing-a-model) before interpreting the results.

### Use your own ratings

Use [the complete CSV example](docs/python_library.md#from-csv-to-a-report)
for private columns or multiple files. The exception in the quick start
stops a single analysis. In a batch, record the reason and skip that file.
Use one row per rating. Remove unnecessary personal details before fitting.
Version 0.4.1 saves unused columns too. Exported tables can include IDs.
In the preview replace `mf.load_example()` with
`mf.read_ratings("ratings.csv")`. Match the ID columns, `rater`, `pair` and `columns`
to your file. With `import pandas as pd`, check `pd.crosstab(data[rater], data["Task"])` against your roster.
Two raters can have identical counts and still have scored disjoint sets of work.
Text input keeps task IDs `01` and `1` distinct and preserves literal `NA`.
Correct unreadable scores or mark verified missing values explicitly.
Use the full score range of the rubric, even if some scores
never occur. [Check the design](docs/python_library.md#first-analysis) before
interpreting a difference. In the preview, read `check["summary"]` for the link and advice.
Detailed `comparisons` may include IDs and can be empty on invalid input. To locate a missing assignment, [compare the
original plan with the returned scores](docs/python_library.md#compare-planned-and-observed-scoring).
For a fixed number of extra readings, [choose works and readers for one
difference](docs/python_library.md#choose-additional-readers-for-one-difference)
with `check_rater_contrast(..., additional=4)` in 0.5.0.dev41.
For workshop practice, [find a missing example](docs/python_library.md#find-a-missing-practice-example)
with one blind reading at a time. Keep targeted readings separate from estimation.
A link between raters can coexist with large differences in writer ability.
If work was assigned by proficiency, [inspect the assignment and compare
MML with JMLE](docs/python_library.md#compare-assignments-and-estimators).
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
print(analysis)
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

### Optional figures and reports

The core install supports text, CSV, LaTeX and saved projects. For figures,
PDF, SVG and HTML, stay on the same version. Next to the local preview
wheel, run the following command in your activated environment.

```bash
python -m pip install "./mfrmpy-0.5.0.dev70-py3-none-any.whl[figures]"
```

Add `word` inside the brackets for editable Word tables. Bayesian models
use the `pymc` extra and Python 3.12–3.14.
See [installation options](docs/python_library.md#installation) for local wheels and source installs.

With Matplotlib installed, run this in the same notebook.

```python
figure = analysis.plot("interval")
figure
```

### Save and reopen a project

To add measures listed under `PendingOutputs`, you can save now and
continue later. Reopening the file and adding measures reuse the fitted
model. Choose an unused filename. If you already loaded a saved project,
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

The full repository also includes an [offline writing assessment](https://github.com/Ryuya-dot-com/mfrmpy/blob/ebe355c1476e5de94a41cc0de9f5a55ac04c56d3/examples/wright_groups/README.md).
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

## Documentation and support

This is the Python package repository. Report library problems in [mfrmpy issues](https://github.com/Ryuya-dot-com/mfrmpy/issues). The Web and Desktop repository maintains the applications and shares their calculation engine with this package.

The repository retains older application code for reproducing results.
Some templates label the documents they generate as private and prohibit
recruitment. These notices apply to the generated study materials. The
templates are outside the Python wheel and source distribution.

- **Download 0.4.1:** [GitHub release](https://github.com/Ryuya-dot-com/mfrmpy/releases/tag/v0.4.1)
- **Package documentation:** [Python guide](docs/python_library.md)
- **Statistical scope and interpretation boundaries:** [Analysis scope](docs/analysis_scope.md)
- [作文の採点で学ぶ Q・A 行列（日本語・実行例付き）](examples/qa_essay/README.md)
- [Save a fit before computing diagnostics](docs/python_library.md#save-the-fit-before-diagnostics)
- **Changelog:** [Release notes](CHANGELOG.md)
- **Web & Desktop applications:** [MFRM_Python_Application](https://github.com/Ryuya-dot-com/MFRM_Python_Application)

## Reopen four saved rater comparisons

The Japanese companion contains two school comparisons and two annual comparisons, their synthetic ratings, and the verified 0.3.0.dev9 wheel. Open the included offline HTML immediately, or use the reader to reproduce the tables and trace the ratings behind each estimate or withheld result. [Download the examples (ZIP)](https://github.com/Ryuya-dot-com/mfrmpy/raw/refs/tags/v0.4.1/examples/rater-comparisons-0.3.0.dev9.zip) · [Japanese walkthrough](https://github.com/Ryuya-dot-com/mfrmpy/blob/ebe355c1476e5de94a41cc0de9f5a55ac04c56d3/examples/rater_comparisons/README.md)

## License

See the [MIT license](LICENSE) and [responsible use notice](LICENSE_NOTICE.md).
