# mfrmpy: Many-facet Rasch analysis in Python

`mfrmpy` brings the supported MFRM Desktop calculations to Python scripts and
notebooks. It uses the same Python engine as the existing MFRM Web and desktop
applications. It does not require R, FACETS, Streamlit or Tkinter for analysis.

This guide covers the **0.5.0** development preview (and stable **0.4.1**). Both use `fit()` and return an `Analysis` object.
If you used `analyze()`, start with the
[migration examples](../CHANGELOG.md#migrating-from-03x).
**Updating from 0.4.1?** The default unanchored MML constraint changed.
Refitting can reverse the direction of a rater difference. Opening a saved
project preserves its calibration. [Check the old setting and migration example](../CHANGELOG.md#upgrading-from-041)
before refitting.

For a first comparison, run the [writing example](../README.md#quick-start).

Choose a rating scale model (RSM) or partial credit model (PCM),
then select an [estimator](#choosing-an-estimator) for your design.
Check [estimation and standard errors](analysis_scope.md#estimation-and-standard-errors)
before reporting a difference. For observed-score generalizability and
decision studies, the [design limits](analysis_scope.md#g-studies-and-d-studies)
determine which intervals are available.

## Where to start

### Choose one reader question

Call `compare_raters` with the [writing example](../README.md#which-reader-gave-higher-scores).
Supply the full roster, integer scale endpoints and the work key. A person
with a single performance needs `work_facets=[]`. Repeated tasks need the
task ID and, when relevant, an attempt ID. Set the target before fitting.

| Question | Target | Primary evidence |
|---|---|---|
| Who gave higher scores on this matched sample? | `"scores"` (default) | Average matched criterion gaps within work, then works within person. Take the median across people, including ties. No model fit. |
| Who appears less severe in the full additive rating model? | `"severity"` | Choose [MML or CML](#short-person-records) in advance. MML assumes a common normal population and estimates the SD. CML conditions on each person's total. |
| What is the common severity difference conditional on paired grades? | `"matched_severity"` | Matched conditional logits, deleting a person with all their ratings for uncertainty. Ties give no directional information. |

The logit targets require independent people and `reader_errors="independent"`
given performance. With unknown or shared errors, report the observed
pattern and review the scoring process. Both full-model routes assume
conditional independence across marks. Review assignment and missingness
under the chosen model. With several criteria on the same essay,
[review dependence](#multiple-criteria-on-the-same-work) before using them.
The paired target needs common steps within each pair and a stable reader effect.
A person with more informative disagreements can contribute more.

Read the printed answer first. In `answer.evidence`, each row identifies the
target, unit, role, SE where available, limits, use and reason. Positive
means the first reader gives higher scores. For every native severity row
we negate the estimate and map [L, U] to [−U, −L]. The SE is unchanged.
`answer.details` retains the native results and design checks. Keep the unit,
direction, `ComparisonStatus`, `ComparisonReasons` and `LessSevereReader`
columns when exporting the evidence. A row can have a usable exploratory
interval while the overall direction is held. For example, a missed
rating may require checking the assigned roster first. Score bounds require
independently sampled comparable people. A median of zero is not equivalence.

`answer.status` distinguishes descriptive evidence, an exploratory direction,
a held direction and unavailable limits. `answer.less_severe_reader` is empty
when a direction cannot be supported. Read `answer.reasons` for design and
sensitivity warnings. Opposite observed and adjusted patterns can reflect
different weights or assignment. Review them without averaging the answers.
An unavailable primary analysis stays unavailable even if another interval
looks decisive. No result certifies a reader or establishes a formal test.


### Short person records

Choose the reader order once. For a severity contrast, specify a primary
model **before** comparing results. If you have only scores and no record
of how the work was selected, start with `target="scores"`.

1. Check the [assignment and common work](#what-was-actually-paired).
   Do the two readers see comparable people? Are marks independent given
   person and facet effects? A copied criterion adds no independent work.
2. With one plausible normal population and ignorable assignment, choose
   `estimator="MML"` (the severity default). It estimates the population SD
   with adaptive quadrature. Inspect quadrature, SD boundary warnings and
   disagreement with the fixed-person and matched sensitivity checks.
   In a separate `fit`, request these settings explicitly. Fix the SD only
   with an external justification in the same units.
3. If people differ systematically across assignments, consider
   `estimator="CML"` for short planned records. It uses all eligible
   facets and removes the fixed person intercept by conditioning on the
   total across the person's grades. It assumes a common step structure,
   additive effects and independent grades given those effects. Allocation
   by ability alone can be compatible. Selecting grades after seeing them
   can change probabilities within a total. Declare actual selection and
   allocation. Reconcile losses before drawing conclusions.
4. For a joint fixed-person calibration, `fit` keeps ordinary JMLE.
   Short records make its reader contrasts vulnerable to bias.
   Use `jmle_bias_check()` for sensitivity. Keep the original interval
   attached only to the original point. A reversal calls for review.

In this synthetic example, A gives the higher mark three times and B nine.
A positive native severity difference means A is stricter. The comparison
table reports the same interpretation with **negative** higher-score logits.
The conditional estimate is −1.099 logits in that table. Its interval
includes zero. A few people can change the apparent direction.

```python
import pandas as pd
import mfrmpy as mf

ratings = pd.DataFrame({
    "Writer": [i // 2 for i in range(24)],
    "Reader": list("AB" * 12),
    "Mark": [1, 0] * 3 + [0, 1] * 9,
})
columns = dict(person="Writer", facets=["Reader"], score="Mark",
               rating_min=0, rating_max=1)
pair = dict(facet="Reader", difference=("A", "B"), work_facets=[],
            allocation="independent")
design = mf.check_design(ratings, **columns, interval_requests=[pair],
                         selection="planned")
print(design["comparisons"][0]["estimator_guidance"])
answer = mf.compare_raters(
    ratings, **columns, rater="Reader", difference=("A", "B"),
    work_facets=[], target="severity", estimator="CML",
    reader_errors="independent", allocation="independent", selection="planned",
)
print(answer)
fixed = mf.fit(ratings, **columns, method="JMLE", interval_requests=[pair],
               selection="planned", outputs=[])
print(fixed.jmle_bias_check()[["Target", "Scale", "JMLE", "AdjustedJMLE", "Use"]])
```

With two binary marks per person, the native conditional gap equals
log(9/3) and ordinary JMLE gives twice that. The first-order adjusted
point is +0.753 here. The correction can overshoot. For 29 against one,
it even reverses direction. Read `DirectionReversed` and `Reason`. The
MML comparison carries this diagnostic as `SensitivityPointOnly` on the
JMLE row in the same higher-score direction as the primary comparison.
The SE and limits on that row always belong to ordinary JMLE.

`compare_raters` runs CML only when explicitly requested. Person totals
with just one possible pattern contribute no information. Inspect
`answer.details["person_total"]` for native estimates, informative people
and support checks when the fit runs. The count includes records that
inform nuisance effects alone. CML needs planned selection or a complete
plan and verified matches. It enumerates at most 100,000 possible patterns
per assignment with at most 16 marks per person and a five-million-cell
calculation budget. A limit, separation or unidentified contrast can
leave no interval. No alternative model is selected automatically.
`fit(method="CML")` is unavailable. The conditional comparison supplies
no person measures. [Simulation results and limits](analysis_scope.md#short-record-bias)

### Reader independence and criterion dependence

Two readers can score blindly while each carries an impression across
several criteria. Keep the criterion in `facets`. Include only the task
and other identifiers of the performance in `work_facets`. Use `[]` for
one performance per person. A criterion label cannot create another work.

```python
import mfrmpy as mf

data = mf.load_example()
columns = dict(person="Person", facets=["Rater", "Task", "Criterion"],
               score="Score", rating_min=0, rating_max=5)
pair = dict(facet="Rater", difference=("R1", "R2"), work_facets=["Task"])
design = mf.check_design(data, **columns, interval_requests=[pair])
print(design["comparisons"][0]["record_support"])
answer = mf.compare_raters(
    data, **columns, rater="Rater", difference=("R1", "R2"),
    work_facets=["Task"], target="severity", reader_errors="independent",
    criterion_errors="unknown", selection="planned",
)
print(answer)
```

The roster has 30 people and 240 combinations of person, task and reader.
Each combination has four marks. The observed median gap remains visible.
The full model is held. Before using the example on your own data, check
blind scoring, retention and whether the work identifiers match the roster.

| Evidence before fitting | Choice in `compare_raters` |
|---|---|
| Readers might influence each other | Keep `reader_errors="unknown"` or use `"shared"`. Describe scores. |
| Independent readers, several marks by the same reader on a work, dependence plausible or unknown | Use `criterion_errors="dependent"` or `"unknown"`. Hold ordinary MML and CML. Prespecify one criterion or [model a reader impression](#model-a-reader-impression) if justified. |
| Marginal paired score probabilities still obey the common-step model and people are independent | For a separate sensitivity analysis use `target="matched_severity"`. Deletions remove whole people. A declared concern holds the direction. |
| Independent marks given person and facet effects | Use `criterion_errors="independent"`. Select [MML or CML](#short-person-records) according to assignment and population assumptions. |

For the original estimators, omitting `criterion_errors` retains earlier behavior. Where multiple
marks occur the pooled comparison assumes conditional independence and
prints a reminder. A negative diagnostic cannot verify this assumption.
The argument governs `compare_raters`. For a separate `fit` or a saved
analysis, inspect the design before using model intervals. A requested
model never switches to a different estimator following a hold.

For a pair with a declared work key, `SingleRatingShare` is the fraction
of retained people with one mark. `MultiReaderPeople` counts people with
two or more readers anywhere on the roster. `MultiMarkReaderWorks` counts
reader and performance combinations with distinct marks on more than one
facet combination, including unmatched readers. `ReaderWorks` is the
denominator. See `coverage` for exact pair matches. A person with one
reader and five grades cannot directly connect two readers.

**Conditional point check.** For ordinary CML with full support and
full rank, read `answer.evidence.loc["CML", "SensitivityPointOnly"]`.
The first-order adjustment accounts for fitted nuisance effects after
conditioning on person totals. It excludes all free person locations.
The row keeps the ordinary CML estimate, SE and profile limits. No
adjusted interval is available. With the binary example above the
higher-score contrast changes from −1.099 to −0.987 logits. A reversal
holds the direction. A missing adjustment has its own `AdjustmentReason`.
[Evidence on sparse and dependent marks](analysis_scope.md#step-distance-and-local-dependence)

### Model a reader impression

When blind readers each score several criteria on one work, each reader
may carry a common impression across the marks. Use `MML-impression`
only when a **shared additive shift** is plausible. The comparison
integrates a normal work location and a separate, independent normal
shift for every reader on every work. The SD of the shifts is common
across readers. This cannot tell us when an impression formed or why.

Prespecify one task. In this synthetic example each writer contributes
one work. Keep the full panel, even when comparing only two readers.

```python
import mfrmpy as mf

data = mf.load_example()
essays = data.loc[data.Task == "Task1"]
result = mf.compare_raters(
    essays, person="Person", facets=["Rater", "Criterion"], score="Score",
    rating_min=0, rating_max=5, rater="Rater", difference=("R1", "R2"),
    work_facets=[], target="severity", estimator="MML-impression",
    allocation="independent", selection="planned",
    reader_errors="independent", criterion_errors="dependent",
)
print(result)
print(result.evidence.loc["MML-impression"])
```

The first reader gives higher scores. The contrast is **+0.473 logits**
with an exploratory 95% interval [0.182, 0.763]. The fitted work SD is
0.929 and the reader-by-work SD is 0.160 logits. One work per writer
combines writer and work differences. Never recode several works from
one writer as independent people. This comparison uses one criterion
facet and one reader facet, a common rating scale and common steps.
Allow different panels across works when allocation is independent.
Resolve missing or duplicated grades with the roster before fitting.

The estimate is a difference in reader locations **conditional on the
latent effects**. Positive still means the first reader scores higher.
A point at a variance boundary is for sensitivity only. No interval or
direction is supplied there. Read `result.details["impression"]["history"]`
for the integration checks on a fit. Internal estimates use the native
severity sign. Use the evidence row for reporting.

The criterion setting alone never selects this model. Explicitly choosing
`MML-impression` assumes the normal shift. A generic dependence warning
does not establish that assumption. If unsure, use
`criterion_errors="unknown"` to keep just the matched summary. Other
dependence can inflate the estimated difference severely. The observed
and expected tie counts compare criteria within the same reader and
work, restricting to pair totals that allow both ties and non-ties.
They are descriptive, overlap within works and cannot verify the model.
[Read the counterexample and numerical limits](analysis_scope.md#reader-by-work-effects)

### Persistent and temporary impressions

If the same reader may react consistently to one writer across tasks,
keep the writer ID stable. Plan two or more tasks, some returning
readers, some shared works and several criteria per reader and work.
A person and task must identify one work. For each writer, vary who
scores the work independently of ability. Keep every planned grade
and check missing or repeated cells against the roster.

```python
import mfrmpy as mf

result = mf.compare_raters(
    mf.load_example(), person="Person", rater="Rater",
    facets=["Rater", "Task", "Criterion"], work_facets=["Task"],
    score="Score", rating_min=0, rating_max=5, difference=("R1", "R2"),
    target="severity", estimator="Pairwise-impression",
    selection="planned", allocation="independent",
    reader_errors="independent", criterion_errors="dependent",
)
print(result.evidence.loc["Pairwise-impression"])
print(result.details["impression"].get("support", result.reasons))
```

In this synthetic example the work variance reaches its lower bound.
The R1 relative to R2 point is about +0.63 logits. Positive means higher
grades by R1. Treat the point as sensitivity only. There is no interval or
direction recommendation. Use `VarianceBoundary` to identify the affected
component and ignore the numerical floor of 0.001 logits.

| What varies | Field | Evidence within a person |
|---|---|---|
| Stable person location | `PersonSD` | Different readers on different tasks |
| Work quality around that location | `WorkSD` | Different readers of one work |
| Persistent reader response | `PersistentSD` | Same reader on different tasks |
| Temporary reader response | `ImpressionSD` | Same reader and work, different criteria |

Check the people and pairs in `support`. A new panel on every task can
leave zero returning readers. Keep at least some readers across tasks
when the two responses matter. In one fixed-budget simulation, keeping
both readers improved separation. Replacing one improved the severity
comparison. Counts alone cannot establish adequate precision.

Choose this pairwise composite likelihood before looking at the grades.
It assumes independent people, independent normal additive shifts, fixed
reader severities, common rating steps and conditional independence given
the shifts. Read the approximate person-cluster SEs on interior fits.
For a model with only temporary reader shifts, keep
[the three-component analysis](#several-works-per-person). If dependence
is unclear, report the matched grades and investigate the procedure.
[Conditions and a severe failure](analysis_scope.md#crossed-reader-shifts)

### Missing marks and unequal panels

Freeze one row per planned person, task, reader and criterion **before**
grading. Keep the full plan even if a reader withdraws. Supply a row with
a blank score or omit the row in the returned file. Each observed key
must occur once in the plan. Investigate duplicates and substitutions.
Never enter a zero for a lost mark.

```python
import mfrmpy as mf

full = mf.load_example()
plan = full.drop(columns="Score")
# Simulated absence on task 2 and one missing criterion on task 1.
absent = (full.Rater == "R4") & (full.Task == "Task2")
partial = ((full.Rater == "R3") & (full.Task == "Task1")
           & (full.Criterion == full.Criterion.iloc[0]))
returned = full.assign(Score=full.Score.mask(absent | partial))
options = dict(person="Person", rater="Rater", facets=["Rater", "Task", "Criterion"],
               work_facets=["Task"], score="Score", rating_min=0, rating_max=5,
               difference=("R1", "R2"), target="severity", estimator="Pairwise-impression",
               reader_errors="independent", criterion_errors="dependent",
               allocation="independent", selection="planned", planned_assignments=plan)
held = mf.compare_raters(returned, **options)
print(held.details["returns"])
checked = mf.compare_raters(returned, **options, missing="independent")
print(checked)
print(checked.details["impression"].get("returning_by_reader", {}))
```

All 240 R1 and R2 pairs were returned, yet 150 grades are missing.
The plan reveals 30 completely lost reader-work combinations and 30
partially scored combinations. R4 returns to no writer, but every
writer still has a returning reader. The work variance is at its
lower boundary. Keep the point (+0.632 logits) as a sensitivity result.

- The default `missing="hold"` preserves the matched description and
  withholds the model when the actual and planned assignments differ.
  `details["returns"]["verified"]` checks the assignment keys only.
  `LostReturningPeople` counts people who lost **all** returning readers.
  Inspect `returning_by_reader` to see who still connects the tasks.
- Choose `missing="independent"` only after documenting that the losses
  are independent of grades and latent person, work and reader effects
  given the planned design. A schedule change decided before grading
  may qualify. Absence after seeing difficult work may violate this
  assumption. This option requires the plan, independent assignment and
  planned selection. It fits observed marks without imputation. Median
  bounds remain on hold for incomplete returns.
- `pair_weighting="person"` gives each observed person equal weight.
  `pair_weighting="rating"` weights each person's mean pair contribution
  by their observed grade count. Decide before fitting. Compare the two
  as sensitivity analyses if lengths vary. Informative record length
  can bias either result. Neither choice repairs selection by score.

Both options apply to `Pairwise-impression` only.
[Large panels and the limits of this comparison](analysis_scope.md#incomplete-reader-panels)

### Check ties and separate criterion steps

A high tie count can reflect the spacing of the categories. It can also
reflect the way one reader uses several criteria together. Start with
a check on the same works, then examine sensitivity to step spacing.
Here the pair is fixed before looking at scores. The separate model
comparison uses the full panel.

```python
import mfrmpy as mf

d = mf.load_example()
rubric = dict(person="Person", task="Task", rater="Rater", criterion="Criterion",
              score="Score", rating_min=0, rating_max=5)
# Fix the two readers before inspecting the marks.
pair = d[d.Rater.isin(["R1", "R2"])]
swap = mf.check_within_reader_ties(pair, **rubric)
print(swap["coverage"])
print(swap["pairs"].to_string(index=False))

# Compare the step assumptions on all four readers.
options = dict(person="Person", facets=["Rater", "Task", "Criterion"], score="Score",
               rater="Rater", difference=("R1", "R2"), work_facets=["Task"],
               rating_min=0, rating_max=5, target="severity", estimator="Pairwise-impression",
               allocation="independent", reader_errors="independent",
               criterion_errors="dependent", selection="planned")
shared = mf.compare_raters(d, **options)
separate = mf.compare_raters(d, **options, step_structure="criterion")
print(separate.centered_steps)
print(separate.criterion_ties)
print(separate.variance_components)
print(shared)
print(separate)
```

**Which works inform the check?** For R1 and R2 all 60 works have two
complete readings. Only 10 works from 9 writers can change the number
of Content–Language ties while preserving both readers' totals and
both marks on each criterion. R1 and R2 together gave 5 such ties,
compared with 5.75 expected on those works. Each work can contribute
zero, one or two ties. Do not count a work more than once per pair.
With only two criteria this check has no informative swaps.

Supply one row per person, task, reader and criterion. Include the full
rubric for each work. `coverage` counts work with other than two readers
first, then incomplete rubrics among the rest. A blank mark or an omitted
cell makes the rubric incomplete. Whole missing readers, works or criteria
cannot always be recognized from observed rows. Compare with the plan.
A missing ID or duplicate key needs correction. `pairs` shows counts
on informative works only. An empty excess means no comparison. This
description assumes a common category structure across readers *within*
each criterion, unit slopes, common additive reader shifts across criteria,
conditional independence and no selective reporting of the paired marks.

**How much does the model change?** `step_structure="criterion"` estimates
separate centered step locations with common grade endpoints. The default
is `"shared"`. Choose the specification before interpreting a reader
difference. Each criterion must have every grade and at least three
categories to estimate separate spacing. Inspect the following tables on
the result. Tables without the required evidence are empty.

| Table | Interpretation |
|---|---|
| `centered_steps` | Adjacent thresholds in grade order relative to the criterion center. Each column sums to zero. |
| `criterion_ties` | Within a reading, ties by pair and original grade total. Only totals at which a tie is possible but not forced. Expectations use estimated model parameters. |
| `variance_components` | SD in logits, proximity to zero, numerical floor and slope of the negative composite log likelihood as each variance increases with other parameters fixed. A positive slope at the floor favors the lower limit locally. |
| `criterion_returns` | For verified roster keys, each criterion's planned and missing counts, other observed marks, and bounds on the planned mean. |

These two tie comparisons condition on different information and have
different denominators. On all four readers the gap is +0.632 logits
with either step structure after rounding. The work variance
is at the boundary in both fits. Hold both intervals. Stability of a
point cannot establish a direction.

For the [incomplete roster above](#missing-marks-and-unequal-panels),
inspect `checked.criterion_returns`. The lower and upper means use
respectively the lowest and highest possible grade for every missing
mark, without fitting or imputing. Other means average the **remaining**
criteria on that reader's work, once per planned focal mark with at
least one other observed grade. Compare their denominators. An entire
missing reading has no such comparison. Neither similar nor different
means can determine the missingness mechanism.

[Derivation, numerical boundaries and limits of identification](analysis_scope.md#interpreting-excess-ties)

### Separate reader steps and display effects

**If you have only final grades**, check how often two criteria receive
the same middle grade after accounting for each reader's own category
use. Choose the pair and grade range before looking for unusual counts.

```python
import mfrmpy as mf

wide = mf.load_example().pivot(
    index=["Person", "Task", "Rater"], columns="Criterion", values="Score"
).reset_index()
check = mf.check_reader_step_ties(
    wide, person="Person", task="Task", rater="Rater",
    criteria=("Content", "Language"), rating_min=0, rating_max=5,
)
print(check["reason"])
print(check["windows"].query("Tables > 1"))
```

Supply one complete row per person, task and reader. Each window starts
at `Lowest` and spans four consecutive grades. `LowerCriterion` indexes
the row criterion in the six-cell comparison. Within a reader and task,
the comparison holds each work's sum and each criterion's histogram
fixed. `Excess` is observed minus expected ties in the two middle grades.
One possible table leaves it blank. Fewer than four categories cannot
support this check. Windows overlap. Never sum the two orientations
or infer independence from a small excess. Use the
[double-reading check](#check-ties-and-separate-criterion-steps) for a
different comparison that fixes both readers' totals on the same work.

**If you can record measurements before grading**, separate the effect
of showing the first grade from the effect of changing the rubric.
This requires a real recording stage for each criterion, on a stable
scale across readers and conditions. A decimal copy of the grade or a
model prediction from final grades cannot recover this information.

Keep person IDs consistent across the files. Resolve ambiguous numeric
spellings such as integer 1 and floating-point 1.0 against the original
roster. Preserve leading zeros in text IDs. A hidden display may be a
missing value or an empty CSV cell. A shown display must contain the
reader's actual first grade.

1. Freeze an independent calibration file from other people under both
   rubrics, with the first grade hidden. Record `ID`, `Reader`, `Rubric`
   (`original` or `revised`), `Display` (`hidden`), measurements
   `BeforeX` and `BeforeY`, and grades `X` and `Y`. Check that a fixed
   threshold rule is plausible for each reader, criterion and rubric.
2. Preassign two different readers per person, one independent work
   per person. Keep both roster rows. Randomize works within reader
   pairs, with at least eight works per pair. Eight permits computation,
   and can give extremely imprecise results. Keep the master plan private.
3. Send each reader just their own IDs, works and rubric. Lock the
   measurement and grade for X in a separate file with `LockedAt`.
   Both readers must finish X before anyone learns the display condition
   for that work. Give each reader only their own second-stage rows.
4. Record the actual `Display`, `DisplayedGrade` (own X or blank),
   `DisplayAt` even when hidden, and `FinishedAt` after Y. Use elapsed
   seconds on one clock. Include both measurements, both grades, IDs and
   rubric in the returned data. Reconcile any missing or changed records
   before analysis. Never fill in the actual display from the plan.

The following uses the four synthetic files in the preview practice folder.
In a live experiment, save the plan before scoring and use the original
saved copy for all checks.

```python
import pandas as pd
import mfrmpy as mf

saved = pd.read_csv("reader-plan.csv")
keys = dict(person="ID", rater="Reader")
plan = mf.plan_scoring_experiment(saved[["ID", "Reader"]], **keys, seed=660001)
pd.testing.assert_frame_equal(plan, saved, check_dtype=False)
locked = pd.read_csv("reader-locked.csv")
setup = dict(**keys, planned_assignments=plan, rating_min=0, rating_max=3)
sheet = mf.prepare_second_criterion(
    locked, **setup, first_grade="X", first_signal="BeforeX",
)
print(sheet.loc[sheet.Reader == "A"].head())
result = mf.compare_reader_experiment(
    pd.read_csv("reader-responses.csv"), **setup, locked=locked,
    calibration=pd.read_csv("reader-calibration.csv"),
    criteria=("X", "Y"), signals=("BeforeX", "BeforeY"),
    design="randomized", permutations=999, seed=661001,
)
print(result["threshold_changes"])
print(result["contrasts"])
```

Use `design="randomized"` only after checking how the experiment ran.
The default `"unknown"` returns descriptions without SEs or tests.
A file check cannot certify concealment, prevent recall or enforce access
control. Maintain the same criterion order and prevent readers from
communicating or carrying changes across works.

- `thresholds` gives feasible boundaries and checks whether all observed
  conversions can jointly agree with calibration. `threshold_changes`
  gives revised minus original. A lower boundary makes the higher grade
  easier to reach at the same measurement. Unresolved changes can have
  either direction or include zero.
- `arms` shows each pair's four groups. `YIncompatible` is the fraction
  of second grades impossible under calibration. `YAmbiguous` counts
  possible grades that calibration does not force. Both are fractions of
  all reader records. Check hidden groups for drift before interpreting
  display differences.
- `contrasts` compares **shown minus hidden** within each rubric and
  **revised minus original** within each display. The interaction is
  the revised display effect minus the original one. `half_covariance`
  uses pre-conversion measurement units multiplied together. Grade
  means use the supplied numeric codes. A change of 0.10 in
  `y_incompatible` means ten percentage points. These quantities answer
  distinct questions and cannot be combined into a severity estimate.

Read the [identification assumptions and counterexamples](analysis_scope.md#reader-specific-steps-and-display-effects)
before assigning a cause. With a single record per person and only two
binary grades use the [four-group grade comparison](#randomize-rubric-and-display).

### Randomize rubric and display

Separate two questions. Does a revised rubric change the probability of
reaching a grade? Does seeing the first mark change how two marks move
together? Use **one independent work per person** in this separate study.

1. Freeze the roster, the X then Y order, the two boundaries for the
   association and the analysis plan. Save the randomized plan separately.
   Assign readers independently of condition. Avoid spillover between
   versions and residual clustering of people within readers or classes.
2. Use the allocated rubric throughout. Keep the display assignment secret
   until X is recorded and locked. Show or hide X during Y. A hidden
   display cannot prevent recall. Record actual assignments, order,
   lock times, reader, deviations and withdrawals.
3. Compare the actual records with the plan. Use `design="randomized"`
   only after checking the procedure. A matching table cannot verify it.

```python
import mfrmpy as mf
import numpy as np
import pandas as pd

roster = pd.DataFrame({"ID": range(960)})
plan = mf.plan_scoring_experiment(roster, person="ID", seed=63012001)
# Synthetic grades only. In a study, enter actual assignments independently.
x, noise = np.random.default_rng([63012, 1]).normal(size=(2, len(plan)))
new = plan.Rubric.eq("revised").to_numpy()[:, None]
rho = .25 + .48 * plan.Display.eq("shown").to_numpy()
y = rho*x + np.sqrt(1-rho**2)*noise
xc = np.where(new, [-1.6, -.5, 1.45], [-.95, 0., .95])
yc = np.where(new, [-1.4, -.35, 1.5], [-.8, .15, 1.1])
records = plan.assign(X=(x[:, None] >= xc).sum(1), Y=(y[:, None] >= yc).sum(1))
out = mf.compare_scoring_experiment(
    records, person="ID", criteria=("X", "Y"), cutoffs=(2, 2),
    rating_min=0, rating_max=3, design="randomized", planned_assignments=plan,
)
print(out["arms"])
print(out["contrasts"].to_string(index=False))
```

Read `revision_hidden` as revised minus original with X hidden.
At boundary 2 the Y rate rises from 43.75% to 62.92% in this example.
`display_original` and `display_revised` are shown minus hidden within
each version. The estimated changes in threshold correlation are +0.472
and +0.605. Their difference, `display_interaction`, is +0.133 with
Holm-adjusted p = 1. Compare the changes directly. Never treat a signal
in just one arm as evidence that the effects differ.

- Inspect the first mark as a negative control for display. A difference
  warrants checking concealment and allocation. Check *both* margins
  before interpreting association. `FirstRate` and `ReferenceRate` are
  probabilities of reaching or exceeding `Boundary`.
- Review the four counts and `MinCell` per arm. An empty cell holds affected
  correlation comparisons. Very small counts make normal approximations
  unreliable. `HolmP` adjusts across all planned checks, including holds.
- With uncertain randomization, a missing plan or different allocations,
  use the descriptive rows only. Resolve absent arms, duplicate people
  and missing grades before analysis. Retain all original assignments.
- A display effect is compatible with changing how a grade is assigned.
  Even the entire table can be identical under two different mechanisms.
  [See the counterexample and the extra measurements needed](analysis_scope.md#rubric-and-display-experiment).

### Several works per person

Use one row per observed mark. A person and task must identify a
single work. Use one criterion facet and one reader facet. Keep the
same person ID across tasks. Plan independent allocation and grading,
common steps and one stable reader severity. Use this analysis only
when a shared additive shift is plausible for the criteria. If a
reader recognizes the same writer across tasks and carries over an
impression, the model can misallocate variation.

```python
import mfrmpy as mf

repeated = mf.compare_raters(
    mf.load_example(), person="Person", facets=["Rater", "Task", "Criterion"],
    score="Score", rating_min=0, rating_max=5, rater="Rater",
    difference=("R1", "R2"), work_facets=["Task"], target="severity",
    estimator="MML-impression", reader_errors="independent",
    criterion_errors="dependent", allocation="independent", selection="planned",
)
print(repeated)
print(repeated.evidence.loc["MML-impression"])
```

| Quantity in logits | Which observations separate it? |
|---|---|
| `PersonSD` | Different tasks by the same person |
| `WorkSD` | Different readers of the same work, after accounting for the person and fixed task |
| `ImpressionSD` | Multiple criteria assigned by one reader on one work |

Here 30 writers provide 60 essays. The estimated person SD is 0.988.
Both additional variances reach the lower boundary. Treat +0.614
logits for R1 relative to R2 as a sensitivity point. The boundary
does not establish zero dependence. The `VarianceBoundary` column
identifies affected components. Ignore the computational floor of
0.001 logits. No model interval or direction is available there.

Interior fits add approximate model SEs for the three SDs (suffix
`_SE`). These can be unstable near zero. Do not use them to test for
a variance component. Inspect `repeated.details["impression"]` for the
counts of repeated people, shared works and multiple-criterion blocks.
The fit estimates population variation, with no individual ability
scores. Planned incomplete panels are allowed. Reconcile omissions
and repeated cells first. `work_facets=[]` retains the original
one-work analysis, where `WorkSD` includes person variation.
[Assumptions, accuracy and failures](analysis_scope.md#repeated-works-and-protocols)

### Compare criterion ties

Before scoring, choose two criteria. Randomly assign different people
to two grading procedures. Keep the rubric and criterion difficulties
stable. Record one complete pair from one work and one reader per
person. Preserve the assigned arm, blinding, reader, rubric version,
mark order and missingness in your records. The table below illustrates
the input format with synthetic marks.

```python
import pandas as pd
import mfrmpy as mf

pairs = pd.DataFrame({
    "ID": range(12), "Procedure": ["joint"]*6 + ["control"]*6,
    "Content": [1,1,1,1,2,2,0,0,2,2,1,3],
    "Style":   [1,1,1,1,2,2,2,2,0,0,3,1],
})
ties = mf.compare_criterion_ties(
    pairs, person="ID", protocol="Procedure", procedures=("joint", "control"),
    criteria=("Content", "Style"), rating_min=0, rating_max=3,
    design="randomized",
)
print(ties["strata"])
print(ties["observed_ties"], ties["expected_ties"], ties["conditional_p"])
```

At each total, compare how often the two marks agree. The counts for
the first arm sum only across informative totals. In this example
there are six ties against three expected. With undocumented allocation
leave `design` at its default to see counts only. Binary pairs cannot
provide informative totals. Supply 1 to 20,000 independent rows.
A low two-sided conditional probability suggests a difference at the
same totals. A rubric change can produce the same signal. Additive
shifts cancel and dependence common to both arms can go undetected.
Do not use this screen to select a model or clear a reader.

### Exchange assignments at fixed cost

Before collecting scores, use `plan_overlap` on a **two-column roster**
with one row per work and reader. Every assignment covers the same
rubric. Limit a reader's possible assignments with an optional two-column
`eligible` table of allowed pairs, including the starting roster.

```python
import pandas as pd
import mfrmpy as mf

pairs = ["AB", "CD"] + ["AC", "BD"] * 8 + ["AD", "BC"]
roster = pd.DataFrame([(i, r) for i, pair in enumerate(pairs) for r in pair],
                      columns=["Work", "Reader"])
plan = mf.plan_overlap(roster, work="Work", rater="Reader",
                       difference=("A", "B"), seed=61)
print(plan["metrics"])
print(plan["swaps"])
assignments = plan["plan"]
```

Every work retains two readers. Each reader still grades ten works.
Lower resistance means more information under an equal-weight linear
approximation. Omit `difference` to reduce the mean over all pairs.
Naming one pair can leave other pairs worse off. Inspect the mean,
worst pair and worst pair after losing any one whole work. `Fragile`
means that such a loss can disconnect readers. No new grades are created.

Start with a connected roster of 2 to 32 readers. Use one rubric length
and cost per assignment. Each step tries eligible exchanges and keeps
the best strict improvement without increasing the worst resistance
above the initial maximum. Ties in target resistance favor a lower mean,
then a lower maximum. The current assignments, row order and seed
determine equivalent choices. `limit_reached` signals that the search
used all `max_swaps` (default 100). A local solution may miss a better
joint rearrangement. Randomize work allocation independently of scores
and check conflicts before using the plan. A seed for ties cannot do this
for you. [Planning assumptions and validation](analysis_scope.md#fixed-budget-exchanges)

### When most people have one rating

First count **people**. A person with two grades on one essay has
multiple ratings but may have just one reader. Inspect the matched
work and the assignment record separately. In `check_design`, read
`record_support` and `estimator_guidance` for the requested pair.

* A single mark gives just one possible pattern at its total. Such people
  add nothing to the conditional comparison. Check whether enough linked
  work remains. Select CML only if the assumptions above are defensible.
* When assignment is ignorable and one normal population is plausible,
  estimated-SD MML can use the single marks. If stronger writers go to
  stricter readers, the population comparison can even point the wrong way.
  With unknown assignment, describe matched scores and check the roster.
* In an unanchored JMLE rating scale model a single **interior** mark
  can affect the shared steps and, through them, a reader contrast.
  Endpoint-only people leave the calibration. Use the following check
  when a joint calibration is needed.

This constructed stress case has 17 two-reader records and 40 one-reader
records. It illustrates a failure of the first-order approximation.
In real data, declare planned selection and independent allocation only
when the design supports those statements.

```python
import mfrmpy as mf
import pandas as pd

pairs = [(0, 1), (0, 1), (1, 0), (1, 1), (1, 1), (1, 1),
         (1, 2), (1, 2), (2, 1), (2, 2), (2, 2), (2, 2),
         (2, 3), (2, 3), (3, 2), (0, 2), (1, 3)]
shared = [(i, r, x) for i, pair in enumerate(pairs) for r, x in zip("AB", pair)]
single = [(100+i, "AB"[i % 2], 1+(i//2) % 2) for i in range(40)]
ratings = pd.DataFrame(shared + single, columns=["Person", "Rater", "Score"])
columns = dict(person="Person", facets=["Rater"], score="Score", rating_min=0, rating_max=3)
request = dict(facet="Rater", difference=("A", "B"), work_facets=[], allocation="independent")
fixed = mf.fit(ratings, **columns, method="JMLE", outputs=[], selection="planned",
               interval_requests=[request])
result = fixed.jmle_bias_check(refit_repeated=True)
print(result.T)
```

Read all values in native A minus B severity logits, positive for a
stricter A. Ordinary JMLE gives +2.782. The change of −4.462 comprises
−3.807 from single ratings and −0.654 from multiple ratings, up to
rounding. The adjusted point is −1.680. **Leave direction open.**

`SingleRatingContribution` and `MultipleRatingContribution` split one
calculation at the original fit. Only `refit_repeated=True` fits another
model. On the 17 remaining people, `RepeatJMLE` is +1.954 and
`RepeatAdjustedJMLE` is +0.762. Removing people changes the fitted
steps, information and potentially the population. Specify this check
before seeing the sign. Never select the sample that gives a preferred
direction. Neither adjusted point has an interval.

The optional refit requires planned selection, no excluded rows, numeric
grades, all original facet levels and the same unanchored unit-weight
model described in [the bias check](analysis_scope.md#short-record-bias).
It preserves the requested contrasts, signs, iteration cap and tolerance.
Read `RepeatUse` and `RepeatReason` separately from `Use` and `Reason`.
A subset result cannot release a held original contrast. For
`compare_raters` the contribution columns follow the higher-score
direction of the evidence table. [Real data, TAM and simulations](analysis_scope.md#single-ratings-and-sign-reversals)

### What was actually paired?

In `answer.coverage`, read the rows for **People**, **Works** and **Marks**.
`First` and `Second` follow the requested reader order. `Shared` counts the
units both readers graded. `Matched` requires at least one identical person,
work and remaining facet combination. For instance, two readers can see
the same writers on different tasks, or score different criteria on the
same essay. Neither creates a matched mark. The full additive design may
still link the readers. See `answer.details["status"]` for that separate check.

Use a work key that distinguishes attempts or versions. Include all its
columns in `facets`. The software cannot infer whether two recordings with
the same ID are the same performance. Repeated keys count once for auditing
and block a direct comparison of ambiguous grades.

```python
import mfrmpy as mf

full = mf.load_example()
plan = full.drop(columns="Score")  # synthetic assignment before any loss
answer = mf.compare_raters(
    full.iloc[1:], person="Person", score="Score", facets=["Rater","Task","Criterion"],
    rater="Rater", difference=("R1","R2"), work_facets=["Task"],
    rating_min=0, rating_max=5, planned_assignments=plan,
)
print(answer)
print(answer.coverage)
```

Here 239 of 240 planned pairs of marks were completed. Both readers
still share 30 people and 60 works. In a real study use the original
assignment register. A plan reconstructed from returns hides omissions.
`Planned` counts units with at least one planned pair. `Completed` counts
units with at least one of those exact pairs returned. An unplanned
replacement never completes a different pair. Without a plan both fields
are missing. These counts describe the supplied roster, not the size of
a source population. Inspect `answer.details["plan"]["missing"]` and
`["unplanned"]` for the actual keys. The full roster includes other
readers, so missing ratings and missing *pairs* can differ.

With `selection="score"`, `"quota"` or `"unknown"`, the comparison keeps a
valid observed gap for that subset. It withholds population bounds and
severity even if all recorded scores are present. With a missing return,
an unplanned rating, an allocation concern, similar profiles under review
or unresolved partial matching, the comparison also holds the median
bounds. With fewer than six matched people no finite 95% median bounds
are available. A complete file alone cannot verify sampling. The default
for complete pairs still assumes symmetric retention. After CSV import
supply the sampling rule again. See [selection assumptions](#decide-whether-a-comparison-can-be-used).

Keep the comparison table with the summary. The `Median` row records its
own reason and `ComparisonReasons` records all checks. `details` retains the
underlying audit, whose unqualified order statistics may still be present.
Use the comparison table for reporting. Native `fit()` output is separate.

[Choose an extension by question](#choose-an-extension-by-question) for worked studies.

For multiple experiments, wide criterion columns or ratings on different
days, [start with the original records](#start-with-the-original-records).
For your own files, follow [the CSV example through to a report](#from-csv-to-a-report).
Start with [one comparison](../README.md#quick-start) or
[fit published fluency ratings from OSF](#analyze-published-fluency-ratings-from-osf).
An assignment check describes the evidence for a specified comparison.
An exploratory interval does not certify an individual's pass or fail status.

| What you have | What to do next |
|---|---|
| A pandas DataFrame of ratings | [Check the design](#first-analysis) and pass the same columns to `fit()`. For a comparison, check [which ratings link the raters](#which-ratings-support-a-rater-comparison). |
| A fitted analysis or a saved project | [Inspect the result](../README.md#inspect-or-save-the-result). Use `summary()` to find tables and plots, then work with pandas DataFrames or Matplotlib figures. [Add diagnostics](#save-the-fit-before-diagnostics) on the existing fit. |
| A list of works for double scoring | [Allocate before seeing scores and audit the returns](#plan-and-audit-independent-double-ratings). |
| A plan for collecting scores | [Check a rating schedule](#generate-and-check-a-rating-schedule) or [compare proposed assignments](#compare-proposed-assignments-before-collecting-scores) before collecting data. |
| Multiple readers per script or randomly sampled facets | [Choose crossed or hierarchical Bayesian grading](#fit-crossed-random-facets-and-hierarchical-raters) and check co-ratings before sampling. |
| A custom Q and A design | [Build a RatingDesign](#specify-q-and-a-before-fitting) to prepare inputs for TAM or index individual ratings. For a Bayesian rater comparison, [check the contrast before sampling with PyMC](#compare-rater-severity-across-groups-with-pymc). |

### Which score do you need?

| Question | Start here | What to report |
|---|---|---|
| How much stricter is one rater than another? | [Request the difference](../README.md#quick-start) and [inspect the links](#which-ratings-support-a-rater-comparison). | Signed difference in logits, interval status and permitted use. If the comparison is withheld, keep the reason. |
| Did a rater score a task differently from the fitted model's expectation? | [Screen rater-by-task cells](#check-a-rater-on-a-particular-task) using the existing fit. | Observed minus expected rating in points and the conditional shift in logits. Keep the calibration and sign convention explicit. |
| What rating would this person receive under reference conditions? | [Read Fair Average](#fair-average-and-dff-what-is-available) from the fitted analysis. | Expected points at mean or zero reference locations. State which reference you chose. |
| What might a particular rater give this calibrated work next time? | [Predict the next occasion](#predict-the-next-rating-occasion) from earlier ratings. | Probabilities for every category and an expected rating. [Check the forecast](#score-a-held-out-occasion) once the ratings arrive. |
| Which promised grades are missing? | [Reconcile the log](#plan-and-audit-independent-double-ratings) and [check the effect of each missing cell](#compare-planned-and-observed-scoring). | Distinguish missing records from excluded grades. A restored link cannot guarantee adequate precision. |
| Which rubric boundary needs discussion? | [Inspect split grades](#review-prompts-and-rubric-boundaries). | Keep the number of co-rated works and examples of disagreement. |
| Would changing the number of raters improve score dependability? | [Plan a D study](#g-study-and-d-study-without-an-mfrm-fit) from observed scores. | Specify the facets to resample and whether the decision is relative or absolute. |

The same expected score can come from very different probabilities. For
example, a certain 3 and equal chances of 1 and 5 both have mean 3.

## Choose an extension by question

Start with the unit that was scored and the quantity you need. Run one
synthetic example from the table. The **source distribution** includes the
[exercise folder](../examples/extensions/steps.py) under `examples/extensions`.
The local practice kit puts the same files under `extensions`. A wheel by
itself installs the library. Keep the exercise files and their CSVs together.

1. [Install this preview](#choose-dependencies-for-your-analysis). Only the
   three starred examples need Python 3.12+ and the `pymc` extra.
2. From the source root, open the exercises with `cd examples/extensions`.
   In the practice kit, use `cd extensions`. Copy one complete `python`
   command below. The star marks an extra dependency. Omit the star.
3. Open `report.txt` in the new folder printed at the start. The `fit`
   examples also save and reopen the project before displaying estimates.
   Keep the folder private. Projects contain the input, and reports can
   identify people or scripts. The custom group example saves summaries,
   without a reusable posterior.

| What do you need? | Example and model | Check before writing a conclusion |
|---|---|---|
| Different category boundaries for each criterion | [`python steps.py`](../examples/extensions/steps.py) · PCM with criterion steps | Centered offsets within criterion, in logits. Inspect counts and disorder. Conditional screening cannot prove rubric quality. |
| A reader by task effect after adjusting the main effects | [`python joint.py`](../examples/extensions/joint.py) · joint fixed-SD MML | A positive interaction raises the expected coded rating. Read the difference row, its reason and qualification. Total effects also include main effects. |
| A replacement reader on an already rated script | [`python scripts.py`](../examples/extensions/scripts.py) * · hierarchical rater | Match the original row to `replacement`. Distinguish the shared latent grade, a replicate from the current reader and one from a new reader. |
| Population spread of sampled readers and tasks on distinct performances | [`python spread.py`](../examples/extensions/spread.py) * · crossed random facets | `variance.Estimate` gives posterior mean SD in logits. `MeanVariance` averages squared SDs. Few levels make prior sensitivity important. |
| Two readers on the same works, with incomplete returns | [`python pairs.py`](../examples/extensions/pairs.py) · conditional pair interval | Keep the full roster. Compare equal retention with the specified bound. Cluster repeated works by person. |
| Variation of a severity gap with a feature within a prompt | [`python feature.py`](../examples/extensions/feature.py) · paired explanatory model | Compare common and reader-specific steps. `step_confounded` leaves the change unknown. A single prompt cannot establish a between-prompt slope. |
| Change over years on calibrated works | [`python years.py`](../examples/extensions/years.py) · conditional drift | Empty years rely on the model. Score the forecast from earlier data alone. Smaller Brier and normalized ranked probability scores are better within the same metric. |
| A change in a reader gap between schools | [`python gap.py`](../examples/extensions/gap.py) · prespecified fixed-SD group contrast | Check assignment first, then interval status. A point alone leaves both reference comparisons open. |
| Population means and variance ratio on a common scale | [`python groups.py`](../examples/extensions/groups.py) * · linked PyMC populations | Compare support with and without reader invariance. Read each target separately. Use the median for the variance ratio. Local support cannot certify a global order. |
| Which extra peer rating connects panels? | [`python peers.py`](../examples/extensions/peers.py) · Q and A design audit | Vary whether content is shared across performances. Check the requested pair. The roster only assesses structural support. |
| Two skills updated by one grammar score | [`python skills.py`](../examples/extensions/skills.py) · exact enumeration | Known coefficients and a specified association drive the update. No skill model is estimated from essays. |
| Task-specific raters and unequal numbers of scores | [`python nested.py`](../examples/extensions/nested.py) · MINQUE(0) G/D study | Count readers per task. Separate omitted records from unassigned cells. Identify which coefficients exist for the observed design. |
| Weighted composite for two observed scores | [`python composite.py`](../examples/extensions/composite.py) · multivariate G/D study | Use the Composite row and fixed original-scale weights. Inspect covariance warnings. G covers ranking and Phi covers absolute decisions. A plan projects a future design. |

**Stop rules.** A design check only addresses the stated target. Preserve
any hold. For the two Bayesian facet examples a preplanned second attempt
increases tuning and target acceptance once after a sampling hold. Never
search seeds for a desired decision. Use a sampled result only after inspecting
the chains, assignment and prior sensitivity. The two examples deliberately
reuse numbers under different hypothetical collection protocols. Removing a
script label cannot turn shared work into independent performances.

**Reporting pattern.** Give the unit and counts, ordered target, model and
assumptions, estimate with unit, interval type or reason for withholding,
then one limit and the next check. A successful computation cannot license
formal inference. Keep projections, forecasts and validation on fresh data
separate. For a requested neural estimator, bounded GPCM or latent regression,
stop here. These are outside the supported fitting interface.

## Scope of analysis

The interface available to a script and the evidence for interpreting its
results are separate questions. Check the status and reason for each estimate.

| Intended use | Entry points | Interpretation |
|---|---|---|
| Fit, inspect and reopen an analysis | [Public API](#public-output-api), `Analysis` and `RatingDesign` | Check design support before interpreting a comparison. Keep any exploratory or withheld status with the result. |
| Inspect networks and group summaries | [Plots](#rating-networks-peer-assignments-and-group-effects) | Shared assignments describe coverage. The group plot displays estimates supplied by the caller. |
| Investigate a feature or a change over time | [Prompt contrasts](#how-much-does-relative-severity-change), [calibrated drift](#track-rater-drift-on-calibrated-works) and [one-step forecasts](#predict-the-next-rating-occasion) | Paired prompt estimates are point estimates. Drift conditions on external calibration. Only a forecast based on earlier observations can evaluate a held-out occasion. |
| Fit optional Bayesian models | [PyMC models](#compare-rater-severity-across-groups-with-pymc) | [Check priors, replicated ratings and sensitivity](#check-priors-replicated-ratings-and-sensitivity-in-two-schools) for one signed comparison. |
| Compare MML intervals | [Align a severity contrast in TAM and ConQuest](#compare-the-same-severity-interval-in-tam-and-conquest) | Check the population, constraints and covariance on the same observed ratings. |
| Analyze published ratings | [Fluency ratings from OSF](#analyze-published-fluency-ratings-from-osf) | Download the authors' CSV and compare two conditions with an ordinal model. The paper used linear mixed models. |

Links into `validation/` and the saved rater comparisons refer to the full
repository. The wheel contains the library and example writing data. The
source distribution also includes the package guides, tests and selected examples.

## Installation

### Choose dependencies for your analysis

Use Python 3.11–3.14 in a fresh virtual environment. For PyMC use Python
3.12–3.14. On macOS or Linux, run `python3.12 -m venv .venv` and
`source .venv/bin/activate`. On Windows PowerShell, use
`py -3.12 -m venv .venv` and `./.venv/Scripts/Activate.ps1`.

Choose **one** installation method. Run the command in your terminal.

| What you have | Command for the core library |
|---|---|
| Local preview wheel in this folder | `python -m pip install ./mfrmpy-0.5.0.dev70-py3-none-any.whl` |
| Preview source folder containing `pyproject.toml` | `python -m pip install .` |
| [GitHub release](https://github.com/Ryuya-dot-com/mfrmpy/releases/tag/v0.4.1) | `python -m pip install "https://github.com/Ryuya-dot-com/mfrmpy/releases/download/v0.4.1/mfrmpy-0.4.1-py3-none-any.whl"` |
| A downloaded stable wheel | `python -m pip install ./mfrmpy-0.4.1-py3-none-any.whl` |
| The extracted 0.4.1 source directory | `python -m pip install .` |

If you tried a preview labeled 0.4.1, create a new environment first.
Pip may keep the preview when the version numbers match.

Check the interpreter and installed version before you run the examples.
If you are using a notebook, select the same environment for its kernel.

```bash
python -m pip check
python -I -c "import mfrmpy as mf; print(mf.__version__, mf.__file__)"
```

Expect `0.5.0.dev70` for this local preview or `0.4.1` for the stable release.
If the version or environment path differs, stop and check the interpreter.
The CSV workflow below uses the preview. For the stable release use the
[matching stable guide](https://github.com/Ryuya-dot-com/mfrmpy/blob/v0.4.1/docs/python_library.md).

Run the [writing example](../README.md#quick-start) outside the source directory.
Keep copies of existing projects and save reopened files under new names.
Older applications may require the original files.

| Feature | Install option | Direct requirements |
|---|---|---|
| Model fitting, design checks, CSV, LaTeX and project files | Core | NumPy ≥1.26, pandas ≥2.2.3, SciPy ≥1.10, PyArrow ≥16.0 |
| Matplotlib figures, SVG, PDF and HTML | `figures` | Matplotlib ≥3.8 |
| Editable .docx tables | `word` | python-docx ≥1.1, imported as `docx` |
| Bayesian rater models and posterior summaries | `pymc` | PyMC ≥6.4 and arviz-stats ≥1.3, both requiring Python ≥3.12 |
| Source and installed-package tests | `test` | pytest ≥8 |

PyMC installs PyTensor. The Bayesian extra has higher numerical-library
requirements than the core minimum. Let pip resolve these together.
Creating Word or LaTeX output does not require Office or a TeX installation.
The research scripts that use R, PyTorch or CmdStan have separate environments.

For figures and editable Word tables with the local preview run
`python -m pip install "./mfrmpy-0.5.0.dev70-py3-none-any.whl[figures,word]"`.
Check the version again. **For the stable release only**, use
`python -m pip install "mfrmpy[figures,word] @ https://github.com/Ryuya-dot-com/mfrmpy/releases/download/v0.4.1/mfrmpy-0.4.1-py3-none-any.whl"` from GitHub,
`python -m pip install "./mfrmpy-0.4.1-py3-none-any.whl[figures,word]"`
beside the wheel or `python -m pip install ".[figures,word]"` from source.
Include `pymc` in the brackets for Bayesian models.

Archives that use pandas 3's NaN-string semantics require pandas 3 to
preserve those semantics. Reports use English captions and retain your
input labels. The [Web and desktop applications](https://github.com/Ryuya-dot-com/MFRM_Python_Application)
are distributed separately.

### Test a source checkout

For a source checkout with Python 3.12–3.14, install
`python -m pip install ".[test,figures,word,pymc]"` and run
`python -m pytest tests`. To test an installed wheel, stage the source
distribution's tests, examples and pyproject.toml outside the checkout
and run `python -I -m pytest tests --installed` there. When all optional
dependencies are installed, use `--fail-on-skip` to require every test.

## Choosing an estimator

Identify the target contrast and check who rated the same work. For a
population question, consider MML first if a common ability distribution
is defensible. For a fixed set of people, decide whether there are enough
ratings to estimate each person separately.

| Question | Python settings | What to check |
|---|---|---|
| Estimate a severity contrast under a common normal ability distribution | `method="MML", population_sd="estimate", quad_points="adaptive"` | Review the population assumption, the supported comparison and `tables("quadrature")`. Fix the SD only when justified. |
| Estimate a reader difference conditional on each person's total | `compare_raters(..., target="severity", estimator="CML")` | Short planned records, additive shared steps, independent marks and ignorable selection within totals. |
| Estimate individual locations as fixed parameters | `method="JMLE"` (existing default) | Check connectedness, separation and ratings per person. Very short records may bias the contrast. |
| Compare a main-effect analysis with FACETS and score extreme persons | `method="FACETS"` | Check the direction, centering, step structure and retained ratings. Read `tables("facets")` for the conditional person measures. |

[Choose a route for short person records](#short-person-records) before
inspecting estimates. These options answer different questions about what
is fixed or modelled. The number of ratings alone cannot choose for you.

The example uses synthetic ratings. For your own CSV, [read the ID columns
as text and check the scoring design](#first-analysis). Replace the column
names, rubric endpoints and two rater IDs with yours.

```python
import mfrmpy as mf

data = mf.load_example()
design = dict(person="Person", facets=["Rater", "Task", "Criterion"],
              score="Score", rating_min=0, rating_max=5)
request = dict(facet="Rater", difference=("R1", "R2"), level=.95)
population = mf.fit(data, method="MML", population_sd="estimate",
                    quad_points="adaptive", interval_requests=[request], **design)
print(population)
print(population.tables("quadrature")[0][1].to_string(index=False))
comparison = mf.fit(data, method="FACETS", facets_xtreme=0.3, **design)
print(comparison.tables("facets")[0][1])
```

Read the MML line for **R1 minus R2**. The estimate in logits precedes
the two limits in brackets. A wide DataFrame can hide the `Estimate` column.
Never substitute a limit for the estimate. With this coding, higher scores
indicate better performance and a positive difference means R1 tends to
score more strictly. Use the interval for exploration. If the comparison
is withheld, check [which ratings link the raters](#which-ratings-support-a-rater-comparison).

For sparse ratings, consult the [simulation of prespecified contrasts](https://github.com/Ryuya-dot-com/mfrmpy/blob/ebe355c1476e5de94a41cc0de9f5a55ac04c56d3/validation/m2_sparse_intervals.md#adaptive-quadrature-for-a-prespecified-rater-contrast)
and [short-record JMLE results](analysis_scope.md#specified-structural-intervals).
The simulation designs differ. A study of [scoring density and rater configuration](https://doi.org/10.1111/bmsp.70034)
examines reliability in mixed human and machine scoring. A [Rasch estimation study](https://doi.org/10.3390/stats4040048)
compares item estimators across ability distributions and test lengths.
Neither establishes a universal estimator ranking for many-facet contrasts.
Review bias, interval availability and conditional coverage in the intended design.

### Compare the same severity interval in TAM and ConQuest

Start from the same observed rows and decide which rater is subtracted.
For this comparison, a positive R3 minus R1 value means that R3 is stricter.
All fits use an additive rating scale model with a fixed standard normal
ability distribution. Item difficulties, rater severities and common steps
each sum to zero. R3 is constrained to equal −R1 − R2. This makes the contrast
weights on the two free rater coordinates (−2, −1).

Use the full covariance matrix for the contrast variance. In the
[TAM calibration](https://cran.r-project.org/web/packages/TAM/refman/TAM.html)
the comparison differentiates the integrated likelihood at the estimated
coefficients. In [ConQuest](https://conquestmanual.acer.org/s4-00.html)
it reads the empirical estimate covariance matrix. Both use 161 equally spaced
nodes from −8 to 8. The Python comparison uses 31 Gauss–Hermite nodes and
a tight EM tolerance. Each interval is a pointwise 95% Wald interval.

The [paired comparison](https://github.com/Ryuya-dot-com/mfrmpy/blob/ebe355c1476e5de94a41cc0de9f5a55ac04c56d3/validation/m2_sparse_intervals.md#tamconquestとの比較)
contains 500 simulated data sets per design, each with 60 people and 240
ratings. The three implementations agreed on whether each interval
covered 1.2 logits. Coverage ranged from 92.6% to 96.2%. The historical
Python run with its original stopping tolerance withheld 1,215 of 2,000
intervals. The agreement refers to the tighter fits.

A separate [four-design check](https://github.com/Ryuya-dot-com/mfrmpy/blob/ebe355c1476e5de94a41cc0de9f5a55ac04c56d3/validation/evidence/m2_engine_refits.csv)
includes TAM 4.3.25 and ConQuest 5.47.5 and 5.72.3. The largest absolute
endpoint difference from the Python fit was below 0.000037 logits.
This checks numerical alignment under these constraints. Different
population models, contrasts and uncertainty calculations need separate
comparisons.

### When a contrast interval nearly touches zero

The example above requests R1 minus R2. If you already fitted the model
without that request, add it to the retained fit.

```python
request = dict(facet="Rater", difference=("R1", "R2"), level=.95)
result = population.diagnose(outputs=[], interval_requests=[request])
print(result)
```

For an eligible MML comparison, mfrmpy checks whether a finer integration
rule could change whether the interval includes zero. It checks the particular
contrast only when needed, keeping the fitted parameters fixed. A short notice
appears if zero falls inside just one of the two intervals or if the closer
check was needed but unavailable. Keep the original estimate and interval.
If the notice appears, report the sensitivity and avoid drawing a firm
conclusion from which side of zero the limit falls on.

Use `result.tables("intervals")` for numeric limits and a note with the
additional evidence. Opening an older project never triggers integration or
refitting. Its note may say the finer check was unavailable. To request the
check on the retained fit, repeat the `diagnose` call with the same request.

#### Optional sensitivity analysis

The automatic check cannot establish coverage or predict every change after
refitting. If the interpretation hinges on the last few digits, compare
separate fits while holding the rows, scale, contrast, model, population and
convergence settings constant.

```python
for grid in ("adaptive", 121, 241):
    check = mf.fit(data, method="MML", mml_engine="Direct",
                   population_sd="estimate", quad_points=grid,
                   reltol=1e-11, maxit=400, interval_requests=[request], **design)
    print(grid, check.tables("intervals")[0][1].to_string(index=False))
```

An integer requests a common fixed grid. The adaptive rule centers nodes
separately for each person. Inspect any withholding reason. In this example,
the 0.4.0 development build withheld the 121-point interval because the
covariance matrix changed under refinement. Both other fits returned an
interval. If the conclusion changes, report the sensitivity and the unrounded
estimates and limits.
Choosing a grid because it excludes zero would bias reporting.

In a simulated 12-rater example, an adaptive lower limit of +0.000288 logits
became −0.000030 at the same estimate with 29 adaptive points instead of 15.
A separate fit on a fixed 241-point grid gave −0.000036. This is a case of numerical
sensitivity. It says little about the practical importance of the difference.
When ratings are incomplete, also compare planned with observed assignments
and investigate why scores went missing. If omissions depend on unseen scores,
increasing the integration order cannot correct the resulting selection.

### FACETS comparison scope

`method="FACETS"` selects mfrmpy JMLE with [main Xtreme scoring](https://www.winsteps.com/facetman64/xtremescore.htm).
The equivalent setting is `method="JMLE", facets_xtreme=0.3`. Both use the
same JMLE tolerance, `1e-6` without interval requests at fit time and
`1e-11` with them. For comparisons across versions, set the same explicit
`reltol` on both fits. The scoring option preserves that choice.
The summary records JMLE and the scoring adjustment separately. Both settings
survive project save and reload.

For unit-weight additive RSM or PCM, use unanchored effects and a
noncentered Person facet. Interior rows retain their JMLE. For all-minimum
or all-maximum records, move the observed **total** inward by the specified
number of points and solve for the logit measure giving that expected total
under the calibrated facets and steps. A person with four binary scores of 1
has a target of 3.7 at the default setting. Check the Status column.

Choose a fraction strictly between 0 and 1. The FACETS manual describes
0.9 as near the practical upper end and 0.5 as a separate bias adjustment.
For one binary rating the fraction must be below 0.5. At 0.5 the two
adjusted totals coincide, and larger adjustments reverse their ordering.
This ordering safeguard is specific to mfrmpy. Values indistinguishable
from the endpoint at machine precision are rejected.
The descriptive measures have no SE or interval and stay separate from
ordinary estimates, diagnostics and calibration. Scoring is withheld if convergence or identification is unverified.
This includes checks after removing extreme persons. A person with a perfect
total cannot by themselves link otherwise separate rater panels.

This option does not reproduce FACETS iteration rules, multi-element
extreme handling, weighted ratings, bias-cell corrections or standard errors.
The [test on a linked 32-rating design](../tests/test_facets_scoring.py)
checks four rater and two criterion locations against a saved FACETS 4.5.4
run. The extreme-score tests use an independent score equation.
For comparison with R, match Python JMLE to mfrmr JML and MML to MML.
Align the contrast order, constraints, SD, quadrature and uncertainty
definition before comparing values.

## Start with the original records

Write one sentence before opening the file. Record **which group and occasion**,
**what is rated**, the two levels **in subtraction order**, and what should
be held constant. Check the study codebook. A plausible result for another
experiment can pass every design check.

| What is in one row? | Preparation and choice |
|---|---|
| One listener's response to an edited recording | [Map speaker group and timing to the file labels](#analyze-published-fluency-ratings-from-osf). Fit all conditions in the selected experiment. |
| A work, its reader and several criterion scores | Use the wide example below. A common range permits either shared steps (RSM) or separate steps (PCM). Choose from the meaning of the rubric. |
| One score, repeated scoring days or different instruction groups | Select the intended day and reader roster before fitting. Use the single-day example below. [Tracking change](#track-rater-drift-on-calibrated-works) needs a separate design. |
| One score per row, already in scope | [Compare raters and retain holds](#from-csv-to-a-report). |

### Wide rubric columns

Example with three columns, each scored 0–3. Substitute the exact headers,
complete criterion list, scale and reader IDs. Keep **all** eligible readers
for estimation. The pair belongs only in `interval_requests`. Filtering
the estimation data to two readers can change the estimate even if the
number of shared essays stays the same. Here an ID identifies one essay. Resolve attempts, blanks
and duplicated cells against the source before using this complete-data example.

```python
import pandas as pd
import mfrmpy as mf

traits = ["Content", "Form", "Language"]
pair = ("A", "B")
keys = ["Essay", "Reader"]
raw = mf.read_ratings("essays.csv", usecols=[*keys, *traits])
if raw[keys].apply(lambda x: x.str.strip().eq("")).any().any() or raw.duplicated(keys).any():
    raise ValueError("Check IDs and repeated ratings before reshaping.")
roster = set(raw["Reader"])
print(len(raw), "source rows,", len(roster), "readers")
data = raw.melt(id_vars=keys, value_vars=traits, var_name="Trait", value_name="Mark")
if set(data["Reader"]) != roster or len(data) != len(raw) * len(traits):
    raise ValueError("Check for missing readers or dropped rows.")
data["Mark"] = pd.to_numeric(data["Mark"], errors="raise")
if not data["Mark"].isin(range(4)).all():
    raise ValueError("Review missing or unexpected marks.")
print(pd.crosstab(data["Trait"], data["Mark"]))
settings = dict(person="Essay", facets=["Reader", "Trait"], score="Mark",
                rating_min=0, rating_max=3, model="PCM", step_facet="Trait",
                interval_requests=[dict(facet="Reader", difference=pair)])
scope = "All eligible essays and readers, separate steps by trait"
```

### One scoring day

Alternatively, start here for one score per work and reader on a specified
day. Replace the sample eligibility list with the assigned roster. Compare
string IDs by membership. Numeric conversion and alphabetical ranges can
change which records qualify. Inspect the cross-tab before dropping any columns.

```python
import pandas as pd
import mfrmpy as mf

day, eligible, pair = "2", ["01", "02", "03", "10"], ("03", "02")
cols = ["Essay", "Reader", "Mark"]
raw = mf.read_ratings("days.csv", usecols=[*cols, "Day"])
print(pd.crosstab(raw["Reader"], raw["Day"]))
keep = raw["Day"].eq(day) & raw["Reader"].isin(eligible)
data = raw.loc[keep, cols].reset_index(drop=True)
data["Mark"] = pd.to_numeric(data["Mark"], errors="raise")
if (set(data["Reader"]) != set(eligible) or not data["Mark"].isin(range(1, 6)).all()
        or data.duplicated(["Essay", "Reader"]).any()):
    raise ValueError("Check the roster, scale and repeated ratings.")
scope = f"Day {day}, eligible readers {eligible}"
settings = dict(person="Essay", facets=["Reader"], score="Mark",
                rating_min=1, rating_max=5, model="RSM",
                interval_requests=[dict(facet="Reader", difference=pair)])
```

### Check and report either comparison

Run this block after **one** preparation above. The example uses estimated-SD
MML assuming one normal population of works. The target is a **reader
severity difference**. The population assumption concerns the works.
If work allocation depends on
quality, [examine that assumption](#choosing-an-estimator) before interpreting
the contrast. Short records can also bias JMLE. Keep estimator options in
`fit`. Starting in dev47, both calls accept the same `model` and `step_facet`.
For older previews omit `model` from `check_design` only.

```python
print(scope, pair, len(data), "ratings on", data["Essay"].nunique(), "essays")
check = mf.check_design(data, **settings)
print(check["summary"])
if not check["ok"] or check["excluded_rows"]:
    raise ValueError("Review the design and exclusions before reporting.")
analysis = mf.fit(data, **settings, method="MML", population_sd="estimate",
                  quad_points="adaptive", outputs=[])
print(scope)
print(analysis)
```

* **Support.** Count shared essays once. Matching on remaining facets also
  counts common essay–trait combinations. In the interval table,
  `PersonOverlap` counts IDs in the column supplied as `person`. Name the
  actual unit (essay, recording, script or writer) in your report. Five matches on one essay still
  give one essay. A direct link can have zero exact matches. The model then
  adjusts across settings. Verify assignment, omitted conditions, missingness
  and dependence between scores on a work.
* **Result.** Report the full ordered target, model, estimator, estimate in
  logits, interval or hold reason and allowed use. In the default severity
  direction a positive difference predicts lower ratings by the first reader.
  Use the requested pair in `print(analysis)`. A substring such as `1` can
  also match `10` in individual rows. Never substitute the last row.
* **Limits.** A screening interval spanning zero leaves direction uncertain.
  It cannot establish equality. A returned interval remains exploratory even
  when it excludes zero. Separate centered step estimates do not establish
  superior fit, distinct boundaries or a reader-by-trait effect. One day
  cannot establish individual drift. Repeated works across days can involve
  entirely different readers.

## From CSV to a report

`read_ratings(path, usecols=None)` reads rectangular UTF-8 CSV including a
possible BOM. It checks the original header and every row width before
returning the requested text columns. Select columns by keyword. Duplicate,
blank or padded headers stop the import, even outside the selection.
A blank field stays blank. An ID such as `NA` stays an ID. Review the
roster and scoring key separately. A DataFrame with renamed headers
cannot recover lost source labels.

**Local preview 0.5.0.dev70.** For one rater comparison per file, save the
block as `batch.py` next to the CSV files and run `python batch.py` in
the activated environment. Change `files` (without `.csv`), the five headers,
the ordered pair and the rubric endpoints. Use fictitious or coded IDs.
Keep the local projects private. They contain the ratings and IDs.

Use this example when each person gives one performance per task and each
rater scores it once per criterion. Repeated attempts need their own design.
Before running, verify headers, allowed scores, missing codes and the roster.
The example uses a common rating scale from 0 to 5 and MML with a common
normal population and estimated spread. Check [the estimator assumptions](#choosing-an-estimator)
if assignment depends on proficiency. Read only the required columns.
Check whether an omitted column identifies another facet or attempt.

```python
from pathlib import Path
from tempfile import mkdtemp
import pandas as pd
import mfrmpy as mf

files = ["Spring", "Fall"]
person, rater, task, trait, score = "Person", "Rater", "Task", "Criterion", "Score"
pair = ("R1", "R2")
keys = [person, rater, task, trait]
columns = dict(person=person, facets=keys[1:], score=score, rating_min=0, rating_max=5)
allocation = "unknown"  # change only with records of how work was assigned
pairs = [dict(facet=rater, difference=pair, work_facets=[task], allocation=allocation)]
folder = Path(mkdtemp(prefix="results-", dir="."))
print(folder.resolve())

for name in files:
    report = folder / f"{name}.txt"
    try:
        data = mf.read_ratings(f"{name}.csv", usecols=keys + [score])
    except (ValueError, OSError) as error:
        report.write_text(f"Hold. Check input. {error}", encoding="utf-8")
        continue
    print(name, len(data), data[keys].nunique().to_dict())
    if data.duplicated(keys).any() or any(data[k].str.strip().eq("").any() for k in keys):
        report.write_text("Hold. Check repeated ratings and missing IDs.", encoding="utf-8")
        continue
    check = mf.check_design(data, **columns, interval_requests=pairs)
    print(check["summary"])
    if check["excluded_rows"]:
        report.write_text("Hold. Verify excluded rows. " + check["summary"], encoding="utf-8")
        continue
    if not check["ok"] or check["save_input_issues"]:
        report.write_text("Hold. " + check["summary"], encoding="utf-8")
        continue
    support = check["comparisons"][0]
    review = ""
    if (support["assignment"][0]["different_persons"] or support["pair_evidence"].get("ProfileCheck")
            or support["pair_evidence"]["Review"] != "matched" or allocation == "ability"):
        audit = mf.check_rater_contrast(data, **columns, rater=rater, difference=pair,
                                       work_facets=[task], allocation=allocation, compare_methods=True)
        test = audit["sensitivity"]
        review = audit["review"] + "\n" + test["estimates"].to_string(index=False)
        if test["hold_direction"]:
            report.write_text("Hold. " + review, encoding="utf-8")
            continue
    fit = mf.fit(data, **columns, method="MML", population_sd="estimate",
                 quad_points="adaptive", interval_requests=pairs)
    project = folder / f"{name}.mfrm"
    fit.save(project)
    restored = mf.load_project(project)
    text = [check["summary"], review, str(restored)]
    for title, table, note in restored.diagnose(outputs="measures").tables("fair_average"):
        rows = table.loc[table.Facet.eq(rater)]
        text.extend([title, rows.to_string(index=False), note])
    report.write_text("\n".join(text), encoding="utf-8")
    print(restored)
```

1. Match the printed counts to your roster. Text preserves IDs like `NA` and
   distinguishes `01` from `1`. Investigate any discrepancy before using a result.
   Never silently drop repeated rows, fill missing scores with zero or shrink
   the rubric. Resolve file or column errors in the source and rerun.
2. Open each text file in the new result folder. A hold is a reason to stop
   that comparison. Keep the reason, check missing assignments and consider
   independent ratings of the same work across groups. With no link, equal
   severity cannot be inferred. A held file has no new project or fit.
   Zero shared IDs can still mean a connection through another rater.
   Report that path. Shared person IDs need a work ID check.
3. Report the first rater minus the second in logits. With this coding a
   positive estimate suggests stricter scoring by the first. Include the
   interval and permitted use, or its withholding reason. State how the
   raters are linked and whether they saw different ability mixes. A link
   alone cannot justify a test or a personnel decision.
4. `ObservedAverage` describes actual ratings. `FairM` and `FairZ` predict
   points at mean and zero reference locations respectively. Neither measures
   fairness. Keep the notes. Review labels before sharing a report. Never
   export the full design dictionary, which can contain individual IDs.

To review later, use `mf.load_project` on the saved path. Repeating
`diagnose` on that fit does not re-estimate the model.

## First analysis

Use one row per rating with separate person, facet and score columns.
Specify the full integer range of the rubric even when an endpoint is
absent. Keep missing ratings distinct from zero scores. Scores within the
integer tolerance are rounded to the nearest category. Fractional, infinite
and complex scores produce an input error. The bundled example is synthetic.

**Which records refer to the same work?** Check the IDs against the original
assignments. Two unknown IDs cannot establish that two raters scored the
same work. A numeric NaN that the column treats as a value, or an infinity,
stops the analysis. Row numbers count data rows from 1, excluding the header.
Use a missing value for an unknown ID. The text `"nan"` is a literal label.
Converting a whole ID column to text before checking missing values can
accidentally give unrelated works the same label.

ID labels are converted to strings and trimmed. Give distinct labels to
different IDs that would become identical, such as the number `1` and the
string `"1"`. Check both scored and planned assignments. If a saved fit
reports that its IDs need correction, retain the original file, verify the
IDs and refit from the corrected ratings. Renaming an existing estimate
cannot repair a false link.

Compare ID formats in the roster and the ratings before checking coverage.
A blank can change a numeric column from integers to floats, turning `1`
into `1.0` even when the row with the blank is later excluded. Verify the
original assignments before using the same labels in both tables. For
integer IDs with missing entries, pandas `Int64` preserves integer labels.
Read text IDs such as `001` as strings to preserve leading zeros.

Rows with a missing person or facet ID, a missing score or a blank score
are excluded. Check `included_rows` and `excluded_rows` in the design check.
A nonblank score that cannot be read as a number (for example `"４"` or
`"NA"`) gives `invalid_input` in `check_design()` and stops `fit()` before
estimation. The message names the score column and up to five data rows,
counted from 1 without the header, even when the index repeats. Inspect
the original records before correcting the codes or marking a score missing.
Older projects that retain such excluded text require a refit. If the file
reader already replaced text with missing values, only the source can tell
you which entries changed.

Row index labels may repeat or span several levels. Supply the
actual person and facet IDs in columns. Projects keep the original
input index. Boolean score columns use False = 0 and True = 1, retaining
missing entries as missing. Convert dates and durations explicitly to the
intended category codes before fitting.

**Observation weights.** The public MFRM workflow gives every retained
rating weight 1. An extra column named `Weight` has no effect on inclusion,
including rows marked 0. If a zero flag means that a rating must be
excluded, filter those rows before both the design check and the fit.
Keep `Weight` out of the selected facet names. The package warns when an
unselected `Weight` column includes missing or non-unit values.

Rename selected columns called `InputRow` or `OriginalIndex` before analysis.
These fields identify the original input rows in the audit. For an older
fit with these column names, verify row references against the original data.
Use facet names distinct from the model parameter names `theta`,
`population` and `steps`. Avoid collisions with interaction labels such
as `Rater:Task`. A selected facet must also have a name distinct from
the output columns.
For example, rename a rater column called `Expected`, `Level`, or `P_0`
(for a scale including zero) to `RaterID` before calling `check_design()`
and `fit()`. Unselected columns can keep those names. Older reports may
have lost the facet labels or produced incorrect observed averages.
If reopening a project reports a conflict, rename the column in the original
ratings, update the facet references and refit. Keep the earlier file.

For a five-category rubric, `3, 3, 3, 3` and `1, 2, 4, 5` each contribute four
observed ratings on the declared 1–5 scale. A blank score contributes no
response. RSM pools category support across ratings, while PCM assesses it
within each level of the chosen step facet. If a category is absent from a
person's ratings, keep the rubric scale and assess the response pattern
separately from the person's ability estimate.
[Five-category validation examples](https://github.com/Ryuya-dot-com/mfrmpy/blob/ebe355c1476e5de94a41cc0de9f5a55ac04c56d3/validation/rating_category_support.md)

The [quick start](../README.md#quick-start) compares two raters with MML.
In this preview, send the same list of ordered pairs to the design check and fit.
Here each writer produces one essay per task. Use the [stable instructions](https://github.com/Ryuya-dot-com/mfrmpy/blob/v0.4.1/docs/python_library.md) with 0.4.1.

```python
import mfrmpy

data = mfrmpy.load_example()
rater, pair = "Rater", ("R1", "R2")
columns = dict(
    person="Person", facets=[rater, "Task", "Criterion"],
    score="Score", rating_min=0, rating_max=5,
)
pairs = [dict(facet=rater, difference=pair, work_facets=["Task"])]
preflight = mfrmpy.check_design(data, **columns, interval_requests=pairs)
print(preflight["summary"])
if not preflight["ok"]:
    raise ValueError("Review the design check before fitting.")
```

`preflight["summary"]` gives the overall design check and a short action
for up to three requested pairs. The ordered `comparisons` list contains
each support check, including its path and assignment counts. A shared
person ID need not mean a shared task. Keep these records private.

- `design_ok` retains the whole-design screen. With pairs supplied, `ok`
  also requires support from observed assignments for all pairs and no
  identified selection hold or reliance on extreme scores alone.
  A false value calls for review. Some contrasts can still be identifiable.
  An invalid input can leave `comparisons` empty.
- Use this combined check for explicit `facet` and `difference` pairs in
  an additive model. Use the ordinary design check without requests for
  weighted contrasts, individual locations, interactions, G/D or Bayes.
  A successful screen cannot establish convergence, interval coverage
  or useful precision. Always inspect the fitted result.
- For an indirect link inspect `preflight["comparisons"][0]["overlap"]`.
  For confounding or a missing link, [compare the original roster](#compare-planned-and-observed-scoring)
  before commissioning more ratings. For a wide interval on an identified
  target, check the relevant precision and sampling assumptions.

Already have a pandas DataFrame? Use it in place of `mfrmpy.load_example()`.
For CSV data, use
`mfrmpy.read_ratings("ratings.csv")`.
Compare `pd.crosstab(data["Rater"], data["Task"])` with the roster. Read all
IDs as text to preserve distinct task labels such as `01` and `1`. This keeps codes such as
`NA` visible. If the codebook defines `NA` as missing **only in Score**,
add `na_values={"Score": ["NA"]}` to that call.
[Select the input before fitting](#choose-what-goes-into-a-project). A project
retains the original table, including rows excluded from estimation.

For a single facet use `facets=["Rater"]`. Names are case sensitive.
`data.columns.tolist()` shows the original spelling and any extra spaces.

| What the check found | Where to look |
|---|---|
| Separate rating groups | `preflight["disconnected_facets"]` identifies the facets. Check which shared assignments actually received ratings and whether anchors link the groups. |
| A score absent from all retained ratings | `preflight["unused_categories"]` lists unused scores on the declared scale. Check the rubric and score coding before changing the scale. |
| A score absent for an individual rater in a PCM | Run `mfrmpy.check_design(data, **columns, step_facet="Rater")` and inspect `["step_owner_gaps"]`. The summary names the first affected level. The dictionary includes all levels with gaps. |

Reopen older JMLE projects with unused scores and check `summary()` and
the measures table, including on very wide rubrics. A missing category
can occur together with score separation. The category warning remains
visible. If the joint separation check finds no finite maximum or fails,
free locations and fit statistics are blank and calibration plots are
withheld. A fixed anchor still records the specified constraint.
Check the original coding and rubric if most categories are absent.
Changing the rubric or the scores requires a new fit.

A connected design alone does not establish that an interval is available.
Here the requested coefficient difference is R1 minus R2. Labels are strings,
including when the source codes are numeric.

```python
analysis = mfrmpy.fit(
    data, **columns, interval_requests=pairs,
)
print(analysis)
```

With an interval requested at fit time, JMLE uses `reltol=1e-11` by default.
On the example data, R1 minus R2 is −0.633 logits. The exploratory 95%
interval is [−0.834, −0.432]. The separate stationarity check can still
withhold a comparison if the fitted model does not satisfy the estimating
equations closely enough.

For another comparison, add the request to the fitted analysis. Use
`outputs=[]` to skip observation diagnostics. The original analysis stays unchanged.

```python
second = analysis.diagnose(
    outputs=[],
    interval_requests=[dict(facet="Rater", difference=("R2", "R3"))],
)
print(second)
analysis.save("writing.mfrm")
restored = mfrmpy.load_project("writing.mfrm")
```

The input and design audit stays with the analysis. [Inspect the tables
and plots](../README.md#inspect-or-save-the-result) before interpreting estimates.

### Optional type checking for column settings

If you use mypy or Pyright, you can annotate the shared dictionary above.

```python
from typing import TypedDict

class Columns(TypedDict):
    person: str
    facets: list[str]
    score: str
    rating_min: int
    rating_max: int

columns: Columns = {
    "person": "Person", "facets": ["Rater", "Task", "Criterion"],
    "score": "Score", "rating_min": 0, "rating_max": 5,
}
```

The five keys in `Columns` work with both `check_design()` and `fit()`.
For a design check, use `DesignSettings` to describe a dictionary with
any of the 16 optional keywords.

```python
from mfrmpy.types import DesignSettings

options: DesignSettings = {"person": "Person", "design": "~ Rater + Task + Criterion",
                           "score": "Score"}
preflight = mfrmpy.check_design(data, **options)
```

mypy and Pyright can flag a misspelled keyword such as `scroe` in a call
or in a dictionary declared as `DesignSettings`.
The long forms `person_col`, `facet_cols` and `score_col` remain valid.
Choose one spelling per column. Python checks conflicting aliases and
combinations such as `design` with `facets` at runtime. Ordinary dictionaries
still work at runtime. A checker may reject a loosely inferred dictionary
or miss unknown keys when it sees only `dict[str, Any]`.

### Reuse your own fit settings

For a rating scale, start with five choices. Identify the person, facets
and score, then supply the two endpoints of the rubric. Here a one-sided
formula takes the place of `facets=["Rater", "Task", "Criterion"]`.

Use `functools.partial` to give a project its own defaults. In this example
only the writing analyses use the tighter tolerance. The 600-iteration
limit applies to one call. These values illustrate how overrides work.

```python
from functools import partial
import mfrmpy as mf

ratings = mf.load_example()
rubric = dict(person="Person", design="~ Rater + Task + Criterion",
              score="Score", rating_min=0, rating_max=5)
preflight = ratings.pipe(mf.check_design, **rubric)
if not preflight["ok"]:
    raise ValueError(preflight["status"])

fit_writing = partial(mf.fit, **rubric, method="JMLE", reltol=1e-11)
fitted = ratings.pipe(fit_writing, maxit=600)
details = fitted.diagnose(outputs="measures")
controls = details.summary().set_index("Field")["Value"]
print(controls.loc[["Method", "IterationLimit", "RelativeTolerance"]])

title, measures, note = details.tables("measures")[0]
raters = measures.loc[measures["Facet"].eq("Rater"), ["Level", "Estimate"]]
print(raters)
```

`ratings.pipe(fit_writing, maxit=600)` is equivalent to
`fit_writing(ratings, maxit=600)`. A later `fit_writing(ratings)` uses
the library limit of 400. Ordinary calls to `mf.fit` keep their defaults.
Keep separate sets of options for different estimators. Leave options
unspecified to use the defaults for that method. Avoid editing lists or
dictionaries held by a partial function in place.

Keep the original call for reproducibility. Saved `fit_settings` include
internal records of how defaults were chosen. Copying them into a new call
can fail or override automatic choices. After reopening a project, `summary()`
shows the retained controls. For MML, check `MMLEngine`, `PopulationSDMode`,
`QuadratureRule` and the final `QuadraturePoints`. A `fixed` rule uses a
common grid. With `quad_points="auto"`, this grid can still be refined.
Use `tables("quadrature")` to see each attempt.

Use `diagnose()` to add measures without fitting the base model again.
Bias or joint analyses can fit additional models. To change the estimator
or its stopping rule, call `fit()` again.

## Choose what goes into a project

In the 0.5.0 development preview, `save()` stops before writing if the
input has extra columns, repeated column labels, unused categorical labels,
a custom row index, a column-axis name or DataFrame attributes. Version 0.4.1 saves those
without asking. This check applies to reopening and resaving too.
Check `check_design(...)["save_input_issues"]` before fitting if you plan
to save without `include_extra_data=True`.
It does not anonymize the data. Review identifiers, free text, category
labels, settings and exported reports separately.

Filtering rows can leave the full roster in a pandas categorical column.
Before fitting, remove unused labels from an ID column on a working copy
with `ratings["Person"] = ratings["Person"].cat.remove_unused_categories()`
if it is categorical. Check any intentional unused scale levels separately.
The warning reports a count without disclosing the labels. A project saved
with explicit consent preserves them, even after reopening and saving again
with consent. A default resave repeats the check.

For example, with a copy of the writing data, keep just the model columns.
Substitute study IDs for names **before** doing this with real ratings.
Also retain fields required by any supplementary analyses you plan to run.

```python
import mfrmpy as mf

data = mf.load_example().assign(Contact="synthetic")
required = ["Person", "Rater", "Task", "Criterion", "Score"]
if not data.columns.is_unique:
    raise ValueError("Resolve duplicate columns first.")
ratings = data.loc[:, required].reset_index(drop=True)
ratings.attrs.clear()
ratings.columns.name = None
analysis = mf.fit(ratings, person="Person", facets=["Rater", "Task", "Criterion"],
                  score="Score", rating_min=0, rating_max=5,
                  method="MML", population_sd="estimate", quad_points="adaptive")
analysis.save("selected-ratings.mfrm")
```

An existing fit cannot discard fields silently because its stored evidence
describes the original input. If you have checked all that input and intend
to keep it, use `analysis.save("full-input.mfrm", include_extra_data=True)`.
Otherwise prepare a reduced input and fit it separately. Check for changes
in repeated-rating diagnostics. To share only a table, review its contents
and use a targeted export. A project is a resumable analysis, not an
anonymous report.

## Read person scores

With the unanchored additive MML fit above, inspect the person rows together.

```python
details = analysis.diagnose(outputs="measures")
title, people, note = details.tables("person_scores")[0]
print(people[["Person", "Ratings", "EAP", "PosteriorSD", "FairM", "Use", "HoldReason"]].head())
print(note)
details.export("person-results", format="csv", kind="person_scores")
```

Read `Use` and `HoldReason` before using a number. EAP is the mean
of the person's posterior distribution in logits. The posterior SD
conditions on fitted calibration values. `PopulationSD` records whether
the population SD was fixed or estimated, and `Sigma` gives its value.

A blank EAP means that its numerical stability could not be confirmed.
The two quadrature orders must support the fitted calibration, including
stationarity and score stability. Each person's posterior mean must also
change by at most 1% of that person's original posterior SD. A failure
limited to precision can still leave a checked EAP. An older record with
a passing maximum change covers all people. A failed maximum without
individual evidence cannot certify a subset. Inspect the review and
explicitly refit with adaptive quadrature where supported. These checks
measure sensitivity and do not bound the continuous integration error.

FairM converts the EAP to expected points at mean reference locations.
The new table leaves this column blank when the numerical review or
individual precision is unavailable, or when the rating groups cannot be
compared. The original Fair Average table can still show separate model
predictions. Never use them to reconstruct a withheld difference.
The point conversion is nonlinear. Averaging predictions across the
posterior can change rankings. This table does not implement that second
quantity or provide a grade, a classification or a score interval.

### Predict with fixed anchors

In 0.5.0.dev18, use the existing fit and tables for an additive RSM or PCM.
This example treats a synthetic rater location as fixed. In your study,
establish the source, coding, scale and uncertainty of the fixed values first.

```python
import mfrmpy as mf

a = mf.fit(mf.load_example(), person="Person", facets=["Rater", "Task", "Criterion"],
           score="Score", rating_min=0, rating_max=5, method="MML",
           anchors=[dict(Facet="Rater", Level="R1", Anchor=0.)],
           outputs="measures")
print(a.tables("quadrature")[0][1][["Points", "Passed", "Action", "Reason"]])
print(a.tables("fair_average")[0][1][["Level", "FairM", "FairMStatus"]].head())
if "person_scores" in a.summary().set_index("Field").Value.AvailableTables:
    print(a.tables("person_scores")[0][1].head())
```

Both individual and group-mean constraints stay in the model. The check
uses the free coordinates including the population intercept when estimated,
and log SD when estimated. It compares the grouped and row likelihoods
and gradients, checks rank and separation and compares posterior moments
at two integration orders. A passing anchored review supports conditional
point predictions. It leaves general SEs, intervals and the person table's
posterior SD blank. The quadrature table's acceptance concerns predictions.
The general uncertainty review can still be unavailable.

Read the predictions as exploratory expected ratings at reference locations
for the fitted levels. A common change of origin can shift all ability
estimates without materially changing FairM. A mistaken anchor can also
distort predictions. These checks cannot establish that the supplied
locations are valid or propagate their calibration error. Do not compare
unlinked groups. Check repeated ratings and missing categories. If a
saved fit lacks evidence, refit from the original records and keep the
old archive for comparison.

### Allow for uncertain anchors

Use `anchor_calibration` in the same MML fit. This adds the person measures
even if you omit `outputs`. The question is how the **same person's fitted
prediction on the same work** would change under a different calibration.
Start by checking the overlap of sampling units and the origin of the
external logits. Keep fixed levels and group means on a single facet.

```python
import mfrmpy as mf
import pandas as pd

pilot = pd.DataFrame({"R1": [-.4, -.2, -.1, .1, .2, .4]})
cal = dict(kind="independent", source="Six independent pilot panels",
           work_ids=["W1", "W2", "W3", "W4", "W5", "W6"],
           blocks=pilot, bias_bound=.10)
a = mf.fit(mf.load_example(), person="Person", facets=["Rater", "Task", "Criterion"],
           score="Score", rating_min=0, rating_max=5, method="MML",
           anchors=[dict(Facet="Rater", Level="R1", Anchor=pilot.R1.mean())],
           anchor_calibration=cal)
_, people, note = a.tables("person_scores")[0]
print(people[["Person", "EAP", "EAPCalibrationSD", "EAPCalibrationLow",
              "EAPCalibrationHigh", "FairM", "FairMCalibrationSD"]].head())
print(note)
```

The example uses six independent block estimates in logits. Each block
must estimate the same location on the same scale. List all external
sampling IDs in the same namespace as the receiving person IDs. A shared
work, class or cluster violates independence even when its records have
different labels. ID overlap is rejected. Use the separate [shared-work
procedure for rater contrasts](#use-a-calibration-project-with-shared-works)
when that is the target. This prediction option cannot estimate the
cross-sample covariance.

Give exactly one labelled DataFrame. Its column labels match the fixed
level names and the names of any group means. Use unique row labels.

- `blocks` contains one independent, equally precise calibration vector
  per row. Set the anchors to the column means. The covariance of the mean
  is the sample covariance divided by the number of blocks. With one
  anchor and an estimated population mean, the 95% limits use Student's t
  with one fewer degree of freedom than the number of blocks. This requires
  independent identically distributed normal block estimates. A group mean
  counts as one anchor. An optional `bias_bound` adds a justified maximum
  absolute origin error in logits to both sides. The example's 0.10 is
  illustrative. Omit this keyword only if assuming zero bias is reasonable.
- `covariance` has the same labels on both axes and describes the estimated
  anchors jointly in squared logits. Keep the off-diagonal entries. The
  calculation uses equally weighted paired displacements along the columns
  of the symmetric matrix square root scaled by the square root of the
  number of anchors. This matches the input covariance. The resulting
  spread is an approximation for nonlinear predictions. It cannot establish
  tail probabilities or recreate uncertainty in an estimated covariance.
- `draws` supplies complete, equally weighted plausible calibration vectors
  in logits, including any dependence. Rows give absolute values. For
  example, use a separate calibration model's joint posterior draws if
  the two samples are independent and the scale is aligned. The reported
  SD describes the finite set (denominator equal to the number of rows).
  Retain enough draws to check simulation error. The source label, covariance,
  and any supplied joint draws are saved. Use de-identified material.

`EAPCalibrationSD` measures calibration variation in logits.
`FairMCalibrationSD` and `RawFairMCalibrationSD` use stage and declared
rating units respectively. The corresponding `CalibrationShift` columns
give the mean prediction change relative to the supplied point calibration.
A common origin change with a fitted population mean leaves FairM unchanged.
For other changes the program refits the model on exactly the same ratings.
If a required fit or prediction fails, the calibration summary is withheld
for the entire set. Inspect `a.summary()` for the method, refits and reason.
Saving and reopening reuse the calculations.

**Never use these limits for pass or fail.** The interval targets the EAP
that the same data would give at the true origin. It excludes uncertainty
about the individual and the estimation error of the receiving sample.
A zero calibration SD can coexist with substantial individual error.

## Check the observational unit before using intervals

One event is keyed by person and all fitted facet levels. If multiple
retained rows have the same key, general uncertainty and requested
rater intervals are withheld, including when reopening earlier results.
A retained point may still reflect extra weight on duplicated ratings.
Check the source records before interpreting it. Correct import duplicates
before fitting. For genuine repeat ratings, review residual dependence and
model the occasion when appropriate. A new row number alone cannot justify
independence. No ratings are silently deleted.

## Save the fit before diagnostics

Use `fit(data, outputs="standard", **settings)` to fit the model and calculate
standard diagnostics in one call. With the default `outputs=()`, `fit()`
returns the fitted model, settings, convergence record and identification
audit before calculating observation diagnostics. Save that result to resume
the analysis later.

```python
fitted = mfrmpy.fit(
    data, person="Person", facets=["Rater", "Task", "Criterion"],
    score="Score", rating_min=0, rating_max=5, method="MML",
)
fitted.save("calibration.mfrm")

restored = mfrmpy.load_project("calibration.mfrm")
analysis = restored.diagnose(outputs="measures")
print(analysis.tables("measures")[0][1])
analysis.save("measures.mfrm")
```

`analysis.diagnose()` returns an updated result without refitting the base model.
If all requested outputs already exist, the original result can be returned.
If an output fails, the supplied fit remains available for saving or retrying.
Already computed sections are reused. Choose any combination of:

| `outputs` | Computed information |
|---|---|
| `"measures"` | Measures, fit statistics, conditional/qualified uncertainty, reliability and fair-average report tables |
| `"agreement"` | Agreement and Krippendorff's alpha |
| `"scorefile"` | Observation-level scores, predictions, residuals and category probabilities |
| `"pca"` | Residual PCA with its existing availability and interpretation checks |

In 0.5.0.dev40 the same diagnostic table names work in `fit(outputs=...)`,
`diagnose(outputs=...)` and `tables(...)`. Requesting `"fair_average"`,
`"reliability"` or `"person_scores"` calculates the shared measures
section once. `"agreement_summary"` and `"pairwise_agreement"` request
agreement. The table selector still filters the result. Eligibility
requirements such as the MML restriction on person scores still apply.

The `"standard"` selection includes measures, agreement and scorefile, plus
PCA if `compute_pca=True`. This is the default for `analysis.diagnose()`.

Residual PCA withholds individual axes with numerically tied or zero
eigenvalues. Projection columns give the diagonal of the projector onto
a positive tied eigenspace. They are invariant to rotations within that
space. A distinct numerical eigenvalue does not imply sampling stability.

For JMLE, public facet-level measure tables use the joint information
under the fitted constraints. `ConditionalSE` holds other estimates fixed.
If joint precision cannot be verified, the screening interval is withheld.
Person errors and conventional JMLE separation summaries keep their
existing definitions. Use a requested contrast for a difference between
levels. Overlap of individual intervals is not a test of the difference.
Use `outputs=[]` to request only a supplementary analysis.
The analysis retains computed sections, and `summary()` lists computed and
pending outputs. While measures are pending, `MeasuresHint` shows how to
obtain the Fair Average and reliability tables. Calling `tables()` with no
argument lists available tables. Explicitly requesting a pending diagnostic
table emits a warning with the calculation to run and returns only available
tables. For example, if `analysis.tables("fair_average")` returns `[]`,
use `details = analysis.diagnose(outputs="fair_average")` followed by
`details.tables("fair_average")`. The original analysis stays unchanged.
A figure requiring a pending section explains which calculation is needed.
`analysis.tables("measures")` builds that table without constructing step,
agreement or supplementary tables. Neither output selection nor completing
diagnostics changes the model's inference qualification.

`fit()` accepts supplementary `interval_requests`, `bias_requests`,
`joint_settings` and G/D workflow settings. Add or replace a
request later with `fitted.diagnose(outputs=[], interval_requests=[...])`.
Within a single call, identical interval requests run once, in the order of
their last occurrences. For example, requesting the same pair at 95%, 90%
and 95% yields the 90% table followed by the 95% table. Omitting `level`
means 95%. A pair and a named severity contrast remain separate even when
their labels match. A later call can [recheck the saved result](#recheck-a-saved-fixed-sd-interval).

Only explicitly requested bias-cell or joint-model analyses perform their
documented separate fits. An MFRM `fit()` with no requests saves the estimate
before report diagnostics. The optional [automatic quadrature check](#check-and-refine-mml-quadrature)
runs during fitting even when `outputs=()`.

MML diagnostics retain a same-point check at fitted GH order `q` and `2*q-1`:
analytic observed information without regularization, positive definiteness,
inverse residuals, scaled gradients, covariance/score changes, and posterior
mean/SD stability. General SEs, interval bars, separation, reliability and strata
are withheld when this evidence is absent or fails. Person locations also
require the [posterior mean checks](#read-person-scores). Inspect
`analysis["result"]["numerical_review"]["reason"]` for the failed checks.
Displaying or reopening an analysis never refits it or manufactures missing
evidence. An explicit refit may use a tighter `reltol`, more `quad_points`, or
`mml_engine="Direct"`; no setting guarantees passage. These checks are not a
continuous-integral error bound or a coverage certificate. Use [adaptive GH](#check-and-refine-mml-quadrature) for a person-specific grid in supported unanchored fits.

For MML with structural anchors, `population_mean="auto"` estimates the
population mean and defaults to the Direct optimizer. Unanchored auto fixes
the mean at zero. Use `population_mean="fixed_zero"` explicitly to reproduce
the former anchored model, or `"estimate"` with an anchored origin facet.
Calibration metadata affects uncertainty propagation, not this model choice.
General anchored-model uncertainty remains withheld where the ordinary
numerical review does not support it; anchor-sensitivity intervals use their
dedicated mean-estimating information calculation.

Partial analyses use schema 3 `.mfrm` archives. Version 0.4.0 reads
schemas 1, 2 and 3. Existing complete fits continue to save as
schema 2; older applications cannot open partial schema-3 analyses. Use
0.3.0.dev8 or later to open files with timezone-aware datetime columns, elapsed
times (timedelta) or time windows built with `pd.cut`. These columns can be kept
alongside string occasion labels. Timestamps retain their unit and time zone.
Version 0.3.0 also reads and writes pandas Arrow-backed integer, floating-point,
boolean, string, null, date, time, timestamp and duration columns, including
rating tables loaded with `dtype_backend="pyarrow"`. Archives with these columns
require a reader that supports the new Arrow dtype records. The 0.3.0 reader
also restores array-valued DataFrame attributes. A timestamp in those attributes
retains its local time and UTC offset at the recorded instant. A named regional
zone also retains its daylight-saving rules when its time-zone object exposes a
zone key. An offset alone suffices to compare recorded instants. Archives storing
a region key or a sub-minute UTC offset require the updated reader.

Use 0.4.1.dev18 or later to reopen files with an unmasked NaN in a pandas
`Float32` or `Float64` column or a complex NumPy array in DataFrame attributes.
Earlier readers could report a content mismatch or an unsupported dtype even
after a successful save. Reopen the original file with the updated reader
before deciding whether to refit.

Large JMLE designs eliminate person columns before a reduced rank calculation
when the original dense audit would exceed its limit. Specified rater contrasts
use the same elimination, including fixed/group constraints, group differences
and planned assignments. The 5,000,000-element limit applies to the remaining
distinct-row/nonzero-column system, rather than the original person-expanded
matrix. This is an algebraic rank check, not evidence of interval coverage.
If even the reduced system exceeds the limit, identification remains unknown.
Coordinate-level null-vector summaries are not constructed on the reduced JMLE
path. Old archives keep their recorded audit state; loading does not rerun it.

These changes do not provide out-of-core estimation. The input and fitted state
remain in memory; large agreement/PCA matrices and explicit scorefiles can
still be expensive. Project limits remain 128 MiB compressed and 512 MiB
uncompressed. MML's separate covariance-size and numerical qualification checks
are unchanged.

### Recheck a saved fixed-SD interval

Opening a project from 0.4.1.dev7 or an earlier build in 0.4.1.dev8 or later
can withhold fixed-SD structural intervals and joint interaction results.
The source check covers the whole estimator, including iteration controls.
The same check applies when moving from 0.4.0rc1 to 0.4.0rc2.
The estimates of the original main-effects model remain available. Keep
the original archive and save any updated analysis under a new name.

After a change to the numerical code or runtime, a saved fixed-SD MML
comparison may show `Withheld`. Repeat the original request, including the
direction and confidence level. Each request replaces any identical request
and puts the updated table last. For example, to check R1 minus R2 at 95%,
select the last table and the row for that difference.

```python
saved = mfrmpy.load_project("ratings.mfrm")
request = dict(facet="Rater", difference=("R1", "R2"), level=.95)
checked = saved.diagnose(outputs=[], interval_requests=[request])
_, table, note = checked.tables("intervals")[-1]
if "Target" in table:
    row = table.iloc[-1]  # The requested difference follows the individual levels.
    for field in ("Target", "Estimate", "Lower", "Upper", "Use", "Reason"):
        print(field, row[field])
    print(note)
else:
    print(table.Reason.iloc[0])
```

The estimate and limits are in logits. A missing limit (`NaN`) indicates
that the interval was withheld. Check the reason even if an estimate remains.
A retained number alone cannot justify comparing unlinked raters.

This check uses the current implementation without refitting the model
or modifying the saved file. Named severity contrasts use the
same fixed-SD checks. For a facet with a positive score direction, reverse
the coefficient weights to express the same comparison as a severity contrast.

For a saved joint interaction, first decide whether to fit that separate
model again. If so, supply the original `joint_settings` to `diagnose()`.
The following example uses the bundled writing data and assumes that the
original comparison was R1 versus R2 on Task1 under a fixed N(0, 1) population.

```python
joint = dict(facet_a="Rater", facet_b="Task",
             difference=(("R1", "Task1"), ("R2", "Task1")))
updated = checked.diagnose(outputs=[], joint_settings=joint)
print(updated.tables("joint")[0][1].to_string(index=False))
updated.save("ratings-checked.mfrm")
```

Verify the targets, signs and use restrictions in both tables before
reporting. Do not repeat the joint fit for a project that only needs
an interval recheck.

## Generate and check a rating schedule

Use `generate_rating_schedule` to order submitted works for one rater. A unit
is the entity being evaluated, such as a student. A work is one specific
submission, such as an essay, a portfolio piece or a recording. Supply one
row per ordinary work. Units can contribute different numbers of works.
Column names, task labels, window labels and window sizes come from the study.

```python
import pandas as pd
from mfrmpy import generate_rating_schedule, check_rating_schedule

essays = pd.DataFrame({
    "Student": ["S1", "S1", "S2", "S3", "S3"],
    "Essay": ["e1", "e2", "e3", "e4", "e5"],
    "Prompt": ["argument", "narrative", "argument", "narrative", "argument"],
})
benchmarks = pd.DataFrame({
    "Student": ["B1", "B2"], "Essay": ["b1", "b2"],
    "Prompt": ["argument", "narrative"],
})
columns = dict(unit="Student", work="Essay", task="Prompt")
plan = generate_rating_schedule(
    essays, **columns, window_sizes={"first": 2, "middle": 2, "last": 1},
    references=benchmarks, reference_budget={"first": 1, "middle": 2, "last": 1},
    seed=17,
)
audit = check_rating_schedule(plan, **columns)["planned"]
print(audit["presentations"])  # 5 essays + 4 benchmark presentations
print(audit["windows"])        # reference work IDs and ordinary unit counts
```

Window sizes count ordinary works and must sum to the inventory size. Windows
follow the order supplied. Every ordinary work is presented once. Each added
reference slot counts toward the budget, including the first presentation.
An integer budget divides the slots evenly across windows, giving any
remainder to the earliest windows. A mapping specifies exact counts, with zero
for omitted windows. The default budget is zero. Use distinct work IDs across
the two inventories. The reference panel is shuffled once, then cycled across
the slots in window order. A panel smaller than one window's reference budget
can repeat within that window. A final shuffle interleaves works in each window.
The same inventories in the same row order, window order and seed reproduce
the schedule. The result is a randomized candidate for checking.

Inventory metadata is carried through. The generator adds `Presentation`,
`Window`, `Exposure` and `Reference`. Exposure counts ordinary works seen
so far from the same unit, including the current work. Generated reference
presentations use exposure level 1 throughout. For a design without a task
facet, pass `task=None` to both calls. To retain a session's rater ID, use a
`Rater` column or give its name via `rater=`. An unlabelled reference inventory
inherits the session's rater.

Use `check_rating_schedule` on a generated or independently built schedule.
`shared_ordinary_units` gives unit IDs shared by each window pair.
`contrasts` distinguishes comparisons within unit from those within the exact
same work, with the connecting work IDs in `path`. The additive design includes
exposure, window and any supplied task and production order. Pass a boolean
completion column using `observed=` to compare planned and completed rows in
session order. A contrast marked `estimable` is identifiable from the
assignment under that model. Assess the magnitude and precision using ratings.

A source-checkout example uses published rating and timing parameters to compare
four schedules. Its CSV records three criterion scores and one elapsed duration
per presentation, and the same example runs through the schedule audit and a
scored MML fit. [Simulation settings and results](https://github.com/Ryuya-dot-com/mfrmpy/blob/ebe355c1476e5de94a41cc0de9f5a55ac04c56d3/validation/jin_eckes_schedule.md)

## Compare candidate rating schedules by simulation

Use `compare_rating_schedules` to choose a presentation order for one rater
when the aim is to detect a specified positive task or window difference.
Supply named plan factories that each take an integer allocation seed. Pass
the contrast, its scale origin, the exact number of additional reference
presentations and a simulator for the intended medium. Each factory returns a
DataFrame in presentation order with the same ordinary works, units and tasks.
Column names can be supplied using `unit`, `work`, `task`, `reference` and
`rater`. Use `task=None` for a task-free plan or `reference=None` for a
reference-free plan with zero budget.

```python
from mfrmpy import compare_rating_schedules

# plans maps names to functions such as lambda seed: generate_rating_schedule(..., seed=seed).
result = compare_rating_schedules(
    plans, target="late-early", reference_budget=12, simulate=simulate_sessions,
    scale_origin="early window at zero severity (logits)", seed=20261203,
    templates=40, sessions_per_template=25, quantile=.95,
)
result.to_csv("comparison.csv", index=False)
```

`simulate_sessions(plan, target, rng, sessions, include_change)` generates
ratings and fits the requested contrast. It returns a mapping whose `null`
array has one estimate per session under no change. When `include_change` is
true it also returns a `change` array under the prespecified alternative.
Positive values must have the same direction under both conditions. Encode an
unavailable fit as `numpy.nan`. For paired comparisons, draw shared noise
by stable work or unit ID across plans using the supplied generator. Preserve
the plan and simulator settings alongside the CSV to reproduce a custom study.

The first set of allocations produces a separate null quantile for each plan.
Selection ranks and confirmation ranks use that frozen threshold on two fresh
sets of allocations. A positive is strictly above threshold. Detection and
false-positive rates count all attempted sessions in their denominators.
Inspect `change_returned`, `null_returned` and `calibration_returned` alongside
the rates. Plans share a rank when their detection rates tie. A missing
calibration threshold or a split with no returned fits for either condition
leaves its rank empty. Ranking uses detection alone; compare false-positive
counts and fit availability when interpreting a close result.

The source checkout includes a runnable four-plan comparison. For example,
from the repository root after installing mfrmpy 0.4.1 and Matplotlib:

```shell
python validation/compare_rating_schedules.py --target late-early --reference-budget 12
```

The reference simulator supports two window contrasts, a task C–A contrast,
and 0–12 additional presentations from six reference works. The library
accepts other inventories, contrasts and budgets through the same interface.
[Study settings, reproduction and held-out results](https://github.com/Ryuya-dot-com/mfrmpy/blob/ebe355c1476e5de94a41cc0de9f5a55ac04c56d3/validation/jin_eckes_schedule.md#未使用の割付での再評価)

## Audit the playback order before scoring

`check_rating_schedule` reads one rater's session, one row per planned
presentation. Supply speaker and recording IDs, task, playback position within
speaker (`Exposure`), time window, unique session-wide `Presentation` position
and a boolean `Reference` flag. Use `reference=None` if the schedule has no
reference clips. Each recording ID identifies the same performance on every
replay. For multiple sessions, call the function once per session.

```python
import pandas as pd
from mfrmpy import check_rating_schedule

schedule = pd.read_csv("validation/presentation_order_results/balanced_schedule.csv")
audit = check_rating_schedule(schedule, unit="Speaker", work="Recording")["planned"]
links = next(row for row in audit["shared_ordinary_units"]
             if row["windows"] == ["early", "late"])
print(len(links["units"]))  # 32
contrast = next(row for row in audit["contrasts"] if row["unit"] == "work"
                and row["factor"] == "window" and row["difference"] == ["late", "early"])
print(contrast["estimable"], contrast["path"])
```

The example in the source checkout has 300 ordinary presentations and 12
reference presentations. Three reference recordings link early to middle and
three others link middle to late. The path lists the recording IDs for each
step. Each window also lists the reference recordings it contains.

To audit a playback log, add a boolean column and pass its name as
`observed="Heard"`. The result contains both `planned` and `observed` and lists the
omitted session positions. Retained rows keep their original window membership
and order. Ordinary within-speaker exposures are recounted from one, and
reference clips keep their supplied exposure. For a reordered session or
different time windows, supply the actual order, exposures and window labels
in a separate call. To reproduce three missed late replays in the example:

```python
schedule["Heard"] = ~(schedule.Reference & schedule.Window.eq("late"))
report = check_rating_schedule(schedule, unit="Speaker", work="Recording", observed="Heard")
```

Read `difference=[a, b]` as a minus b. Window order follows first appearance
in playback order. Tasks sort by ID and exposures sort numerically.
The rank check adjusts for task, exposure, window and the number of
previous plays of the same recording, with one free effect per speaker
or recording. The generated `Replay` column starts at zero. The audit
recomputes `replay_counts` on retained presentations. Exclude a row only
if the recording was not heard. A heard but unscored play may affect the
next response and needs a separate sensitivity analysis.
Pass `production_order="ProductionPosition"` to include recording order
as another categorical effect. If everyone records A, B, C in that order,
the task C minus A difference is confounded with recording position.
`position_counts` gives presentation counts for each observed combination.
A recording-level window comparison using only early originals and late
repeats confounds window with replay. The old check assuming no replay
effect remains in `estimable_without_replay`.
`estimable` reports structural identification under this additive design;
a null value means the numerical size limit was reached. Effect sizes and
uncertainty require scored observations.

## Keep the original grades and the sampling rule

**Development version 0.5.0.dev17.** Use the same keyword arguments for
design checks, fitting and comparisons. No conversion function is needed.

```python
import pandas as pd
import mfrmpy as mf

print(mf.__version__)
roster = pd.DataFrame({"id": range(16)})
plan = mf.allocate_double_ratings(roster, work="id", first="A", n=12, seed=42)
scores = roster.assign(A=[1, 1.5, 4, 1] * 4, B=[1.5, 1, 4, 4] * 4)
scores.loc[~plan.DoubleScore, "B"] = 99
rubric = dict(rating_levels=[1, 1.5, 4], missing_codes=99)
pair = dict(work="id", difference=("A", "B"))
audit = mf.audit_double_ratings(plan, scores, selection="planned", **pair, **rubric)
print(audit["rows"], audit["hold_reason"])
print(mf.paired_rater_interval(audit["pairs"], **pair))
long = scores.melt(id_vars="id", var_name="rater", value_name="grade")
settings = dict(person="id", facets=["rater"], score="grade", selection="planned", **rubric)
print(mf.check_design(long, **settings)["summary"])
fit = mf.fit(long, **settings, outputs="measures")
print(fit)
print(fit.tables("fair_average")[0][1])
```

Give **every** grade in increasing numeric order including unused ones.
An integer scale with known endpoints can still use `rating_min` and
`rating_max`. Supply either those endpoints or `rating_levels`. In
`conditional_rater_contrast` use either `rating_max` or the ordered grades.
Missing codes are checked before coding, on the original scale. Use one
number or a sequence. Keep a separate reason column for absences. A
nonconsecutive undeclared integer scale stops the paired calculation.
A missing code adjacent to genuine scores can look legitimate. Declare
the full scale to reject it. Do not bin averages or continuous scores.

Each model step advances by one position. The grades above map to 0, 1,
2. The saved analysis retains the source score column in
`fit["rating_scale"]["original"]`, the code counts and the model input.
In the Fair Average table, `RawObservedAverage`, `RawFairM` and `RawFairZ`
are in original grade units. Each prediction sums grade times probability.
The original `FairM`, `FairZ` and score diagnostics use ordinal positions.
A sum of positions can correspond to several original sums. Use the
original records for observed-score G/D studies. Fit these separately.

### Decide whether a comparison can be used

For a fit with `selection="score"`, `"quota"` or `"unknown"`, treat the
point estimates as descriptions of the retained ratings. Requested
contrast intervals, joint interaction tests, group DFF intervals and
anchor sensitivity intervals are withheld, including after reopening
a project. Numerical records remain in the project. Use the table's
reason and the original assignments to review the selection rule.
Omitting a work key does not resolve a discrepancy with the planned
roster. Check missing and unexpected assignments before interpreting
the direction of the comparison.

When reading a CSV, pass a sequence of distinct column names to
`read_ratings(usecols=...)`. Rename selected fields that conflict with
the row audit, for example `ScoreNumeric` or `ExclusionReason`.

- Use `first="A"` on the plan or audit, or a per-work `FirstRater` in the
  plan. Reversing `difference` changes signs and directional counts.
  It leaves assignments intact. An unidentified lone mark outside the
  draw is `unknown_role`. A completed pair outside the draw is off plan.
- `selection="planned"` confirms that assignment and retention would be
  equally likely if the two marks were exchanged. A random draw alone
  cannot verify losses after scoring. Keep unselected and omitted IDs.
- For `selection="score"`, give `first_score` as the column name of the
  frozen first marks in the plan. Include the initial rater and the
  prespecified `InclusionProbability` for every eligible work. Check
  `by_first_score`, `selection_issues`, `minimum_ratio` and `method_review`.
  With independent draws, strictly positive probabilities and justified
  bounds for all score exchanges and subsequent losses, set e.g.
  `retention_ratio=4` for sensitivity limits only. The observed probability
  range is a minimum check. Unseen grades and later losses can require
  larger bounds. A between-task bound covers the ratio of both factors.
- `selection="quota"` holds ordinary comparisons even with a proposed
  ratio. A fixed number selected by rank couples the works. Use
  `selection="unknown"` if the rule is missing. Incomplete direct pairs
  without a declaration withhold ordinary inference. Complete, unaudited
  inputs still assume symmetric retention. A filtered file cannot prove
  that the assumption holds. Keep the plan and raw log. The in-memory
  audit passes its rule to comparisons through DataFrame attributes.
  After CSV export, repeat the audit before comparing.
- A binary two-rater JMLE table keeps its complete-pair exact interval
  alongside the usual approximation. Read `CompletePairs`, `IncompletePairs`,
  `DiscordantPairs`, `ZeroDecisionDiffers`, `ConditionalUse` and
  `SelectionHold`. The exact calculation conditions on the discordant
  works. Under unresolved selection both comparisons are exploratory.
  A single two-rater coefficient difference is shown in one Word or
  LaTeX table. CSV keeps the full set of diagnostic columns. With a
  declared rubric, the editable person table reports RawFairM in grade
  units. Neither a population model nor conditioning automatically repairs
  assignment by ability, adjudication, or differential loss.

## Review prompts and rubric boundaries

Before planning a field study, inspect one row per work, probe and reader.
Use nonblank string IDs, keyed integer grades starting at zero, and one
common grade scale. Here the local team wants to distinguish 1 from 2.
The boundary is the first grade on the upper side of that distinction.
It need not be a pass mark. Use a separate call for a different scale.

```python
import pandas as pd
import mfrmpy as mf

ratings = pd.DataFrame({
    "Work": ["w1", "w1", "w2", "w2", "w3", "w4"],
    "Probe": ["Clarify"] * 6,
    "Rater": ["A", "B", "A", "B", "B", "A"],
    "Grade": [1, 2, 2, 2, 1, 1],
    "Pair": ["p", "p", "p", "p", "q", "q"],
    "Side": ["low", "low", "high", "high", "low", "high"],
})
check = mf.review_rubric(ratings, work="Work", levels=4, boundary=2, min_separation=.25)
print(check["rubrics"])
print(check["changes"])
```

- Without paired comparisons omit `Pair`, `Side` and `min_separation`.
  To compare prompts use one distinct low and high work per pair per
  probe. Determine sides before examining these grades. Balance and
  blind the reader assignments. The seed is required by the common
  interface. These summaries use no random sampling.
- `categories` counts ratings and works and reports the mean within-work
  share. `boundaries` reports the share at or above each grade and the
  chance that two distinct readers of the same work straddle it, averaged
  across multiply scored works. Missing information stays missing.
  Use `examples` privately to locate split works at your chosen boundary.
  Never show earlier votes to a new reader.
- `rubrics` gives each pair equal weight. `RangeGap` is the mean high
  minus low grade divided by the grade range. `MinLeaveOneGap` drops
  the strongest pair. `WinWithHalfTies` averages the ordering of all
  high versus low reader combinations within each pair, awarding half
  credit for ties. `CrossingGap` compares the two probabilities of
  reaching the boundary. Reader overlap alone cannot remove confounding.
- `changes` proposes tests of the scoring key, opportunity to demonstrate
  the skill, anchors, or descriptors. For example, replace “clear” with
  “names the conflicting dates and asks which one applies”. Keep the
  content fixed. Compare the original and revision on fresh material.
  A split, an empty grade or sensitivity to one pair is a prompt for
  inspection. These summaries supply no slope, uncertainty bound or
  individual decision. Work quality, edited recordings and ratings of
  one essay cannot establish repeatability across new performances.

### Choose a scoring workshop focus

Start with the blind co-ratings already available. Use the grade table
above or one row per work, `Probe` (task or criterion) and `Rater`.
Use integer `Grade` from 0 through `levels - 1` on one common scale.
Keep only these columns and the applicable ID columns described below.
Use nonblank string IDs without surrounding spaces.

```python
workshop = mf.plan_workshop(ratings, work="Work", levels=4)
print(workshop)
```

Read the status and action together. The first view shows one focus per
area at most. `print(workshop["priorities"])` also wraps the guidance.
For all numbers, use `workshop["priorities"].to_string(index=False)`.
The seed has no effect here. Keep reader and work IDs private.

| Status | What to do |
|---|---|
| `explore` | Use the pattern for practice. There is no second sample. |
| `insufficient` | Check the comparison and support before choosing a focus. |
| `source_missing`, `source_overlap` or `source_conflict` | The check is on hold. Verify the original register, remove overlap or repair the grouping. |
| `panel_changed` | Restore the same comparisons on fresh work. |
| `composition_sensitive` | Hold conclusions. Match peer exposure and inspect `comparisons`. |
| `not_replicated` | Evidence was insufficient to confirm the direction. It may still exist. |
| `replicated` | The relative pattern was supported under the stated assumptions. This cannot establish blame, the cause of a difference or the effect of training. |

For a confirmed aggregate direction, `checked["comparisons"]` displays
each comparator's independent unit counts, weights, directions and reversals.
Give each unit equal mass, then divide its mass equally across events and
the comparisons within each event. `StandardizedMean` reweights new means
to initial shares. Require that mean to retain the direction and at least
one comparator to support it in both samples. If the composition changes,
also require `MixBound` at most 0.05. Each independent check unit has
weight v computed by multiplying each of its comparison shares by the
initial-to-new exposure ratio and summing within the unit. These weights sum
to one. `EffectiveUnits` is 1 / sum(v²). With fixed assignments and independent
check units, the one-sided Hoeffding bound for a nonpositive expected
standardized direction is exp(−EffectiveUnits × max(0, oriented mean)² / 2),
multiplied by the number of selected areas and capped at one. Matched weights
reuse the original bound. This gate can only remove
positive findings. The original bound tests the stated unitwise null.
It does not test the standardized mean or confirm individual peer effects.
Sparse comparator cells can dominate the standardized mean. Check them.

**Choose practice works.** Use `workshop["examples"]` privately. Blind
the new readers to previous grades. Have them note the evidence before
they discuss it. By default practice examples come only from the initial
sample. To search for a missing higher/lower example, see
[one blind reading at a time](#find-a-missing-practice-example).

- For lower or higher grades, the suggested step has the most units with
  a split (lowest step on a tie). Each listed work has the exact adjacent
  grades in the indicated direction between this reader and at least one
  peer on that probe. The search covers all initial works. If none fit,
  collect new examples. The direction check does not confirm the step.
  Crossing counts include wider gaps and multiple peers on one work.
- For midpoint or endpoint use, practise both ends on distinct units.
  Excess disagreement relative to other peers requires three readers.
  With two readers, review both and ask a third to check the largest gaps.
- For a boundary, use the same reader pairs on comparable probes. Inspect
  adjacent examples and the mix of work before changing descriptors.
  For a prompt, check whether the same reader orders known high and low
  works less often than on other probes. Ties count half. Check the labels.
  `ReaderSensitive` warns that removing one reader can erase the direction
  or leave fewer than two units. Cross-score fresh works before editing.
  Work mix can affect both comparisons even with unchanged scoring rules.

**Check once on separate work.** Add `Source` to both tables from one
original register *before* splitting. Use a stable pseudonymous person
or cluster key for each work. Never generate it from new aliases or row
numbers. Fresh work and unit IDs alone cannot establish independence.

```python
# initial and fresh both include Source from the original register.
checked = mf.plan_workshop(initial, work="Work", levels=4, confirm=fresh)
print(checked)
```

Use distinct work and independent unit IDs across samples. Direct reuse
raises an error. For repeated works, supply `Unit` in both tables with
the person or larger independent cluster. Each work is a unit by default.
For independently labelled pairs use `Pair` and `Side` instead of `Unit`,
one `low` and one `high` work per pair and probe. Match readers across
both sides and probes. Set sides from external evidence before scoring.

A source can contribute several works within one unit or pair. If it
spans units or either member reappears across samples, the check is
withheld. An omitted Source column also withholds it. Blank or inconsistent
IDs are invalid. The output omits the Source column. Verify the register
and assignments separately. If the original keys themselves were changed
or dependence was never recorded, the software cannot discover it.

For a simple check, sort `workshop["evidence"].dropna(subset=["Agreement"])`
by `Agreement` ascending or `MeanAbsGap` descending. Each reader and
probe has one such row. These screens help with irregular scoring where
directional comparisons can miss the largest disagreements.

**How the check works.** Each reader comparison uses the sign of the
grade or midpoint-distance difference, or the excess disagreement
rate. The other two comparisons use differences in rates. Within each
unit average the available matched comparisons to get a value D in
[-1, 1]. `Mean` is the average over units. Positive means higher,
farther from the midpoint, more disagreement, more crossings or weaker
ordering, respectively. Rank by signed sum divided by the square root
of the unit count, oriented toward the selected pattern. Require the
direction to survive removing its strongest unit. Prefer directional
patterns over excess disagreement on a tie.

For a direction s fixed on the first sample, assume independent new
units, each with expected sD at most zero under the null, conditional
on the assignment. Average the four products of (1 + λsD) across units,
one product per λ in {0.25, 0.5, 0.75, 1}. Each has expectation at most
one. `AdjustedBound` is the number of selected areas divided by this
average, capped at one. Require at most .05 and a stable direction.
This conservative test can have very little power in small samples.
It does not test a pooled mean under arbitrary heterogeneity. Reusing
confirmation works, changing assignments based on grades or searching
across repeated splits can invalidate the check. A matching list of
partners does not ensure balanced exposure or independent performances.

## Plan and audit independent double ratings

### Assign readers before scoring

Use this when initial readers are already assigned and the budget covers
additional readings **in total**. Fix the pair and, if needed, one exact
workshop example in advance. For a probability sample per stratum, use
[the random draw](#random-double-scoring) instead.

```python
import pandas as pd
import mfrmpy as mf

roster = pd.DataFrame({
    "Work": list("abcdef"), "Unit": list("123456"),
    "Task": list("XXYYXX"), "Rater": list("ABCABC")
})
design = {"difference": ("A", "B"), "practice": ("X", 1, 2)}
p = mf.allocate_double_ratings(roster, work="Work", n=3, seed=7, plan=design)
print(p["summary"])
print(p["assignments"])
```

Use plain string IDs, including leading zeros. `Unit` identifies one
independent person. `Work` identifies one exact performance, including
the occasion. Keep all initial readers of that performance under its ID.
A different take needs a different ID. Use a single rubric and occasion
definition throughout. The optional `practice` goal asks for **A giving 1
and B giving 2 on X**. These are adjacent nonnegative grades in reader
order. The plan sees no grades. Omit the goal for a comparison alone.

Keep the entire result. Store the roster, options and seed to recreate it
with the same package version. Send each reader only their own assignments.
In `design`, optional `eligible` is a two-column table of allowed extra
work and Rater pairs. Optional `capacity={"A": 2, "B": 1}` allows up to two
extra readings by A and one by B. Omitted readers then have zero capacity.
Without a mapping all known readers, including the named pair, can help.
Use `allocation="independent"` only with independent assignment records
and a common population. Record proficiency routing as `"ability"`.
The default is `"unknown"`. This label records the design and never
establishes comparability. A seeded tie break does not randomize the roster.

```python
# Illustrative log only. Replace this with actual returned readings.
log = p["roster"][["Work", "Rater"]].copy()
log["Grade"] = log["Rater"].map({"A": 1, "B": 2, "C": 1})
review = mf.audit_double_ratings(p, log, work="Work", difference=("A", "B"))
print(review["summary"])
print(review["follow_up"])
print(review["examples"])
```

Use validated nonnegative integer grades from the pre-exclusion log. Remove
missing-value codes and leave missing readings out of the log. Reconcile
`follow_up` before replacing assignments. `planned` and `returned` distinguish
shared people, identical works, distinct people with an identical work and
`critical_units` whose removal breaks the path. The graph uses common
performances only. A path through another reader does not give a direct
practice example. Check actual model identification and uncertainty separately.

Keep `examples` private. When none matches and all readings are back,
`practice_next` can identify one existing performance requiring the fewest
additional permitted readers, breaking ties by work ID. It requires a **new,
separate** practice budget. Recheck availability and stop once an example is
found. If no eligible completion exists, check staffing before collecting a new
performance for both readers. Never use grade-selected follow-ups for estimating
severity or confirming a workshop pattern. Use independent materials for confirmation.

#### How the plan is chosen

The planner adds at most one reading per person. A work with k assigned
readers contributes its centered reader cross-product to a weighted graph.
Adding a reader contributes k/(k+1) times the outer product of the new
reader indicator minus the existing readers' mean indicator. For the named
pair, minimize graph energy over the other readers with the two endpoints
fixed at 1 and 0. This gives a precision index under a common additive
linear approximation. It is neither a fitted standard error nor an ordinal
interval guarantee. Default work weights are equal. To use independently
calibrated, positive pre-rating weights, give `information` as the name
of one extra column constant within work. Misspecified weights can hurt.

Maximize the index, then prefer fewer extra readings for the same index and
a larger worst index after one extra reading is lost. Resolve ties by new
directly matched people, task coverage among additions, new practice
opportunities, task spread, reader load and seed. `search="bounded"` means
a limited search was used. An unused budget can reflect staffing limits,
one addition per person or no gain found. No plan implies a population
sample or guarantees that a particular grade pair will appear.

### Random double scoring

Use one row per independent work. Fix the two raters, rubric, eligible works,
task labels, draw size and seed before viewing scores. Save the entire roster
and record both scores before applying exclusions.

```python
import pandas as pd
import mfrmpy as mf

works = pd.DataFrame({"id": range(24), "task": ["X"]*12 + ["Y"]*12})
plan = mf.allocate_double_ratings(works, work="id", n=10, strata="task", seed=42, first="A")
log = plan.loc[plan.DoubleScore, ["id"]].copy()
log["A"] = [0]*8 + [1]*2 + [0]*3 + [1]*7
log["B"] = 1 - log["A"]
log["saved"] = True
audit = mf.audit_double_ratings(plan, log, work="id", difference=("A", "B"),
                                retained="saved", selection="planned")
print(audit["summary"])
print(audit["follow_up"])
print(audit["directions"])
change = mf.paired_task_contrast(audit["pairs"], work="id", task="task",
                                 tasks=("X", "Y"), difference=("A", "B"))
print(change["estimate"], change["lower"], change["upper"], change["p_value"])
```

In 0.5.0.dev40, `summary` counts retained, missing and excluded pairs.
`follow_up` lists the work ID, the log status and missing reader column
names for each incomplete or unrecorded planned pair. It contains no grades.
Check the original log before requesting any further reading. An absent
record may be a filing problem. Excluded complete pairs remain in the
audit and are never put on this list. Keep the roster private and review
`hold_reason`, `selection_issues` and `method_review` before interpreting
a difference. A complete log alone cannot prove symmetric retention.

The allocation draws exactly `n` without replacement per stratum or overall
when `strata` is omitted. The roster includes inclusion probabilities. Archive
it separately from the fit along with the settings and raw log. The audit
reports off-plan second ratings, missing log rows, incomplete pairs and
exclusions. Its `pairs` keeps every planned pair and masks excluded or incomplete
scores. Without a retention flag all logged complete pairs count as retained.
The audit cannot infer the direction of unrecorded scores or establish
symmetric retention. For feature-dependent allocation in long data see
[the prompt audit](#compare-allocation-and-recording-conditions).

#### Find a missing practice example

Use this option only for a higher or lower reader pattern. Keep the initial
grades fixed. To prevent a reader from seeing a different version of the
same response, add a string `Material` column to the initial table with
one shared ID across those versions. Keep `Unit` for the person or cluster.
For example, two recordings can have different work IDs and the same script
ID in `Material`. Check any exposure outside the initial table separately.

```python
request = {"n": 4}   # total additional readings across all rounds
workshop = mf.allocate_double_ratings(
    initial, work="Work", n=0, seed=0,
    review={"coaching": {"levels": 4, "additional": request}},
)
print(workshop)      # facilitator only
plan = workshop["additional"]
```

Use `additional=4` as a shortcut. The outer `n=0` leaves random sampling
off. Nothing is sent automatically. The facilitator can inspect `unit`,
`work`, `reserve` and `assignments` in the plan. Keep this report private.

| Plan status | Action |
|---|---|
| `rate` | Verify availability and prior exposure. Ask the one reader in `assignments` to score the indicated work on this probe. |
| `collect` | No eligible completion on existing work. Obtain **one** new performance on the same probe, with new material from a new person outside both samples. Register the missing work ID first. |
| `available` or `found` | Stop. Review the initial or newly observed match in `examples` privately. |
| `hold` or `exhausted` | Stop. Staffing, permission, registration or budget limits prevent another attempt. |
| `not_applicable` | No higher/lower focus. Follow the original workshop advice. |

Send only the masked work, probe and **full rubric** to the assigned
reader. Withhold prior scores, other readers' identities, the target
grades and direction. A reserved second reader receives nothing yet.
After each return, put all additional grades so far in `request["observed"]`
and repeat the call with the same initial data, budget and any original
`confirm` table. For example, after one actual rating on existing work:

```python
# returned_grade comes from the blind reader. Never substitute a target grade.
request["observed"] = plan["assignments"].assign(Grade=returned_grade)
```

The log needs the work ID, `Probe`, `Rater` and `Grade`. For new work,
use a distinct work ID and provide the new `Unit` if different. Include
`Source` from the original register and `Material` when used initially.
Keep these IDs consistent throughout the log. New performances are
standalone practice works even for a paired initial design. With a
confirmation sample, new collection requires Source in both tables.
If there are outstanding assignments, reconcile those before rerunning.
`used` counts returned readings, `remaining` counts unused slots. The
application does not persist your log or track pending requests.

- To limit assignments, use `capacity` and `eligible` as in the
  [additional reading plan](#choose-additional-readers-for-one-difference).
  Map reader IDs to total extra reading limits. Unlisted readers in a
  capacity map get zero. An eligible table lists allowed initial work
  IDs, `Probe` and `Rater` only. An empty table with these columns rules
  out all existing works. When `eligible` is set, explicitly authorize
  readers for new performances with e.g. `"new": ["A", "C"]`. Without
  `eligible`, all readers on the probe are considered unless restricted.
  Use `"new": []` to disable collection.
- A reader who saw the work on any probe, or another version with the
  same recorded Material, cannot read it again. Any eligible reader
  on this probe can serve as a practice peer. Restrict assignments if
  readers are not interchangeable. A new pairing cannot verify the
  original comparison. Check the full exposure register before release.
- Prefer one remaining grade over two, then existing work over collection.
  If two are needed, secure both slots, ask the focal reader first and
  skip the other reading if the focal grade misses. For equal numbers of
  readings, prefer smaller distances to the missing grade(s) using the
  mean of available grades adjusted for reader shifts. A shift is the
  reader's mean difference from peers, averaged within each initial unit
  and shrunk with four neutral units. Ties use workload and IDs. This
  heuristic assumes roughly equal grade spacing and stable scoring.
  It neither estimates a success probability nor guarantees minimum cost.
- Only recorded exact grades in the selected direction count. The added
  readings never change the original screen, evidence or confirmation.
  Use them for practice only. Keep them out of later independent checks,
  reader-severity estimation and the score-blind contrast allocation.

### Exact changes in relative severity

The target in logits is (A minus B severity on X) minus (A minus B severity
on Y). Positive means A is relatively stricter on X. Use independent works,
one per person, with 0/1 ratings under a common logistic slope and a constant
rater difference within task. Use distinct string labels. Within each task
the first-lower to second-lower odds cancel the person effect. Given both
discordance totals and the total number of first-lower outcomes, the count
on X has weights proportional to

`choose(mX, j) choose(mY, k-j) exp(j * change)`.

Here mX and mY count discordances and k counts first-lower outcomes. The
estimate solves the conditional score equation. The interval inverts the
two inclusive tails and the unadjusted p-value doubles the smaller tail,
capped at one. Prespecify the comparison and handle multiplicity separately.
One-sided support yields an infinite endpoint and no finite estimate.
Fixed margins leave no test or interval. Review `counts` for missing and tied pairs.

The default assumes no differential directional retention. If the two
directional retention multipliers have a ratio between 1/G and G, use
`retention_ratio=G` with independent retention across works and constant
multipliers within task. This expands the endpoints by log G and uses
worst-case null tails. No adjusted point estimate is implied. Do not
choose G after inspecting significance. With outcome-dependent recording,
repeat scoring on a randomized audit sample where possible.

The `jmle_sparsity` entry of `check_design()` counts retained ratings per
person. A short panel can leave incidental-parameter bias even as more
persons are sampled. For the ordinary unrestricted binary two-rater design
the screen shows first-lower and second-lower counts a and b in the stated
label order. The conditional gap is log(a/b) and the profiled JMLE gap is
twice that value. Both require positive counts in both directions. These
are design-specific calculations. The true bias in a data set is unknown.
Use [the paired interval](#two-raters-on-the-same-works) after checking the
assumptions. In larger panels compare defensible population models and
plan more ratings per person. Existing fits retain their requested method.

### Parallel ratings and practical group differences

```python
import itertools
import pandas as pd
import mfrmpy as mf

pairs = list(itertools.product(range(3), repeat=2))
one = [pair for pair, count in zip(pairs, [30, 20, 30, 20, 100, 120, 30, 120, 530])
       for _ in range(count)]
data = pd.DataFrame(one + [(2-a, 2-b) for a, b in one], columns=["u", "v"])
data["school"] = ["B"]*len(one) + ["A"]*len(one)
data["id"] = data.index
result = mf.parallel_group_contrast(
    data, work="id", group="school", groups=("B", "A"), ratings=("u", "v"),
    margin=0.1, assume_parallel=True)
print(result["status"], result["decision"], result["lower"], result["upper"])
```

The target is the first population mean minus the second, in logits.
Set a scientifically meaningful nonnegative `margin` in advance. For the
default analysis, set `assume_parallel=True` only for independent people
from two normal populations on a common logit scale. The default assumes the same severity origin.
See [common works](#link-the-two-scoring-panels-with-common-works) for
unequal severity and sensitivity analysis. Each person must have two
conditionally independent equivalent 0/1/2 scores with weights
`(1, exp(x+t), exp(2x))` at ability minus severity x. The step t may differ
by group. Copies, different response functions, unlinked free origins
or selective missingness invalidate this interpretation. The code cannot
establish independence from the ratings alone.

The ratio of (1,1) to (0,2) probabilities identifies exp(2t). For the
conditional mean h of the half-score, the mean identifies E[h] and the
cross-product identifies E[h²]. At equal means, increasing the normal SD
increases E[h²] strictly because the two increasing transformed quantile
curves cross once. This establishes global identification under these
specific assumptions. `model_identified` concerns the model. A particular
sample may still leave the step or variance unresolved.

The default `method="profile"` integrates the nine ordered pair
probabilities over each group's normal distribution. At either endpoint
the log likelihood drops by half the one-degree-of-freedom chi-squared
critical value. The contrast is the only quantity fixed there. The common
location shift, variances and steps can all change. The fitted values in
`details` include `at_lower` and `at_upper`. The returned
`expected_information_se` is for planning and comparison.

These are asymptotic limits. Use caution with few works or rare cells.
`variance_boundary` flags a near-zero SD at the estimate or either endpoint,
where the usual reference distribution may be inaccurate. Missing score
categories, perfect agreement, unstable information, a numerical search
boundary or failed endpoint checks can withhold the interval. The search
covers absolute locations below 40, SD below 40 and absolute steps below
25. Do not interpret a search limit as a scientific bound. Check
`status` and `decision` separately. A decision requires the entire
interval above the margin, below its negative or inside the equivalence
region. A precise nonzero effect can still be practically equivalent.

For the previous point estimate, limits and group details, set
`method="legacy"`. Its outer bounds can remain wide even at arbitrarily
large sample sizes. Its finite-sample reasoning does not transfer to
the profile method.
The conservative interval combines six simultaneous bounds by Bonferroni.
In each group use exact conditional binomial limits for the step, a two-sided
Hoeffding bound for the average half-score and a lower Hoeffding bound
for the average half-score minus the product of half-scores. The last
statistic lies in [0, 1/2] and estimates E[h(1-h)]. This expectation is
largest at zero location and increases with t, giving an upper bound on SD.
For t up to log 4, the derivative of h is even and decreases on the positive
half-line, so spreading a normal distribution moves its mean score toward
the midpoint. Larger steps use the bound |∂h/∂t| ≤ ∂h/∂x for inverse location.
Combine opposite group endpoints. Bounds concern unconditional repeated
sampling under the model. Holds can be regarded as the whole real line.
Returned intervals alone have no separate conditional coverage guarantee.

### Check the two raters and the population distribution

Keep the order of the two rating columns consistent within each group.
Equivalent independent ratings imply equal probabilities for (i,j) and
(j,i). For each group, inspect `symmetry` for both counts, their signed
difference divided by their sum, and an exact two-sided conditional
binomial p-value adjusted over the six comparisons by Bonferroni.
At a family threshold of 0.001 the parallel methods withhold a comparison
as `asymmetric_ratings`. A missing category can be reported first.
This conservative screening threshold is separate from the interval level.
Swapping the columns randomly can hide differences. Passing the check
cannot establish equivalence, independence or normality.

For **two fixed raters per group** with a shared severity midpoint,
use `method="rater_profile"`, `assume_parallel=False` and
`assume_centered_raters=True`. The two columns have severities (+b, −b)
in that order, estimated separately in each group. Positive b means
the first rater is stricter. Inspect `details[group]["severities"]`.
The profile varies both offsets along with locations, SDs and steps.
This requires conditional independence, normal populations, common steps
within each pair and a common unit. Independently justify the shared
midpoint or specify a residual `severity_bound`. Rotating unidentified
raters or rater-specific category functions can violate this model.

For profiles without common works, inspect each group's
`response_fit` in `details`. This compares observed and fitted counts,
in order 00, 01, 02, 11, 12, 22 after pooling directions for equivalent
ratings, or row-major order for two fixed raters. The deviance has an
approximate chi-square reference with 2 or 4 degrees of freedom,
respectively. `approximate_p` is omitted (None) at a variance boundary
or when any expected count is below five. These are separate descriptive
checks per group without multiplicity adjustment. A large discrepancy
calls the model-based interval into question even when `decision` gives
a direction. Agreement cannot confirm normality. Different distributions
can give identical counts.

For **unknown distribution shapes**, two scores identify only a few
integrals of the response probabilities. Even the sign of a latent
mean difference can depend on the normality assumption. If each
population's ability relative to its scoring origin is known to lie
in a finite interval, supply that interval in logits. Use scientific
bounds justified before seeing the data. Normal distributions are
unbounded. A bounded analysis is a separate sensitivity scenario.

```python
# Use the preceding two-group example. These are distinct assumptions.
args = dict(work="id", group="school", groups=("B", "A"),
            ratings=("u", "v"), margin=.1)
bounds = mf.parallel_group_contrast(
    data, **args, method="bounded", ability_bounds=(-6, 6), assume_parallel=True)
print(bounds["status"], bounds["decision"], bounds["lower"], bounds["upper"])
fixed_pair = mf.parallel_group_contrast(
    data, **args, method="rater_profile", assume_parallel=False,
    assume_centered_raters=True)
print(fixed_pair["status"], fixed_pair["details"])
```

The bounded method retains equivalent independent ratings. It uses six
unordered cell probabilities and the conditional split of total 2 per
group. Simultaneous exact binomial limits allocate the error probability
across all 14 quantities. Over at least 512 subintervals,
linear interpolation preserves each mean. An explicit curvature bound
widens the cell probabilities to cover the interpolation error for any
continuous or discrete mixing law. Linear programs bound each mean. The outer limits
can be conservative even with large samples. `bounded_distribution`
returns no point estimate and `model_identified=False`. An unresolved
step, incompatible bounds or a failed numerical check withholds the
decision. Valid input bounds lie in the numerical range [−100, 100].
Coverage refers to simultaneous unconditional inclusion under the model.
Selection on a returned result may affect conditional coverage.

Both new methods accept a residual origin bound. Independent calibration
via `common` is currently available only with the parallel normal profile.
Use `distribution` and `rating_model` to document the assumptions for
each reported decision.

### Compare populations using calibrated tasks

**Single-task decisions in 0.5.0.dev18.** Both estimation and planning
use the mean of each whole population, including any exceptional part.
With a specified normal core and one task the primary interval spans the
assumed-model limits and the sensitivity limits. The latter allow any
fraction from zero through one of a distribution on `ability_bounds`,
while retaining the allowed normal core. A failed model check still
withholds the comparison. Inspect `assumed_interval` separately. A
`distribution_sensitive` hold means the narrower model gave a decision
that the primary interval cannot support. The default can leave even a
large sample undecided. An external calibration and a single score
distribution cannot establish a bound on population misspecification.

With independent evidence, prespecify `sensitivity_bound` between
`contamination` and 1, e.g. 0.05 if at most 5% may depart. Setting it
equal to `contamination` reproduces the previous conditional calculation.
For multiple tasks the default retains the specified population model.
Check alternative bounds there too. In planning, `half_width` describes
the sensitivity component and `design_half_width` bounds the combined
interval. Compare simulated widths, correct decisions, wrong decisions,
and holds over all trials. A design missing a scenario supported by
another design cannot win by omitting it.

Use `calibrated_group_contrast` when the task parameters are known on
one external logit scale. Use `plan_calibrated_contrast` before collecting
ratings to compare complete batteries at the same cost. These are
standalone analyses. The ordinary fit and its saved project are unchanged.

Each person supplies one row, with an independent response to each task
conditional on that person's ability x. A task with calibration (b, t) has
weights 1, exp(x − b + t), exp(2(x − b)) for scores 0, 1, 2. Difficulty b
includes any fixed severity. Both groups use the same calibrated columns.
People and groups must be independent. Do not reuse copies of a score as
new observations. By default the calculations condition on the supplied
task values. For one task, [allow for a joint external calibration
interval](#use-an-external-variance-sample) when available. If you
estimated parameters on the same data, have unlinked raters, or lack
independent evidence for these assumptions, do not confirm calibration.

#### Use all three rating frequencies for one task

At a sensitivity limit of one, `method="category_bounds"` uses simultaneous
bounds for the three category frequencies in each group. It retains
the normal component with its unbounded tails when supplied. A family
of affine inequalities bounds the population means. The calculation
allows continuous mixtures and pads for interpolation between nodes.
The limits are outer bounds. A wide interval can reflect the uncertainty
about the population shape even when there are many observations.

```python
import numpy as np
import pandas as pd
import mfrmpy as mf

marks = np.repeat([0, 1, 2, 0, 1, 2], [4941, 9999, 15060, 9467, 11066, 9467])
d = pd.DataFrame(dict(id=range(60000), group=np.repeat(["A", "B"], 30000), u=marks))
options = dict(work="id", group="group", groups=("A", "B"), tasks={"u": (0., .5)},
               assume_calibrated=True, ability_bounds=(-6., 6.), normal_sd=1.,
               location_bounds=(-1., 1.), contamination=0., margin=.1)
out = mf.calibrated_group_contrast(d, **options, score_margin=.12)
print(out["lower"], out["upper"], out["decision"])
print(out["task_score"])
```

The first comparison concerns the difference in population means in
logits. The second describes the mean rating on this task in points
from 0 to 2. The score interval uses a separate two-sample Hoeffding
bound. It requires independent representative observations and a
common scoring rule. It can describe performance even when the assumed
latent model fails its check. Omit `score_margin` for an interval without
a practical score decision. Each interval has its own confidence level.
Choose the scientific target before inspecting results.

Only if independent evidence establishes an upper limit on the **whole**
variance within each group, give `max_population_variance` in squared
logits to both estimation and planning. Include exceptional cases and
allow for uncertainty in that external evidence. The normal component's
SD or the variance of the observed ratings cannot establish this limit.
This option applies to a single task at sensitivity limit one. Read
`without_variance_bound` alongside the result. If `variance_sensitive`
is true, the decision depends on the supplied limit. A false limit can
reverse the direction even with arbitrarily large samples. For example,
two populations with identical three-category response probabilities can
have different latent means. The planning output flags scenarios exceeding
the variance limit and suppresses the recommendation in that case.
Score decisions never select a design for latent ability.

#### Use an external variance sample

Use this option only when the reference measurements support a limit on
the **whole** variance within each target group. The following synthetic
example assumes normal external measurements in logits, a common task,
and a separate joint 99% calibration rectangle. The main sample can have
an arbitrary ability distribution within the specified bounds. The pilot
means do not enter the calculation.

```python
import numpy as np
import pandas as pd
import mfrmpy as mf

current = pd.DataFrame(dict(id=range(120), g=np.repeat(["A", "B"], 60),
    u=np.repeat([0, 1, 2, 0, 1, 2], [5, 16, 39, 39, 16, 5])))
pilot = pd.DataFrame(dict(id=[f"P{i}" for i in range(60)],
    g=np.repeat(["A", "B"], 30), x=np.random.default_rng(48).normal(0, .65, 60)))
sample = dict(data=pilot, work="id", group="g", groups=("A", "B"), value="x",
              source="Separate reference sample", method="normal",
              assume_transportable=True)
region = dict(source="Joint calibration limits", level=.99,
              difficulty=(-.03, .03), step=(.46, .54))
options = dict(ability_bounds=(-6., 6.), margin=.1,
               max_population_variance=sample, task_calibration=region)
out = mf.calibrated_group_contrast(current, work="id", group="g", groups=("A", "B"),
    tasks={"u": (0., .5)}, assume_calibrated=True, **options)
print(out["variance_calibration"]["estimates"])
print(out["status"], out["decision"], out["lower"], out["upper"])
print(out["without_variance_bound"])
```

Read `variance_calibration["estimates"]` by group. Here the sample
variances are 0.286 and 0.398. The upper limits are 0.582 and 0.810
squared logits. The latent difference interval is [0.771, 5.160] logits.
Removing the variance restriction gives [−0.870, 9.487], which leaves
the direction unresolved. `variance_sensitive` flags this change.
The second analysis retains the same main-sample confidence bands.

1. Use one row per independent external person. Supply both group labels
   in comparison order and distinct IDs across samples. For planning,
   supply the same `max_population_variance` and `task_calibration` to
   `plan_calibrated_contrast`. The order in the external request sets the
   scenario order. Power holds the external evidence fixed and generates
   responses at the stated task values. It does not average over future
   calibration samples or guarantee power throughout the rectangle.
2. Confirm `assume_transportable=True` only if each target variance is no
   larger than the corresponding external measurement variance after
   justified allowances. This holds for comparable populations measured
   with conditionally unbiased additive error. A selected sample, severe
   range restriction or a shrunken person estimate can break the inequality.
   Do not enter raw rubric points, posterior SDs or a column of EAPs by
   default. A falsely small bound can reverse the decision.
3. Use `method="normal"` only for independent identically distributed
   normal **external observations** within each group. The one-sided
   upper limit is (m−1) times the sample variance divided by the lower
   chi-square quantile with m−1 degrees of freedom. Otherwise, if the
   external instrument has known finite limits, use `method="bounded"`
   and `bounds=(low, high)` in external logits. Never infer these limits
   from the observed minimum and maximum. The program inverts a bounded
   lower-tail inequality for the sample variance. It averages the squared
   differences divided by two over pairings, using the concentration of
   floor(m/2) independent pairs. It also uses the squared range divided
   by four as a deterministic ceiling. Both approaches need at least two
   external measurements per group.
4. If previous validation guarantees that the regression slope of the
   external measurement on true ability is at least a positive number s
   (at most one), use `min_slope=s`. The default is one. The variance
   limit is divided by s squared, then a prespecified nonnegative
   `allowance` for population variance drift is added in squared logits.
   These are fixed guarantees. A fitted slope or an observed change
   alone does not establish them. If transport cannot be defended,
   omit the variance setting. A `variance_conflict` hold means that the
   external upper limit contradicts the specified normal core.
5. Omit `task_calibration` when treating task parameters as known. When
   using it, supply a **simultaneous** rectangle including both point
   values. Its failure probability must be smaller than the overall
   error probability. A difficulty uncertainty of d and step uncertainty
   of h add at most d/2 + h/4 times a score's range to its expectation
   error. This follows from the covariances with the rating and the
   middle-category indicator. Discrete grid fits require fixed task values.

With the example's 95% target, 1% is reserved for the task calibration,
1% for each external variance and 2% for the six observed category
proportions together. Without task uncertainty, the total risk splits
equally between external variances and main ratings. The program uses
two-sided exact binomial limits with a simultaneous adjustment for the
six proportions. Without a variance sample, all remaining risk goes to
the ratings. This construction controls the chance of issuing a wrong
latent interval under the stated sampling and transport assumptions.
It does not guarantee conditional coverage among returned intervals alone.
An expected rating difference is a separate target with its own level.

#### Decide how much distributional uncertainty to allow

- By default, each population may follow any distribution on
  `ability_bounds`. Justify these bounds before observing outcomes.
- For a normal core, give a common externally known `normal_sd`, an
  interval `location_bounds` for the unknown core means, and
  `contamination` between 0 and 1 (exclusive of 1). Each group can have
  its own proportion from zero up to this limit following an arbitrary
  distribution on `ability_bounds`. The normal component has unbounded
  tails. The entire distribution, including the exceptional fraction,
  contributes to the mean. No scores are trimmed.
- A contamination limit of zero assumes a normal population with known
  SD. A limit of one switches to the bounded-only model, so omit the
  normal arguments. The two endpoint models make different assumptions.
  The previous `parallel_group_contrast` can estimate unknown steps and
  SDs for equivalent pairs under its own assumptions.

#### Compare designs before data collection

This example assumes one unit of cost per rating. Each candidate spends
as much of the budget as possible on equal numbers of people in the two
groups. Prespecify the meaningful difference, candidate tasks and
population scenarios. A population is a sequence of (mass, mean, SD)
components. SD zero is a point mass. The comparison is first minus second.

```python
import mfrmpy as mf

def battery(difficulties):
    return {f"task{i}": (b, .5) for i, b in enumerate(difficulties)}

designs = {"repeated": battery([0]*6), "spread": battery([-4, -2, 0, 0, 2, 4])}
model = dict(ability_bounds=(-6, 6), location_bounds=(-1, 1),
             normal_sd=1., contamination=.05, margin=.1)
reference = [(1., 0., 1.)]
scenarios = {
    "equal": (reference, reference),
    "same mean with a tail": ([(.95, -.30/.95, 1.), (.05, 6., 0.)], reference),
    "higher": ([(1., .4, 1.)], reference),
}
plan = mf.plan_calibrated_contrast(
    designs=designs, scenarios=scenarios, budget=600_000,
    replicates=1000, seed=18, target_power=.8, **model)
print(plan["status"], plan["recommended"])
for name, row in plan["designs"].items():
    print(name, row["per_group"], row["half_width"], row["worst_lower"])
```

Each design reports its interval method, a pre-data upper bound on
half-width and a population identification check. For bounded scores it
also reports the bias and sampling allowances. With any unrestricted
fraction on a nontrivial interval, finitely many three-category tasks do
not identify the mean globally. `identification["ambiguity_bound"]` bounds
the possible difference between two **single-population** means that
produce the same response law. It is an upper bound, not a sharp
identified set. `example`, when numerically available, gives two lists
of (ability, probability) pairs for the exceptional fraction. The same
normal core is added to both when necessary. `mean_gap` includes the
fraction. Neither the example nor the upper bound describes a sampling
confidence interval. The optimizer retries a numerical failure using an
interior-point method without presolving. If only the separate ambiguity
optimization fails, the score's bias span is still a valid upper bound
and the output marks this with `bound_source="score_bias"`. Failure of
both attempts on the primary score raises an arithmetic error.

Under a single normal with known SD, expected total
is strictly increasing in its location and there is no such ambiguity.
The default in this case is now `normal_inverse`. For this method the
actual interval width depends on the observed scores. Inspect
`mean_width` by scenario and `half_width` on the observed comparison.
The planning `half_width` bounds all possible half-widths over the
prespecified location range. Fields for a fixed linear score apply
only to `bounded_score`.

`coverage` is the simulated fraction of intervals containing the true
difference. `power` is the fraction making the correct practical decision,
including withheld decisions in the denominator. The whole interval must
be above the margin, below its negative or inside the equivalence region.
The rates describe total-score intervals before the pattern screen below.
`returned` counts nonempty intervals passing the cumulative total check.
`coverage_if_returned` conditions on these. Both `coverage` and
`reject_zero` use all simulations as their denominator. The former counts
reported intervals containing truth. `coverage_before_screening` assesses
the interval without the cumulative check. `total_conflicts` counts
incompatible total distributions. The
reported `simultaneous_power_lower` uses one-sided exact binomial limits
with 5% error shared across all design–scenario pairs. For two or more
tasks it then deducts 0.01 for possible additional pattern holds. This
conservative allowance requires no independence between screening and
estimation. It assumes valid calibration and does not simulate task drift. Eligible designs
reach the target on this lower limit for every scenario marked
`in_model`. The recommendation maximizes the worst of those limits, with
ties broken by narrower intervals then name. If none qualifies, expect
`recommended=None`. Scenarios outside the specified family are stress
tests only. This selection does not guarantee power in untested populations.
Use more replicates near the target. Computation is explicit and local.

#### Analyze a complete battery and check discrete mixtures

The following separate synthetic pair illustrates how to examine support
sensitivity. The grid is a modeling assumption. Do not select the
distributional allowance after inspecting the outcomes.

```python
import numpy as np
import pandas as pd
import mfrmpy as mf

rng = np.random.default_rng(19)
x = rng.normal(np.repeat([.4, 0.], 2000))
p = np.exp(np.column_stack((0*x, x+.5, 2*x)))
cdf = np.cumsum(p/p.sum(axis=1, keepdims=True), axis=1)[:, :2]
scores = (rng.random((len(x), 2, 1)) > cdf[:, None, :]).sum(axis=2)
data = pd.DataFrame(scores, columns=["u", "v"])
data["id"] = data.index
data["group"] = np.repeat(["A", "B"], 2000)
out = mf.calibrated_group_contrast(
    data, work="id", group="group", groups=("A", "B"),
    tasks={"u": (0., .5), "v": (0., .5)}, assume_calibrated=True,
    margin=.1, ability_bounds=(-6, 6), location_bounds=(-1, 1),
    normal_sd=1., contamination=.05,
    support_grids=[np.linspace(-6, 6, k).tolist() for k in (13, 25)])
print(out["status"], out["lower"], out["upper"], out["decision"])
for fit in out["discrete_fits"]:
    print(fit["numerical_status"], fit["numerical_difference_range"])
    print(fit["all_converged"], fit["same_fit_difference_range"])
```

Before interpreting the interval check `status`. A `model_conflict`
means that the allowed means have no intersection with the interval
or cannot explain the observed distribution of total scores.
A `calibration_conflict` indicates a discrepancy in the conditional
response patterns. Both withhold the interval and decision. Investigate
calibration transfer, dependence, or model restrictions before proceeding.

The `total_conflicts` list names groups whose cumulative score frequencies
are incompatible with every allowed core location. The check compares
simultaneous Hoeffding bands (1% error across two groups and all nontrivial
thresholds) with outer probability bounds over location cells. Higher
abilities decrease cumulative probabilities. For mixtures, allow both
extreme contaminating abilities and any permitted fraction. This check
can detect some departures from the declared SD or distribution even if
the score means agree. Close alternatives can still pass. If normality
or the SD lacks external justification, use a broader model.

Under the stated model, conditioning on the pair total removes ability.
For each pair of tasks within each group, `calibration_check` evaluates
10 versus 01, 20 versus 02, 21 versus 12, and 11 versus the combined
20 and 02 patterns using the known category weights. These are exact
two-sided equal-tail binomial checks with Bonferroni control across
all four comparisons, pairs and groups at 1%. A single task or an
uninformative pattern cannot establish invariance. A common shift of
every difficulty can mimic a population difference. Non-rejection does
not validate calibration. Coverage guarantees for the underlying interval
are unconditional and do not transfer to the subset passing these checks.

The total is sufficient with these fixed calibrations. On each supplied
grid the discrete marginal likelihood estimates all mixing weights. The
three starts use normal weights centered at the grid midpoint with SD 1
and SD 2, and uniform weights. Two-node grids use the endpoint derivatives
and a bracketed score root, independently of starting weights. The optimizer checks the largest improving direction
toward any node. A successful run needs solver convergence and a bound
of 0.000001 on remaining average log likelihood gain. `runs` records the
weights, means, convergence and gap per person. Deviance is relative to
the saturated **total-score** distribution. Only converged solutions can
supply a numerical fit. Inspect partial convergence and unresolved ranges.

Linear programs find the smallest and largest means reproducing the
selected fit's probabilities for all observed totals, subject to numerical
tolerances. Contrasts combine the two groups' extremes. These ranges
describe equivalent fitted response probabilities. They do not account
for sampling uncertainty or possible abilities off the selected grid.
They never replace the interval or determine its decision.

Inspect `numerical_difference_range` first. It is an outer bound on the
range of differences within 0.000001 of the optimum per person in each
group, using the simplex tangent and a lower bound on the logarithmic
remainder. It can be wider than the actual range. With
`numerical_status="margin_sensitive"` the bound cannot certify a
single practical conclusion. With `unresolved`, convergence or range
checks are incomplete. Even `stable_at_margin` describes numerical
sensitivity on that grid only. A near-flat likelihood can make mean
estimates unreliable despite convergence of the objective.

#### How the calibrated interval is calculated

For `contamination=0`, form a simultaneous confidence rectangle for the
two expected scores per task using independent people, each contributing
an average in [0, 2]. Divide the error probability among four tails.
Choose the tighter of Hoeffding and Bernstein radii before seeing the
scores. Bound the variance by a centered second moment on each location
grid cell, with the interpolation allowance described below. Invert
the monotone response curve separately within each group's declared
range and subtract opposite endpoints. Integration uses composite
Gauss–Legendre quadrature and piecewise Chebyshev interpolation,
with outward rounding in the inversion. This removes the fixed linear
approximation bias. Precision can still be poor at a floor or ceiling.

For the bounded-score method with positive contamination, intersect the resulting
bounded-score interval with the differences compatible with the model.
A linear program selects one bounded transformation W of the total
using only the calibration, model restrictions, sample sizes and level.
It minimizes a bound on the span of E[W] − E[x] plus a Hoeffding sampling
allowance. The score difference is a contrast of transformed sample means,
not an unbiased estimate in general. The full span of bias is added on
each side. A mesh of 0.01 logits bounds all intermediate locations by
linear interpolation. For J tasks, the second derivative of any expected
score is bounded in absolute value by J times its range. Each interpolated
axis therefore adds at most J times the range times the squared mesh
spacing divided by eight. The normal integral uses linear basis functions
and accounts for the tails beyond eight SDs.

The design also bounds the population variance by the expected squared
deviation from the midpoint of the score range. Before seeing responses
it takes the smaller of the two-sided Hoeffding and Bernstein sampling
bounds. The resulting interval can be conservative, especially with
little calibration information. Repeating tasks at one difficulty and
adding different difficulties need not provide comparable precision.

Supported settings include 1 to 16 tasks, absolute difficulties and
steps up to 12, finite bounds within [−20, 20] logits, core SD from 0.05
to 5, and ordered grids of 2 to 101 distinct nodes. Missing scores
withhold the comparison. A complete row is required for each person.

### Link the two scoring panels with common works

Two populations alone cannot separate a mean difference from a severity
difference. Suppose panel B is stricter by 0.3 logits. Even with infinitely
many people, identical population means then look 0.3 logits apart on
the two local scales. When the panels have an established common origin,
omit `common` to use the dev11 calculation.

Otherwise collect a separate set of works, each scored independently
once by each panel. Use the same scoring procedure as for the population
samples. This synthetic example was chosen to illustrate a misleading
directional decision when the two population means are equal.

```python
import itertools
import pandas as pd
import mfrmpy as mf

def expand(counts):
    pairs = itertools.product(range(3), repeat=2)
    return [pair for pair, count in zip(pairs, counts) for _ in range(count)]

b = expand([35, 38, 40, 48, 104, 172, 32, 153, 378])
a = expand([21, 32, 33, 29, 91, 144, 26, 152, 472])
data = pd.DataFrame(b + a, columns=["u", "v"])
data["school"] = ["B"]*len(b) + ["A"]*len(a)
data["id"] = data.index
common = pd.DataFrame(expand([28, 36, 15, 28, 20, 27, 10, 16, 20]),
                      columns=["B", "A"])
common["id"] = [f"link{i}" for i in common.index]
options = dict(work="id", group="school", groups=("B", "A"),
               ratings=("u", "v"), margin=0.1, assume_parallel=True)
unlinked = mf.parallel_group_contrast(data, **options)
print(unlinked["estimate"], unlinked["decision"])
linked = mf.parallel_group_contrast(data, common=common, **options)
if linked["status"] == "estimated":
    print(linked["common"]["severity_difference"], linked["estimate"])
    print(linked["lower"], linked["upper"], linked["decision"])
sensitivity = mf.parallel_group_contrast(
    data, common=common, severity_bound=0.3, **options)
print(sensitivity["lower"], sensitivity["upper"], sensitivity["decision"])
```

Assuming equal severity gives −0.374 logits and favors A. With the common
works the fitted severity difference is +0.322 logits. The population
contrast is −0.016 with a 95% interval of [−0.385, 0.354]. Neither a practical
difference nor equivalence is established. The local locations also change
because the common works inform the steps.

Use distinct work IDs across and within samples. Each group name selects
its column in `common`. Different IDs alone cannot establish independence.
Require independent people, no reuse of population works, no copying or
selection based on scores, and the same response unit across panels.
Each panel must retain its own step and severity from calibration to
population scoring. Common works need no normal distribution.

Write δ for first minus second severity. Given the total of common
scores (r, s), each possible split has weight proportional to
`exp(t1 * I(r=1) + t2 * I(s=1) - δ*r)`. The factor for ability is
constant at fixed total. The joint fit adds this conditional log likelihood
to the two population log likelihoods and profiles **first local location
minus second local location plus δ**. This propagates uncertainty in
severity and both steps. In `common`, `severity_at_lower` and
`severity_at_upper` are nuisance values at the population contrast
endpoints. They do not bound severity. The search requires |δ| below 40.

Inspect `common["pair_counts"]` (rows first, columns second, scores 0–2),
`by_total` (0–4) and `informative_ids`. Totals 0 and 4 provide no link.
A (1,1) tie contributes information because (0,2) and (2,0) were possible.
Missing pairs, no informative works or all first scores at their conditional
minima or maxima withhold the estimate. Few informative works can make
the asymptotic approximation unreliable. There is no automatic fallback
to equal severity. Linking requires `method="profile"`.

Without common works, the fit requires all categories in each population.
With common works, a category absent from population ratings may still
inform the step through the calibration pairs. Inspect
`details[group]["missing_categories"]`. In this case the fit checks
joint support in the two locations, two steps and severity difference,
then also checks observed curvature at the maximum. A free direction
or an improving direction can still give `joint_rank_deficient` or
`joint_separation`. A category absent by design calls for a different
model. These checks do not establish that a panel's scale transfers.

At the fitted parameters, `se_double_populations` and `se_double_common`
in the link results project the contrast SE when doubling both population
samples or the common sample alone, holding the mix of common totals fixed.
`se_floor` is the expected-information limit as both populations grow with
a fixed common sample. These conditional forecasts are local approximations.
Compare against `expected_information_se` and the costs of each option.

If the severity difference could change by at most b logits between common
and population works, specify a positive `severity_bound=b` based on external
evidence. Without common works, b bounds the entire unknown severity gap.
This expands the reference interval by b on each side and uses that full
range for decisions. `status="bounded_origin"` leaves `estimate` unset,
`model_identified` false and the reference results in `at_zero_shift`.
Fitted parameters and SEs refer to the reference model. This sensitivity
analysis only covers an additive shift within the specified bound.
Changes in steps, copying and non-normal populations require separate
evidence. Without a shared origin, a valid link or a defensible bound,
withhold the population comparison.

### Plan a group difference before collecting scores

This planner assumes a known shared origin. It excludes the cost and
uncertainty of estimating a link. When linking, use pilot data to
[compare the two ways of increasing sample sizes](#link-the-two-scoring-panels-with-common-works).

```python
import mfrmpy as mf

plan = mf.plan_group_contrast(
    locations=(.4, 0.), sds=(1., 1.), steps=(.5, .5),
    margin=.1, budget=1000, costs=(2, 2), target_power=.8)
print(plan["sizes"], plan["expected_width"], plan["power"])
print(plan["required"])
```

Supply locations relative to the common severity origin in subtraction
order. Specify the positive integer cost of one complete pair in each
group. The default budget unit is one rating. The design compares two
independent groups with two scores per person. It does not optimize
different tests, selective double scoring or missing scores.

The top-level allocation maximizes the approximate probability of a
correct practical decision within the supplied budget. Its objective
is independent of `target_power`. For the most precise allocation see
`minimum_variance`. This minimizes v₁/n₁ + v₂/n₂, where v is the location
diagonal of the inverse information per person with unknown SD and step.
A rare category can make the two allocations very different. `required`
gives the lowest cost reaching the **approximate** target under the stated
generating parameters. Its `spent` includes both groups. The normal
parallel model with a shared origin is used throughout planning.
At the exact margin, `power` and `required` are undefined.

- `group_eligibility` gives the probability of observing all three
  categories and a disagreement in each group. Inclusion-exclusion uses
  the nine integrated pair probabilities. `eligibility` is their joint
  pass probability and an upper bound on the chance of obtaining an
  interval. Numerical and boundary failures can lower that chance.
- `normal_power` approximates the chance of a correct directional
  decision outside the margin or a correct equivalence decision inside.
  `normal_reject_zero` concerns two-sided rejection of zero. `power` and
  `reject_zero` multiply these two approximations by `eligibility`.
  This treats the normal approximation as applicable among eligible
  samples. Eligibility and the decision can be associated. Neither the
  resulting power nor the proposed sample sizes are guarantees.
- `expected_width` uses twice the normal critical value times the
  planned SE. Recalculate across plausible SDs, steps and locations.

To check a proposal before collecting ratings, supply a positive
`replicates` and an integer `seed`. This optional calculation refits
draws for each plan and checks symmetry. Identical allocations share
the same draws. Review the simulation for each allocation separately.

```python
import mfrmpy as mf

rare = mf.plan_group_contrast(
    locations=(.4, -.4), sds=(1., 1.), steps=(-5., -5.),
    margin=.1, budget=296, replicates=100, seed=73)
for option in (rare, rare["minimum_variance"], rare["required"]):
    check = option["simulation"]
    print(option["sizes"], option["eligibility"], check["return_rate"],
          check["power"], check["power_interval_95"], check["statuses"])
```

Here the original 74 people per group can pass the count checks in
at most about 9% of samples. The proposed plan has 466 per group.
Simulation `power` counts a withheld interval as no decision.
`coverage_if_returned` uses returned intervals only. The Monte Carlo
standard error and exact 95% binomial interval describe simulation
uncertainty under this generating model. Increase the example's small
replication count before relying on a close result. Simulation checks
the proposed allocations without optimizing simulation outcomes.

### Conditional severity with several raters

```python
import pandas as pd
import mfrmpy as mf

ratings = pd.DataFrame([[0, 1, 2], [2, 1, 0], [1, 1, 1], [1, 0, 2],
                        [1, 2, 0], [2, 0, 1], [0, 2, 1]] * 20,
                       columns=["A", "B", "C"]).reset_index()
fit = mf.conditional_rater_contrast(
    ratings, work="index", difference=("A", "B"),
    additional_raters=("C",), rating_max=2)
print(fit["status"], fit["estimate"], fit["lower"], fit["upper"])
```

The contrast is first minus second severity in logits. Positive means
the first rater is stricter. Use independent works, locally independent
scores on the same 0-based scale, and ignorable assignment and retention.
Leave unassigned cells missing. Conditioning on each work total removes
its location. The standalone analyses leave existing JMLE fits unchanged.

**Interval choice.** Methods conditioning on auxiliary totals default to
inclusive exact conditional tails when feasible. For example, 1 versus
6 binary disagreements gives a 95% exact interval containing zero even
though the likelihood-ratio interval excludes it. Read `interval_method`,
`support_size`, `likelihood_ratio_interval` and `zero_decision_changed`
when available. With separation the point is absent and one exact limit
can be infinite. `interval="likelihood_ratio"` requests the previous
asymptotic limits. A profile fit supports only likelihood-ratio intervals.
For auxiliary totals, an exact convolution covers score spans up to 4,096
and two million transitions. Pure direct unit gaps use the binomial law.
If convolution exceeds the budget, `auto` reports `exact_unavailable`
and uses the likelihood ratio. Set `interval="exact"` to require exact
limits and withhold the result on a resource limit.

**Sparse raters.** With binary scores, `method="auto"` conditions on
the auxiliary raters' totals as well. This removes one unknown severity
per auxiliary rater. If C shares m discordant works with A and n with B,
and C scores 1 on t of these, the number x of A–C pairs scored (0,1)
has weight proportional to
`choose(m,x) choose(n,t-x) exp(x*d)` at severity difference d.
Direct pairs contribute separately. Independent bridges can be numerous.
Inspect `informative_blocks`, `direct_pairs` and `contributing_works`.
Auxiliary severities are conditioned out and have no reported point estimates.

With ordinal scores, explicitly choose `method="rater_totals"` for this
strategy. It fixes each unordered score set as well, requires common
category offsets and exchange-symmetric retention, and loses information
from ties. Other blocks use exact enumeration of assignments, separately
after removing A and B from the network. Each enumerated block supports
up to 12 raters including the targets, six ratings per work and a total
score range of 4,096, subject to state and transition limits.
`conditioning_limit` signals that enumeration was too large. No fallback
fits a different model. `fixed_total` means no variation remains for the
target. For exact tail limits, see `paired_rater_interval` where supported.

**Shared category counts.** With ordinal scores and ignorable assignment
and retention, `method="shared_steps"` fixes each work total, each
auxiliary rater total and the pooled counts of the interior categories
in the linked component. These sufficient statistics remove shared
offsets while allowing scores to move between works. The method can
recover a contrast even when `rater_totals` leaves a fixed score.
If retention can depend on the unordered score set within a total,
use the stronger conditioning when justified. An unequal pair alone
does not guarantee usable information. Use a common scale, up to
13 categories, 4,096 works, six ratings per work, ten auxiliary raters
per block, 100,000 patterns per work, 100,000 states and two million
transitions. The result reports `conditioning_limit` on excess cost.

**Fixed rater panels.** Ordinal `auto` and explicit `method="profile"`
use all patterns at the observed work total, including alternatives to
interior ties. The log weight adds category offsets and subtracts each
score times rater severity. Other rater effects are profiled. Their
information must increase with sample size. Many raters each contributing
few informative works can cause severe bias and poor coverage. Check
`check_design(...)["jmle_sparsity"]` for counts of unequal works.
Enumeration allows 100,000 patterns per panel and five million design
entries overall.

Each connected component has its own origin. The second target or a
local reference has severity zero. Check `origin_by_rater` before using
`severities`. Never compare locations with different origins. With one
shared ordinal scale, even disconnected components inform its common
category offsets. To fit different scales, give a pre-specified mapping
such as `step_groups={"A":"west","B":"west","C":"east","D":"east"}`
for the four supplied rater columns. Each scale has zero end offsets.
Inspect `offsets_by_group`. Select just the intended columns to restrict
the analysis to a given panel.

`linked_works` counts informative rows in the target component.
`used_works` also counts rows providing shared scale information.
`excluded_works` and `uninformative_works` distinguish other panels
from rows that add no information under the chosen conditioning.
A shared scale alone cannot connect the targets. The profile can still
estimate a contrast when only nuisance directions are unbounded or
unidentified. Such coordinates are reported as `None`. Inspect
`rank`, `parameters`, `removed_patterns` and `status`. Separation or
rank loss affecting the target withholds the estimate.

### Replay planning with two windows

```python
import mfrmpy as mf

choices = mf.plan_replay(8, within=(.25, .25), across=(.25, .25))
print(choices.head(2))
```

Give the number of independent reference recordings, each presented twice,
and the probabilities of an increase and decrease per binary pair in each
group. The default represents independent fair binary ratings. For each
candidate split, pass the integer `first` and `second` budgets to
`generate_rating_schedule` in that window order. Keep ordinary works in both
windows. The cyclic panel gives abs(first minus panel size) within-window
pairs. Check actual `reference_pairs` with `check_rating_schedule` using
a flag for hearings, including unscored hearings. Count scored pairs
separately. A third presentation or alternating windows needs another model.

Assume a common additive replay effect and a constant window shift. With
k pairs and directional probabilities p and q, the probability that both
directions occur is 1 − (1−p)^k − (1−q)^k + (1−p−q)^k. Multiply the two
groups' probabilities. The approximate window SE uses the sum of reciprocal
expected conditional information values, k p q / (p+q) in each group,
under a square root. These are planning scenarios. Check alternative rates
and spacing effects before choosing an allocation.

### Refit residual PCA on resampled people

```python
import mfrmpy as mf

study = mf.bootstrap_residual_pca(
    mf.load_example(), person="Person", facets=["Rater", "Task", "Criterion"],
    score="Score", rating_min=0, rating_max=5, axes=(1, 2),
    replicates=5, seed=73)
print(study["status"], study["returned"])
print(study["draws"])
```

Use complete observed rows, independent people and one rating per person
and facet combination. The function refits an ordinary unanchored RSM
with JMLE or default MML. Sampling within identical assignment patterns
preserves the observed design. Each sampled person gets a new ID. Check
singleton strata, failed fits and the denominator before interpreting
results. Five replicates only illustrate the call. Increase the count until
Monte Carlo uncertainty is adequate for the decision.

Request consecutive one-based axes. Each successful refit reports the
largest principal angle in degrees and absolute cosines for individually
resolved axes in the same numerical order. A tie crossing the selected
boundary withholds that space. Request the whole tied block instead.
`contributions` gives the diagonal of the orthogonal projector and the
frequency of largest contribution across valid refits, splitting ties.
Rows index facet combinations. A stable subspace can have unstable
individual axes. These exploratory screens do not establish rater bias.
Save the returned tables separately from the fitted project.

## Two raters on the same works

Use `paired_rater_interval` for a prespecified pair when both raters use
the same ordered rubric. The default treats works as independent. For
[repeated works](#repeated-works-by-the-same-person), specify the person
ID in `cluster`. Each row represents one work,
with an ID and integer category scores in separate columns. Keep incomplete
rows. A positive difference means the first rater is stricter.

```python
import pandas as pd
import mfrmpy as mf

ratings = pd.DataFrame({
    "Work": range(1, 13),
    "A": [0, 0, 1, 1, 0, 0, 1, 0, 1, None, None, 2],
    "B": [2, 1, 2, 2, 1, 0, 3, 2, 1, 1, 0, 1],
})
pair = dict(work="Work", difference=("A", "B"), selection="planned")
print(mf.paired_rater_interval(ratings, **pair))
print(mf.paired_rater_interval(ratings, **pair, retention_ratio=3))
```

Ten of 12 works have both scores. Eight pairs differ. Under equal retention
the estimated difference is 1.668 logits, with a 95% interval of
[0.014, 5.286]. The sensitivity interval [−0.706, 6.383] includes zero.

**Choosing a bound.** Imagine the same work with scores 1 and 2. How likely
is the pair to remain in the data when A gives 1 and B gives 2, compared
with the reverse? The default `retention_ratio=1` assumes equal probabilities.
A bound of 3 allows either probability to be up to three times the other
for every pair. It is illustrative. Use information about assignment,
withdrawals or independent audits to justify a bound. The observed percentage
of missing scores cannot determine it. Use zero for an observed category
and `None`, `pd.NA` or `NaN` for an unrecorded rating.

**Scope.** The model assumes additive severity, common steps, higher scores
for better performance, independent rating errors conditional on the work,
and independent retention across works. Within each work the probability
of retaining both scores must be positive for both orientations of any
informative pair. Avoid pooling criteria, repeated works from a person,
fixed omission quotas, or ratings selected through adjudication without
checking these assumptions. For indirect connections with the same rubric,
see [additional raters](#a-comparison-through-other-raters). For other
facets see [assignment support](#which-ratings-support-a-rater-comparison)
and `fit`.
The paired calculation uses no population SD and leaves existing fits unchanged.

**Output.** The result exposes `difference`, `level` (default .95),
`retention_ratio`, `works`, `complete`, `discordant`, `estimate`, `lower`,
`upper` and `status`. The estimate is a conditional maximum likelihood
estimate, available only under equal retention when both directions occur.
Intervals invert inclusive tails of the weighted sign sum conditional on
the unordered scores. They can be conservative. If every unequal pair
favors one direction, `status="unbounded"` has one infinite endpoint.
With no complete pairs or only ties, `no_complete_pairs` or `all_tied`
has no estimate or limits. Unavailable values are `None`. Otherwise the
status is `bounded`. The exact calculation supports a total absolute score
gap up to 4,096. Use a single prespecified contrast and bound when making
a confidence statement.

### Repeated works by the same person

If the same person submits several works, a rater may consistently score
that person lower across tasks. Use a unique work ID for every row and a
second ID for the person. Decide on the independent units from the design.

```python
repeated = ratings.assign(Person=[1,1,2,2,3,3,4,4,5,5,6,6])
result = mf.paired_rater_interval(repeated, **pair, cluster="Person")
print(result)
```

Five of six people contribute at least one unequal pair. The estimate stays
at 1.668 logits. The conservative 95% interval [−0.453, 5.299] includes zero.
The result gives the ID column in `cluster`, the total number of units in
`clusters` and the number with unequal pairs in `informative_clusters`.
Counts of works and pairs still refer to rows. Supply a consistent nonmissing
ID even on incomplete rows.

This option allows dependent directions of disagreement within each person.
People must be independent. Given the person's **entire** set of retained
unordered score pairs and pattern of missing ratings, the odds that A gives
the lower score on a pair with gap d must be exp(d times the severity
difference). The difference must be common across tasks. Clustering cannot
correct selective missingness, rater-by-person differences in severity or
changes in the rubric.

The point solves the same marginal score equation as before. It need not
maximize the joint likelihood. With multiple informative pairs per person
the interval inverts conservative probability bounds and may be wide.
If each person contributes at most one unequal pair the ordinary calculation
applies. The default `method="conditional"` with a cluster ID requires
two raters and `retention_ratio=1`. Omit `cluster` to reproduce the independent
calculation.

### Selective omissions on repeated works

If which rater scores lower can influence whether both ratings remain
available, use the planned roster. Include a row for each planned work,
even if both scores are missing. Enter missing scores as missing values.
Do not drop incomplete pairs before analysis. If the roster is unknown,
this method is unsuitable.

```python
sensitivity = mf.paired_rater_interval(
    repeated, **pair, cluster="Person", method="marginal", retention_ratio=3
)
print(sensitivity)
```

The 95% sensitivity interval is [−1.499, 8.784] logits. This example allows
the probability of keeping a pair to be up to three times as large in
either direction of disagreement. Justify this bound for each planned
work using the recording process or an audit. Here, 3 is illustrative.
Compare bounds using the same roster and method. Even at a bound of 1
this analysis differs from conditioning on the whole missingness pattern.

Use a prespecified roster of independent people. Within a person, both
the directions and omissions may be dependent. For each work, before
omission, the odds of A giving the lower score given its own unordered
scores must be exp(d times the common severity difference). The retention
bound applies to this work averaging over the person's other works.
The calculation averages contributions over all planned works per person,
then combines independent people. It returns limits only, with
`estimate=None`. At zero the test uses the direction of disagreement
and gives equal weight to small and large gaps on a person's works.
It can have very low power even in large samples. An interval containing
zero does not establish agreement. The sensitivity calculation is intended
to check the effect of plausible omissions on a planned comparison.

At 95%, the probability of falsely excluding the true difference is at
most 5% over repeated draws of the **whole roster** under these assumptions.
This does not guarantee 95% coverage among returned intervals alone.
With no unequal pairs the procedure excludes nothing and reports the
usual hold reason. If the two one-sided tests exclude every common
difference, `status="incompatible"` has no endpoints. Check the common
severity assumption and the retention bound. This method requires
`cluster` and cannot use `additional_raters`.

### A comparison through other raters

In the development preview, a requested MML pair with different person
sets reports `PersonOverlap` and `AssignmentAdvice` when the interval is
available. A count of shared people cannot establish that the assigned
groups have similar abilities. Check the roster and how it was assigned.
For a single independent work per person with common steps, the conditional
comparison below can avoid a common ability distribution assumption. Sparse
links may leave one or both limits infinite. Do not treat repeated criteria
on a single work as independent rows.

When A and B score different works, C may provide a link by scoring works
with both. Name the additional rater columns before examining the results.
Omit `additional_raters` to use only the original direct comparison.

```python
import pandas as pd
import mfrmpy as mf

ratings = pd.DataFrame({
    "Work": range(1, 9),
    "A": [0, 0, 1, 2, None, None, None, None],
    "B": [None, None, None, None, 2, 3, 2, 1],
    "C": [1, 2, 2, 1, 1, 1, 1, 2],
})
comparison = mf.paired_rater_interval(
    ratings, work="Work", difference=("A", "B"), additional_raters=["C"],
)
print(comparison)
```

Here the estimated severity of A minus B is 1.584 logits. The 95% interval
[−0.969, 5.866] includes zero. All eight works connect the raters, although
A and B have no directly paired scores.

Use one row per independent work, with the same rating scale, common
steps and constant rater severities. Enter every available score for the
selected raters on that row. A triply scored work contributes once with
all three scores. A row with just one score or identical scores gives no
information about who was stricter. Planned gaps are allowed. Given a
work and its unordered observed scores, the probability of observing
the rater pattern must be unchanged when those scores are reassigned
among its raters. For example, assigning C after A and B disagree can
violate this assumption. The two-rater sensitivity bound does not apply
to joint assignments. Only `retention_ratio=1` is supported here.

The calculation holds the additional raters' score totals fixed. It uses
all selected raters in the connected group, without choosing a path based
on the estimated differences. `complete` and `discordant` still count
direct pairs only. `linked_works` counts works with unequal scores in the
common component. `support_size` counts possible totals for B after
conditioning. Both fields are `None` in direct mode.

- `disconnected` means no chain of works with unequal scores connects
  A to B. Both support counts for the common component are zero.
- `fixed_total` means a connection exists, but fixing the other raters'
  totals leaves only one possible total for B. Neither status supplies
  an estimate or an interval.
- `unbounded` and `bounded` have the same interpretation as for two raters.

#### Why does a connected panel sometimes give no estimate?

Keep just works 1 and 5 from the example above. A and C scored the first,
B and C the second. Keep these assignments fixed and change only C's
second score. The values below are hypothetical.

```python
two = ratings.loc[ratings["Work"].isin([1, 5])].copy()
for score in [2, 3, 1]:
    two.loc[two["Work"] == 5, "C"] = score
    result = mf.paired_rater_interval(
        two, work="Work", difference=("A", "B"), additional_raters=["C"],
    )
    print(score, result.status)
```

| C's score on work 5 | Status | What you can conclude |
|---|---|---|
| 2 | `disconnected` | B and C tied. Only the first work provides an unequal pair. |
| 3 | `fixed_total` | C gave the higher score both times. Keeping C's total fixed leaves no alternative assignment. |
| 1 | `unbounded` | The interval has one infinite endpoint and includes zero. The data do not establish who was stricter. |

For the original eight works, both endpoints are finite and the interval
still includes zero. Check the endpoints before reporting a direction.

For small panels the exact calculation supports up to 12 raters in the
connected group, six observed ratings per informative work and a sum of
within-work score ranges up to 4,096. It stops with a `ValueError` above
100,000 intermediate states or two million transitions. No approximate
interval is substituted.

## Which ratings support a rater comparison?

Use `check_rater_contrast` when you need to trace one comparison through the
observed assignments. If you supplied the ordered pair to `check_design`, reuse its
`comparisons` entry. Use this separate call for [extra readings](#choose-additional-readers-for-one-difference), a planned roster, group
contrast or estimator comparison. Reuse the `data` and `columns` from the [first analysis](#first-analysis)
or [quick start](../README.md#quick-start). This check takes the short
column names `person`, `facets` and `score`. Keep the declared scale when
you take a subset. Here R1 and R2 both scored all 30 writers.

```python
import mfrmpy as mf

support = mf.check_rater_contrast(data, **columns, rater=rater, difference=pair)
print(support["status"], support["overlap"][0]["kind"])
print(support["overlap"][0]["path"])
```

The assignment check eliminates integer incidence rows exactly, including
when one proposed rating would restore a contrast. A long chain can identify
a difference very imprecisely. Structural support alone gives no assurance
of finite estimates or useful precision. In ordinary MML, combinations of
facets can separate the observed scores even if each level has both outcomes.
A finite optimizer endpoint then need not be a finite maximum. Moving points
are withheld. A profile or contrast unchanged along every such direction
can still be displayed without qualifying a confidence interval.

For this unanchored example, `direct` means both raters scored some of
the same writers. For `indirect`, inspect each link through other raters.
With `none` and `common_location_only`, check for missing shared ratings.
A common population assumption alone cannot supply those observations.
The IDs in a path refer to the specified person column. If a writer has
several works, check the work IDs before claiming that both raters saw
the same work.

The first rater minus the second is always expressed in **severity** logits.
A positive contrast means the first rater is stricter. The returned
`contrast_weights` apply to the model coefficients, so they change sign if
`positive_facets` codes the rater coefficient as leniency. The structural
test concerns the location shared by the adjacent logits of an RSM or PCM
with centered steps. Category use, precision and finite parameter estimates
each require separate checks.

For **MML**, read `AssignmentSupport` on each eligible pair or named
contrast in `result.tables("interval")`. The field is blank for level rows.
`observed` means that the specified additive model identifies this
comparison with a separate location per **person ID**. It does not imply
that the readers scored the same performances. `population_dependent` means they do not. For
example, if A always rates shared works on X and B on Y, the difference
can depend on assuming a common population for the singly rated works.
Check how those works were assigned before interpreting the interval.
`unverified` means the calculation exceeded the rank audit limit.
These labels do not assess model fit or interval coverage.

### Distinguish people from performances

For a pair, `work_facets=["Task"]` in an interval request declares one work
per person and task. Use `[]` for one work per person. Include only fitted
facets that identify the work. Omission leaves work counts unknown.
The same setting is available in `check_rater_contrast`. Do not use it for
multiple attempts unless the key actually distinguishes them.
For a declared work key, `allocation="unknown"` holds the MML interval
when the two rated ID sets differ. Set `allocation="ability"` if allocation
depended on proficiency, which also holds the interval. Use
`allocation="independent"` only with documentation of allocation independent of
proficiency and a defensible common population. Equal ID sets cannot establish
this by themselves. Keep the same setting for check, fit and sensitivity.
This is an explicit assumption, not a test. The legacy request without a
work key retains its model-only interpretation. Check `AllocationHold`,
and avoid attributing differences to readers when allocation is unresolved.

`SharedIDs` counts people or declared ID units, `SharedWorks` counts their
shared works, `MatchedWorks` requires a match on all remaining facets,
and `MatchedCells` counts distinct matched combinations. Zero matches
can coexist with additive identification. Inspect `Review` and `Evidence`
even on a saved interval row.

For unweighted ratings on the original integer scale, `MedianScoreGap` is
a sensitivity check in points. Subtract second from first on matched cells,
average within work, average works within ID, then take the median over IDs.
Positive means higher scores. For n independent identically sampled IDs, the
two-sided bounds use order statistics k and n+1−k for the largest k with
twice the Binomial(n, 0.5) lower tail through k−1 at most the error rate.
Ties stay in the data. There are no finite bounds at 95% below six IDs.
This estimates a population median for the matched sample under representative
sampling. It cannot repair selective missingness or replace a logit interval.

With a declared work key the diagnostic groups nonzero matched score
differences by absolute size. It chooses the size with the most within-work
pairs (smaller size breaks ties). Under local independence and additive
common reader effects, conditional on unordered grades and the total count
of positive signs, the positions of those signs are uniform in that group.
`DependenceP` counts assignments with no more within-work opposite-sign
pairs than observed, including ties. A tail at most .05 holds the requested
model interval for review. This is a per-comparison diagnostic. It has low
power in small samples, cannot distinguish dependence from interaction,
and does not verify independence or imply 95% coverage after screening.
It requires prespecified assignments and no reader-specific steps.
If there are no within-work pairs at a common magnitude the check is unavailable.
More than 240 gaps at that size or over 12 per work also require separate review.

For a single remaining rubric facet or a facet called Criterion, inspect
overlapping profiles. The program flags at least 90% exact agreement over
at least two IDs as a descriptive screen. Identical, nonconstant profiles
with the same cells across at least two IDs withhold the requested interval.
Review the scoring sheet. Never delete a criterion based on agreement alone.
If the declared key occurs twice for a reader and all other facets also
match, the interval is held. Identify repeated attempts from the register.
More than 64 levels require separate review. The screen cannot rule out
dependence, or detect every copied column. All model intervals remain
conditional on the response model. With severe dependence rely on the
independent-ID analysis for its own target and reconsider the model.

### Multiple criteria on the same work

Four marks on an essay tell us more about that essay. They still come
from one writer. To check a reader contrast on **directly matched marks**,
use the original long table, including the other readers.

```python
import mfrmpy as mf

data = mf.load_example()
check = mf.check_rater_contrast(
    data, person="Person", facets=["Rater", "Task", "Criterion"],
    score="Score", rating_min=0, rating_max=5, rater="Rater",
    difference=("R1", "R2"), work_facets=["Task"],
    compare_methods="paired",
)
print(check["paired"]["summary"])
```

This example has 240 matched marks on 60 works from 30 writers.
The matched severity estimate is −0.632 logits. Its exploratory 95% interval
is [−0.908, −0.357], width 0.551. R1 tends to give higher scores than R2.
Check on independent material. An interval on matched marks cannot authorize
a withheld model interval or a claim about a reader's competence.

- Use the ID of the independent person across **all** their tasks and occasions.
  `work_facets` identifies an actual performance within that person. Use `[]`
  for one work each. The two readers must score the same cell, including criterion.
  An indirect link or two different works from one person cannot supply a pair.
- With uneven coverage, check the roster first. Supply `selection="planned"`
  only with evidence of score-independent selection and retention.
  Use `allocation="independent"` only for documented independent assignment.
  Resolve missing or unplanned readings on a supplied roster. Keep the full
  roster even when a subset would produce a narrower interval.
- `compare_methods=True` also runs the existing MML and JMLE checks. With
  `work_facets` it includes `paired` and adds reasons to hold a direction.
  `compare_methods="paired"` skips both calibrations. Omitting `compare_methods`
  fits nothing. Existing calibration, model intervals and saved coefficients
  are unchanged. For an old project, run this separate check on its original
  rows and settings. Record the returned summary beside the project.

#### What the ID interval estimates

Positive values mean greater severity of the first reader. For a nonzero
absolute difference d, its marginal probability of the second reader scoring
higher is expit(d × severity difference), given that pair's unordered grades.
This follows by taking the ratio of the two grade assignments under a common
additive rating scale with independent readers given performance and common
steps within the pair. Steps may differ across criteria if both readers
share them. The score equation sums d times (indicator minus probability).
It pools matched marks. Writers with more informative matches contribute
more. It is a different calculation from calibrating all readers together.

The equation remains unbiased at the common difference if this marginal
relation holds for each retained pair. It need not hold conditional on all
the other pairs. Ties contribute zero. For k IDs with unequal marks, remove
each of these IDs in turn, including all tasks and criteria. The standard
error is the square root of (k − 1)/k times the sum of squared deviations of
the deletion estimates from their average. Center the interval at the full
paired estimate and use the 97.5th percentile of t with k − 1 degrees of
freedom. This is a small-sample approximation. Six informative IDs is an
operating minimum, with no assurance of precision or nominal coverage.
The estimate and limits use ordered grade steps, even with nonconsecutive labels.

`paired` includes `estimate`, `se`, `lower`, `upper`, `width`, `informative_ids`,
`deletion_range`, `lost_deletions`, `hold_direction`, `reason` and `use`.
The deletion range describes influence. It is not a confidence interval.
A missing point or limit is `None`. Check the reason before proceeding.
If removing one ID leaves all disagreements in one direction, obtain independent
ratings from more people. Identical profiles, repeated keys, unresolved selection
and assignment concerns also require review. Model holds stay in force.
Reader copying, varying reader effects and score-dependent losses can bias
the paired estimate itself. Neither a quiet diagnostic nor clustering can
rule these out. With a known roster, see the separate
[marginal sensitivity analysis](#selective-omissions-on-repeated-works).
The observed median gap in points answers a different question.

### Check benchmark groups with blind ratings

Can an extra reader help when two readers might share errors? Arrange a
third reader to grade each selected performance without seeing either grade.
Fix the roster first. Use the same rubric, criterion and performance. Keep
one performance and one criterion per person in the reference table.

```python
from mfrmpy.experimental import compare_with_reference

reference = compare_with_reference(
    grades, blind_grades, person="Person", facets=["Rater"], score="Score",
    rater="Rater", difference=("A", "B"), work_facets=[],
    rating_min=0, rating_max=2, selection="planned", allocation="independent",
    primary_reader="C", max_width=0.5,
)
print(reference["summary"])
```

Use `work_facets=[]` only for one work per person. If grades include a task
or criterion, include its column in both tables and in `facets`. Mark actual
tasks in `work_facets`. Match person IDs exactly and use different reader IDs
in the two files. Document planned allocation and check all returns first.
This experimental analysis assumes conditional independence of blind
ratings from both original readers and one another. Separate IDs alone
cannot establish independence.

**Read the first range as a reader comparison.** Positive A minus B severity
means A is stricter. With multiple reference readers specify the
`primary_reader` selected before scoring. If missing, the severity comparison
is withheld and location evidence remains available. Keep this reader fixed
even if someone else returns more grades. The two conditional log odds use that same reader. Both
performance location and the reference reader's constant severity cancel.
The two estimates share people. Their uncertainty is combined by person.
This comparison uses only the selected overlap. It does not depend on the
estimated span or certify transfer to other work.

The exploratory 95% interval assumes a common adjacent-category model,
unit discrimination, common thresholds within each comparison and stable
reader severity. A and B can have correlated errors given performance
as long as those margins still hold. A shift in only one reader's rubric
can bias the result. At least 12 different people and six disagreements in
each comparison with the reference reader are needed. Each
comparison must include disagreements in both directions. One person alone
supporting a direction triggers a direction hold. The procedure uses half
a unit win in each direction on each comparison, an allowance for the largest
observed grade difference per comparison and a smaller t degrees of freedom
when the directions are unbalanced. This is a simulation-checked approximation.

**Check the actual benchmark works separately.** Add an optional `Boundary`
column to the blind table to identify groups defined before scoring. Leave
it out for one group. To check a prespecified maximum within-group span of
0.5 logits, use `max_width=0.5`. Choose a limit for your purpose. A single blind grade per
person may help the reader comparison while leaving the span unresolved.

Under `reference["locations"]`, `positions` gives relative locations
in logits centered on the selected works and `widths` describes each group.
Point estimates are regularized. The limits use separate exact conditional
comparisons and include uncertainty across all linked pairs. No grading
information from A or B enters these location estimates. A missing endpoint
is open. No common point estimate is available for disconnected comparisons.

Read `span` for the largest observed group span. The default uses joint
pairwise limits only. For an additional independent lower limit, supply
`reader_groups=(["C", "D"], ["E", "F"])` and `person_order=planned_ids`.
The first team selects work pairs and the second checks them. Specify every
reader and person exactly once from the plan. The order breaks ties in
selection-team means. Fix it independently of scores. Carry the plan along
when anonymizing IDs. The software cannot verify when the plan was made. Combining
the resulting lower limit with the pairwise limits targets at least 95%
joint confidence under independent ratings. Identical reference columns
trigger review. A narrow observed span cannot establish a population limit.
Never use a fitted span as a hard limit for another study. With an open
upper end, report that the proposed span remains unverified.

### Calibrate threshold spacing locally

**Start with the observed grade gap.** A spacing is the distance in logits
between successive grade transitions. A three-grade scale has one spacing.
The printed grade numbers do not determine it. An underestimated upper limit
can give a misleadingly narrow severity range.

Use `check_rater_contrast` with the same main-sample settings as in the
[next example](#when-task-performance-varies-by-person). Declare planned
selection and independent allocation only when documented. Use a separate
fixed pilot, different people with distinct IDs, the same grade coding and
one complete grade per person from a single reader in the pair. Supply just
the person, reader and grade columns with their original names.

```python
local = {"pilot": pilot_grades}
result = mf.check_rater_contrast(
    main_grades, **settings, compare_methods={"step_spacing": local})
print(result["review"])
```

- **Ordinary random sample.** A mix of ability levels can mask a wide spacing.
  Only lower limits are available unless independent evidence bounds the
  full population span of performance locations (`width` in logits). The
  marginal estimate in `steps` is descriptive. Avoid using the observed score
  range or an estimated SD as a hard bound.
- **Independent benchmarks.** Before grading, form one group per transition
  with a different person for each performance. Add the column `Boundary`,
  numbered 1 through the number of transitions. Set `distance` to lower and
  upper limits on **every** higher-group minus lower-group performance location
  for neighboring groups on a common logit scale. Include uncertainty in placing
  the benchmarks. Group means alone are insufficient. Do not derive locations
  from these grades. All people stay in their original groups.
- **Optional second reader.** Have both readers grade every benchmark once.
  With `width` bounding the largest within-group span, `reader_check` compares
  the two on these benchmarks alone. It needs at least six people in every
  group and sufficient variation. With small groups even a finite range can
  be unstable. Prespecify the intended comparison. Never pick the narrower
  result or pool the two ranges.

For example, with independently supported benchmark locations, replace
`local` above with the following illustrative settings.

```python
local = dict(pilot=benchmark_grades, pilot_reader="A", distance=(3.5, 4.5), width=0.5,
             external=(0.0, 2.0), tolerance=0.5, drift=0.0)
```

Read `result["same_work"]["calibration"]` when the design passes review.
With two readers, designate `pilot_reader` before scoring. Without it the
calibration stays on hold. The dedicated experimental entry point is
`mfrmpy.experimental.compare_with_pilot`. Its result is the same-work
comparison itself. `steps`
reports the middle grade index, relevant counts, limits and a conditional
estimate using the midpoint of the distance bounds when finite. For banks
the counts are eligible grades per group. For a mixed sample they are the
three grade frequencies. A missing endpoint means the data cannot bound it.
`step_spacing` combines simultaneous 99% limits across all spacings, assuming
ordered thresholds. `drift` adds the maximum absolute pilot-to-main spacing
change in logits. Zero assumes stability. If stability cannot be defended,
keep the observed grade gap. The main comparison combines these limits
with an approximate 96% person-level interval to target 95% overall.
This is exploratory and conditional on the stated bounds. Coverage among
returned ranges is not guaranteed.

Prespecify `external` as a band including external uncertainty and
`tolerance` as the largest acceptable discrepancy. `within_tolerance` requires
every possible local and external pairing to agree within tolerance.
`outside_tolerance` indicates separation beyond tolerance for at least one
spacing. `inconclusive` leaves transfer unresolved. The band 0–2 is too wide
to demonstrate agreement within 0.5 even with perfect local information.
Review category order on `check_order`. External limits never shrink the
range. These checks concern spacing only. They cannot validate reader
stability, comparable content or the location bounds themselves.

### When task performance varies by person

Choose a limit on changes in **grade steps** and an acceptable proportion of
people above it before collecting a fixed-size pilot. Each assigned reader
scores both tasks on the same criteria. Keep one scoring design and sample
independent people from the target population. A single reader per person
can suffice if randomized from the pair. Count people once. Missing returns,
score-selected samples and unknown assignment block the check.

```python
import mfrmpy as mf

pilot = mf.load_example()
settings = dict(person="Person", facets=["Rater", "Task", "Criterion"],
    score="Score", rater="Rater", difference=("R1", "R2"), work_facets=["Task"],
    rating_min=0, rating_max=5, selection="planned", allocation="independent")
check = mf.check_rater_contrast(
    pilot, **settings, compare_methods={"max_change": 1, "max_rate": .20})
print(check["review"])
```

For each person, average absolute changes within matching reader and criterion.
The example flags a mean above one step. With two separate one-sided 95%
exact binomial limits, the upper bound at or below 20% supports this operational
tolerance and a lower bound above 20% prompts review. Otherwise the result is
inconclusive. Inspect individual criteria too. Averages can hide local problems.
Even zero exceedances need 14 independent people for this example.
Use one planned look. These results cannot certify parallel tasks or
distinguish differences in performance from noise.

**With shared work**, use `compare_methods={"step_spacing": None}` on the
main sample to describe grades. If independent calibration supports a range
on every adjacent threshold spacing, replace `None` with those limits in logits.
For example, `(0, 2)` assumes ordered thresholds no more than two logits apart.
Never infer those limits from grade labels. Include calibration and transfer
uncertainty when choosing them. For a manual pair, there is no coverage correction for
a misspecified range. Use `result["review"]`. The computed range is in
`result["same_work"]`. A positive score gap and positive severity have opposite
meanings. No point estimate is supplied.

The range uses the two marginal partial-credit distributions with equal
category thresholds within a matched pair and constant reader severity.
It allows shared scoring errors on the same performance and arbitrary
person-by-task shifts. It inverts a person-level t test for the ratio of mean
B minus A to mean intermediate grade count (both readers combined), averaging
matched cells within person. It then uses bounds on that ratio for each
severity difference. This is an approximate, exploratory 95% range, conditional
on the supplied spacing bounds. It requires 3 to 51 categories, at least ten
independent people with double readings and sufficient intermediate grades.
An incompatible middle grade frequency can trigger a hold on three grades.
Passing this check cannot verify the bounds. Never select a method by interval width.

For two tasks, `plan={"difference": ("R1","R2"), "crossover": "spread"}`
in `allocate_double_ratings` assigns one extra reading per person before
adding a second. Keep the whole roster and check actual returns. Reserve the
pilot for design decisions. Do not pool it into an independently planned analysis.

### When readers share errors on one work

Even blind readers can react to the same feature of a performance.
Set aside the paired sign-based logit interval if their errors may be shared.
Clustering cannot remove bias in a point estimate. For one task, see the
[same-work range and observed gap](#when-task-performance-varies-by-person).

With two tasks, compare A on the first with B on the second and A on the
second with B on the first. Match the same person and criterion within
each order. Never relabel two criteria on one essay as separate tasks.

```python
import mfrmpy as mf

data = mf.load_example()
settings = dict(
    person="Person", facets=["Rater", "Task", "Criterion"], score="Score",
    rating_min=0, rating_max=5, rater="Rater", difference=("R1", "R2"),
    work_facets=["Task"], allocation="independent", selection="planned",
    compare_methods="crossover",
)
observed = mf.check_rater_contrast(data, **settings)["crossover"]
print(observed["summary"])
```

Use `allocation="independent"` only for documented independent assignment.
Use `selection="planned"` only for prespecified, score-independent selection
and retention. Supply the full `planned_assignments` by criterion when
available. Resolve missing and extra records before analysis. Keep person
IDs stable across tasks. Prespecify two tasks and retain the assignment log.

`observed_gap` averages A minus B in grade steps, first across criteria
within person and order, then across people within each order, then equally
over the two orders. Both orders must exist. This description includes ties.

Only proceed with evidence for stable performance apart from a fixed task
shift, common category steps within each criterion across readers and tasks,
one additive severity difference and independent errors between performances
conditional on the person. For the synthetic example, assume these conditions.

```python
result = mf.check_rater_contrast(data, **settings, parallel_tasks=True)
print(result["crossover"]["summary"])
```

The exploratory severity estimate is −0.619 logits with limits [−0.864, −0.374].
Positive severity corresponds to lower marks. The original fitted model
and any holds stay unchanged. Task-specific strengths, different rubric
steps, feedback and carryover can undermine this estimate. A narrow interval
cannot establish comparability. Leave `parallel_tasks` off if unsure.

#### Plan two task orders before assigning readers

Give `allocate_double_ratings` a table of unique work IDs, `Unit` and `Task`,
one work per person per task and no reader or score column. Use
`plan={"difference": ("A", "B"), "crossover": True}`. Both readers must be
eligible for every work. Use the complete returned `roster` to schedule
the two randomized orders. `n` is the budget after one reading per work.
Each pair of extras completes both tasks for another person, balancing
the two orders. An odd extra stays unused. Keep the seed. Do not change
primary assignments after seeing marks.

`audit_double_ratings` checks a one-grade-per-reading log against the
unchanged plan. For multiple criteria expand the roster to one row
per criterion in `planned_assignments` when checking the contrast.
Two task orders can be informative even without shared work. This
does not supply the same-work examples needed for training.

#### Why use both task orders?

In each order the log odds of B giving the higher mark given the
unordered grades equal the grade distance times the sum of the
severity contrast and a signed task term. The task term reverses sign.
Average the two coefficients equally to remove it. `tasks` gives the
task order. `estimates` gives coefficients with A on each task in turn.
`matched_cells` and `informative_ids` give the counts for each order.

For each order let g be a person's summed score contribution, h their
information and H the total information. Use g/(H − h) as a linearized
change for deleting that person. Average the changes across orders
within person, counting an absent contribution as zero. Take the
square root of the sum of squared averages for the standard error.
This retains covariance between orders. The t multiplier uses one
fewer degree of freedom than the smaller informative person count.
Six people per order is an operating minimum. Separation after
deleting one person or zero variation prevents limits. Independent
people are required. Use the interval for exploration only.

### Compare assignments and estimators

A link can exist even when the first rater mostly scores beginners and the
second mostly scores advanced writers. MML can then attribute a difference
in ability to severity. For eligible MML comparisons, `DifferentPersons=True`
flags unequal sets of scored IDs among levels with nonzero weights. The
column is omitted if all eligible comparisons use the same people. The
flag alone does not establish an imbalance. Check the original allocation,
including task assignments and missing work, even when the sets coincide.

Reuse the [quick start](../README.md#quick-start) variables. Here both
raters scored the same 30 writers. The two fits use the same ratings.

```python
review = mf.check_rater_contrast(
    data, **columns, rater=rater, difference=pair, work_facets=["Task"], compare_methods=True,
)
print(review["assignment"][0])
comparison = review["sensitivity"]
print(comparison["estimates"].to_string(index=False))
print(comparison["mml_minus_jmle"], comparison["zero_inclusion_changed"])
print(review["review"])
print(comparison["direction"], comparison["hold_direction"])
```

For R1 minus R2 the estimates are about −0.614 logits (MML) and −0.633
(JMLE). Both exploratory intervals exclude zero. The difference between
estimates is about +0.020 logits. `zero_inclusion_changed` is `False`.

`zero_inclusion_changed=False` also occurs with intervals on opposite
sides of zero. Check `direction` and `review_reasons`. Estimates
within 1e-10 logits of zero have no usable sign. This numerical tolerance
does not define a practically meaningful difference. Hold directional
conclusions when signs reverse, zero inclusion differs, evidence is incomplete, direct support
depends on one ID, or profiles need review. Seek blind ratings of works
from other IDs. Agreement alone cannot validate the assignment mechanism.

To see an **indirect** link, keep two ratings per writer, task and
criterion in the same example. R1 and R4 now score different writers.
R2 links them by scoring writers from both sets.

```python
first = data["Person"].isin(data["Person"].unique()[:15])
keep = (first & data["Rater"].isin(["R1", "R2"])) | (
    ~first & data["Rater"].isin(["R2", "R4"])
)
linked = mf.check_rater_contrast(
    data.loc[keep], **columns, rater="Rater", difference=("R4", "R1"),
)
print(linked["overlap"][0]["kind"])
print(linked["assignment"][0])
```

The two raters have zero writers in common. R2 scores all 30 writers,
so removing one writer cannot break the link. Removing every writer
on either side would break it. The minimum is 15. The check does not
fit a model unless you request a comparison of methods.

- `shared_persons` counts IDs scored by both raters. `min_link_persons` is
  the fewest IDs whose removal cuts **all** paths between them. It is zero
  for disconnected raters. Two separate paths, each relying on a different
  single writer, give two. Repeated ratings of a writer count once. Inspect
  `overlap` for an example path and `status` for the full design check.
  The count measures connectivity only. It supplies no threshold for precision
  or for the influence of a population assumption. Group checks return one
  assignment summary per requested group in order.
- With a separate placement score collected before allocation, pass
  `assignment_score="Placement"`. Each retained row must have a finite
  value, constant within each person. `first_mean`, `second_mean` and
  `mean_difference` give unweighted means and their first-minus-second
  difference in **placement score units**. A missing side has no mean.
  Do not use the outcome being analyzed. Similar means can hide different
  distributions. The score never enters either fit.
- Only `compare_methods=True` starts both model fits. Supply both rubric endpoints
  and an unanchored additive RSM pair with default coding. Unless the status
  is `observed`, both comparisons are withheld without fitting. Otherwise
  estimated-SD MML with adaptive quadrature and fixed-person JMLE each
  request a 95% interval. Read `Status`, `Reason` and `CIUse` for each row.
  The signed estimate gap in logits and the change in zero inclusion are
  available only if both intervals are returned. Check for instability even
  if both intervals include zero. The gap can also reflect sparse-person
  bias in JMLE. Agreement cannot establish valid coverage, rule out assignment
  bias or justify choosing whichever interval excludes zero.

### Check a fit after relabelling readers

Keep the same people, rating rows, anchors, model, tolerance and ordered
contrast. Map both names in `difference`, keeping the first reader first.
Compare the interval status, estimate and SE before rounding. Swapping
the two readers reverses the sign. Changing their names should leave the
meaning and orientation intact.

For JMLE in RSM and PCM, the search uses an orthonormal basis for each
sum-constrained location block and both interaction margins. If the last
level equals the negative sum of the other levels, the original search
stretched the mean direction of those coordinates. Scaling this direction
by the inverse square root of the number of levels removes that stretch.
For a group anchor the starting values divide the remaining target total
equally among free members. Stored parameters retain the original
coordinates. Floating-point rounding, stopping criteria and weak links
can still matter. Check precision before interpreting a change near zero.

`RelativeTolerance` records the requested tolerance. `JMLEObjectiveTolerance`
shows the effective relative objective stop, capped at `1e-13` in this
search. The iteration budget and independent point and interval checks
still apply. A later `diagnose()` uses the retained fit.

For MML the facet and step SE calculation now uses the exact coefficients
of each linear constraint. If the population SD is estimated, the
covariance audit includes log SD. A reader difference also needs the
covariance between the two reader estimates. Request the difference
directly instead of combining two level SEs. After an upgrade,
[recheck stored fixed-SD intervals](#recheck-a-saved-fixed-sd-interval)
at the original estimates. A joint interaction fit requires a new fit.

In a balanced binary example with predicted probability one half, each
standardized squared residual equals one. Infit and Outfit both equal
one, but their fourth-moment degrees of freedom are undefined. Read
`FitReason` when ZSTD is blank. A constant squared residual cannot
distinguish good and poor fit.

### Which JMLE contrasts can be reported?

`print(result)` shows the first three requested comparisons in order, with
their scale, direction, estimate and interval where available. A fixed value
or a reason for withholding an interval appears where appropriate. A count
points to any additional comparisons, including holds or numerical notices.
Use `result.tables("intervals")` for the full set and the interpretation notes.

Pass `interval_requests` to `fit()` for an unpenalized additive
RSM or PCM. To add the same request to a saved fit, use `diagnose()`.

```python
pair = {"facet": "Rater", "difference": ["C", "B"]}
result = fitted.diagnose(outputs=[], interval_requests=[pair])
print(result)
print(result.tables(kind="intervals")[-1][1].to_string(index=False))
```

For JMLE this gives C minus B. For MML with fixed or estimated population
SD it also requests the individual levels. In MML you can omit the pair
to request levels alone. A pair subtracts fitted coefficients. With the
default coding a positive rater difference means C is stricter. With
`positive_facets=["Rater"]` it means C is more lenient. To specify weights
on **severity** regardless of coding, use `contrasts` in place of `difference`.

Here A and B form one panel, C and D the other. Work e links the two panels.
The only shared rating pair on e is B = 1 and C = 0.

```python
import pandas as pd
import mfrmpy

ratings = pd.DataFrame({
    "Work": list("aabbccddee"),
    "Rater": list("ABABCDCDBC"),
    "Score": [1, 0, 0, 1, 1, 0, 0, 1, 1, 0],
})
targets = {
    "Between panels": {"C": 1, "B": -1},
    "Within panel": {"A": 1, "B": -1},
    "Panel means": {"C": .5, "D": .5, "A": -.5, "B": -.5},
}

def compare(rows):
    fit = mfrmpy.fit(rows, person="Work", facets=["Rater"], score="Score",
                     method="JMLE", model="RSM", rating_min=0, rating_max=1,
                     reltol=1e-11)
    return fit.diagnose(outputs=[], interval_requests=[dict(facet="Rater", contrasts=targets)]
    )

linked = compare(ratings)
split = compare(ratings.iloc[:8])
for analysis in (linked, split):
    table = analysis.tables(kind="intervals")[0][1]
    print(table[["Target", "Estimate", "SE", "Status"]])
```

In the linked example the between-panel targets have no finite estimate
(`no_finite_contrast_mle`). Separation leaves A minus B unchanged, but
its uncertainty is unverified (`contrast_invariant_covariance_unverified`).
All three estimates and intervals are withheld. In the split example
the panels have no common work. The two between-panel targets are
`unidentified_contrast`. A minus B is 0 with SE 2 (`provided`).
A third case keeps both ratings on e and changes them to two maximum
scores. The assignment graph is connected. For JMLE, the ability of e
can increase indefinitely whatever the difference between B and C.

```python
perfect = ratings.copy()
perfect.loc[perfect.Work.eq("e"), "Score"] = 1
check = mfrmpy.check_design(
    perfect, person="Work", facets=["Rater"], score="Score",
    rating_min=0, rating_max=1,
)
print(check["summary"])
print(check["jmle_calibration"])
print(compare(perfect))
```

Here `connectivity_ok` is true and the assignment `nullity` is 0.
All 10 ratings remain in the data. The additional JMLE check finds 8
informative ratings and one unidentified direction. The general intervals
and common-scale rankings are withheld. Locations that can move without
worsening the likelihood are blank, even when the affected rater used
both categories. The numerical fit is retained for audit. A minus B remains estimable with
SE 2. Keep all observed ratings in a real analysis.

Changing the location origin with `noncenter_facet="Rater"` gives the
same calibration rank and A minus B result in this example. The individual
rater locations can still diverge, so their intervals remain withheld.
Fixed values and group means can constrain the scale. The check retains
these constraints. Reopen older projects to recheck requested differences
without refitting.

With both rubric endpoints supplied, `check_design()` checks the
[JMLE calibration rank](analysis_scope.md#estimation-and-standard-errors)
after a full-rank assignment check. `jmle_calibration` records
`omitted_persons`, `ratings` and `nullity`. It is `None` when the check
does not apply or cannot start. A missing nullity within that record
means the additional rank check exceeded its computational limit.
A positive nullity sets `ok=False` and `status="jmle_calibration_rank_deficient"`.
This warning is specific to JMLE, including `method="FACETS"`. MML requires
its own checks. A zero nullity alone does not establish a finite estimate.

Supply a nonempty mapping of contrast names to finite, nonzero sets of
weights that sum to zero. Use fitted level labels as strings. Weights
apply to severity in logits even when positive facet coefficients represent
leniency. An imposed difference (`fixed_by_design`) has a value and no
sampling interval. A provided interval uses the joint information, including
the estimated steps, and is for screening only. Check `Reason` on held rows.
When you request a JMLE interval in `fit()`, the default `reltol` is
`1e-11`. Fitting without that request retains `1e-6`. Adding a request in
`diagnose()` uses the existing fit without changing its precision.
For an identified, unpenalized RSM or PCM with a finite JMLE calibration,
`JMLEPointCheck` in `summary()` records a separate check on the point fit.
After a successful optimizer stop the score and joint information must imply
a squared Newton decrement at most 0.0001 and a maximum absolute correction
at most 0.001 on the expanded location and cumulative-step scales.
These numerical safeguards are implementation choices. They do not establish
coverage or remove incidental-parameter bias. If needed, the fit retries
within `maxit` using a tolerance at most 1e-13. The summary records the
initial iteration count as `JMLERefinedAfterIterations`. An unresolved
check prevents reporting. Older successful fits are checked on their retained
parameters without refitting. The separate interval check still uses a
squared decrement limit of 0.000001.

For `stationarity_unverified`, check `RelativeTolerance` in `summary()`.
If it exceeds `1e-11`, try a separate fit on the original data with
`reltol=1e-11`. If the check still fails, withhold the comparison.
A stricter tolerance cannot correct bias from estimating many abilities
with few ratings each. In [four simulated designs with four ratings per
person](analysis_scope.md#specified-structural-intervals), only 64.8% to
92.2% of returned JMLE 95% intervals covered the true difference at
`reltol=1e-10`.
See [estimation and standard errors](analysis_scope.md#estimation-and-standard-errors).

`diagnose()` copies the analysis and retains distinct requests. Repeating
an identical request replaces that entry. Use `level=.90` in a request to
change the default .95. Saving the copy retains the names, weights and level.
Reports use the saved ratings and coefficients without refitting. Use
`kind="intervals"` with `analysis.tables()`, `analysis.export(..., format="csv")`
or `analysis.report()`.
The HTML report also includes the comparisons. The general measures table
keeps its calibration-wide restrictions.

#### Plot the requested comparison

```python
figure = result.plot("interval", index=0)
result.export("comparison.pdf", format="pdf", kind="interval")
```

For a 6.5-inch manuscript column, use `figure.set_figwidth(6.5)` before
`figure.savefig("comparison.pdf")`. The estimate and interval heading spans
two lines. Check the final size when labels or numerical warnings are long.

A request for A minus B draws just that difference. Read the point and
its interval on the same row. A positive coefficient difference favors
lower scores for A under default coding and higher scores for A when that
facet is in `positive_facets`, holding other model terms constant. Named
severity contrasts retain their direction under either coding. A fixed
value has a diamond and no bar. A withheld interval has a reason in place
of the bar. For a category hold, the note can identify an unobserved score
and the affected level using retained observations with positive weight.
For example, if each rater has separate PCM steps, a missing endpoint for
a third rater can affect the calibration of the requested pair. The original
reason codes remain in the interval table.

If you reuse a severity contrast name on the same facet with different
weights, the printed analysis and interval plots distinguish the definitions.
For example, `Gap (B − A)` and `Gap (A − B)` compare the same raters in
opposite directions. Other contrasts show the weights beside the name.
The table and CSV retain the original `Target` and its separate `Weights`.

When every interval is withheld, **Requested level** identifies the
request. A label of 90% does not imply that a 90% interval exists.
For example, the same unlinked pair can have separate 90% and 95%
requests. Match the figure to `result.tables("intervals")[index]`.
Read `Target` in subtraction order and `IntervalLevel` as a fraction.
Check `CIEligible` on the specific row. In the CSV manifest, a true
value means at least one row in that table has an interval.

If a fixed-SD MML check is unavailable, a pair request retains one
withheld row and a whole-facet request lists each fitted level. These
rows carry the request and reason without numerical estimates or limits.
An anchored fit can estimate the population mean even without predictor
terms. This check requires a fixed mean and unanchored facets.
Reopening a saved analysis displays the original request without refitting.

The short numerical caution stays beside the affected estimate
even when the caption is separate. For details see
[intervals near zero](#when-a-contrast-interval-nearly-touches-zero).

Use `result.plot("interval", view="levels")` on an MML pair request to
include its individual coefficients. Read the row marked `(difference)`
for the comparison. Its interval uses the covariance of the two estimates.
Overlap between the individual intervals cannot answer the same question.
A request for levels alone shows every level. A named request shows all
its contrasts. For multiple requests, match the zero-based integer
`index` to the position in `result.tables("intervals")`. For instance,
`index=1` selects the second request. Negative indices, Boolean values
and the unrelated `facet` and `level` selectors raise `ValueError`.
The same options work in
`plots=[dict(kind="interval", index=0, view="levels")]` for HTML or vector
export. Numeric tables keep all rows regardless of the plotted view.

### How can I review all raters?

For a large panel, start with the measures table. Filter its `Facet`
column to your rater facet. A profile may show only a subset of the
raters. A comparison between two prespecified raters answers a separate
question and uses the covariance of their estimates.

For a profile of the baseline fit, use `result.plot("rater_severity")`
with the measures output available. Match each label to the same facet
and level in `result.tables("measures")`. A diamond marked `(fixed)` is a
constraint. An open circle marked `(point only)` shows an estimate without
a screening interval. A filled circle with a bar shows an estimate with
its screening interval. Check the horizontal axis for the direction and
the table for levels omitted from the profile.

### Does the rater difference change between two schools?

Both assignments below have six works, eight ratings and four ratings per
rater. The question is whether (R1 − R2) at school A minus (R1 − R2) at
school B can be distinguished from differences in the quality of the works.

```python
import pandas as pd
import mfrmpy

def school_comparison(assignments):
    rows = [(school, work, rater) for (school, work), raters in
            zip([("A", "a1"), ("A", "a2"), ("A", "a3"),
                 ("B", "b1"), ("B", "b2"), ("B", "b3")], assignments)
            for rater in raters]
    data = pd.DataFrame(rows, columns=["School", "Work", "Rater"])
    data["Score"] = [0, 1] * 4
    return mfrmpy.check_rater_contrast(
        data, person="Work", facets=["Rater", "School"], score="Score",
        rater="Rater", difference=("R1", "R2"), group="School", group_difference=("A", "B"),
    )

both, r1, r2 = ("R1", "R2"), ("R1",), ("R2",)
for assignment in [(both, r1, r2, both, r1, r2), (both, both, r1, r1, r2, r2)]:
    result = school_comparison(assignment)
    print(result["status"], [g["kind"] for g in result["overlap"]])
# observed              ['direct', 'direct']
# common_location_only  ['direct', 'none']
```

The second assignment leaves both B-school raters free to explain the score
difference through the quality of their assigned works. The group argument
adds a rater-by-group interaction. Its coefficient raises the coded score,
so the weights for interaction cells (R1,A), (R2,A), (R1,B), (R2,B) are
(−1, +1, +1, −1) for this severity contrast. These are design results for a
prespecified comparison. The function fits no interaction and tests no DFF null hypothesis.

| `status` | How to read it |
|---|---|
| `observed` | The contrast is a linear combination of observed design rows while each person or work has its own location. |
| `anchor_dependent` | Observations and the supplied fixed-level or group-mean constraints together identify the contrast. Inspect the assumed calibration values. |
| `fixed_by_anchors` | The constraints already fix the contrast before seeing the ratings. `observation_estimable` separately records whether the assignments could support it without the anchors. |
| `common_location_only` | The free-person check fails. A second, unanchored calculation imposing a common person location removes the structural ambiguity. A population model would need its own distributional and numerical checks. |
| `unsupported` | The observed allocation, any supplied anchor constraints with free person locations, and the separate common-location calculation each leave the contrast unresolved. For example, one task per rater can confound task difficulty with severity. |
| `audit_size_limit` | The reduced calculation still exceeds five million matrix entries after person elimination and duplicate-row removal. Estimability is unknown. The overlap paths are still available. |

The check treats retained rows as unit-weight ratings. When preparing data
for a weighted analysis, pass only the ratings that enter that analysis.
For example, remove a zero-weight row that the estimator would exclude.
`observed` describes structural support with free work locations. CML also
depends on the possible response patterns at each observed total. A work
with all minimum or all maximum scores has only one such pattern and
contributes no conditional information, even if two raters scored it.

When both rubric endpoints are supplied, inspect `comparison["score_support"]`.
`category_counts` counts retained ratings by score and `by_rater` counts them
by rater and, if specified, group. Unlisted categories have zero ratings.
Replicate ratings count separately in these distributions.
`works_at_minimum` and `works_at_maximum` use all retained ratings for each
work ID, including across groups for a shared work location.
`observation_estimable_without_endpoint_works` checks the contrast's
assignment support after dropping all such works, with no anchors.
This check uses all remaining assignments, including alternate paths.
It is a CML design diagnostic. Finite estimates, category-step support
within each calibration scope, and interval accuracy require their own checks.

`overlap` reports one shortest path per requested group (or one for the entire
additive design), with **all** shared person IDs on each link. Paths describe
assignments. Other facets in the rank calculation can still confound the rater
difference. Set `person` to a unique performance or recording ID to trace
rescoring of the same work. For comparisons by `group`, each work ID must
belong to one group by default. Apply that rule across both ratings and the
planned roster. If schools each use numbers such as `1` for different works,
use globally unique IDs such as `A:1` and `B:1` in both tables. When the same
recording is intentionally scored under different groups or conditions, pass
`shared_work_locations=True` to give each repeated ID one shared location.
The result records this setting. The reported paths still describe each
group's own assignments.

Missing scores and incomplete assignments contribute no links. Replicate
ratings of one work contribute one assignment to the rank calculation. The
design check also accepts a single observed score category. Supply both rubric
endpoints to check that every retained score is in range.

Supply `anchors`, `group_anchors`, `noncenter_facet` and `positive_facets`
using the same conventions as `fit`. Interaction rows and columns have zero
margins under those constraints. The check treats external anchor values as exact.
`estimable_with_anchors` is `None` when no anchors are supplied or the rank
calculation is size-limited. Use the original ratings to run this preflight
independently of a fitted or archived analysis.

### Choose additional readers for one difference

**0.5.0.dev41.** To compare A and B, first try having them independently
read each other's work. If their schedules prevent that, a third reader
can link them. Check outstanding logs before asking for new ratings.

```python
import pandas as pd
import mfrmpy as mf

ratings = pd.DataFrame({
    "Student": ["01", "02", "03", "04", "05", "06"],
    "Task": ["X", "Y", "X", "Y", "X", "Y"],
    "Reader": ["A", "A", "B", "B", "C", "C"],
    "Score": [1, 2, 2, 3, 1, 3],
})
columns = dict(person="Student", facets=["Reader", "Task"], score="Score",
               rater="Reader", difference=("A", "B"))
check = mf.check_rater_contrast(ratings, **columns, additional=4)
plan = check["additional"]
print(plan["summary"])
print(plan["assignments"])
```

Here B reads 01 on X and 02 on Y. A reads 03 on X and 04 on Y.
The assignment table contains identifiers only. Keep it private.
Randomize presentation order independently. Do not show earlier scores
or reader identities to the new readers. The existing `check["status"]`
describes only the returns so far. Once the ratings arrive, append them
to the original data and check again without `additional`. Do not enter
planned cells as observations. A link can disappear if a rating is missing.

Only C is available in this alternative. Both links need a reading.

```python
request = dict(n=2, capacity={"C": 2}, seed=42)
relay = mf.check_rater_contrast(ratings, **columns, additional=request)["additional"]
print(relay["assignments"])
print(relay["fragile"])  # True
```

One reading costs one unit. A work is identified by the person and every
selected facet except the reader. Use one row per work and reader.
For repeated attempts include an attempt ID. For a whole rubric scored in
one sitting, plan on one common criterion per work. Do not count its
separate grades as independent performances. Each person gets at most
one new reading in a plan. The plan addresses one unanchored severity
difference with the default orientation. It does not optimize group
interactions, other pairs or predictions for new people.

- `n` is a ceiling. Without a `capacity` map all observed readers are
  available. A map gives **additional** limits by reader label (strings).
  Omitted readers in the map cannot take more work. Use `eligible` with
  a DataFrame of permitted person, task and reader combinations for
  conflicts of interest or unavailable scripts. Use the original ID types.
  Recorded cells and all cells in `planned_assignments` are unavailable.
  Reconcile missing rows or provide the roster or explicit eligibility.
- Default weights are equal. Only if justified, `information="PilotInfo"`
  names a column of positive relative precision weights, constant within
  each work, from independent evidence available before scoring. An example
  is a predicted grade variance under a common rating-scale model at a
  prespecified location. Never use first grades, agreement or fitted
  residuals from this sample. Incorrect weights can decrease precision.
  The software cannot verify their independence. `seed` (default 0)
  resolves ties and does not provide sampling probabilities.
- `before` and `after` are design indices for the same data and weights.
  Larger is better. The index is the minimum weighted sum of squares
  of reader locations about each work's reader mean when A minus B is
  fixed at one. Weights are scaled to a maximum of one. A direct pair of
  unit weight contributes 0.5. Two unit pairs linked only through C
  give 0.25. Zero indicates no same-work path. This working approximation
  is neither an estimated standard error nor a coverage guarantee.
- Among equal maxima the search prefers fewer readings, then higher
  `worst_one_missing` (remove any one new reading), then spreads work
  across facet combinations and readers. `fragile` means a single missing
  return can disconnect the pair. `search="exhaustive"` checks all sets
  within the constraints. `"bounded"` keeps up to 64 partial plans per
  size once a size exceeds 60,000 possible sets. It can miss an improvement.
  The panel limit is 64 readers. Use the eligible roster to narrow a large
  search. Review `status` if no assignments are proposed. A selection
  hold still applies to the original data.
- Scores determine which records exist but do not rank work. This design
  can yield more finite estimates without reducing their conditional error.
  Use [same-work comparisons](#two-raters-on-the-same-works) only under
  their sampling and rating assumptions. Check for score-dependent missingness,
  changes across tasks and dependence. The plan does not establish symmetric
  retention. Do not keep adding readings until an interval excludes zero.

### Compare planned and observed scoring

Pass a long-form `planned_assignments` table with the work ID and all facets
used in the contrast. For example, both schools planned to double-score one
work. School B has one missing score. Use the original group and rater columns.

```python
import pandas as pd
import mfrmpy

roster = pd.DataFrame(
    [("a1", "A", "R1"), ("a1", "A", "R2"), ("b1", "B", "R1"),
     ("b1", "B", "R2"), ("b2", "B", "R2")],
    columns=["Work", "School", "Rater"],
)
scored = roster.assign(Score=[3, 4, 2, None, 4])
review = mfrmpy.check_rater_contrast(
    scored, person="Work", facets=["School", "Rater"], score="Score",
    rater="Rater", difference=("R1", "R2"), group="School", group_difference=("B", "A"),
    planned_assignments=roster,
)
print(review["status"])  # common_location_only
print(review["plan"]["planned_observation_estimable"])  # True
print(review["plan"]["missing"])
# [{'assignment': {'Work': 'b1', 'School': 'B', 'Rater': 'R2'}, 'restores_contrast': True}]
```

The roster comparison counts unique work-by-facet cells. A blank or absent
score for a planned cell counts as missing. A scored cell absent from the
roster is listed as unplanned and remains in the observed design. Directly
shared works are counted once per group, even when both raters scored several
tasks on the same work. The structural calculation includes all supplied
facets and can detect confounding that these counts cannot show. For example,
in school A, X rates task i and Y rates task j on the same work. In school B,
both rate task i on a second work. With only those four ratings, the task
difference is inseparable from the change in X versus Y across schools.
Having Y also rate task i on the first work resolves that ambiguity.

`planned_observation_estimable` checks the proposed roster by itself.
`completed_observation_estimable` checks the observed design plus all its
missing planned cells. Both checks concern structural support from the
assignments without anchors. If observed support is absent,
`restores_contrast` shows whether a particular missing cell would suffice
on its own. Several missing cells may be needed together. `None` means the
single-cell check was unnecessary or unavailable, including when the observed
design already supports the contrast or the rank check exceeds its size limit.
These checks use cell identities and leave the observed status unchanged.

An observed comparison can still be biased when missing ratings depend on the
scores that would have been assigned. In a five-category DFF simulation,
assignments supported the comparison under both random omissions and low-score
omissions. With the same number of missing ratings, low-score omissions produced
more false positives under both fixed-SD MML and CML. When interpreting a
comparison with missing scores, check the retained assignment history and any
rules for which performances receive a second rating.
[Score-dependent omissions in the DFF simulation](https://github.com/Ryuya-dot-com/mfrmpy/blob/ebe355c1476e5de94a41cc0de9f5a55ac04c56d3/validation/m5a_group_dff.md#得点に依存する欠測の反復検証)

## Can the plan separate between- and within-prompt differences?

Use `mfrmpy.explanatory.check_prompt_contrast` when a work has one numeric
feature, such as a prespecified text or audio embedding score. Consider
whether A becomes stricter relative to B as the **prompt mean** increases
or as a **work departs from its prompt mean**. Each question may depend
on different shared ratings. A shared prompt means that the raters covered
the same prompt, potentially on different works. A direct link requires
the same work. A common offset in the feature must leave the two slope
questions unchanged. The check subtracts the origin before scaling and
uses that same scale to convert the fitted slopes back to feature units.
If the two columns are proportional on the shared works, both separate
changes are withheld. Choose units that retain differences at input precision.

```python
import pandas as pd
from mfrmpy.explanatory import check_prompt_contrast

rows = []
for prompt, mean, readers in [
    ("P0", -1, "AB"), ("P1", -1, "B"),
    ("P2",  1, "AB"), ("P3",  1, "A"),
]:
    for reader in readers:
        for deviation in (-1, 1):
            work = f"{prompt}/{reader}/{deviation}"
            for rater in (reader, "C"):
                rows.append((prompt, work, rater, mean, mean + deviation))

plan = pd.DataFrame(rows, columns=["Prompt", "Work", "Rater", "M", "X"])
check = check_prompt_contrast(
    plan, work="Work", prompt="Prompt", rater="Rater",
    feature="X", prompt_mean="M", difference=("A", "B"),
)
print(check["contrasts"][["target", "common_prompts", "critical_prompts",
                          "all_deletions_supported"]])
print(check["links"])
```

A and B share no works. Each shares six with C. Both cover P0 and P2.
Deleting either of these prompts loses the between-prompt contrast.
The within-prompt contrast survives every single deletion. To compare
assignment plans, run the check on each plan with the same feature and
mean definitions.

Supply one row per assignment and a unique ID for each work across all
prompts. Repeat the same feature on all rows of a work. The optional
`prompt_mean` column supplies a fixed value per prompt. If omitted,
each distinct planned work contributes once to its prompt mean, even
with one rater, missing scores or ties. Use training-only or independent
means when assessing new works. Keep the source and size of an external
reference sample with the analysis.

For feature $X$ and prompt mean $M$, the design assumes a severity
$a_r + b_r M + c_r (X-M)$ for rater $r$. The targets are the differences
$b_A-b_B$ (`between`) and $c_A-c_B$ (`within`). Positive slopes of the
difference mean that A becomes relatively stricter. Same-work pair
differences eliminate work locations. The diagnostic checks whether each
target belongs to the row space of these differences, first on the whole
plan and then after omitting each prompt with the remaining means fixed.

With `score="Mark"`, keep planned rows and supply integer ratings on
one rubric, leaving missing marks empty. The additional `discordant`
scope uses only pairs with two observed unequal ratings. A work with
three or more raters can contribute several links. Their counts overlap.

| Result | Interpretation |
|---|---|
| `prompts` | Feature means, distinct works, assignments of the first and second raters, works shared directly and works with two or more assignments. With scores, also count works with at least two marks and those with differing marks. |
| `links` | Distinct works and prompts per linked rater pair for each scope. Inspect the intermediate raters when the target pair connects indirectly. |
| `contrasts` | One row per scope and target. `common_prompts` counts prompts where each target rater contributes to at least one qualifying pair. `critical_prompts` lists deletions that destroy an initially estimable contrast. |
| `deletions` | Individual checks and remaining overlap by omitted prompt, scope and target. |

`status` distinguishes `no_comparisons`, `disconnected`, `not_estimable`
and `not_evaluated` (the reduced design exceeds the rank check's size limit).
If sample means happen to vary despite no shared prompts, a between-prompt
slope can be numerically estimable. The check flags `no_common_prompt`
in this case. `all_deletions_supported` requires `supported` on the full
design and every deletion. An empty list of critical prompts alone is
insufficient.

This diagnostic treats the supplied features and means as fixed. It
cannot verify latent prompt types, independence, finite estimates,
interval coverage or transfer to new prompts. It fits no model and
sets no minimum overlap threshold.

### Can a paired comparison have a finite solution?

After scoring, use `check_prompt_separation()` to see whether an
unpenalized conditional fit can have a finite solution. Use the same
score codes, independent works and at most two planned raters per work.
The default assumes shared category steps. Both paired functions also
allow [rater-specific steps](#allow-rater-specific-category-steps).
The model is conditional on the unordered
pair of marks. The sign of a nonzero gap contributes the direction of
the comparison and its magnitude enters the likelihood.

```python
import pandas as pd
from mfrmpy.explanatory import check_prompt_separation

# P1 has only positive B-minus-A gaps. P2 has both directions at each X.
rows = []
for work, (task, mean, x, gap) in enumerate([
    ("P1", -1, -1, 1), ("P1", -1, -1,  1),
    ("P2",  1,  2, 1), ("P2",  1,  2, -1),
    ("P2",  1,  0, 1), ("P2",  1,  0, -1),
]):
    rows.append((work, task, "A", mean, x, 1))
    rows.append((work, task, "B", mean, x, 1 + gap))
data = pd.DataFrame(rows, columns=["Work", "Task", "Rater", "M", "X", "Mark"])
check = check_prompt_separation(
    data, work="Work", prompt="Task", rater="Rater", score="Mark",
    feature="X", prompt_mean="M", difference=("A", "B"),
)
print(check["separation"])
print(check["contrasts"][["target", "direction", "status"]])
print(check["works"][["work", "prompt", "gap", "status"]])
```

Both slopes are identifiable in the design. Yet A always gives the lower
mark on P1. The likelihood can improve as A becomes arbitrarily strict
relative to B there, keeping the differences on P2 fixed. The joint
classification is `quasi_complete`.

| Target | Direction | Status | Interpretation |
|---|---|---|---|
| `between` | `decrease` | `separated` | The A−B difference can decrease without bound as the prompt mean increases from −1 to +1. |
| `within` | `none` | `finite_limit` | The within-prompt slope difference remains fixed along all separating directions. Its limiting value depends on the P2 comparisons. |

**Read the joint and target results together.** Joint `overlap` means a
finite maximum exists in the identified space. Under `complete`
separation every discordant work can move to perfect ordering.
Under `quasi_complete` separation only some can. Neither separated
case has a finite joint maximum. The classification covers all included
works, even if separation affects other raters.

- `works` shows each work once. The gap is the second listed rater's
  mark minus the first's, using sorted IDs. Unpaired works, missing marks
  and ties contribute to planned centroids but no conditional likelihood.
  `separated` identifies works whose order can be predicted perfectly in
  the limit. `retained` identifies those remaining in the finite calculation.
  Keep all planned rows when comparing with the design audit.
- `contrasts` reports whether the requested slope is estimable in the
  observed discordant design and invariant along separating directions.
  `direction` describes possible movement of the requested first-minus-second
  contrast (`increase`, `decrease`, `both` or `none`). It does not test the
  sign of an effect. Missing entries indicate unavailable checks.
- `finite` passes the ordinary finite-solution and curvature checks.
  `finite_limit` only passes them on the retained comparisons.
  `information` measures local curvature for the change over the observed
  discordant range of that component. Values at or below the numerical
  floor of 0.000001 give `weak_curvature`. This floor gives no guarantee of
  useful precision. `nonconvergence` and `numerical_failure` withhold the
  result even when a finite optimum exists mathematically.
- As in the design audit, check for `no_comparisons`, `disconnected`,
  `not_estimable`, `no_common_prompt` and `not_evaluated` (size limit).
  `undetermined` means the numerical checks could not certify a decision.
  No coefficient, confidence interval or significance test is returned.
  For panels with three or more planned raters use the design audit only.

**Why withhold a finite limit?** If an entire prompt separates, the
within-prompt change can depend on the other prompt alone. Suppose only
two discordant works in its high-feature group remain. With unit gaps,
a finite change then requires each rater to give the lower mark once
in that group. The fitted high-group log odds must be zero, whatever
their true value. Inspect the order counts in both groups of each prompt.
Even ordinary finite fits can be affected by selection. See the
[exact comparison of reporting rules](analysis_scope.md#when-a-finite-limit-can-be-misleading)
for the two-prompt assumptions and examples.

### How much does relative severity change?

Use `estimate_prompt_contrast()` for the paired model above. Choose two
values of the prompt mean (`between`), two deviations from that mean
(`within`), or both. Each comparison holds the other component fixed.
The same conditional fit supplies both estimates and their diagnostics.

```python
import pandas as pd
from mfrmpy.explanatory import estimate_prompt_contrast

# M is a known reference mean for each prompt. Each gap is B minus A.
rows = []
for task, m, w, gaps in [
    ("P1", -1,  0, [1, -1]),
    ("P2",  1,  1, [1, 1, 1, -1]),
    ("P2",  1, -1, [1, -1, -1]),
]:
    for gap in gaps:
        work = len(rows) // 2
        rows.append((work, task, "A", m, m + w, 2))
        rows.append((work, task, "B", m, m + w, 2 + gap))
data = pd.DataFrame(rows, columns=["Work", "Task", "Rater", "M", "X", "Mark"])
result = estimate_prompt_contrast(
    data, work="Work", prompt="Task", rater="Rater", score="Mark",
    feature="X", prompt_mean="M", difference=("A", "B"),
    between=(-1, 1), within=(-1, 1),
)
print(result["changes"][["target", "start", "end", "status", "change_logit"]])
print(result["support"])
```

On P2 the odds of A giving the lower mark are 3 to 1 at a deviation of
+1 and 1 to 2 at −1. Every gap has magnitude one, so the **within**
change is log(6), or +1.792 logits. A becomes relatively stricter.
The **between** change is +0.203 logits. It compares fitted lines at
the same deviation. These estimates describe relative severity on this
scale. They cannot establish unfairness.

- `changes` gives the first rater's slope minus the second's per feature
  unit and `change_logit = slope * (end - start)`. Only `finite` rows
  contain values. Reversing the endpoints reverses the change. Reversing
  the raters reverses both the slope and the change.
- `support` counts each rater's discordant works and prompts, including
  comparisons through other raters. Both endpoints must lie within
  **each** rater's range for the requested component. An otherwise finite
  result outside either range has status `outside_range`. Passing this
  check does not establish support for every combination of the two
  components. Inspect `diagnostic["works"]` and the design audit as well.
- `result["diagnostic"]` contains the full separation check on the training
  data, with the ordered pair, common prompt count and both slope checks.
  A `finite_limit` remains withheld. No standard error, test or interval
  is available from this function.
- Without `prompt_mean`, average distinct planned works, including ties
  and works with missing marks (`mean_scope="all_planned"`). For a split,
  pass a boolean column name such as `holdout="Test"`. Mark every row
  of an evaluation work true to exclude it from both the means and the
  likelihood (`training_only`). Check `held_out_works` for excluded IDs.
  With supplied means the scope is always `supplied_unverified`. Confirm
  their source independently. Apply the same split before preprocessing
  the feature itself.

### Allow rater-specific category steps

Can different use of the middle category explain the apparent change
in relative severity? Fit both models to the same pairs. The example
has one prompt with a known feature mean of zero. A positive gap means
A gave the lower mark.

```python
import pandas as pd
from mfrmpy.explanatory import check_prompt_separation, estimate_prompt_contrast

rows = []
# Within-prompt feature, lower mark, number of positive and negative gaps.
for x, low, positive, negative in [(-1, 0, 3, 9), (-1, 1, 3, 1),
                                    (1, 0, 1, 3), (1, 1, 9, 3)]:
    for j in range(positive + negative):
        marks = (low, low + 1) if j < positive else (low + 1, low)
        work = len(rows) // 2
        for who, mark in zip("AB", marks):
            rows.append((work, "P", who, x, 0, mark))
data = pd.DataFrame(rows, columns=["Work", "Task", "Rater", "X", "M", "Mark"])
options = dict(work="Work", prompt="Task", rater="Rater", feature="X",
               prompt_mean="M", score="Mark", difference=("A", "B"))
for model in ("common", "rater"):
    fit = estimate_prompt_contrast(data, **options, within=(-1, 1), steps=model)
    print(model, fit["changes"][["status", "change_logit"]])

# Retain whole works with {0,1} at X = -1 and {1,2} at X = +1 only.
lower = data.groupby("Work").Mark.transform("min")
aligned = data.loc[lower == (data.X + 1) / 2]
check = check_prompt_separation(aligned, **options, steps="rater")
print(check["contrasts"][["target", "status"]])
```

The common-step fit reports **+1.022 logits**. For the pair of marks
{0,1}, A gives the lower mark one quarter of the time at either feature
value. For {1,2} the fraction is three quarters at either value. Only
the mixture changes. Allowing separate steps gives a change of **zero**
up to numerical error. In the restricted data, the within-prompt change
is `step_confounded`. The data cannot distinguish a feature effect from
a difference in the use of categories.

- `steps="common"` is the default. `steps="rater"` allows a separate
  category step pattern for each rater, constant across prompts and
  feature values. It adjusts both slope checks and every requested
  allocation subset. The diagnostic includes `steps="rater"` and
  `low` and `high` in `works`. Missing pairs have no observed endpoints.
  Keep the original integer codes even if some categories are unused.
- `step_confounded` means the target was identifiable under shared
  steps and loses identification with separate steps. A slope may
  remain identifiable even if some individual steps cannot be recovered.
  The fit reports no individual thresholds. Separation can still prevent
  a finite estimate. The planning function `check_prompt_contrast()`
  cannot check this extension before marks are available.
- Use the comparison as a sensitivity analysis. It cannot diagnose the
  cause of an observed change or correct selective missingness. Fitting
  more parameters can also increase error. Do not choose a model by
  which estimate is closer to zero.

### When category use changes with the feature

Use `steps="rater_feature"` in the two scored-pair functions to let
each rater's category steps depend linearly on the prompt mean and the
within-prompt deviation. Supply the rubric endpoints even when a score
never occurs. This example uses the same two raters, two feature groups
and 0–2 rubric throughout.

```python
import pandas as pd
from mfrmpy.explanatory import check_prompt_separation, estimate_prompt_contrast

rows = []
# Feature, lower mark, counts of A lower and B lower.
for x, low, a, b in [(-1, 0, 9, 3), (1, 0, 3, 9),
                     (-1, 1, 1, 5), (1, 1, 5, 1)]:
    for i in range(a + b):
        marks = (low, low + 1) if i < a else (low + 1, low)
        work = len(rows) // 2
        for who, mark in zip("AB", marks):
            rows.append((work, "P", who, x, mark))
data = pd.DataFrame(rows, columns=["Work", "Task", "Rater", "X", "Mark"])
options = dict(work="Work", prompt="Task", rater="Rater", score="Mark",
               feature="X", difference=("A", "B"), rating_min=0, rating_max=2)
for mode in ("common", "rater", "rater_feature"):
    fit = estimate_prompt_contrast(data, **options, steps=mode, within=(-1, 1))
    print(mode, fit["changes"][["status", "change_logit"]])

# Keep the declared rubric even in a subset without a mark of 2.
subset = data[data.groupby("Work").Mark.transform("max") == 1]
check = check_prompt_separation(subset, **options, steps="rater_feature")
print(check["contrasts"][["target", "status"]])
```

Both fixed-step fits give **−0.446 logits**. Across the two feature
groups the change in log odds of A being lower is −2 log(3) for {0,1}
and +2 log(5) for {1,2}. The varying-step model gives **+0.511 logits**,
their arithmetic mean. It weights the transitions equally in the
definition of severity even though there are twice as many {0,1} pairs.
In a sparse sample one of those changes can be very uncertain.

For this model each rater's step deviations sum to zero across **all
rubric transitions** at every feature value. The severity change is
the change in the mean over these transitions, measured in logits.
This is an identifying convention. The data must also support that
mean. No individual step slopes or confidence intervals are returned.

- Supply integer `rating_min` and `rating_max` with the lower endpoint
  strictly smaller. The paired functions require endpoints strictly
  between −2⁵³ and 2⁵³ to preserve integer codes in floating point.
  For the original models these arguments are optional and validate
  scores when supplied. The diagnostic records both endpoints.
- In the restricted sample, the within change is
  `step_feature_confounded`. Stable rater steps would allow the contrast,
  but variation in the unobserved transition cannot be inferred. Using
  a 0–1 rubric here would change the question. A gap spanning the entire
  rubric can still inform severity even with unused interior categories.
- `step_confounded` identifies an earlier loss under stable rater steps.
  As in the other paired fits, separation may withhold an identifiable
  contrast. A finite estimate alone gives no assurance of precision.
  Keep the same declared endpoints in every allocation subset and when
  comparing models. Whole-work holdouts are excluded before checking
  scores. The result cannot establish which step model generated the data.

### Compare allocation and recording conditions

Pass the same `allocation` mapping to the three prompt functions. Keep
one row per planned assignment, including missing marks. The original
tables still describe the full eligible plan. Only calls with this option
add an `allocation` result.

```python
import pandas as pd
from mfrmpy.explanatory import (
    check_prompt_contrast, check_prompt_separation, estimate_prompt_contrast,
)

# AB receives a random sample with both marks required. AC and BC
# provide the other links. M is a fixed reference mean for each task.
rows = []
for pair in ("AB", "AC", "BC"):
    for m in (-1, 1):
        for w in (-1, 1):
            gaps = [1, -1, w] if pair == "AB" else [1, -1]
            for gap in gaps:
                work = len(rows) // 2
                for who, mark in zip(pair, [2, 2 + gap]):
                    rows.append((work, m, who, m, m+w, pair == "AB", pair == "AB", mark))
data = pd.DataFrame(rows, columns=[
    "Work", "Task", "Rater", "M", "X", "Random", "Required", "Mark",
])
data.loc[data.index[-1], "Mark"] = None
data["Reason"] = data["Mark"].isna().map({True: "Recording lost", False: None})

flags = {"randomized": "Random", "recording_guaranteed": "Required"}
options = dict(work="Work", prompt="Task", rater="Rater", feature="X",
               prompt_mean="M", difference=("A", "B"))
plan = check_prompt_contrast(data, **options, allocation=flags)
scored = dict(**options, score="Mark", allocation={**flags, "missing_reason": "Reason"})
finite = check_prompt_separation(data, **scored)
fit = estimate_prompt_contrast(data, **scored, within=(-1, 1))

audit = fit["allocation"]
print(audit["summary"][["stratum", "route", "works", "missing_marks", "recording_gaps"]])
print(audit["changes"][["stratum", "route", "status", "change_logit"]])
missing = audit["assignments"].query("not observed")
print(data.iloc[missing["row_position"]])
```

For the direct AB works, A has twice the odds of giving the lower
mark at W = +1 and half the odds at W = −1. With these unit gaps the
change in A minus B severity is log(4), about +1.386 logits. The lost
mark belongs to a planned BC work. It remains in the indirect plan and contributes no observed comparison.

Supply at least one of these column names. Use distinct input columns.

| Key | Meaning |
|---|---|
| `randomized` | Boolean work-level flag declaring random allocation. |
| `recording_guaranteed` | Boolean work-level flag declaring that all planned marks were required to be recorded. A missing mark under this commitment counts as a recording gap. |
| `missing_reason` | Optional label on an assignment with a missing mark. Requires `score`. Leave it blank for observed marks. A missing or blank reason on a missing mark counts as unexplained. |

Each supplied flag must be complete and constant within a work. The flags
are declarations. The functions cannot verify random assignment or recover
unrecorded scores. A missing mark never changes a work's declared stratum.
Check `recording_gaps` before interpreting a subset as fully recorded.

- `stratum="all"` pools eligible works. Each observed combination of the
  supplied flags adds a stratum, such as `randomized+guaranteed`. Omitted
  flags are unknown. Supplying only a reason gives the pooled stratum.
- `route="all"` uses the entire stratum. `direct` retains works assigned
  to **both** requested raters. `indirect` excludes those entire works,
  including their other raters. It tests whether the remaining links can
  support the comparison. A route name alone does not establish a path.
- `summary` counts works and assignments separately. With scores, compare
  `scored_by_two_or_more`, `ties` and `discordant_works` with the requested
  pair's `direct_observed` and `direct_discordant`. `assignments` has one
  row per eligible input assignment with zero-based `row_position`, work
  ID, stratum, route membership (`direct`), feature components and any
  recording evidence. Use `iloc` even when input index labels repeat.
- `contrasts` repeats each function's ordinary design or separation checks.
  The design audit also returns `links`. Estimation additionally returns
  `support` and `changes`. A subset with no works has status `empty`.
  `missing_rater` means that at least one target rater has no assignment
  there. Such rows carry no pooled slope or change.
- Holdout works are removed before estimation and averaging. Each subset
  keeps the same prompt means and comparison points. Each has its own
  rank, separation and range checks as applicable. A difference between
  estimates can reflect sample composition or uncertainty. Agreement
  cannot rule out selective omissions. No test of differences between
  subsets or correction for missingness is performed.

Before requesting more second ratings, compare the number of attempts
with the number of recorded disagreements for each pair in each feature
group. A missing second mark and a tie both use an assignment. Neither
reveals the ordering. If most comparisons go through a third rater,
check whether direct comparisons can corroborate that route. The
[three-rater simulation results](https://github.com/Ryuya-dot-com/mfrmpy/blob/ebe355c1476e5de94a41cc0de9f5a55ac04c56d3/validation/evidence/prompt_addition/summary.csv)
compare five allocation rules at fixed cost for a binary, two-group design.
Compare rows with the same `law` and `budget`. Read `returned` alongside
`coverage_returned` to see how often an estimate was available.

### How does this relate to latent regression?

A linear latent regression might model work quality as
$q_i = \mu + \lambda_M M_i + \lambda_W W_i + u_i$, with $W_i=X_i-M_i$.
In [TAM](https://alexanderrobitzsch.github.io/TAM/reference/tam.mml.html)
the covariates for the latent trait enter through `Y` or `formulaY`.
A separate linear predictor for severity is
$s_{ri} = a_r + b_r M_i + c_r W_i$. The adjacent log odds depend on
$q_i - s_{ri}$ and the common category step. A joint model must anchor
the common trend. Adding the same slope to quality and every rater's
severity leaves all rating probabilities unchanged.

Given two unequal marks, comparing their two possible orders eliminates
$q_i$ and the shared steps. With `steps="rater"`, differences in
cumulative steps across the observed gap remain in the order model.
The fitted trends here are $b_A-b_B$ and
$c_A-c_B$. They describe how the two raters respond differently to the
feature. The paired fit cannot estimate the latent regression coefficients
or a difficulty common to both raters. Estimating those requires retaining
information about rating levels and specifying the scale and population.

## Specify Q and A before fitting

`RatingDesign` accepts a named compensatory Q matrix and a category design A.
Use finite numeric IDs or explicit text labels for retained ratings. A numeric
infinity or a NaN with a valid nullable mask cannot establish a link between
raters. The checks run before label conversion, TAM export and event indexing.
The [Japanese essay tutorial with editable CSVs](../examples/qa_essay/README.md)
compares two rating assignments and fits the crossed ratings with TAM.

```python
from pathlib import Path
import pandas as pd
from mfrmpy import RatingDesign

folder = Path("examples/qa_essay")
q = pd.read_csv(folder / "q.csv", index_col="Item")
a = pd.read_csv(folder / "a.csv", index_col=["Item", "Rater", "Score"])
model = RatingDesign(q_matrix=q, a_matrix=a)
ratings = pd.read_csv(folder / "ratings.csv").query("Crossed")
audit = model.check_contrast(ratings, person="Essay", score="Score", weights={"R2_language": 1})
inputs = model.tam_inputs(ratings, person="Essay", score="Score")
```

The first A index level identifies a Q row, any intervening levels identify facets,
and the last level gives the integer score. Supply every category of the common
consecutive scale for every declared profile. Item and facet levels are named strings.
Q columns are continuous ability dimensions. A columns are free coefficients:
encode reference levels, shared effects and other linear constraints in the weights.
For zero-based category index `k`, the ability weights are `B[k] = k * Q[item]`.
`model.probabilities(theta=..., coefficients=...)` takes both vectors by name and
returns category probabilities indexed by profile and original score.

`check_contrast` audits a weighted sum of the A coefficients under unrestricted
person-specific abilities. Omitted coefficient weights are zero. With `score`
omitted it checks the planned design; otherwise it uses rows with observed scores.
`estimable` is True or False, or None if the reduced rank check exceeds its size limit.
This test concerns structural identification. It does not estimate sampling precision.

Every adjacent category uses the same Q loading for a given item. With a
fractional loading such as 0.1, earlier builds could treat rounding differences
between steps as evidence for a contrast. Recheck the original Q, A and
assignments with `check_contrast()` or `compare_assignments()`. For observed
ratings, rebuild the model with `rater_model()` and inspect the contrast or
group report. These structural checks require no sampling.

`tam_inputs` supplies arrays in generalized item × category × coefficient (A) or
dimension (B) order, a person × generalized-item response matrix, and the axis labels.
Missing ratings are NaN. Scores are recoded starting at zero; `scores` records the
original labels. Repeated person/profile ratings get distinct columns with the
same A and B. Check conditional independence if multiple scores describe one performance.
The external estimator determines the population distribution and uncertainty. Save Q, A
and the long ratings table to reconstruct the pre-fit design. Ordinary native calibration
and fitted `.mfrm` results use the existing `fit()` and `analysis.category_design()` routes.

For a Python likelihood with one observation per rating, use `event_inputs`.
Given a peer-rating `RatingDesign` named `design` and its long table `ratings`,
the speaker and rater columns identify people in the same population.

```python
e = design.event_inputs(ratings, person="Speaker", score="Score",
                        shared_ids=[("Speaker", "Rater")],
                        context=["Script", "Performance", "Panel"])
```

`e["profile"]` selects the A and B profile for each retained row.
`e["y"]` indexes the original labels in `e["scores"]`, starting at zero.
`e["row_position"]` indexes the input frame by position, retaining repeated observations
and skipping missing scores. For each role or context column, `e["index"][col]`
addresses `e["levels"][col]`. Roles within a declared group share one level order,
including people observed in only one role. Context IDs carry no equality constraints
on latent variables. The [PyMC peer-rating example](../examples/peer_pymc/README.md)
fits the same ratings with either a shared script level for content or an additional
performance-specific deviation. It compares within- and between-panel severity
contrasts with the structural audit for each model.

### Compare proposed assignments before collecting scores

`RatingDesign.compare_assignments()` answers a planning question. If one extra
rating is available, which assignment would identify the severity difference of
interest? Each named candidate adds its own rows to the same baseline roster.
Use one row per planned rating, including repeats. An empty candidate mapping
audits the baseline alone. If you start with a score file, select the rows that
belong to the intended roster. Every supplied row counts even if its score is blank.

From the source checkout or source distribution, this compares two equally
costly additions to a 40-student peer assessment. One student repeats a content
rating. In the other plan a second student hears the same performance.

```python
import pandas as pd
from examples.peer_pymc.peer_design import peer_specification

design, settings = peer_specification(vary_content=True)
roster = pd.read_csv("examples/peer_pymc/peer_ratings.csv").drop(columns="Score")
c3 = roster.query("Speaker == 'C3' and Item == 'Content' and Rater == 'A1'")
result = design.compare_assignments(
    roster, {"repeat_A1": c3, "invite_A2": c3.assign(Rater="A2")},
    differences=[("A2", "A1"), ("B2", "A1"), ("A3", "A1")], **settings,
)
print(result["summary"][["scenario", "first_rater", "second_rater", "status", "newly_estimable"]])
print(result["evidence"].xs(("invite_A2", "A2", "A1"), level=[0, 1, 2]))
```

Supply the same `person`, `rater`, `units`, optional `fixed` coefficients and
`shared_ids` as for `rater_model()`. For a difference of rater differences,
supply both `group` and `group_difference=(first_group, second_group)`. The
measurement specification stays fixed across plans. The audit uses free latent
unit locations, the declared Q loadings and the free A coefficients.

| Output | How to read it |
|---|---|
| `status` | `estimable` or `not_estimable` from the location rank check. `missing_target` indicates an unassigned target rater or group/rater cell. `not_evaluated` indicates the reduced matrix exceeds the rank calculation limit. |
| `n_added`, `newly_estimable` | Additional planned rating rows and whether the contrast becomes estimable relative to the baseline. An unavailable rank decision leaves the change undetermined. |
| `evidence_kind`, `n_evidence_rows` | One sufficient set of rows. `direct` uses a matched pair for each required rater comparison. `indirect` follows a chain through other raters. Matching requires the same item and nuisance design, including fixed offsets. `design_rows` gives rows that jointly identify the contrast by rank when a chain of such matches is unavailable. Other sufficient sets may exist. |
| `evidence` | Original person, item, rater, unit and other model ID columns for those rows. After selecting a scenario and rater pair, `source` and zero-based `row_position` address `roster.iloc[pos]` or that candidate's additions with `.iloc[pos]`, even with duplicate index labels. |

In this example only `invite_A2` newly identifies A2 minus A1. The two rows in
its evidence refer to C3's content in the baseline roster (A1, position 24) and
the candidate (A2, position 0). Both assessments must take place under the
specified measurement conditions. After collection, use `rater_model()` on the
actual ratings to audit observed support. A structural link can be established
with very little information about the size of a severity difference.
[Classroom example and CSV outputs](../examples/peer_pymc/README.md#1評定の追加でどの評価者差を識別できるか)

### Update two skills from a grammar score

The [essay example](../examples/qa_essay/essay.py) uses the Q and A matrices
and known coefficients to compute grammar score probabilities. From a source
checkout with mfrmpy installed, the optional example can also run a discrete
Bayesian network. The core package does not require pgmpy.

```bash
python -m pip install pgmpy==1.1.2
python examples/qa_essay/essay.py --output essay-results --pgmpy
```

Content and Language each have states −1 and +1. Content starts with equal
probabilities, and Language matches Content with probability 0.7. Rater is
independent of both skills before observing the score. Language and Rater
determine the probabilities of Grammar scores 0, 1 and 2. For each rater and
score, the script checks variable elimination against the four possible skill
combinations and saves both posterior probabilities in `network.csv`.

| Observed grammar score | P(high Language) | P(high Content) |
|---|---:|---:|
| R1 gives 0 | 0.1781 | 0.3712 |
| R2 gives 0 | 0.3186 | 0.4274 |

The example assigns greater severity to R2. A zero from R2 therefore
provides weaker evidence against high Language. The change in Content
depends on the assumed association between skills. These are conditional
probabilities under specified coefficients and priors. The example does
not estimate the network from the essays or validate MML intervals.

## Fit crossed random facets and hierarchical raters

Use a single long table. Start with the question about repeated measurements.

| Question | Settings for `fit(method="Bayes")` | What is shared? |
|---|---|---|
| How much do sampled readers or tasks vary? | `random=["Rater", "Task"]` | One severity per reader and one difficulty per task across all assigned rows. |
| How do readers grade the same script? | `hierarchy={"performance": "Script", "rater": "Rater"}` | One unobserved grade for each script, plus reader errors. |
| How would a new reader from this population score the script? | Combine the two settings and request `outputs="predictions"`. | The same latent grade, with a new draw of severity. |

The default estimator elsewhere is unchanged. Install the
[optional PyMC dependencies](#choose-dependencies-for-your-analysis)
for sampling. Screening the design, reading saved analyses and displaying
their tables work without PyMC. These models are exploratory.

### Start from planned ratings

The following synthetic example uses two readers for each of 36 scripts.
A person submits three different scripts. Each reader sees only part of
the collection. Keep the script ID distinct from the person ID.

```python
import pandas as pd
import mfrmpy as mf

# Three assessments per person. Two independent readers on each script.
rows = []
for p in range(12):
    for t in range(3):
        for a in range(2):
            r = (p + t + a) % 4
            grade = int(p >= 4) + int(p >= 8)
            if (p*7 + t*3 + r) % 5 == 0:
                grade += 1 if r < 2 else -1
            rows.append((f"P{p}", f"P{p}-{t}", f"T{t}", f"R{r}", min(2, max(0, grade))))
data = pd.DataFrame(rows, columns=["Student", "Script", "Task", "Rater", "Score"])
design = dict(person="Student", design="Rater + Task", score="Score", rating_min=0,
              rating_max=2, random=["Rater", "Task"], selection="planned")
hierarchy = {"performance": "Script", "rater": "Rater", "spread": "common"}
audit = mf.check_design(data, **design, hierarchy=hierarchy)
print(audit["summary"])
if not audit["ok"]:
    raise ValueError(audit["reason"])
result = mf.fit(data, **design, method="Bayes", hierarchy=hierarchy,
                interval_requests=[{"facet": "Rater", "difference": ("R3", "R0")}],
                outputs="predictions", control={"seed": 120})
print(result)
for title, table, note in result.tables(["sampling", "intervals", "variance"]):
    print(title, table.to_string(index=False), note, sep="\n")
for title, table, note in result.tables(["performances", "predictions"]):
    print(title, table.head(2).to_string(index=False), note, sep="\n")
```

For **distinct performances**, omit `hierarchy` from both calls to fit ordinary crossed random facets.
In that case the table only needs Student, Rater, Task and Score. Drop
unused columns before saving a project with the default privacy check.
For hierarchical grading with readers as the only random facet,
use `random=["Rater"]`. Omitting `random` in a hierarchical model gives
each nonconstant facet a sum-to-zero constraint and a fixed prior scale.

Inspect the design and sampler before extracting estimates.
`tables("sampling")` is empty if the design prevented sampling.
Check `summary()` for the settings and table inventory. Save and reload
the result with the usual `save()` and `load_project()` methods. The
archive keeps the input, settings, diagnostics and summaries. It does
not contain a live sampler, posterior chains or a restart point.

### Model and scale

In both models the first layer is an adjacent-category rating scale
model (RSM). The log odds of position k over k−1 equal ability minus
the additive facet effects minus the common step k. All categories,
including unused ones, need to be declared. Supply ordered
`rating_levels` for nonconsecutive grades. The model uses positions
starting at zero. Each observed row has unit weight.

- People have mean zero in the population. By default the population
  SD is fixed to `population_prior_sd=1`. For `population_sd="estimate"`
  this value becomes the scale of a half-normal prior. Each step has an
  independent Normal(0, 1.5) prior, with 1.5 denoting SD. There is no
  separate intercept. The mean of the steps is free.
- For each facet named in `random`, the levels are independent zero-mean
  normal effects conditional on an estimated SD. That SD has a half-normal
  prior with `control["facet_scale"]` (default 0.8). The realized sample
  of levels need not sum to zero. Other facets subtract their sample
  average from independent Normal(0, 1.5) coefficients. A single fixed
  level contributes zero. These scales use each term's own unit.
- With `hierarchy`, the reader term moves from the first layer to the
  observation layer. If the latent grade is k, the probability of grade
  y for reader r is proportional to
  `exp(-0.5 * ((y - k + severity[r]) / spread[r])**2)`,
  normalized over all available positions. Multiply the conditional
  probabilities of all readers of a unit **before** summing over k.
  This is a discrete latent-grade model. The shift is measured in grade
  positions. It is neither a logit difference nor the observed mean
  grade difference after truncation.
- Set `hierarchy["criterion"]` to a criterion facet column when different
  criteria define separate latent grades within each script. Conditional
  independence across these grades assumes no residual halo. A script
  belongs to one person and one combination of the other task conditions.
  Use `hierarchy["spread"]="common"` (default), `"rater"` for independent
  reader-specific spreads, or a known positive spread in positions.
  Estimated spreads have independent normal priors on the log scale,
  centered at the log of `control["noise_scale"]` (default 0.75), with
  log SD 0.35. This regularization can materially affect sparse comparisons.

### Read the posterior tables

- `person_scores`, `measures` and `steps` show posterior means, SDs and
  central 95% credible intervals. Positive facet effects lower scores.
  For readers in the hierarchical model, distinguish severity from
  conditional spread. In the ordinary model all additive terms use logits.
  `interval_requests` calculates signed differences or named zero-sum
  contrasts from the joint draws. Read `intervals` for their units and
  probability of a positive difference. Each interval is pointwise.
  `IntervalType="posterior_equal_tailed"` identifies these summaries.
  In the CSV manifest, `CIEligible` records the presence of interval
  bounds. Both `CoverageQualified` and `SupportsFormalInference` remain false.
- `variance` summarizes population SDs. Its Estimate and interval are for
  the **SD**. MeanVariance averages the squared draw. The continuous
  prior assigns zero probability to exactly zero. A positive lower
  quantile does not demonstrate a nonzero variance. Compare plausible
  prior scales, especially with only two to four sampled levels.
- `performances` gives the probability of each latent grade, conditional
  on all recorded grades. ExpectedPosition uses ordinal positions.
  Agreement between readers cannot establish the absence of shared bias.
- With `outputs="predictions"`, `predictions` gives marginal grade
  probabilities for a replicate at each original row (one-based). Compare
  the current levels with replacement of one random facet at a time.
  Hierarchical predictions always retain the script and replace only the
  reader when random. One fresh effect per posterior draw is shared
  across rows for that replacement. A new reader-specific spread is
  drawn from its specified prior. These are conditional replications.
  Do not score them as independent test predictions, or use them as
  externally calibrated error bounds for individual decisions.

### When the estimates are withheld

Check the additive assignment rank, replication, category support and
the network of readers sharing the **same** script and criterion.
A proper prior can conceal confounding. The screen conservatively holds
the entire fit when the additive design fails, the co-rating network
is disconnected, a random facet lacks two replicated levels, the
selection rule indicates score-based or quota selection, or there is
no grade variation. A binary latent grade requires a known spread.
Estimating spread needs at least two shared units and reader-specific
spread needs at least two per reader. These are minimum screens, not
proof of identification. Identify missing grades with `missing_codes`.
Missingness must be ignorable. The default assumes planned allocation
and flags an omitted selection declaration. Never claim
`selection="planned"` for a score-selected sample.

`control` defaults to four sequential PyMC NUTS chains, 1,000 tuning
iterations and 1,000 retained draws per chain, `target_accept=.93` and
`seed=42`. The sampling table records `Numerics`. Facet sampling uses
float64 and temporarily disables PyTensor's Numba fast math to prevent
cache-dependent rounding during adaptation. These compiler flags are
process-wide. Run unrelated concurrent PyTensor work in separate
processes. Keep the same software versions, hardware and data order
for a replay. Use the saved project to recover the original summary.

Divergences, depth limits, nonfinite diagnostics, maximum
rank R-hat above 1.01, minimum bulk or tail ESS below 400, or minimum
energy BFMI below 0.3 withhold numerical tables. Check design and priors
first. A fresh fit with longer tuning and higher target acceptance can
test a numerical problem. Keep the initial failure in your record.
Passing diagnostics cannot establish external validity or coverage.

Use additive, unanchored RSM data. PCM, interactions, custom sign and
origin constraints, extra estimators and legacy post-fit diagnostics
are not supported on this path. Use the existing PyMC design interface
below for custom measurement matrices and direct access to draws.

## Compare rater severity across groups with PyMC

Suppose R1 and R3 mark work in schools A and B. How much larger is R3's
severity relative to R1 in school B? Start with a one-dimension Q named
`ability` and A with four common steps and item difficulties. The
[two-school script and data](../examples/peer_pymc/schools.py) provide this
`design` and the long table `ratings`.

```python
model = design.rater_model(ratings, person="Person", score="Score", rater="Rater",
                           group="School", units={"ability": ("School", "Person")})
target = model.contrast(("R3", "R1"), group_difference=("B", "A"))
print(target.report())
print(ratings.iloc[target.direct_rows()])

import pymc as pm
with model.pymc_model():
    trace = pm.sample(chains=4, draws=1000, tune=1000, random_seed=20261203)
print(target.report(trace))
```

The first report works with the core install. The second part uses the
[`pymc` extra on Python 3.12–3.14](#choose-dependencies-for-your-analysis). Both reports
use the same observed rows and model. Positive severity reduces the odds of
moving up one category. The example reports (R3 − R1) in B minus (R3 − R1) in A.
A tuple of unit columns treats work IDs as local to each school. Use a single
work-ID column for globally shared works when the same latent level is intended.

* `units` assigns an ID column or tuple of columns to each named Q dimension.
  Distinct dimensions have separate effects even when they use the same IDs.
  `shared_ids` aligns role labels for external priors, e.g. speakers and raters.
  `fixed` holds specified A coefficients at named values. A separate severity
  term is added for each rater or observed group/rater combination.
* `location_support="observed"` means the signed contrast is in the row space
  of the adjacent-category design with free unit effects, free A coefficients,
  and severity. This is conditional on declared equalities and a given positive
  observation scale. `assumption_dependent` means that common population
  distributions or other restrictions must supply information to locate the
  contrast. `not_evaluated` means the reduced rank calculation exceeded its limit.
  Missing target rater cells raise a descriptive error. Individual scores,
  category usage and MCMC convergence govern other aspects of inference.
* `direct_rows()` gives original row positions where both target raters scored
  the same item with matching nuisance effects in the same group. Indirect
  paths through other raters can identify the contrast with no directly matched
  rows. Use `ratings.iloc[...]` to inspect works and scores.
* The default PyMC priors are independent Normal(0, 1) for unit effects
  and severity, and Normal(0, 2) for free A coefficients (standard deviations).
  `pymc_model(model=graph, effects=..., severity=..., coefficients=..., log_scale=...)`
  accepts PyTensor vectors in an existing PyMC graph. The axes are
  `model.unit_levels[dimension]`, `model.raters` and `model.free_parameters`.
  The log scale is log standard deviation on the rater axis and divides
  adjacent log odds through its exponential. The peer example fixes rubric
  steps to establish the scale. For a custom likelihood, `pymc_logits(...)`
  exposes the category logits and `model.y` the zero-based observed categories.
* `report(trace)` gives the posterior mean, equal-tailed 95% limits and width
  for this contrast alongside location support, even when the comparison relies
  on population assumptions. Inspect chain diagnostics before interpreting the interval.
  Preserve the labelled posterior and `constant_data` groups when saving draws.
  A design identifier checks the observed measurement and coefficient axes on reload.
  The location audit assumes known rater scales. With a symbolic `log_scale` or
  older draws lacking scale metadata, `location_support="scale_unverified"`
  and `estimable=None`. The conditional design result is in `fixed_scale_support`.
  Reciprocal changes in two rater scales can reverse a severity contrast while
  preserving every observed probability. Justify identification in the full
  model before interpreting a posterior difference or its sign.

### Check priors, replicated ratings and sensitivity in two schools

**Can we tell whether the R3 minus R1 severity gap is larger in school B?**
The [workflow](../examples/peer_pymc/workflow.py) holds the same 480 synthetic
ratings and four common item difficulties across fits. Each school has 40
matched work–item pairs from 20 works scored by both raters. The analysis
uses all retained ratings, including R2's. It stops before sampling when
the observed allocation cannot locate the requested contrast. See the
[example with missing shared ratings](../examples/peer_pymc/schools.py)
for a comparison that depends on population assumptions.

Run from the source tree with the [PyMC extra](#choose-dependencies-for-your-analysis).
The first command creates a new directory and runs **only** the prior check.

```bash
python examples/peer_pymc/workflow.py prior school-check
```

1. **Inspect the possible ratings.** Each school–rater severity has an independent
   zero-centred normal prior with SD 1, 0.5 or 2 logits. The SDs for work effects
   and free item and step coefficients stay at 1 and 2. Each scenario generates
   1,000 complete sets of ratings at the original assignments with
   [PyMC prior predictive sampling](https://www.pymc.io/projects/docs/en/stable/api/generated/pymc.sample_prior_predictive.html).
   Compare the five category proportions and paired score discrepancies in
   [the prior check](../examples/peer_pymc/checked/prior.csv) with plausible
   rating behaviour. The screen flags observed values outside the central
   95% of the replications. These are descriptive checks. Review even a broad
   range that contains the data.
2. **Check the sign and units.** Positive severity lowers scores. The observed
   matched score difference uses R1 minus R3 so that higher values point
   in the direction of greater R3 severity. In B the observed mean was 1.30
   score points. With severity SD 0.5, the prior predictive range was
   −1.00 to 0.975 points. Keep the original scenarios visible when assessing
   sensitivity. A mismatch alone cannot identify which prior needs revision.
3. **Fit and check the chains.** After reviewing the prior check, run the
   second command. It fits each model separately, using four NUTS chains
   with 1,000 tuning iterations each. Each chain retains 1,000 draws for
   SD 1 and 0.5, and 3,000 for SD 2. The wider prior needed more draws in
   the example. The final command reads the saved xarray groups without
   sampling. Use the same inputs and [package versions](../examples/peer_pymc/checked/settings.json).

```bash
python examples/peer_pymc/workflow.py fit school-check
python examples/peer_pymc/workflow.py replay school-check
```

The example uses [ArviZ Stats](https://python.arviz.org/projects/stats/en/latest/api/generated/arviz_stats.diagnose.html)
for rank-normalized R-hat, bulk and tail ESS, and the Monte Carlo standard
error (MCSE) of the contrast mean. It checks energy by chain and reports
tree-depth hits separately. Its reporting rules withhold estimates for
divergences, nonfinite diagnostics, maximum R-hat above 1.01, minimum ESS
below 400 or a chain BFMI below 0.3. Passing these checks leaves the
measurement and sampling assumptions open to review.

**Can the fitted model reproduce the matched ratings?** The
[posterior check](../examples/peer_pymc/checked/posterior.csv) repeats the
same discrepancies with [PyMC posterior predictive sampling](https://www.pymc.io/projects/docs/en/stable/api/generated/pymc.sample_posterior_predictive.html).
For SD 1 the B minus A matched score difference was 0.65 points.
Replications had a median of 0.45 and a central 95% range of −0.275 to
1.175 points. These predictions condition on the observed works and raters.
Generalization to new works or schools requires held-out observations.

**How much does the conclusion depend on the severity prior?** The
[refitted comparisons](../examples/peer_pymc/checked/sensitivity.csv) use
`compare_assumptions` for the same signed contrast in logits. Intervals are
equal-tailed posterior intervals. Changes compare posterior means against SD 1.

| Severity prior SD | Mean | 95% credible interval | Mean change | MCSE of change |
|---|---|---|---|---|
| 1 | 0.586 | −0.041 to 1.205 | Reference | — |
| 0.5 | 0.531 | −0.063 to 1.122 | −0.055 | 0.007 |
| 2 | 0.590 | −0.029 to 1.216 | +0.005 | 0.005 |

All three intervals include zero. Each posterior mean favours a larger
gap in school B, with uncertainty about the direction. The MCSE describes
simulation noise in the difference of two independently sampled means.
The comparison varies only the prior SD for severity. It leaves uncertainty
about item drift, work distributions and the rating model unexamined.

For a new work scored by both raters, predict the pair jointly when you
need the probability of disagreement. Multiplying the two individual
probabilities discards their dependence. In a separate
[simulation of 200 two-school datasets](https://github.com/Ryuya-dot-com/mfrmpy/blob/ebe355c1476e5de94a41cc0de9f5a55ac04c56d3/validation/school_sbc.md)
in the full repository, the 95% credible interval covered the true
difference in 187 of 198 reported fits. Two fits were withheld after
diagnostic checks. The joint prediction had lower average log loss on
7,920 new pairs. The simulation used the baseline priors to generate
the data and kept the raters and items known.

If you already have the first score, condition the joint prediction on
that score before selecting work for a second rating. Check how many
large discrepancies you find and miss at the same review budget.
The [two-school review study](https://github.com/Ryuya-dot-com/mfrmpy/blob/ebe355c1476e5de94a41cc0de9f5a55ac04c56d3/validation/school_review.md) in the full
repository compares four second ratings per school with simpler selection
rules. It also checks interval coverage when the prior is tight or the
spread of work quality differs between schools. A discrepancy alone
cannot establish that either rater made an error.

### Estimate group means and variances on a linked scale

Starting from the grouped `model` above, specify which group supplies the
origin and which raters have the same severity across groups. A shared rater's
severity is estimated once from their ratings across groups. In this example
the Q and A specification also shares item difficulties and category steps.

```python
scale = model.group_scale(reference="A", invariant_raters=["R1"])
print(scale.report("B", difference=("R3", "R1")).to_string(index=False))
with scale.pymc_model():
    trace = pm.sample(chains=4, draws=1500, tune=1200, target_accept=.92, random_seed=20261203)
print(scale.report("B", difference=("R3", "R1"), trace=trace).to_string(index=False))
```

Read the mean, variance ratio and relative severity on separate rows.
`contrast.report()["estimable"]` concerns the specified contrast only.
A shared reader supplies an assumption. To substantiate invariance, use
independent linking evidence. Simply dropping the sole link can leave
the group origin unidentified.

This hierarchy accepts one fixed Q dimension and observed trait units nested in
one group each. With `origin="auto"`, the reference sets the reported
contrast. A design check tests whether the free item coefficients and
pooled severities can absorb a common shift of all population means.

- If they cannot, `origin` in the report is `free`. All means have
  independent Normal(0, 2) priors, including the reference mean.
- If they can, it is `centered`. Subtract the group average from
  independent Normal(0, √2) variables, giving exchangeable means and
  a prior SD of 2 for each pairwise difference.
- If the check is unavailable, automatic model construction stops.
  The location and marginal audits assess contrasts before imposing
  priors or a choice of origin.

For earlier traces or an intentional zero reference mean, specify
`origin="reference"` on `group_scale`. This fixes the reference at
zero and puts independent Normal(0, 2) priors on the remaining means.
On an externally anchored scale this can change fitted probabilities.
The archived two-school example explicitly retains this earlier prior.
Refit when changing the origin rule. All group SDs have HalfNormal(1.5)
priors. Each unit
has one standard normal deviation shared by its repeated ratings. Fixed loadings
and the unit observation scale determine the measurement unit. Free A and
severity coefficients have the priors of the enclosing rater model. The A matrix
can share selected item/step effects, introduce group shifts, or fix calibrated
coefficients via `fixed`. List invariant raters by their original labels. An
empty list allows every observed group/rater cell its own severity. With shared
role IDs, only people who received ratings enter the group ability distribution.
Pass draws from this hierarchy to the fitted `scale.report(..., trace=trace)`
so the report uses the same invariance constraints as the fit.

| Report field or target | Interpretation |
|---|---|
| `population_mean_difference` | Target minus reference. `location_support` checks for compensation by rater and rubric shifts holding deviations and SDs fixed. If linked, the additional local check allows group SDs to vary. `distribution_unverified` means this second check failed or exceeded its budget. `local_only` under `marginal_support` indicates local evidence at design probes using category probabilities and available repeated-score moments. Even a passing check cannot prove global uniqueness or mean ordering. A proper prior can still give an interval. |
| `finite_unit_mean_estimable` | For that same direction, can the **average of the observed units** be compared with each unit level completely free? Each distinct unit has equal weight irrespective of its number of ratings. This stronger check can fail even when a common distribution within each group links its mean. |
| `reference_sd`, `group_sd`, `variance_ratio` | The SD of each population and the target/reference **variance** ratio computed in each draw. Their interpretation depends on the normal population model and the information in repeated ratings. Location rank gives no verdict on variance precision or identification. |
| `relative_severity_difference` | The requested rater difference in the target group minus that difference in the reference. `observed` is conditional on the specified measurement equalities. If both raters are declared invariant, the difference is exactly zero by construction. Omit `difference` for population targets alone. |

`not_evaluated` marks an audit exceeding the reduced rank calculation limit.
`mean`, `low95`, `high95` and `width95` summarize posterior draws conditional on
the chosen scale. For `variance_ratio`, the reference SD has positive posterior
density near zero under the half-normal prior. Its inverse second moment is
infinite, so `mean` and `mean_change` stay blank. Use `median`, `low95`,
`high95` and `median_change`. Quantiles are interpolated on twice the log SD
difference and transformed back. `log_median_change` compares log medians.
Recompute from draws when a saved summary contains only the old mean. Preserve `constant_data` alongside the labelled posterior
when reloading. A report checks the reference, invariance assumptions and
measurement data against the fitted specification. See the [two-school comparison](../examples/peer_pymc/group_scale.py)
and [all seven audit conditions and four sampled fits](../examples/peer_pymc/group_scale_results.csv).

### Compare assumptions on the same observed ratings

`compare_assumptions` holds the observed sample and signed comparison constant.
For example, how does the estimated B minus A population mean change when a
different rater links the two schools? Starting with the grouped model above,
give each assumption a name and choose a baseline.

```python
scenarios = {
    "R1 shared": model.group_scale(reference="A", invariant_raters=["R1"]),
    "R3 shared": model.group_scale(reference="A", invariant_raters=["R3"]),
    "rubric only": model.group_scale(reference="A"),
}
target = dict(target="population_mean_difference", group_difference=("B", "A"))
result = mfrmpy.compare_assumptions(ratings, scenarios, baseline="R1 shared", **target)
print(result["summary"][["scenario", "support", "finite_unit_mean_estimable"]])
```

The core install computes the design audit. Supply a mapping such as
`traces={"R1 shared": trace_r1, "R3 shared": trace_r3}` to add posterior means,
equal-tailed 95% limits and widths for the available fits. The summary reports
`mean_change` as each posterior mean minus the baseline mean, in the target's
units. Each interval applies to its own scenario. Missing posterior summaries
leave the corresponding estimates and changes blank.

| Target | What stays fixed across scenarios |
|---|---|
| `population_mean_difference` | The ordered groups, reference, trait, units being measured and Q loadings. The audit reports whether the population locations are linked and whether the observed units' mean difference is estimable. |
| `variance_ratio` | The same population specification for the comparison, with the first group's variance divided by the reference variance. The location audit gives no identification or precision test for this ratio. |
| `severity_difference` | The ordered rater pair, and for grouped models the ordered group pair. With both pairs the target is the first group's rater difference minus the second group's. Positive severity means stricter ratings. |

For a severity comparison, inspect the matched ratings themselves. In the school
example, this retrieves both raters' scores on the same works and items. An
indirect path through other raters can support a comparison with no direct match.
The rank audit includes all retained ratings. Population targets leave
`direct_match` and `n_direct_ratings` missing.

```python
raters = mfrmpy.compare_assumptions(
    ratings, scenarios, target="severity_difference",
    difference=("R3", "R1"), group_difference=("B", "A"),
)
refs = raters["ratings"]
positions = refs.loc[refs.scenario.eq("R1 shared") & refs.direct_match, "row_position"]
print(ratings.iloc[positions])
```

Use `result["summary"].to_csv(..., index=False)` and later supply the loaded
table as `saved=` to replay the estimates. Supply one row per saved scenario and
one target per call. Rebuild each fitted specification in its original event
order. The common ratings table passed to the comparison can be reordered and
can have duplicate index labels. The API checks the retained IDs, scores and
multiplicity for each scenario, recomputes the audit and refers to zero-based
positions in this supplied table. Preserve text IDs when reading CSV files.
Analyze a changed sample in its own comparison.

An identifier binds saved summaries to the named scenario, measurements, and
target. For custom PyMC graphs, give different priors distinct scenario names
and retain the fitted graph settings and trace provenance. Their interpretation
and severity scale depend on those external settings. The two-school example
and 40-person peer example replay 12 summaries using the core install.
[Runnable examples and original ratings](../examples/peer_pymc/README.md#同じ対比で仮定を替えて元の評定まで確かめる)

## Reproduce category probabilities and severity contrasts

For a particular task, criterion and rater, `category_design` shows how their
coefficients determine the probability of each rubric score at a specified
ability. Use the `analysis` from *First analysis* above or a restored `.mfrm`.

```python
from scipy.special import softmax
import numpy as np

profile = {"Rater": "R1", "Task": "Task1", "Criterion": "Content"}
d = analysis.category_design(levels=profile, theta=0.4)
print(d["origins"], d["population"], d["anchors"], d["group_anchors"])
print(d["terms"])       # term number, facet, level, transition and coefficient in logits
print(d["A"])           # rows are rubric scores, columns are the numbered terms
print(d["categories"])  # B (ability weight) and conditional probability
z = d["A"] @ d["terms"]["Estimate"] + d["categories"]["B"] * d["theta"]
np.testing.assert_allclose(softmax(z), d["categories"]["Probability"])
```

Check `withheld_reason` first. An MML profile needs numerical evidence at
both quadrature orders for the calibration it uses. A failed stationarity
or score stability check leaves the coefficients and probabilities blank.
Refit with tighter optimizer settings or a finer rule, then check again.
A posterior SD failure alone does not invalidate a fixed-theta prediction.

For rubric score `s`, the ability weight is `k = s - rating_min`. A difficulty
or severity has weight `−k`. A facet in `positive_facets` has weight `+k`.
Each fitted JMLE interaction contributes its selected cell's signed estimate
from the interaction table with weight `+k`. The separate joint MML model
also uses weight `+k` for its interaction cell. Each step up to that score has weight `−1`.
RSM uses one shared ladder, and PCM uses the ladder of the selected step-facet
level. In both models the steps in each ladder sum to zero. The output uses
expanded level coefficients at calculation precision. The A and B weights
follow TAM's category-logit equation. [TAM model and design arrays](https://alexanderrobitzsch.github.io/TAM/reference/tam.mml.html#details)

A fixed effect gives each observed rater a coefficient. A centering constraint
sets its origin. With the JMLE defaults, rater severities sum to zero over
raters with equal weight and person locations are free. For MML, `population`
records the mean and fixed SD of the integrated normal ability distribution.
The probabilities above condition on the supplied `theta` in canonical logits
for either estimator. With `noncenter_facet="Person"` MML centers all unanchored
structural facets while also fixing the ability mean at zero. For the
`Item + Rater + step` comparison with ConQuest's `lconstraints=cases`, use
`noncenter_facet="Item"` and match the population variance. A level anchor or
group-mean anchor sets the origin of its facet. [ConQuest location constraints](https://conquestmanual.acer.org/s4-00.html)

To reconstruct the severity difference, combine the rater coefficients from the
two profiles using the weights from the assignment check.

```python
audit = mfrmpy.check_rater_contrast(
    data, person="Person", facets=["Rater", "Task", "Criterion"], score="Score",
    rater="Rater", difference=("R1", "R3"),
)
severity_difference = 0.0
for term in audit["contrast_weights"]:
    selected = dict(profile, Rater=term["rater_level"])
    design = analysis.category_design(levels=selected)
    row = design["terms"].query("Kind == 'facet' and Facet == 'Rater'")
    severity_difference += term["weight"] * row.Estimate.item()
print(audit["status"], severity_difference)  # R1 minus R3 in severity logits
```

For a fitted `joint_settings` model, pass `joint=True` to use its own main
effects, steps and interaction cell. For a difference between two groups,
request the same pair of facets in `check_rater_contrast`, select each of
the four profiles and apply its weight to the `interaction` row. Use
`shared_work_locations=True` when the same works were scored at both levels
and share a modeled location. Main effects cancel in this contrast. For
example, cells with coefficients `(+h, −h)`
in the first group and `(−h, +h)` in the second give a severity contrast
of `−4h`, because a positive cell coefficient raises the score.

### Estimate a prespecified two-school rater contrast

When each participant belongs to a single school, `joint_settings` can withhold
the whole interaction fit even if `check_rater_contrast` reports `observed` for
the specified difference. In the two-school example, the same fixed-SD RSM can
be fitted by using one severity level per school–rater pair and centering the
shared item effects. Take the severity difference within each school, then
subtract the two differences. Each school's location cancels in this contrast.

Use [the school comparison](../examples/extensions/gap.py) in the
[exercise folder](#choose-an-extension-by-question) with the preview. It runs the
assignment check, builds the composite facet and saves the **prespecified
contrast** even when a numerical check withholds the interval.
From the source distribution run `python examples/extensions/gap.py`.
The two school exercises use separate synthetic datasets.

The example uses a synthetic assignment on a common 1–5 rubric.
`prepare_rater_dff_data(data, rater="Rater", group="School", cell_facet="SchoolRater")`
copies the data and builds the composite levels from the trimmed IDs.
Rows with a missing or blank rater or group keep a missing composite level.
Check the original columns for infinite values and numeric NaNs that are
treated as values. If an older group comparison used these IDs, correct
the original columns, rebuild the composite levels and refit.
Fit an unanchored unit-weight RSM
with fixed-SD MML (SD 1), one common task facet and the composite facet as the
non-centered facet. Keep the original rater and group columns in the input.
For a model-based interval, request `interval_requests=[dict(facet="SchoolRater")]`
when fitting. Check the assignment with `check_rater_contrast` before fitting.

```python
# model is the retained composite-facet fit described above.
analysis = model.with_rater_dff(rater="Rater", group="School", cell_facet="SchoolRater",
    difference=("R3", "R1"), group_difference=("B", "A"),
    important_difference=0.5, interval_level=0.95,
)
analysis.save("dff-example.mfrm")
restored = mfrmpy.load_project("dff-example.mfrm")
print(restored.tables(kind="rater_dff")[0][1].to_string(index=False))
restored.plot(kind="rater_dff")  # requires the figures extra
restored.plot("rater_dff", view="difference", style="halfeye")
restored.plot(kind="rater_dff", view="support", level="R3")
restored.export("dff-tables", format="csv")
```

The example uses +0.5 logits as an illustrative signed reference. Choose a
substantively meaningful value before inspecting the result. The target is
(R3 − R1) in B minus (R3 − R1) in A. Reversing one pair reverses the sign,
so also reverse the reference to ask the same question. With
`important_difference`, the table reports `IncludesZero` and
`IncludesImportantDifference`. Both are missing when no interval can be
shown. The reference is optional and does not trigger a test of equivalence.

`interval_level` selects a retained full-facet review. Omit it when only one
level is saved. With multiple levels and no selection, or with no matching
review, an otherwise supported point is returned with a reason. To calculate
the review for another level from the retained fit, use
`model = model.diagnose(outputs=[], interval_requests=[dict(facet="SchoolRater", level=.90)])`
and select `interval_level=.90`. Half-eye shading uses the retained SE, even
for intervals other than 95%. No interval means no shading.

The support view shows score frequencies and distinct works per group.
With a roster it also compares directly shared works for the requested
pair against the plan. A `level` filter affects only the rater counts and
score frequencies. Repeating the same ordered comparison without a new
roster keeps its plan. A different comparison needs its own roster.
Omit `level` to display up to `top_n` raters per page (default 40).
`index=0` selects the first page. The two requested raters come first,
then the remaining raters in label order. Score colors use the same
frequency scale on all pages, including single-rater views.

```python
review = model.with_rater_dff(
    rater="Rater", group="School", cell_facet="SchoolRater",
    difference=("R3", "R1"), group_difference=("B", "A"), min_ratings=10,
)
counts = review.tables("Group DFF category use")[0][1]
print(counts.drop_duplicates(["Rater", "Group"])[
    ["Rater", "Group", "RaterRatings", "RaterWorks", "CountStatus", "MeetsBothGroups"]
])
pages = [dict(kind="rater_dff", view="support", top_n=10, index=i)
         for i in range((counts.Rater.nunique() + 9) // 10)]
review.export("group_counts.zip", format="zip", kind="rater_dff", plots=pages)
```

The optional `min_ratings` counts ratings per rater in each group. The
example uses 10 for illustration. `CountStatus` reports `no_ratings`,
`below_min_obs` or `met`. `MeetsBothGroups` checks both group counts for
the same rater. Without a minimum, positive counts are labelled `observed`.
These flags describe assignment coverage only. They never remove a rating,
select a test or prove that a contrast is identifiable.

The table includes zero frequencies for unused categories and for a rater
absent from one group. It also includes raters found only in a supplied
roster. `Ratings` counts the fitted rows at one score. `GroupRatings` and
`RaterRatings` count all included ratings in the group and by the rater
within that group. `GroupWorks` and `RaterWorks` count distinct work IDs.
`SharedWorks` counts the rater's works scored by anyone else in that group.
`PairSharedWorks` counts the intersection for the requested pair. Totals
repeat across categories, so take each total once.
Rows excluded during fitting, including missing composite IDs, cannot
contribute to these counts. Reopening a project checks the shared-work
paths against the fitted rows in each group. A path in both groups is
necessary. The original design check must also support the contrast
after accounting for other facets. If the evidence conflicts, the table
retains the requested level and signed reference, marks assignment support
as `unverified` and leaves estimates and interval membership blank.
Repeat `with_rater_dff()` and supply the roster again if one was used.
Fixing the composite facet at zero in `dummy_facets` withholds the DFF
estimate even when the observed design supports the contrast.

`with_rater_dff` returns an analysis with one ordered contrast request and its
assignment evidence. Point estimates and model-based intervals are read from
the fit and its retained numerical evidence without refitting. The same
result and the shared-work table appear in the CSV and offline HTML report.
New requests also retain category counts by group and rater and show how many
shared works have all ratings at a rubric endpoint. The assignment check
after excluding those works describes support relevant to CML. Interpret
the MML estimate and interval with their own fit diagnostics.
Pass `planned_assignments=roster` to retain the planned-versus-observed
diagnostics in `.mfrm` and include them in its tables, CSV and HTML.

When the observed assignments cannot identify the difference, check which
missing rating could restore it on its own. Use the original work, rater,
group and task IDs in the roster. A score column is unnecessary.
For a two-group DFF report, supply the roster for those two groups.
The coverage table lists the requested groups, while the structural
check uses the entire supplied roster.

```python
planned = model.with_rater_dff(
    rater="Rater", group="School", cell_facet="SchoolRater",
    difference=("R3", "R1"), group_difference=("B", "A"),
    planned_assignments=roster,
)
print(planned.tables("Group DFF assignment coverage")[0][1])
planned.plot("rater_dff", view="restoration", presentation="explained")
```

`RestoringCells`, `InsufficientCells` and `UncheckedCells` count the **Yes**,
**No** and **?** cells in each requested group. A blank is outside the set
of missing ratings. Use `level="R3"` to focus on one rater. The figure
shows up to `top_n=40` rows by default, with rows containing a **Yes** first.
Select further pages with `index=1`, `index=2` and so on.
The assignment discrepancies table retains every missing cell. When the
observations already identify the difference, the individual checks are
unnecessary and the missing cells remain unchecked. This is a structural
check. It cannot predict a score or guarantee a finite estimate or a narrow
interval. It does not change the fitted data.

If the assignment cannot identify the contrast, the result and the figure
show why it is withheld. A supported fit with an unavailable information
review can return a point estimate and the reason the interval is withheld.
Request all composite levels with `dict(facet="SchoolRater")` to retain
the information needed here. A named contrast at the same confidence
level can coexist with this request. On its own it leaves this diagnostic
with a point estimate and an explanation of the missing interval.
Individual composite-level intervals still follow their own connectivity
checks. The shown Wald result is a model approximation with
`CoverageQualified=False` and `SupportsFormalInference=False`. The validation
report gives the allocations and effect sizes evaluated for coverage.
In the 20-shared-person simulation, increasing one school's generating ability
SD from 1 to 1.5 reduced correct-direction detection of a true +0.5 logit
contrast from 29.4% to 14.6% under fixed-SD MML.
[School ability variance sensitivity analysis](https://github.com/Ryuya-dot-com/mfrmpy/blob/ebe355c1476e5de94a41cc0de9f5a55ac04c56d3/validation/m5a_school_variance.md#能力sd差と真のdffが共存する場合)

The [group DFF interpretation example](https://github.com/Ryuya-dot-com/mfrmpy/blob/ebe355c1476e5de94a41cc0de9f5a55ac04c56d3/validation/m5a_dff_report.md) uses
the same ratings to compare the MML interval with a conditional likelihood
interval from mfrmr. It traces the shared work IDs back to ratings by task and
reopens a second project with one school's shared ratings missing. An interval
spanning zero can still include differences large enough to matter.

For exploratory item checks, the worked example also requests
`bias_requests=[dict(facet_a="SchoolRater", facet_b="Item")]`. The table
reports conditional `BiasSize` in logits on the first facet's scale. With
the usual negative sign for SchoolRater, positive values mean stricter
scoring than predicted by the fixed calibration. Use these shifts to inspect
tasks and rubric use in the shared works. The
prespecified contrast has its own severity direction and full-information
SE. The mfrmr residual comparison instead reports differences in score units.
[Worked example and interpretation](https://github.com/Ryuya-dot-com/mfrmpy/blob/ebe355c1476e5de94a41cc0de9f5a55ac04c56d3/validation/m5a_direct_overlap.md#公開python-apiで指定対比の点推定を再現する)

### Compare a returning rater across years

The [Japanese walkthrough](https://github.com/Ryuya-dot-com/mfrmpy/blob/ebe355c1476e5de94a41cc0de9f5a55ac04c56d3/examples/rater_comparisons/README.md) reproduces two annual comparisons from saved analyses and traces their estimates to the shared recordings.

For an annual comparison of a returning rater, keep one `Recording` ID per
performance, including when the same recording is scored again. Use a separate
`RaterYear` level for each rating year and rater. The annual example checks the
observed link and requests `B-R3` minus `A-R3` with `interval_requests`, while
allowing the location of new works to differ by their presentation year.
[Annual recording example](https://github.com/Ryuya-dot-com/mfrmpy/blob/ebe355c1476e5de94a41cc0de9f5a55ac04c56d3/validation/m5b_annual_drift.md)

When selecting recordings by their earlier scores, retain the original ratings
for all eligible recordings and record the selection by score band and rater
pair. In the 24-recording simulation, selecting the highest- or lowest-scoring
recordings within each rater pair increased false positives under ordinary CML
even though the assignments supported the contrast. With fixed-SD MML,
sampling across all three score bands met the prespecified coverage criterion
at both tested drift values.
[Replay selection and interval coverage](https://github.com/Ryuya-dot-com/mfrmpy/blob/ebe355c1476e5de94a41cc0de9f5a55ac04c56d3/validation/m5b_annual_drift.md#共通録画を片側の得点帯から選ぶ場合)

Compare category use across rater-year levels when interpreting a severity
change. In the five-category replay simulation, a change in one rater's use
of category 4 appeared as a change in severity under shared-step RSM. A
PCM with `step_facet="RaterYear"` can estimate separate steps subject to
category support in each rater-year. Use the retained category counts and
interval holds to check which step sets the observed scores can support.
[Annual category-use experiment](https://github.com/Ryuya-dot-com/mfrmpy/blob/ebe355c1476e5de94a41cc0de9f5a55ac04c56d3/validation/m5b_annual_drift.md#カテゴリの使い方が年度によって変わる場合)

The [annual anchor-sensitivity example](https://github.com/Ryuya-dot-com/mfrmpy/blob/ebe355c1476e5de94a41cc0de9f5a55ac04c56d3/validation/m5b_anchor_report.md)
compares the unanchored estimate with fixing two raters to their old values,
removing each anchor, and fixing only their mean within each year. From a
repository checkout, reopen the retained example without fitting:

```bash
python -m validation.m5b_anchor_report validation/evidence/m5b_anchor_sensitivity_example.mfrm --read
```

The API can reproduce the conditional and shared-calibration
intervals directly. Keep `Recording` stable for the same recorded performance,
`RatingYear` for the scoring occasion, `WorkYear` for the presentation cohort,
and a unique `Event` ID for each actual rating. A new rating of the same recording
has a new event ID. The following assumes `RaterYear` contains labels such as
`A-R1`, and that both years use the same 1–5 rubric:

```python
settings = dict(person="Recording", score="Score", rating_min=1, rating_max=5,
                method="MML", population_prior_sd=1., quad_points=61, reltol=1e-12)
source = mfrmpy.fit(ratings.query("RatingYear == 'A'"), outputs="standard", **settings,
                       facets=["Rater"], noncenter_facet="Rater")
base = mfrmpy.fit(ratings, outputs="standard", **settings, facets=["WorkYear", "RaterYear"],
                     noncenter_facet="RaterYear", positive_facets=["WorkYear"])
anchors = []
for rater in ("R1", "R2"):
    terms = source.category_design(levels={"Rater": rater})["terms"]
    value = terms.loc[terms.Facet.eq("Rater"), "Estimate"].item()
    for year in ("A", "B"):
        anchors.append(dict(Facet="RaterYear", Level=f"{year}-{rater}",
                            Anchor=value, Source="Year A calibration"))
linked = base.with_anchor_sensitivity(rater="RaterYear", difference=("B-R3", "A-R3"), occasion="RatingYear",
    intervals=True, important_difference=.5,
    scenarios={"Previous values": dict(anchors=anchors, calibration=dict(
        kind="shared", analysis=source, rating_id="Event", facet="Rater",
        level_map={f"{year}-{rater}": rater for year in ("A", "B")
                   for rater in ("R1", "R2", "R3")}))},
)
linked.export("annual.out", format="out", kind="anchor_sensitivity")
linked.export("annual.zip", format="zip", kind="anchor_sensitivity",
                     plots=["anchor_sensitivity"])
# This synthetic calibration uses event and occasion labels beyond the main model.
linked.save("annual.mfrm", include_extra_data=True)
```

`calibration.facet` names the source facet. `level_map` maps **every receiving
rater level** to a source level, including the free target rater for event
matching. Only the entries in `anchors` are fixed. Mapping `A-R1` and `B-R1`
to `R1` uses the same estimated value twice, with its full covariance; these
are not independent calibration estimates. Source and receiving rater signs
and rating scales must agree. Other source facets must have matching names
and signs in the receiving model. The source must be an unanchored fixed-SD
RSM/MML. Use centered calibration or matching noncentered origins for
direct links. An explicit mapping also permits a different source rater facet.
The fixed values must match the source's unrounded native logit estimates.

The optional `occasion` column identifies the distinct occasions of the two
selected contrast levels and adds an all-work overlap table. It does not change
the estimator or certify that the design supports an annual contrast. When you
supply both `occasion` and `rating_id`, include the occasion column in both
inputs, even if rater names already match. The same event ID must refer to
the same occasion, work, rater after mapping, other source facets and score.

The retained example distinguishes three counts: 60 recordings shared between
calibration and the receiving analysis, 120 reused rating events, and 6
recordings scored in both years. The R3-to-R3 comparison path uses 4 of those
6 recordings. They are different types of overlap. `OverlapWorks`,
`ReusedRatings`, `CalibrationLevelMap`, variance components and the occasion
table preserve these distinctions through saving and all report formats.

The [ordinary-API example](https://github.com/Ryuya-dot-com/mfrmpy/blob/ebe355c1476e5de94a41cc0de9f5a55ac04c56d3/validation/evidence/annual_api/annual_drift.out)
returns +0.203 logit without anchors and −0.703 with previous values fixed;
the conditional and shared-calibration SEs are 0.334 and 0.314. Its
[confounded counterpart](https://github.com/Ryuya-dot-com/mfrmpy/blob/ebe355c1476e5de94a41cc0de9f5a55ac04c56d3/validation/evidence/annual_api/annual_mode_confounded.out)
withholds the contrast when rating occasion and live/video mode coincide,
including when only previous-year rater values are fixed. The default plot is a
color-coded forest of the selected individual levels. An explicitly selected
difference plot also shows the signed important-difference line. A sampling-error adjustment does not
remove bias from anchored raters whose severity actually changes.

The public-API check reproduced 18 cases from the existing annual experiments;
it is not a new coverage study. `CoverageQualified=False` and
`SupportsFormalInference=False` remain explicit. Use the
[annual calibration conditions and coverage results](https://github.com/Ryuya-dot-com/mfrmpy/blob/ebe355c1476e5de94a41cc0de9f5a55ac04c56d3/validation/m5b_estimated_anchors.md),
not single-year evidence or the overlap count alone. Older files without these
interval records remain point-only in the ordinary API; the special validation
record in the earlier example is not silently promoted into an API interval.

### Choose the comparison display

The default for `anchor_sensitivity`, including the automatic HTML and ZIP
figures, is **only a color-coded forest of the selected rater levels**.
Colors and marker shapes identify the levels. Each scenario has its own panel
and states its origin: an unanchored fixed person mean and an estimated person
mean located by anchors are different reference systems. Conditional and
calibration-propagated uncertainty appear as separate labelled rows.

```python
# Default: individual B-R3 and A-R3 estimates and their retained intervals.
fig = linked.plot("anchor_sensitivity")

# Explicit alternatives, independent choices of target and display form:
delta = linked.plot("anchor_sensitivity", view="difference")
support = linked.plot("anchor_sensitivity", view="support")
halfeye = linked.plot("anchor_sensitivity", style="halfeye")
three = linked.plot("anchor_sensitivity",
                    levels=["A-R1", "A-R3", "B-R3"])
level_table = linked.tables("Anchor sensitivity levels")[0][1]
plots = [{"kind": "anchor_sensitivity", "view": view}
         for view in ("levels", "difference", "support")]
html = linked.report("html", plots=plots)
linked.export("chosen_figures.zip", format="zip", kind="anchor_sensitivity", plots=plots)
```

The support view counts shared works along one observed path between
the two rater levels. Indirect links can overlap. Do not sum them.
With `occasion`, the last bar counts every work observed on both occasions,
regardless of rater. In the annual example the selected pair shares four
recordings while the two occasions share six. Neither count establishes
identification when occasion and scoring mode coincide.

Each row gives the number of fixed levels and group-mean constraints,
assignment support and the signed difference or a hold. The optional
calibration columns count works in the calibration sample and how many of
them are also in the receiving analysis. These counts are distinct from
the shared recordings in the bars. The interval and constraint tables
provide the uncertainty, anchor values and sources.

The x-axis uses native coefficients in logits. With `FacetSign=-1`, larger
values lower predicted scores (greater severity); with `+1`, the direction is
reversed. Pointwise intervals are normal approximations, not simultaneous
intervals. Fixed anchors appear as fixed points under conditional uncertainty;
propagation can give them nonzero calibration uncertainty. Half-eye shading is
explicitly a normal approximation from the estimate and SE, not posterior draws
or an empirical distribution. No additional density dependency is required.

Individual interval overlap does **not** determine whether the difference
excludes zero. The saved `level_estimates` contain the native estimates and
joint covariance for every fitted rater level, with anchor sensitivities and
joint work contributions when available. The first row of each combination of `Scenario` and `Basis` carries
`JointCovariance` and its `LevelOrder` when available. Read them together
before filtering to particular levels. They recover the contrast variance as
`V[first, first] + V[second, second] - 2*V[first, second]`. The original difference
table remains the direct source for the prespecified comparison and its signed
important difference. The important-difference line is absent from the level
plot because it is a threshold for a difference, not for a native level.

These individual intervals have not received a separate coverage qualification;
`CoverageQualified=False` remains explicit. Existing contrast simulations are
not evidence for individual-level coverage. Old files without level records
recover baseline points from the saved fit, withhold unavailable alternate
levels/intervals with a reason, and never refit or split a contrast SE into two
individual SEs. Their retained differences remain available via
`view="difference"`. To customize beyond these choices, use the public tables
and the plotting library of your choice.

### Compare alternate anchor settings

`with_anchor_sensitivity` takes an unanchored fixed-SD MML RSM and fits
each supported alternative to the same ratings. Supply a label for each
scenario and document the source of each fixed value with `Source`. The
example below uses illustrative anchor values. Formula-based reference fits
reuse their resolved design for the alternative fits. A positive severity
difference means the first level lowers the expected score more, for either
facet orientation. If the model fixed the selected facet at zero with
`dummy_facets`, `AssignmentSupport="fixed_by_model"` appears with a blank
estimate. The reference fit and any shared calibration fit require a fixed
population SD.

```python
import mfrmpy

reference = mfrmpy.fit(
    mfrmpy.load_example(), outputs="standard", person="Person", facets=["Rater", "Task", "Criterion"],
    score="Score", rating_min=0, rating_max=5, method="MML",
)
fixed = [
    dict(Facet="Rater", Level=level, Anchor=value, Source="Illustrative calibration")
    for level, value in (("R1", -0.4), ("R2", 0.2))
]
mean = [
    dict(Facet="Rater", Level=row["Level"], Group="reference", GroupValue=-0.1,
         Source="Illustrative calibration")
    for row in fixed
]
analysis = reference.with_anchor_sensitivity(rater="Rater", difference=("R3", "R1"), scenarios={
        "Fixed R1 and R2": dict(anchors=fixed, leave_one_out=True),
        "Group mean": dict(group_anchors=mean),
    },
)
for title, frame, note in analysis.tables("anchor_sensitivity"):
    print(title, frame)
analysis.save("anchors.mfrm")
```

Set `leave_one_out=True` inside a scenario with at least two distinct
constraints. The full scenario is followed by one alternative per constraint.
Each alternative gets its own assignment check before fitting. One group
mean counts as one constraint. With a shared calibration and a `level_map`,
omitting R1 drops all fixed levels mapped to that source estimate, such as
both A-R1 and B-R1. An independent calibration uses the covariance
submatrix for the remaining levels, matched by label.

In the first table, `FullScenario` identifies the parent and `OmittedKind`,
`OmittedFacet` and `OmittedAnchor` identify the constraint. `ChangeFromFull`
is the estimate after omission minus the full scenario estimate. It stays
blank if either estimate is unavailable. This change measures sensitivity
to the constraint. It is not a test of whether an anchor is valid.

The contrast and changes from `No anchors` are in severity logits. The
constraints table gives the native model sign, value, source and target
levels. A group mean uses one equation for its listed levels. The shared-work
table traces the observed path. `AssignmentSupport` also checks the full
facet structure, so a shared-work link can coexist with an unidentified
contrast. If the constraints already determine the contrast, the table
gives `fixed_by_anchors` and a reason in place of an estimated difference.

Each alternative inherits the reference fit settings. Use
`noncenter_facet` in a scenario to change which facet carries the free
location, as in the annual example. The scenario table records that choice.
The project stores the fitted points and design evidence for reuse in tables,
CSV and HTML. The [annual validation report](https://github.com/Ryuya-dot-com/mfrmpy/blob/ebe355c1476e5de94a41cc0de9f5a55ac04c56d3/validation/m5b_anchor_report.md)
also documents its separate calculations of shared-calibration uncertainty.

#### Choose a group anchor and check what it identifies

Use a group mean when the external evidence concerns a set of raters
collectively. Each member gets equal weight, regardless of workload.
Give every member of a `(Facet, Group)` the **same** target `GroupValue`,
computed from the reference levels. Include at least two distinct levels
per group. A level cannot also belong to another anchor group or have a
fixed value. Use `Source` in sensitivity scenarios only. The `group` and
`group_difference` options for an interaction contrast serve a different purpose.

A single overall mean can set the origin while leaving a contrast between
disconnected panels unidentified. Separate panel means impose an assumption
about the difference between panels. Check `AssignmentSupport` with and
without these assumptions, including the task and scoring mode in the design.
If the goal is to measure annual change, give each rater a separate level
per year and reserve shared works for an independent check on stability.

To omit a member of a group, specify a new scenario with the remaining
members and recompute their reference mean. Keep the omitted rater's
ratings. Even consistent results across all omissions can miss a shift
shared by the entire group. The [group anchor example](analysis_scope.md#when-all-anchor-raters-change-together)
shows how such a shift affects a rater's annual change and the population
mean. The separate [two-form conversion example](https://github.com/Ryuya-dot-com/mfrmpy/blob/ebe355c1476e5de94a41cc0de9f5a55ac04c56d3/validation/evidence/prompt_anchors/conversion.csv) is a
validation calculation. Group anchors alone do not establish that reported
scores are interchangeable across forms.

### Compare conditional and independent-calibration intervals

Set `intervals=True` to add model-based 95% intervals to the sensitivity
report. An anchored scenario with individually fixed levels of the selected
rater facet can specify `calibration`. This uses those levels to set the
location and fits the receiving population mean. The baseline and alternatives
with only a change in SD use a fixed zero population mean. Inspect
`PersonMean` and `PersonSD` in the comparison table.

- `dict(kind="known")` gives a conditional interval for the specified fixed values.
- `dict(kind="independent", work_ids=calibration_ids, covariance=covariance)`
  gives the conditional and propagated intervals. Supply a pandas DataFrame
  in logit squared with the fixed rater levels as both row and column labels.
  Include the off-diagonal covariance. Declare independence based on how
  the calibration and receiving samples were collected. Supply work IDs as
  strings in the same namespace as the receiving work IDs.
- `dict(kind="shared", work_ids=calibration_ids)` records shared sampling
  units. The table can still show a conditional interval. It withholds the
  independent propagation when sampling units are shared or when the work
  IDs supplied for an independent calibration appear in the receiving fit.
- With the fitted calibration project, `dict(kind="shared", analysis=source)`
  also computes a person-cluster sandwich interval when both fits pass the
  numerical checks. An optional `rating_id` column identifies reused rating
  events. [Shared calibration example](#use-a-calibration-project-with-shared-works)

The following uses synthetic ratings and illustrative calibration inputs.

```python
import mfrmpy
import pandas as pd

ratings = pd.DataFrame([
    dict(Work=f"W{p:02}", Rater=f"R{r+1}", Task=f"T{t+1}", Score=(p+2*r+t) % 3)
    for p in range(30) for r in range(3) for t in range(2)
])
reference = mfrmpy.fit(
    ratings, outputs="standard", person="Work", facets=["Rater", "Task"], score="Score",
    rating_min=0, rating_max=2, method="MML", quad_points=121, reltol=1e-11,
)
fixed = [
    dict(Facet="Rater", Level=level, Anchor=value, Source="Illustrative calibration")
    for level, value in (("R1", -0.2), ("R2", 0.1))
]
covariance = pd.DataFrame(
    [[0.030, -0.012], [-0.012, 0.025]],
    index=["R1", "R2"], columns=["R1", "R2"],
)
independent = dict(
    anchors=fixed,
    calibration=dict(kind="independent", work_ids=["cal:001", "cal:002"], covariance=covariance),
)
analysis = reference.with_anchor_sensitivity(rater="Rater", difference=("R3", "R1"),
    intervals=True, important_difference=0.5,
    scenarios={
        "Independent calibration, SD 1": independent,
        "Independent calibration, SD 1.5": dict(independent, population_prior_sd=1.5),
        "No anchors, SD 1.5": dict(population_prior_sd=1.5),
    },
)
_, table, _ = analysis.tables("Anchor sensitivity intervals")[0]
print(table[["Scenario", "Basis", "Estimate", "SE", "Lower", "Upper", "Reason"]])
```

Use `IncludesZero` and, optionally, `IncludesImportantDifference` to
compare the values still compatible with each model. The latter checks the
signed value supplied by the analyst. The conditional and propagated rows
share one point estimate. A zero calibration covariance recovers the
conditional SE and endpoints. The propagated row also gives the labelled
covariance and the contrast's derivatives with respect to the fixed values.
Group-mean scenarios remain available for point-estimate sensitivity. The
interval table labels available intervals as model approximations. If the
score or information changes too much between quadrature rules, `Reason`
records the failed numerical check.
See the recorded designs and coverage when interpreting them. [Independent
calibration example and validation](https://github.com/Ryuya-dot-com/mfrmpy/blob/ebe355c1476e5de94a41cc0de9f5a55ac04c56d3/validation/m3_anchor_interval_report.md)

### Use a calibration project with shared works

For the same facet names and levels, pass the unanchored, centered, fixed-SD MML RSM calibration project and its
unrounded rater coefficients in native logits. Both projects must use
the same person or work ID for the same sampling unit, matching facet names
and signs, the same rating scale, and unit observation weights. Explicitly mapped
annual levels use the [annual workflow](#compare-a-returning-rater-across-years).
Use consistent work IDs across the two inputs. For example, numeric `1`
in one file and text `"1"` in the other can become the same label. Linking
stops on that ambiguity, even without `rating_id`. Confirm the identity
before converting both columns to text. Prefix local IDs when they
represent different works. Only rows used in each fit enter this check.

If one sample uses numeric IDs such as `1` and the other uses `1.0`,
check the original work register before linking the samples. If a saved
comparison cannot verify this match, the overlap count is blank and the
interval that includes calibration uncertainty is withheld. The conditional
interval treats the anchors as fixed. After reconciling IDs, refit any
sample whose IDs changed and repeat the comparison.

This interval assumes independence across sampling units. When two works by one person
have correlated scores, treating each work as an independent person changes
that assumption.

The following uses the synthetic `ratings` table above. All 30 works occur
in both stages. The receiving sample reuses their T1 ratings plus the T2
ratings for R1.

```python
events = ratings.assign(RatingID=["rating-" + str(i) for i in range(len(ratings))])
settings = dict(person="Work", facets=["Rater", "Task"], score="Score",
                rating_min=0, rating_max=2, method="MML", quad_points=121, reltol=1e-11)
source = mfrmpy.fit(events, outputs="standard", **settings)
receiving = mfrmpy.fit(events.query("Task == 'T1' or Rater == 'R1'"), outputs="standard", **settings)
anchors = []
for rater in ("R1", "R2"):
    terms = source.category_design(levels=dict(Rater=rater, Task="T1"))["terms"]
    value = terms.loc[terms.Facet.eq("Rater"), "Estimate"].item()
    anchors.append(dict(Facet="Rater", Level=rater, Anchor=value, Source="Calibration sample"))
linked = receiving.with_anchor_sensitivity(rater="Rater", difference=("R3", "R1"), intervals=True,
    scenarios={"Shared works": dict(anchors=anchors, calibration=dict(
        kind="shared", analysis=source, rating_id="RatingID"))},
)
_, intervals, _ = linked.tables("Anchor sensitivity intervals")[0]
print(intervals[["Basis", "ReusedRatings", "Estimate", "SE", "SharedCrossTerm", "Reason"]])
```

`RatingID` is an event identifier unique within each input. Separate ratings
of the same work have different event IDs, even if their scores agree.
Omitting `rating_id` leaves the reused rating count unknown. Person IDs still
determine which contributions are paired. With only a list of IDs or an
anchor covariance matrix, the conditional interval can be reported and the
shared interval carries a hold reason.

**Reopening earlier projects.** Through 0.4.1.dev8, matching rater names
without a `level_map` could bypass the occasion check. If you supplied both
`occasion` and `rating_id` this way, a positive `ReusedRatings` count is
now blank until verified. The count has no role in the work-based SE.
Open the receiving and calibration projects, verify their work IDs and
repeat `with_anchor_sensitivity(...)` with the original scenarios and
occasion column. This refits the alternatives. Save under a new name.
If the work IDs themselves were ambiguous, correct the original data and
refit the affected projects first. The saved comparison alone cannot
recover the calibration input's original ID types or occasion labels.

The `shared_calibration` row combines calibration and receiving variance
with their signed cross term. Its SE may increase or decrease. The report
retains the source identity and the contributions of each sampling unit, so
the interval, or its hold reason, survives saving and exporting. A common
source of uncertainty in annual comparisons is a change in the anchored
rater's severity itself. A sampling-error adjustment assumes the fixed
values apply to the receiving sample. [Single-year validation](https://github.com/Ryuya-dot-com/mfrmpy/blob/ebe355c1476e5de94a41cc0de9f5a55ac04c56d3/validation/m3_shared_anchors.md) · [Annual anchor sensitivity](https://github.com/Ryuya-dot-com/mfrmpy/blob/ebe355c1476e5de94a41cc0de9f5a55ac04c56d3/validation/m5b_anchor_report.md)

### Check coefficient availability

Inspect `withheld_reason` when estimates or probabilities are missing.
`baseline_state` records the baseline fit's qualification. For a joint model
`joint_interval_reason` reports the selected cell's interval hold separately.
Choosing an unobserved combination of known levels evaluates the model at
that combination. The assignment check describes the observations that can
support a rater comparison. The dense design is limited to five million entries
per requested profile.

## Models and supplementary requests

`fit()` uses the shared application estimators and returns an `Analysis`.
The table lists its MFRM settings.

| Setting | Meaning / default |
|---|---|
| `person_col` (`person`), `facet_cols` (`facets`), `score_col` (`score`) | Identify the person, facets and score. Use a list for `facets` or use a `design` formula in its place. |
| `rating_min`, `rating_max` | Required integer rubric endpoints (`int` or `numpy.integer`), minimum < maximum |
| `model`, `method` | RSM or PCM with JMLE, MML or the [FACETS comparison option](#facets-comparison-scope). Defaults to RSM and JMLE. |
| `facets_xtreme` | Per-person total adjustment in (0, 1), below 0.5 for a single binary observation. Defaults to 0.3 for FACETS and is disabled for plain JMLE. Incompatible with MML. |
| `step_facet` | Required for PCM; one selected facet with separate step structures |
| `maxit`, `reltol` | Iteration limit per fit (400) and stopping tolerance (1e-6, or 1e-11 for JMLE with interval requests at fit time or for `"auto"` or `"adaptive"` MML quadrature). EM counts outer iterations. Hybrid shares the limit between EM and Direct. [Check the iteration budget](#check-and-refine-mml-quadrature). |
| `population_sd` | Ordinary MML uses `"fixed"` by default. Use `"estimate"` to fit the population SD. |
| `mml_engine`, `population_mean` | Ordinary MML uses EM with fixed SD, Hybrid with estimated SD, and Direct by default for automatic or adaptive quadrature. The default mean setting (`"auto"`) fixes the mean at zero for unanchored models. |
| `quad_points`, `population_prior_sd` | Use 31 points by default or 61 when estimating SD. Choose `"auto"` to check and refine a common grid or `"adaptive"` to start with 15 points per person. Fixed population SD defaults to 1.0. |
| `noncenter_facet`, `positive_facets` | Non-centered reference facet (first facet for ordinary unanchored MML with automatic mean, Person for JMLE) and optional list of facets given additive `+1` leniency/easiness orientation |
| `design` | Optional formula-style facet specification string, e.g. `"Rater + Task + Rater:Group"`; an alternative to `facet_cols` / `facet_interactions` / `dummy_facets` (specify the facet design once) |
| `facet_interactions`, `dummy_facets` | Optional two-way interaction pairs fitted inside the JMLE model, and facets whose main effect is fixed at zero |
| `anchors`, `group_anchors` | Fixed-level / group-mean anchor records under the existing identification rules |
| `compute_pca` | Optional residual diagnostics; default `False` |
| `umean`, `uscale` | Reporting origin (0) and positive scale multiplier (1); canonical logits are retained |
| `progress` | Optional callback receiving phase names. The first MFRM fit uses a snapshot of the input taken before the first notification. |

Keep `keep_original=True`. For estimated SD the default engine is Hybrid unless using automatic quadrature.
Use `population_sd="estimate"` in the request and check `PopulationSDMode` in
`summary()`. Use `mfrmpy.types.AnalysisSettings` for the input keywords. Bounded GPCM and
latent regression remain outside this interface. Check the returned
qualifications even when optimization converged.

For MML person scores and reliability, the screening codes in
`StatusReason` begin with `stat.mml_estimated_sd.` when the population SD
was estimated and `stat.mml_fixed_sd.` when it was fixed. Both remain
screening diagnostics. Reopen an rc1 project to regenerate these tables
with the fitted setting. Existing CSV and Word exports retain their original
labels until you export them again.

### Check a rater on a particular task

Start with the [quick start](../README.md#quick-start) or reopen its saved
project as `analysis`. To check whether the fitted main effects explain
each rater's scores on each task, keep the calibration fixed and estimate
only the local shifts. Use your own facet names in the request.

```python
screen = analysis.diagnose(
    outputs=[], bias_requests=[dict(facet_a="Rater", facet_b="Task")]
)
for title, cells, note in screen.tables("bias"):
    print(title)
    print(cells.to_string(index=False))
    print(note)
```

For MML, each local shift integrates all responses for a person together,
holding the main calibration fixed. Expected scores use the unshifted
posterior. The cell SE uses marginal observed information. A failed
comparison across integration orders withholds the shift. Recompute
older plug-in tables with the diagnostic call above. The one-cell LR
reference is exploratory and ignores calibration error and multiple testing.
For JMLE the calculation holds estimated abilities fixed.

Read `Use` before interpreting a cell. With the default rater coding,
positive `BiasSize` means stricter scoring in logits and a negative
`ObsExpAvg` means fewer points than expected. A flagged cell alone
cannot establish why a rater scored that way. To estimate interactions
and the main effects together, fit a separate model.

The conditional shift panels and ranked plot use three decimal places
for direction labels. A shift that rounds to zero appears without a
direction. The horizontal scale of the panels spans at least −0.005 to
+0.005 logits to keep floating-point noise near the reference line.
The heatmap labels use two decimals. Point coordinates and the underlying
estimates keep full precision. A rounded zero does not establish equality.

#### Match a conditional shift to the heatmap

With the `figures` extra, use the same retained diagnostic for the table
and the plot. For the single Rater by Task request above, inspect the
columns that identify the pair, the rating count and the calculation.

```python
title, cells, note = screen.tables("bias")[0]
columns = ["Level A", "Level B", "Ratings", "ObsExpAvg", "BiasSize",
           "Calculation", "Use", "StatusReason", "Reason"]
print(title, cells.filter(items=columns).to_string(index=False), note, sep="\n")
heatmap = screen.plot("bias", view="heatmap")
heatmap.set_size_inches(6.5, 3.6)
heatmap.savefig("conditional-shifts.pdf")
```

Match both labels, since row order can change. With multiple requests,
select the same zero-based position in `screen.tables("bias")` and
`screen.plot("bias", view="heatmap", index=...)`. Check which facet is
first. The color bar identifies its logit scale and whether a positive
shift predicts lower or higher scores. Color shows the magnitude and
sign of the shift. It does not indicate statistical significance.

| Display | What to check |
| --- | --- |
| Open circle | No ratings for that pair entered the fit. Check the assignment and excluded rows. |
| Cross | Ratings entered the fit, but a shift is unavailable. Look for the cell's `Calculation` in the table. Older projects may lack the diagnostic row. |
| 0.00 | A finite shift rounds to zero at two decimals. The table gives three decimals. |
| Message in place of the heatmap | Read the reason before interpreting any shifts. |

Only applicable symbols appear in the legend. A grid with more than
100 cells omits numeric labels and keeps the symbols. For a manuscript,
include the direction, unit and conditional nature of the estimates in
the figure note. To change the table headings for display, use
`cells.rename(columns={"Level A": "Rater", "Level B": "Task"})` for this
pair. Editing a copy or saving the figure does not update the model.

#### Select the same pair in several figures

Check the saved order each time you add or replace a diagnostic. Use the
zero-based position printed beside the title in all three views. For the
single request above, keep `i = 0`.

```python
pairs = screen.tables("bias")
for i, (title, _, _) in enumerate(pairs):
    print(i, title)
i = 0
panels = screen.plot("bias", index=i)
ranked = screen.plot("bias_ranked", index=i, top_n=6)
figures = [
    dict(kind="bias", index=i, view="heatmap"),
    dict(kind="bias_ranked", index=i, top_n=6),
]
screen.export("conditional-shifts.zip", format="zip", kind="bias", plots=figures)
```

The ZIP contains **all** saved bias tables and the two selected figures.
To include the same figures in a complete HTML report, pass
`plots=figures` to `screen.report("html", ...)`. Use a nonnegative integer
`index` for a saved pair. Neither `facet` nor `level` selects a bias pair.

The panels distinguish “No ratings” from “Shift withheld” using the
same records as the heatmap. The ranked plot selects up to `top_n`
finite interior estimates by absolute size, then orders them by signed
shift. Circles mark positive values, squares negative values and diamonds
shifts that round to zero at three decimals. Dashed lines at ±0.5 logits
are visual references. The label gives the rating count when available.
For long labels, increase the width with `ranked.set_figwidth(8)` or
show fewer cells. Check label spacing at the intended print size.

Request each pair once. Repeating a pair in `diagnose()` replaces its
earlier requests in the returned analysis, even if you swap the facets
or change `max_abs` or `omit_extreme`. The first facet sets the sign of
the new shift. To compare two settings, keep both returned analyses.
Opening an older project preserves its saved requests until you update
that pair.

If calibration is withheld, the tables and figures suppress the conditional
shifts along with their uncertainty. Retained cell counts and observed
scores remain available. Read `StatusReason` or the reason for an unavailable
table. A failed optimizer requires a new fit. If a saved MML fit only lacks a
numerical review, repeat the request above to check the same estimates
and recompute the cells. Reopening the file alone runs neither calculation.
Conditional likelihood-ratio values require a recorded unit-weight reference
and method. Missing evidence leaves those fields blank.

### Fit a joint interaction model

This example starts a new PCM fit with a fixed population SD of one.
Inspect the joint result's own status and reason before using any interval.

```python
import mfrmpy as mf

joint = mf.fit(
    mf.load_example(), person="Person", facets=["Rater", "Task", "Criterion"],
    score="Score", rating_min=0, rating_max=5,
    model="PCM", step_facet="Criterion", method="MML", population_prior_sd=1.0,
    joint_settings={"facet_a": "Rater", "facet_b": "Task",
                    "difference": [["R3", "Task1"], ["R1", "Task1"]]},
)
for title, table, note in joint.tables("joint"):
    print(title, table.to_string(index=False), note, sep="\n")
```

Replace the contrast labels with levels that actually occur in your data.
`bias_requests` holds the main effects and steps fixed while estimating
one local shift per observed cell. JMLE uses fixed person estimates.
MML integrates over the person using that person's joint response pattern. The displayed `BiasSize`
uses the first facet's sign. For a negatively signed rater facet, a positive
value indicates stricter scoring and a negative observed-minus-expected
score residual. The SE and likelihood-ratio statistic are for screening
under that fixed calibration. A joint interaction coefficient instead adds
to the score predictor, so a positive coefficient raises expected scores.
For a prespecified change in relative severity, compare the within-group
differences using [the group contrast](#estimate-a-prespecified-two-school-rater-contrast).
Such a change alone does not identify which rater changed.
`joint_settings` refits main effects, steps and interaction terms together in
a fixed-N(0,1), unit-weight model. Both `fit()` and `analysis.diagnose()` require a
fixed population mean of zero and a fixed SD of one for this request.
The example subtracts the R1 × Task1 interaction
from the R3 × Task1 interaction. A positive difference means that the interaction
raises R3's expected score on Task1 more than R1's, relative to their own main
effects. Use the joint covariance to account for the uncertainty of both cells
and all other estimated parameters. The joint table includes the target type
and `Ratings` for each cell. With a fixed population mean and sum-to-zero
effects, a zero-count cell can have a model-implied estimate and interval.

#### Read the same missing pair in the diagnostic and joint plots

When both levels are present but the pair has no retained ratings, the
conditional heatmap shows an open circle. There is no local shift to
estimate with calibration held fixed. If the separately fitted joint
model returns an interval for that cell, its
panel shows a square labelled `(no ratings)`. This estimate depends on
the constraints and the other cells. Inspect the interval width and
check why ratings are missing, especially if omission could depend on
the score. A wide interval and a withheld result have different meanings.

The joint table note flags a requested difference that uses a zero-count
cell. Check both cell rows in the `Ratings` column. The difference itself
has no single count, so its entry is blank. For a withheld model, read
the reason before reporting any cell or difference.

Check whether an overall rater difference is a useful summary when the
raters respond differently to particular tasks. In one synthetic design with a rater-by-task
interaction, 24 of 60 people had two raters per task on two tasks. The
other 36 had one rater per task on four tasks. An additive fit returned
a 95% interval for
the overall severity difference in all 2,000 replications under each
condition. The intervals included the generating value of +1.2 logits
in 1,900 replications (95.0%) with all ratings and in 1,664 (83.2%)
when both R3 and R1 had no ratings on I1. These results concern that
specific model and assignment. Interval availability alone cannot
establish coverage for a new design.

#### Check interval eligibility

Selected structural intervals in ordinary MML require a supported unit-weight RSM/PCM
and suitable identification, termination, boundaries, information and
quadrature checks. When estimating the population SD, the information
matrix includes log SD.
They are pointwise asymptotic intervals, with no finite-sample coverage
guarantee. Holm adjustment of joint tests does not make intervals simultaneous.

Unavailable/failed interval or joint requests remain recorded with a reason;
they do not silently erase a completed baseline fit. For details, see the
[analysis scope](https://github.com/Ryuya-dot-com/mfrmpy/blob/main/docs/analysis_scope.md).

### Check and refine MML quadrature

`summary()` shows `IterationLimit` and, when recorded, `IterationsUsed`
for the retained MML fit. Each new quadrature order has its own budget.
EM counts outer iterations. Each inner M-step can use up to the larger
of 50 and the EM stage budget. Hybrid reserves at least one iteration
for Direct and skips the warm start with `maxit=1`. Older estimated-SD
fits could exceed the requested limit because the effective limit was at
least 300. Use `maxit=300` to reproduce that budget for smaller requests.

For ordinary MML with `population_sd="estimate"`, inspect
`EstimatedPopulationSD` even if `OptimizerTerminated` is true.
When the estimate reaches 0.05 or 10, `ScreeningBlockReason` reports
`stat.mml.estimated_sd_at_bound`. Review the response patterns and
population assumption. The fit retains its coefficients and withholds
standard errors and requested intervals. An earlier quadrature table may
show `accepted` at fitting time. `CurrentHoldReason` identifies the
current restriction. With a fixed SD the specified scale is a model
assumption. It needs its own justification and numerical checks.

#### Location and scale in MML

With the automatic mean setting and no anchors, dummy facets or joint
interaction request, MML fixes the population mean at zero and leaves the
first structural facet uncentered. This lets the observed score distribution
inform the overall difficulty. The other structural facets and each step ladder
sum to zero. Choose the free facet explicitly when matching another engine.
Changing which facet carries the free location re-expresses the same predictors.
Setting `noncenter_facet="Person"` instead fixes the overall location as well.
That extra restriction can change the size and sign of a contrast when exposure
is unbalanced. Explicit `population_mean="fixed_zero"` without a facet retains
the earlier all-centered specification for replay. The new automatic origin uses
`reltol=1e-11` unless supplied. Loading a project never changes its model.

A connected person network does not ensure independent facet estimates.
The signed profile rows and constraint rows must span the requested location.
The check includes fixed and group anchors and the fitted population intercept.
With aliased locations, a profile may still have a unique predictor. In that
case `category_design()` returns the combined `Logit` and probabilities while
leaving the corresponding coefficient cells blank. Unsupported profiles have
a nonempty `withheld_reason`. A size-limited audit cannot certify a profile.

For fixed-SD MML with score separation, a combination can be stable even
when the full information matrix becomes singular. The combination must
remain constant along every separation direction. At both quadrature orders,
the review checks that discarded score and curvature components are negligible
and tests the remaining directions for numerical stability. This check only
supports conditional probabilities. It cannot supply standard errors or
intervals. Refit older projects to obtain missing numerical evidence.

With a single binary observation per person and one free location per distinct
profile, each fitted success probability can be matched at any population SD.
More people with the same assignment do not resolve this. New fits stop
before optimization in this case. Use linked repeat ratings or justify
a fixed SD. Check `PopulationSDHold` in the summary of older projects. A
failed joint information check can also withhold estimates without proving
structural nonidentification. The optimizer record is retained for audit.

#### Two binary ratings per work

For an unanchored additive JMLE difference or named contrast between two
levels, each person must have one rating at each level with all other facets
unchanged. With independent works, local independence and equal retention
if the scores are exchanged, conditioning on the unordered pair eliminates
ability. For severity A minus B the conditional log odds are the log of the
number of A-lower pairs divided by the number of B-lower pairs. Ties give
no information. The interval inverts exact binomial tails on the requested
scale. One-sided samples give an infinite endpoint.

Use `ConditionalEstimate`, `ConditionalLower`, `ConditionalUpper` and
`DiscordantPairs` in the interval table. With 26 versus 14 discordant works,
the conditional estimate is 0.619 and its 95% interval includes zero.
JMLE estimates a person location from two ratings. Its 1.238 estimate and
exploratory interval exclude zero. The original columns retain the JMLE result.
Both estimates are drawn on the same scale in the interval plot when finite.
Use `paired_rater_interval()` for sensitivity to unequal retention. These
conditional results do not justify other comparisons or population claims.

#### Automatic quadrature

Use `quad_points="auto"` for ordinary RSM or PCM fits with a fixed zero
population mean or [an anchored origin](#predict-with-fixed-anchors).
This option defaults to `mml_engine="Direct"` and `reltol=1e-11`. Explicit
engine, tolerance and iteration settings still apply. An omitted order
requests automatic refinement for additive anchored MML and a single
fit for unanchored models. Set an integer for an explicit order.
Dummy facets, adaptive anchored fits and joint interactions are excluded.

```python
import mfrmpy

fit = mfrmpy.fit(
    mfrmpy.load_example(), person="Person", facets=["Rater", "Task", "Criterion"],
    score="Score", rating_min=0, rating_max=5, method="MML",
    population_sd="estimate", quad_points="auto",
    interval_requests=[dict(facet="Rater", difference=("R1", "R2"))],
)
print(fit)
print(fit.tables("quadrature")[0][1].to_string(index=False))
```

The first fit uses 31 Gauss–Hermite points for fixed SD or 61 for estimated
SD. Each row compares the fitted order `q` with `2*q-1` **at the same
parameters**. A row marked `refit` triggers a new optimization at the finer
order. The last possible fit uses 241 points and compares against 481.
The procedure changes the order of a common grid. It does not move nodes
separately for each person.

- `ScoreShift` measures the change in marginal gradient in information units.
  `CovarianceChange` measures the largest relative change across linear
  contrasts. When SD is estimated, both use the joint log-SD coordinate.
- `PosteriorMeanChange` is the largest change in a person's EAP divided by
  that person's original posterior SD. `PosteriorSDChange` is the largest
  relative change in posterior SD. All four limits are 0.01.
- `accepted` means the numerical checks passed. Check the requested contrast
  separately for assignment support, scale identification and category use.
  `stopped` retains the last fit and reports the reason. An optimizer failure,
  structural boundary, singular information or memory limit stops refinement.
  `order_limit` indicates remaining sensitivity at the highest fitted order.

The saved settings contain the actual fitted order. The review table retains
each attempt, including the comparison order. Reopening the project, exporting
tables and adding ordinary diagnostics do not trigger further fitting.
For fixed SD the saved derivatives can also support a later interval request
when the fitted inputs, implementation and runtime still match.

To concentrate the points around each person's posterior, change the call
above to `quad_points="adaptive"`. This option uses Direct MML with a
fixed zero population mean and either fixed or estimated population SD.
It supports ordinary unanchored RSM and PCM fits. Start with 15 points,
compare against 29, and if the review calls for further fits, use 29, 57,
113 and at most 225 points with a final comparison at 449. The `Rule`
column distinguishes adaptive and common-grid fits.

With estimated SD, a failed score or log-SD check on the fitted
adaptive rule can trigger a refit when the corresponding finer check
passes or joint covariance changes beyond its limit. All checks have to
pass again at the new solution. No numerical limit has changed. To
reproduce the previous stopping behavior for a new fit use the archived
0.5.0.dev59 wheel. An integer order requests a common grid.

At each evaluation the adaptive rule locates each posterior mode and scales
the nodes by the inverse square root of the local negative second derivative.
The weights include the normal-density ratio and change of variables. The
optimizer differentiates the node movement and scale. The information review
separately integrates complete-data scores and curvature at those nodes.
Both rules use the same acceptance limits. The adaptive option is useful
when the common grid misses much of the posterior mass. It can cost more
per node. Anchor sensitivity, shared calibration and joint interactions
require their existing common-grid procedures.

### Specify the facet design with a formula string

Instead of listing facets and interactions separately, the facet design can
be given once as a string, mirroring the facet formula in mfrmr:

```python
preflight = mfrmpy.check_design(
    data,
    person_col="Person",
    design="Rater + Task + Rater:Group",
    score_col="Score",
    rating_min=0,
    rating_max=3,
)
analysis = mfrmpy.fit(
    data, outputs="standard",
    person_col="Person",
    design="Rater + Task + Rater:Group",
    score_col="Score",
    rating_min=0,
    rating_max=3,
)
```

Only `+` and two-way `:` terms are allowed (a leading `~` is accepted);
`*`, three-way interactions, intercept terms and function calls are errors,
as are duplicate terms and unknown column names. The string is translated
into the explicit settings, and the two forms give identical results:
main-effect terms become `facet_cols`, an interaction term becomes a
`facet_interactions` pair, and a facet that appears only inside an
interaction becomes a `dummy_facets` entry — its main effect is fixed at
zero, so the example above estimates rater-specific group differences with
the overall group effect held at zero. Passing `design` together with
`facet_cols`, `facet_interactions`, `dummy_facets` or (when the string
names an interaction) `joint_settings` is an error: specify the facet
design once.

The preflight checks the structural rank of the predictor, including interaction
blocks and any zero-fixed main effects. An interaction involving a facet
that varies within a person requires connected person–facet observations.
Even with anchors and `nullity=0`, separate panels can therefore give
`status="disconnected"`. Add shared ratings or omit the interaction.
A group with one level per person can still enter an interaction with a
crossed partner, subject to the rank check.

In-model interactions are fitted by JMLE
with two-way sum-to-zero margins. Use `analysis.tables("interactions")`
to obtain the estimates and cell support. A positive `Estimate` adds to the
linear predictor in logits and raises the expected score relative to setting
that cell term to zero. Cell bias `BiasSize` is on FacetA's local measure scale.
Interaction estimates are withheld when full structural rank is unverified.
For unpenalized RSM and PCM models, score separation can prevent a finite
joint estimate even at full rank. The check includes all interaction cells
and their zero margins. A failed separation check also withholds estimates.
Reopening an earlier project rechecks the stored ratings without refitting.
Standard errors are withheld (`interaction_se_withheld`), and cells with fewer
than 10 ratings are flagged. Only JMLE accepts interactions specified
through `design` or `facet_interactions`. For MML, `joint_settings` requests
a [separate interaction fit](#fit-a-joint-interaction-model) with unit
weights and a fixed standard normal population.

## Track rater drift on calibrated works

Use `workflow="drift"` when external work locations and rating-scale steps
are available on one stable scale. This state-space model has one
latent severity chain per rater. At each occasion, observed scores depend on
the current severity and known work locations. Each chain starts at a
zero-mean normal prior with SD `initial_sd` (default 1). Increments are
independent, zero-mean normal draws with a supplied `innovation_sd` per
equally spaced occasion. Larger positive severity means stricter scoring.

**What the network represents.** A dynamic Bayesian network (DBN) specifies
conditional dependencies within and across occasions. A many-facet Rasch
model (MFRM) specifies how facets affect rating probabilities. Bayesian
estimation places priors on unknown quantities and updates them using the
observations. A static Bayesian MFRM can have no time index. A DBN can model
[two evolving skills](https://github.com/Ryuya-dot-com/mfrmpy/blob/ebe355c1476e5de94a41cc0de9f5a55ac04c56d3/validation/dbn_skills.py) using fixed probability
tables, with no rater or Rasch measurement equation.

Here the transition connects successive severities, and the rating-scale
equation connects each severity to scores at that occasion. This is one
fixed DBN structure. The workflow conditions on the supplied calibration,
steps and innovation SD. It does not learn network edges, estimate a
multi-skill transition system or fit the [Uto research model](https://doi.org/10.3758/s13428-022-01997-z)
that estimates work locations, rater-specific steps and innovation SDs jointly.

```python
import pandas as pd
import mfrmpy

ratings = pd.DataFrame({
    "Rater": ["R1"] * 4, "Year": ["A", "A", "C", "C"],
    "Work": ["W1", "W2", "W1", "W2"], "Score": [4, 5, 2, 2],
})
settings = dict(
    rater="Rater", work="Work", occasion="Year", score="Score",
    occasions=["A", "B", "C"], calibrations={"W1": -0.5, "W2": 0.5},
    steps=[-1, -0.35, 0.35, 1], rating_min=1,
    initial_sd=1, innovation_sd=0.5, level=0.95,
)
result = mfrmpy.fit(ratings, workflow="drift", drift_settings=settings)
print(result)
print(result.tables("drift")[0][1].to_string(index=False))
result.save("drift.mfrm")
figure = result.plot(level="R1")  # requires the figures extra
network = result.plot("drift", level="R1", view="network")
```

The network view aligns the assumed dependencies with the retained
posterior means and pointwise credible intervals. Horizontal arrows show
the random walk with its specified innovation SD. An arrow down to a box
indicates observed ratings for that state. A dashed box means there are no
local ratings. Open circles show interpolation and open triangles show
extrapolation. The arrows are part of the model specification. Smoothing
can use later observations, so this view cannot evaluate forecasting.

Supply the chronological order explicitly, including unobserved periods.
Each rater can score a work once per occasion. Missing scores are omitted.
Only raters with at least one score enter the output. The score range starts
at `rating_min` (default 1) and ends at that minimum plus the number of steps.
For category index k starting at zero, the log weight is k times work location
minus k times severity, less the sum of the first k step thresholds.

- `Severity` and `PosteriorSD` summarize the smoothed state. `Lower` and
  `Upper` are equal-tailed credible limits. Future scores inform earlier
  estimates. Open markers show occasions without scores.
- `Change`, `ChangeSD`, `ChangeLower`, `ChangeUpper` and `PStricter` use
  the joint posterior at consecutive occasions. The last field gives the
  probability that severity increased. These fields are blank at baseline.
- `Ratings` and `SharedWorks` describe direct support. `ChangeSupport`
  distinguishes shared works, disjoint calibrated panels and transitions
  with at least one unobserved endpoint. `Status` identifies interpolation
  and extrapolation. A spike confined to the missing year B cannot be
  recovered from A and C. In this example B lies halfway between their
  smoothed means.
- A forward and backward pass on a uniform grid checks boundary mass,
  resolution and agreement under halving of the spacing. `GridPoints`
  records the retained size. `GridMaxChange` is the largest absolute shift
  among the reported moments, limits and probabilities. A shift above
  0.005 after refinement or unresolved grid limits stop the calculation.

All intervals condition on the supplied calibrations, steps and prior SDs.
Repeat the analysis over substantively plausible SDs and check observed
support before interpreting a change. Reusing estimated calibrations as
known inputs omits their uncertainty. A changing rubric or unstable work
locations can mimic rater drift. These pointwise posterior probabilities
do not provide a decision threshold for flagging raters.

### Predict the next rating occasion

Use `mfrmpy.drift.predict_next` to forecast scores for known raters on
calibrated works. In the example above, withhold C before making a
prediction. At B there are no ratings. The state advances twice from A,
once to B and once to C. Only the history before C enters the forecast.

```python
from mfrmpy.drift import predict_next

history = ratings.loc[ratings["Year"].isin(["A", "B"])]
prediction = predict_next(
    history, drift_settings=settings, target="C", works=["W1", "W2"],
)
print(prediction[["Rater", "Occasion", "Work", "Score", "Probability", "ExpectedScore"]])
```

Use the same equally spaced `occasions` and common steps as for drift.
Include all intervening occasions and the target in chronological order.
The function rejects scores at or after the target. It skips rows with
missing scores and returns predictions only for raters with observed history.
The work locations, steps and prior scales must already be available at
the forecast date. Estimating these inputs using later ratings would leak
future information into the prediction.

- One row represents one possible score for a rater, target and work.
  `Probability` integrates the category probability over the predictive
  distribution of severity. `ExpectedScore` uses the original score scale.
  It repeats across categories. The probabilities are marginal for each
  work. Multiple future ratings can share the same latent severity.
- `Origin` is the occasion immediately before the target. `LastObserved`
  can be earlier. `OriginRatings` and `HistoryRatings` count actual ratings.
  `FilteredSeverity` and `FilteredSD` describe the origin given the history.
  The random walk carries the same mean into `ForecastSeverity` and adds
  the squared innovation SD to its variance. `ForecastLower` and
  `ForecastUpper` bound the central `Level` probability for target severity.
  These limits are in logits and exclude calibration uncertainty.
- Each call filters the supplied raw history from the initial prior.
  When new scores arrive, append the observations once and advance the
  target. Keep the forecasts separate from observations. No running state
  is stored in an `Analysis` or project file. Use `fit(workflow="drift", ...)`
  for retrospective smoothing with later observations.

A transient change can make this prediction worse than a constant-severity
model. Check forecasts against genuinely later ratings. A change in the
recordings' calibration can mimic a change in the rater.

### Score a held-out occasion

After forecasting C, compare the saved probabilities with the two observed
scores at C. Use the category probabilities from `prediction`. A Fair Average
or an expected score alone cannot recover this distribution. The example
requires one observed rating per forecast and the full 1–5 rubric.

```python
import numpy as np

keys = ["Rater", "Occasion", "Work"]
prob = prediction.pivot(index=keys, columns="Score", values="Probability")
scale = np.arange(1, 6)
actual = ratings.loc[ratings["Year"] == "C"].rename(columns={"Year": "Occasion"})
y = actual.set_index(keys)["Score"].reindex(prob.index)
if not prob.columns.equals(pd.Index(scale)) or prob.isna().any().any():
    raise ValueError("Expected probabilities for every category from 1 to 5")
if not y.isin(scale).all():
    raise ValueError("Check the held-out scores and the full 1–5 rubric")

error = prob.to_numpy() - (scale == y.to_numpy()[:, None])
scores = pd.DataFrame({
    "Brier": (error ** 2).sum(axis=1),
    "NormalizedRPS": (error.cumsum(axis=1)[:, :-1] ** 2).mean(axis=1),
}, index=prob.index)
print(scores)
```

Smaller values indicate better predictions. The multicategory Brier score
sums the five squared probability errors (range 0–2). Normalized ranked
probability score (RPS) averages the squared cumulative errors across four
boundaries (range 0–1). Predicting 1 with certainty when the rating is 5
gives Brier 2 and normalized RPS 1. Predicting 4 gives Brier 2 and
normalized RPS 0.25.

Compare models on the same held-out ratings. If scores are missing, report
which forecasts you could evaluate and how many were omitted. These two
works share a rater and an occasion. They illustrate the calculation and
cannot establish which model will forecast better in other sessions.

## G study and D study without an MFRM fit

By default these analyze observed scores in a complete, balanced design with one or two
random facets, at least two levels of each factor and one observation per cell.
Scores can be fractional. Convert dates or durations to a numeric quantity
with an explicit unit before analysis. For example, use
`data["Duration"].dt.total_seconds()` to keep missing durations missing.
This also applies to fixed-facet aggregation, multivariate scores and
MINQUE(0). Older projects with computed G/D results based on temporal
score columns are rejected. Rerun the study from the original data.
The MINQUE(0)
extension below handles supported unbalanced/nested designs. For example:

```python
import pandas as pd
import mfrmpy

ratings = pd.DataFrame([
    {"Person": str(p), "Rater": str(r), "Task": str(t),
     "Score": 0.4*p + 0.3*r + 0.2*t + 0.1*((p+r+t) % 3)}
    for p in range(8) for r in range(3) for t in range(2)
])
gd_settings = {
    "object_facet": "Person",
    "random_facets": ["Rater", "Task"],
    "score_col": "Score",
    "target_population": "Comparable persons, raters and tasks",
    "selected_plan": {"Rater": 4, "Task": 2},
}
preflight = mfrmpy.check_design(ratings, workflow="gd", gd_settings=gd_settings)
print(preflight["summary"])
if preflight["ok"]:
    gd_analysis = mfrmpy.fit(ratings, workflow="gd", gd_settings=gd_settings)
    print(gd_analysis)
    for title, frame, note in gd_analysis.tables():
        print(title, frame.to_string(index=False), note, sep="\n")
```

Save the block as `plans.py`. Run `python plans.py > plans.txt` with a new
filename for each report. In the preview, compare **Observed** (current
design) with **Projected** (the requested plan) from one fit. Keep the
number of tasks fixed when comparing rater counts. A projection assumes
the same universe of raters, tasks and persons. Report “we would expect”
for the planned counts. Only the original ratings were observed.
Inspect negative variance
estimates and interval availability before recommending any change.
If a cell is missing, record the reason and check the roster. Do not
substitute a zero or silently switch estimators.

Keep the column choices in `gd_settings` so the check and the study use the
same design. For a design check alone, `person`, `facets` and `score` can
supply missing columns. If they conflict, `check_design()` warns and uses
`object_facet`, `random_facets` and `score_col` from `gd_settings`. A list
of scores in `score_cols` also takes precedence over a separate `score`.

Unsupported designs return an unavailable result with a reason. G is for
relative decisions and Phi for absolute decisions. These are not MFRM person
reliability. Version 0.3.0 also supports the multivariate workflow
below. A fixed
conditioning facet can be specified through `gd_settings["fixed_condition"]`
under the existing desktop rules; it does not add another random facet.

### Approximate G/Phi intervals

For the supported univariate complete balanced crossed designs, explicitly request a
normal random-effects approximation in `gd_settings`:

```python
"coefficient_intervals": {
    "method": "normal_delta",
    "assumption": "normal",
    "confidence": 0.95,
},
```

This setting assumes independent normal effects for sampled objects, each
random facet, and their interactions/residual. Declaring a target population
does not establish these assumptions. The approximation is not automatically
appropriate for ordinal scores, dependent raters, or very few facet levels.
The default remains point estimates only; the old person-only bootstrap is
still withheld because it omits random-facet sampling uncertainty.

The observed-design, selected-plan and D-study tables include `G_SE`,
`G_lower`, `G_upper`, `G_width`, `G_interval_status` and the corresponding `Phi` fields.
Each row also identifies the interval method, confidence and assumption.
The interval is computed on `log(object variance / error variance)` and
transformed back to [0, 1]. Its covariance includes all ANOVA components:
if expected mean squares satisfy `E[MS] = E v`, the covariance is
`E^-1 diag(2 E[MS]^2 / df) E^-T`, with nonnegative fitted components
substituted into the working expected mean squares. The full covariance,
assumption, confidence level and coefficient-specific status are saved.
`SE` is the delta standard error on the coefficient scale; the asymmetric
interval is not `estimate +/- 1.96 * SE`.

`approximate_normal_delta` means the model-based approximation was returned.
`nonpositive_component` withholds an interval when a relevant raw component
is zero or negative, where clipping invalidates the smooth approximation.
`boundary_coefficient` covers zero object or error variance; numerical range
failures are recorded separately. The point estimates retain the existing
zero-clipping policy. A negative facet main-effect component can therefore
withhold Phi while G remains available. A successful numerical calculation
does not establish nominal coverage, especially with few sampled facet levels.

D-study intervals describe uncertainty in the projected coefficient for the
same universe at the stated counts. They are pointwise intervals, not a
simultaneous band over searched plans or a prediction interval for a future
sample. Shading in the D-study figure shows these pointwise bounds; with two
random facets, shading is limited to the selected plan's count of the second
facet so that overlapping bands do not obscure all curves. Absent
bounds have their reasons in the tables. Fixed-facet slices/composites remain
conditional on those fixed levels. CSV and HTML retain these qualifications.
An updated reader is needed for projects containing this new interval record;
existing point-only archives remain readable without recalculation.

In the recorded normal-model check (3,000 replications per condition, every
true variance component equal to one), 60 objects x 12 levels of one random
facet and 80 objects x 12 x 10 levels of two random facets met the specified
return/coverage criteria for both coefficients at observed and doubled facet
counts. With 20 objects x 3 x 2 levels, Phi returned only 1,330/3,000 intervals;
1,311/1,330 contained the truth at observed counts. Its return and coverage
criteria were not met. With 20 objects x 3 levels, G was conservative and did
not meet the coverage criterion either. These results do not validate other
variance ratios, ordinal scores or nonnormal effects. The calculation is
available as an explicit approximation, not as an automatic coverage guarantee.

### Multivariate scores and a weighted composite

Use `score_cols` for two or more outcomes recorded on **the same complete
balanced crossed cells**, with one or two random facets. The score columns are
fixed outcome dimensions, not an additional sampled facet. Each selected score
must be finite on every retained cell. No pairwise deletion or silent averaging
of duplicate cells is performed. Different task/rater counts for different
scores, incomplete designs, and nested designs are outside this entry.

```python
# Reuse the balanced ratings example above; replace these illustrative columns
# with the actual outcomes recorded on each rating cell.
multi_ratings = ratings.assign(
    Content=ratings["Score"],
    Language=0.7*ratings["Score"] + 0.2*ratings["Rater"].astype(int),
)
multi = mfrmpy.fit(
    multi_ratings[["Person", "Rater", "Task", "Content", "Language"]],
    workflow="gd",
    gd_settings={
        "object_facet": "Person",
        "random_facets": ["Rater", "Task"],
        "score_cols": ["Content", "Language"],
        "composite_weights": {"Content": 0.6, "Language": 0.4},
        "selected_plan": {"Rater": 4, "Task": 2},
        "target_population": "Comparable persons, raters and tasks",
    },
)
print(multi.tables("gd_observed")[0][1].to_string(index=False))
print(multi.tables("gd_covariance")[0][1].to_string(index=False))
print(multi.tables("gd_component_diagnostics")[0][1].to_string(index=False))
multi.save("multivariate.mfrm")
restored = mfrmpy.load_project("multivariate.mfrm")
restored.plot("gd")                  # specified composite
restored.plot("gd", level="Content") # retained individual outcome
```

Specify `score_col` for univariate analysis or `score_cols` for multivariate
analysis, not both. `composite_weights` is required and must name every selected
score, with finite nonnegative values and at least one positive weight. Weights
are used as supplied: `(1, 1)` is a sum and `(0.5, 0.5)` an average. Outcomes are
not standardized before combining them; units and ranges therefore matter.
Doubling every weight multiplies variance by four and SEM by two while leaving
G/Phi unchanged. A zero weight does not remove that score from input validation
or the individual-score results.

`gd_observed`, `gd_selected` and `gd_d_study` contain every individual score and
the specified composite, identified by `TargetType`, `Target` and `Weights`.
`gd_variance` shows their raw and used scalar components. `gd_covariance` stores
the signed component entries in original score-product units (diagonals are
variances). The highest-order interaction remains confounded with residual error.
For each component matrix `Sigma`, the composite raw variance is `w.T @ Sigma @ w`.
Negative scalar estimates are then set to zero for G/Phi, matching a univariate
analysis of the directly formed composite. Covariance entries are **not**
individually clipped, and component matrices are not silently made positive
semidefinite.

`gd_component_diagnostics` reports each matrix's minimum eigenvalue and rank
after scaling by outcome SDs, along with the numerical tolerance and
`PositiveSemidefinite` flag. A non-PSD estimate can arise from sampling variation;
it is retained for inspection rather than presented as a valid fitted joint
covariance. `ComponentPSD` and `ClippedComponents` also accompany the coefficient
rows. Scalar clipping for different targets does not create one corrected joint
covariance model. It should not be used to infer correlations or optimize weights
as if the component estimates were known population values.

`available=True` means the covariance decomposition was computed. A constant
score or a canceling composite can still have undefined G/Phi, recorded as
`undefined_zero_denominator`, while other outcomes remain available. SEM describes
measurement error, not the sampling SE of a reliability coefficient.

The existing fixed-facet slice/sum/mean option can be used when every selected
score satisfies the same elementary-cell checks; its interpretation stays
conditional on the fixed levels. Multivariate intervals are not yet supported:
combining `score_cols` with `coefficient_intervals` raises an explicit error.
The univariate interval coverage results do not qualify multivariate uncertainty.
CSV, HTML, plots and `.mfrm` retain the targets, weights and component diagnostics.
An updated reader is required for these new multivariate records; earlier
univariate archives remain readable without recomputation.

The balanced and MINQUE(0) calculations decompose the centered weighted
score directly and compare it with the covariance projection on the same
cells. An exactly constant composite returns undefined G and Phi
(`undefined_zero_denominator`) while the individual score results remain
available. A signal below numerical resolution or incompatible component
calculations can invalidate the study. Review the original units and weights.
The reader may require refitting an older study when the saved composite
variance is indistinguishable from projection roundoff.

The weight convention follows the distinction between score units and nominal
weights in [Brennan's CASMA report on composite weights](https://education.uiowa.edu/sites/education.uiowa.edu/files/2026-04/casma-research-report-50-archived.pdf).

### Missing, unbalanced and nested designs

Use `method="minque0"` explicitly for missing cells, unequal observations or a
random facet nested in another random facet. The default ANOVA path and its
interval assumptions remain unchanged. For example, tasks can each have their
own raters. The same local rater label may occur in different tasks; it denotes
a different rater within each task when nesting is declared.

```python
import numpy as np
import pandas as pd
import mfrmpy

rng = np.random.default_rng(761)
person_effect = rng.normal(size=20)
task_effect = rng.normal(size=4)
rater_effect = rng.normal(size=(4, 3))
nested = pd.DataFrame([
    {"Person": p, "Task": t, "Rater": r,
     "Score": person_effect[p] + task_effect[t] + rater_effect[t, r] + rng.normal()}
    for p in range(20) for t in range(4) for r in range(2 + t % 2)
    if (p + t + r) % 9 != 0
])
nested.loc[1, "Score"] = np.nan
cfg = {
    "object_facet": "Person", "random_facets": ["Rater", "Task"],
    "score_col": "Score", "method": "minque0", "missing": "omit",
    "nesting": {"Rater": "Task"},
    "selected_plan": {"Rater": 3, "Task": 4},  # 3 raters per task, 4 tasks
    "target_population": "Comparable persons, tasks and task-specific raters",
}
preflight = mfrmpy.check_design(nested, workflow="gd", gd_settings=cfg)
analysis = mfrmpy.fit(nested, workflow="gd", gd_settings=cfg)
print(analysis.summary())
selected = analysis.tables("gd_selected")
print(analysis)
for title, table, note in selected:
    print(title, table.to_string(index=False), note, sep="\n")
audit = analysis.tables(["gd_estimation", "gd_component_support", "gd_excluded_rows"])
analysis.save("nested.mfrm")
restored = mfrmpy.load_project("nested.mfrm")
```

Omit `nesting` for crossed facets. For multiple outcomes, replace `score_col` with
`score_cols` and explicit `composite_weights` as above; every selected outcome uses
the same retained rows. At most two non-object random facets are supported. The
object of measurement is crossed with the random design. Arbitrary nesting,
nesting within persons, repeated observations per cell, non-unit observation
weights and `fixed_condition` aggregation are not supported in this method.

Missing cells can be absent rows. Explicit missing values default to an unavailable
result (`missing="error"`); `"omit"` removes a row when any selected identifier or
score is missing, including a zero-weight outcome. It does not delete rows pairwise
or fill scores with zero. Infinite/nonnumeric scores and blank or ambiguous labels
remain errors, including on rows with another missing field. The original input is
retained. `gd_excluded_rows` lists zero-based `RowPosition`, the original index as
text, affected columns and the action (`omitted` or `rejected_missing`). Metadata
distinguishes input rows, rows with missing values and rows actually omitted.

If the object and relative error components both vanish, G is undefined.
Phi can still equal zero when a rater effect remains. Near zero, MINQUE(0)
rechecks scalar components with exact centered sums of the stored numeric
scores before clipping negative variances. A small positive signal is retained.
Refit older studies flagged for a possible roundoff denominator.

MINQUE(0) fits an intercept and independent random effects with constant covariance
components across levels, conditional on the observed assignment. It solves
`H[i,j] = trace(P K[i] P K[j])` against `Y' P K[i] P Y`, where `P` removes the
intercept and each `K` indicates shared factor levels. The implementation uses
group counts and group score sums, not a dense observation-by-observation matrix.
The component system has at most seven rows. `gd_kernel_gram` and `gd_estimation`
retain that system, numerical rank, scaled eigenvalues, tolerance and condition
number. Insufficient rank returns `unidentified_components` without estimates.
This is a component-identification check under the model, not a guarantee of
precision or a correction for informative missingness. See [Rao's original MINQUE
theory](https://www.sciencedirect.com/science/article/pii/0047259X71900017).

`gd_covariance`, `gd_variance` and `gd_component_diagnostics` retain the raw
estimates and non-PSD diagnostics. Each outcome or composite uses `w' Sigma w`
before negative scalar components are clipped for G/Phi. Clipping changes the raw
estimator; it does not preserve unbiasedness or produce a common repaired covariance
model. The highest-order interaction is combined with residual error. ANOVA degrees
of freedom and sampling SEs are not assigned to MINQUE(0) component estimates.

For an unbalanced observed design, `gd_observed` retains
`GStatus=PhiStatus="no_balanced_observed_design"`, with the reason. Counts of distinct
observed raters/tasks are not automatically reused as replications. You can omit
`selected_plan` to obtain components only; no D table is generated and the figure
explains that a plan is required. An explicit plan projects a **future balanced
mean**, with common counts for all outcomes. For nested `Rater:Task`, the counts
mean raters **per task** and number of tasks. Under the same random-effect model,
relative error is `Var(Person:Task)/n_task + Var(Residual)/(n_task*n_rater)`;
absolute error additionally includes `Var(Task)/n_task + Var(Rater(Task))/(n_task*n_rater)`.
These projections do not estimate reliability of the unequal observed averages.
Complete balanced observations may also use MINQUE(0); crossed results agree
with the existing ANOVA point estimates.

MINQUE(0) coefficient intervals are unsupported, including for a single outcome;
`coefficient_intervals` is rejected. Missingness assumptions, unbiasedness of raw
components under the model, numerical identification and interval coverage are
separate questions. The validation checks point calculations against mfrmr 0.3.2
and independent small dense-kernel calculations; it does not qualify coverage or
claim efficiency over other estimators. Input data, omission, holds, components
and plan results survive save/load without re-estimation; new files require an
updated reader. CSV/HTML and plots use these retained results.

## Results, plots and saved projects

### Report layout and terminology

Reports use English and keep the labels supplied in the input data. The text
report groups retained tables by topic, using the
[FACETS output table index](https://www.winsteps.com/facetman64/outputtableindex.htm)
as a reading guide. A selection keeps its topic number even when earlier tables
are absent.

| Text heading | Related mfrmpy results |
| --- | --- |
| Table 2 | Design and retained ratings |
| [Table 7](https://www.winsteps.com/facetman64/table7.htm) | Measures and fit, optional [FACETS-style person scoring](#facets-comparison-scope), [fair averages](https://www.winsteps.com/facetman64/fairaverage.htm), rescaling, separation, reliability and agreement |
| [Table 8.1](https://www.winsteps.com/facetman64/table8_1ratingscale.htm) | Observed category use and step thresholds |
| [Table 13](https://www.winsteps.com/facetman64/table13.htm) | Conditional bias screening with the main calibration held fixed |
| mfrmpy results | Other retained outputs, including specified contrasts, quadrature review, group DFF, drift and G/D studies |

Use the model, method, status fields and notes to interpret each result.
The numbering identifies related subjects. It conveys no numerical equivalence
to FACETS. For example, an MML standard error depends on the population model.
An estimate with a withheld interval remains a point estimate.
`tables()` and CSV exports retain their original titles, fields and ordering.

HTML follows [APA table](https://apastyle.apa.org/style-grammar-guidelines/tables-figures/tables)
and [figure](https://apastyle.apa.org/style-grammar-guidelines/tables-figures/figures)
conventions. Tables and figures are numbered separately in display order.
Read the title above each display and the notes below. Wide tables scroll
horizontally on screen. The heading of an MFRM report counts the ratings
retained in the analysis. The first table gives the number of distinct
person identifiers. Read **Limits on comparisons and individual scores**
before interpreting estimates. Expand **Estimation and numerical checks**
for the stopping rule, model constraints and reasons for withholding results.
When the report contains several tables or figures, expand the list above
the first table or figure and select a title to go directly to it.
For a pair, the heading gives the subtraction order and the requested
interval level. Check the status in the table to see whether the interval
is available. An MML table can include both level estimates and their
difference, while the default figure shows the difference alone.
The **Data columns and analysis settings** section includes the analysis ID.
See **Software versions and source checksums** for the implementation details.
Check long labels and wide tables at the intended publication size.

### Share a comparison without losing its scope

1. Keep the original file private. Use consistent short pseudonyms in the
   data and assignments before fitting. The map key expands long names on
   the image, so shortening a display is not anonymization.
2. For a short report, export `kind="intervals"` to Word or LaTeX with
   `presentation="explained"`. For a regular two-level contrast, the target,
   logit estimate, SE, interval level, limits and permitted use appear together.
   The default `manuscript` mode retains the detailed panels for editing.
   The CSV and text reports retain the detailed fields and weights.
3. For a complete review, use HTML. Scroll wide tables and figures on a
   small screen. Printing uses a labeled block per row for tables wider than
   five columns. Check print preview for the target paper and font.
4. Read the label for second ratings. Under score-based, quota or unknown
   selection, retained diagnostics describe the observed records. Screening
   bands and cell diagnostics cannot replace a withheld contrast or support
   a population test. The warning stays on standalone graphics and editable
   tables, including manuscript mode. The CSV manifest records `RatingSelection`
   and the fitted `NoncenterFacet`. Blank selection means it was not declared.
5. Wright and Pathway maps shorten long labels next to the points. Check
   the full IDs in the measures table before sharing. On an anchor plot
   the horizontal axis includes zero. Panels sharing an origin use the same
   scale. The near-equality label describes numerical separation below 1e-9
   logits, not a practical equivalence test.

### Editable tables and vector figures

For the development checkout, install `python -m pip install ".[figures,word]"`.
Word uses the optional `python-docx` package. LaTeX export uses only core
dependencies. Both use the qualified rows from `tables()` and present their
interpretation and limitations in the table notes.
The default `presentation="manuscript"` prints only the table body and
column headings. Word stores the title and note in each table's alternative
text. LaTeX keeps them in comments. For a reading copy with visible table
numbers, panel titles and notes, use `presentation="explained"`. Include
the applicable qualifications and any reasons for withholding values when
assembling your manuscript. HTML and text reports keep their own headings.

```python
analysis.export("design.docx", format="docx", kind="design")
analysis.export("design.tex", format="latex", kind="design")
analysis.export("reading.docx", format="docx", kind="design", presentation="explained")
analysis.export("category.svg", format="svg", kind="category")
analysis.export("category.pdf", format="pdf", plots=[{"kind": "category"}])
```

Include the UTF-8 fragment with `\input{design.tex}` after loading
`\usepackage{array,booktabs,longtable}`. For non-Latin labels use XeLaTeX
or LuaLaTeX and fonts with the required glyphs. The alias `format="tex"`
writes the same fragment. Use one-column pages for long tables. Each panel of
a wide table repeats its first column and the row number. Table numbers
follow the retained display order. Use CSV for further calculations.

SVG and PDF each contain one Matplotlib plot. Use `kind` or one entry in
`plots` for options such as `level` or `presentation="explained"`.
With both omitted, the result uses the same default as `analysis.plot()`.
Manuscript mode keeps overall captions in file metadata. Retain the
interpretation notes when inserting the plot in a paper. Use ZIP for
multiple figures.

#### Reporting a group contrast and conditional shifts

Start with the comparison, its direction and the assignment that makes it
possible. Count ratings separately from works and raters. Report the model,
estimator, scale, population assumptions and interval method in Methods.
For the [two-school example](#estimate-a-prespecified-two-school-rater-contrast),
select the contrast by title to export just the main table. Keep the shared
works and assignment checks from `tables("rater_dff")` for review.

```python
# restored contains the saved, prespecified contrast.
contrast = "Prespecified group DFF contrast"
restored.export("schools.docx", format="docx", kind=contrast, presentation="explained")
restored.export("schools.tex", format="tex", kind=contrast, presentation="explained")
# screen comes from the rater by task example linked below.
screen.export("cells.docx", format="docx", kind="bias", presentation="explained")
```

**Illustrative results for synthetic data.** In the example with 480 ratings,
R3 and R1 rated 20 common works in each school. The simulation used
population standard deviations of 1.0 in School A and 1.5 in School B.
The fitted model used marginal maximum likelihood with the standard
deviation fixed at 1 for both schools. The generating contrast was
0.500 logits. This single replicate illustrates reporting under a
misspecified assumption. It cannot assess interval coverage.

For a text-only report, one possible wording is

> The estimated severity difference between R3 and R1 was 0.593 logits
> greater in School B than in School A (*SE* = 0.321, approximate 95% CI
> [−0.036, 1.222], two-sided Wald *p* = .065). The interval included both
> zero and the prespecified difference of 0.500 logits.

With a table, emphasize the second sentence and refer to the table for the
numbers. This interval cannot establish equivalence. The model approximation
does not guarantee coverage for a particular assignment. In the separate
432-rating example, no shared-work path connected the two raters in School B.
Report why the comparison was withheld. An em dash does not represent zero.

**Conditional screening.** For a [rater by task diagnostic](#check-a-rater-on-a-particular-task),
Panel A reports score totals and the mean residual per rating. Panel B
reports shifts in logits, conditional standard errors and exploratory tests.
Match rows by both labels. State which direction predicts lower scores.
The likelihood-ratio tests hold the calibration fixed and use one degree
of freedom per cell, without a multiplicity adjustment. They cannot establish
bias or its absence. If calibration fails, only the descriptive panel remains.

The editable tables condense the results. `tables()` and CSV retain the
diagnostic fields. For displayed probabilities, these two table types use three decimal
places and show values below .001 as *p* < .001. This comparison uses the
retained probability before rounding and only applies to reportable cells.
Follow the journal's instructions for final numbering, precision and layout.

**Presentation sources.** [Jin and Eckes (2022), Table 4 and Figure 6](https://doi.org/10.1177/00131644211043207)
distinguish group descriptions from estimates of rater severity and centrality.
Their Bayesian probability intervals have a different interpretation from
the Wald interval above. [Jin and Eckes (2026), Tables 3–4 and Figure 6](https://doi.org/10.1111/jedm.70054)
illustrate how to separate model comparisons from convergence diagnostics
and explain the plotted quantities. These presentation examples do not
validate the present estimators. See the APA guidance on
[tables](https://apastyle.apa.org/style-grammar-guidelines/tables-figures/tables),
[figures](https://apastyle.apa.org/style-grammar-guidelines/tables-figures/figures)
and [numbers and statistics](https://apastyle.apa.org/instructional-aids/numbers-statistics-guide.pdf).

#### Japanese labels in figures

Install a Japanese font on the computer that **generates** the figure.
For Ubuntu, one option is `sudo apt-get install fonts-ipafont-gothic`.
Restart Python after installation. Matplotlib must be able to find one
of Yu Gothic, Meiryo, Arial Unicode MS, Hiragino Sans, Noto Sans CJK JP,
Noto Sans JP, IPAexGothic or IPAGothic. The library uses DejaVu Sans for
Latin text and falls back to the installed font for Japanese characters.
It does not download fonts or change global Matplotlib settings.

If a plot shows boxes or raises a missing-glyph warning, check the fonts
visible to the current Python environment with
`from matplotlib import font_manager` and
`print(sorted({f.name for f in font_manager.fontManager.ttflist}))`.
Reopen the saved project and export the figure again after correcting
the font setup. No refit is needed. Check the labels in the exported file,
including any names that use rare characters.

### Plain-text reports and ZIP bundles

For reading and sharing results, use a UTF-8 `.out` (or `.out.txt`) report and a
ZIP of tables and plots. A `.mfrm` project is optional and serves a different
purpose: reopening the retained fit without estimation. Text and ZIP reports
cannot be loaded as projects. These are mfrmpy reports, not FACETS output syntax,
input specifications, or a claim of identical estimators. FACETS also describes
a [text Report Output File](https://www.winsteps.com/facetman64/reportoutputfile.htm).

```python
analysis.export("writing.out", format="out")
analysis.export("writing_results.zip", format="zip", plots=[
    "rater_severity",
    {"kind": "fair_average", "facet": "Rater", "statistic": "FairM"},
])
# Optional: retain the analysis for reopening later.
analysis.save("writing.mfrm")
```

The ZIP contains `report.out`, `tables/*.csv`, a CSV provenance manifest,
`plots/*.png` and `plots/*.svg`, and `manifest.json` with the analysis ID, content
fingerprint, file SHA-256 digests, requested plot options and figure captions.
It does not contain the `.mfrm` project or a separate raw-data file; the output
tables can still contain work IDs and retained rating details. Files are written
to temporary storage and the destination is replaced only after success. Parent
directories must already exist. ZIP contents are written incrementally to disk;
the analysis and selected tables still reside in memory.

HTML and ZIP accept the same ordered `plots` list of plot names or dictionaries
of `plot()` arguments. Per-figure options take precedence over report defaults.
HTML always includes all qualified tables and requires the figures extra,
even for `plots=[]`.

For ZIP, `plots=None` (the default) exports the available standard report figures,
including each PCM step-owner's Wright map and category curves. A list selects
specific plots; PCM requests can specify `level`. `plots=[]` omits figures and
needs no Matplotlib. The default figures use their usual row limits, including
`top_n=40`; pass a larger `top_n` when needed. The text and CSV tables include all
selected rows and columns. Figures retain their captions, plotted scope and
holds. A failed plot aborts the ZIP rather than silently omitting that output.

Use `kind="fair_average"`, `kind="rater_dff"` or a list of table kinds to limit
text/CSV construction before export. Plot selection is separate from `kind`.
`analysis.report(kind=...)` returns the same text as a string. No export
performs a fit or automatically fills pending diagnostics; a partial fit's text
lists its computed and pending outputs.

### Fair Average and DFF: what is available

Fair Average predicts points under specified conditions. It cannot tell
you whether a rater is fair. For the same work, a higher rater severity
coefficient predicts **fewer** points. Compare predictions within the
same reference column only if the rating design supports the comparison.

Start with the [quick start](../README.md#quick-start) MFRM fit or a reopened
project. The default fit leaves measures pending, so its Fair Average table
is empty. Request measures once and use the returned analysis. If you already
have `details` from the [saved example](../README.md#inspect-or-save-the-result),
start at the loop.

```python
details = analysis.diagnose(outputs="measures")
for title, fair, note in details.tables("fair_average"):
    print(title)
    print(fair.loc[fair.Facet.eq("Person")].head().to_string(index=False))
    print(note)
```

For rater rows, replace `"Person"` with the exact facet name, such as
`"Rater"` or `"Judge"`. Check `fair.Facet.unique()` if the filter returns
no rows. Read `FairMStatus`, `FairZStatus` and `StatusReason` with the
points. Even when both raters have `point_only` predictions, their
[requested difference may be withheld](#reading-disconnected-rating-groups).
Subtracting the points cannot recover that contrast in logits.

Fair Average is an expected rating on the original score scale. `FairM` evaluates
the fitted level at the unweighted means of the other fitted locations; for a
nonperson level this includes the fitted person mean. `FairZ` sets those other
locations to zero. Neither is the average of predictions across actual partners:
the expectation is nonlinear. PCM uses a target step-owner's own thresholds and
mean thresholds for other targets by default. The reference convention is
described explicitly; numerical identity with FACETS for all designs and extreme
scores has not been established. See [FACETS' definition and cautions](https://www.winsteps.com/facetman64/fairaverage.htm).

The table retains observed means, both predictions, their availability states
and hold reasons. A fixed benchmark contributes its specified ability to the
reference mean even when all its scores are at an endpoint. Its fixed value
has no estimated standard error. Free endpoint levels are withheld. An unbounded JMLE person
mean makes nonperson FairM unavailable; FairZ may still be available and is
labelled as a different reference. Calibration blocks withhold predictions in
the table and plot. Fair Average does not establish that scoring is fair.
No fair-score SE/CI or explicit weighted reference-plan prediction is implemented;
a logit measure SE is not a fair-score SE. The reference-plan/interval separation
in mfrmr 0.3.2 was consulted, not imported as a Python capability.

DFF already has a [prespecified two-group contrast workflow](#estimate-a-prespecified-two-school-rater-contrast),
including observed shared works, score-category use, a plot and retained holds.
Use `analysis.tables("rater_dff")` or select that kind in the exports. It currently
requires an unanchored RSM/MML with fixed positive population SD,
and a negative composite group-by-rater facet. Other rubric endpoints,
category counts and additional facets are computable subject to assignment
and numerical checks; the original coverage experiments used five-category
1–5 responses, SD 1 and a common task facet. Its model-based Wald
interval is distinct from validated coverage: `CoverageQualified=False` and
`SupportsFormalInference=False` remain explicit. Conditional `bias_requests`
cell diagnostics are not a substitute for this ordered difference of rater
differences. Missing observed overlap cannot be supplied by a planned roster.

### Compare references and verify second readings

For unanchored additive MML with the default population mean, the first
facet is normally free. Check the resolved choice in the table note and
in `analysis.summary()`. Holding both the population mean and every
facet sum at zero also constrains the overall score level. On unbalanced
assignments this can reverse a rater difference. To reproduce the former
sum-zero fit, specify `noncenter_facet="Person", population_mean="fixed_zero"`
with the same SD, quadrature and optimizer settings. Opening an old project
retains the resolved constraints. When its original request is missing, the
report says so. Differences follow the specified subtraction order.

Use the following on a PCM fit with measures. For an RSM fit all three
references coincide. These calls reuse the calibration.

    own = analysis.with_fair_average("observed")
    equal = analysis.with_fair_average("equal")
    original = own.with_fair_average("mean_steps")
    print(own.tables("fair_average")[0][1].query("Facet == 'Person'"))
    own.plot("wright", level="Content")

- `mean_steps` keeps the existing person FairM. Average step offsets
  across owners first, then calculate the expected rating.
- `equal` averages expected ratings across owners with equal weights.
- `observed` weights the same predictions by each person's retained
  rating counts per owner, including repeats. This describes that person's
  mix. Different mixes prevent a common interpretation of score bands.

Other facet locations stay at their fitted means. The two alternate views
retain FairMMeanSteps, FairMEqual and FairMObservedMix alongside FairM when
available. Raw-prefixed predictions use the original grades. FairZ and fitted
locations are unchanged. The colour key identifies the chosen weights.
Selecting Content controls the dotted offsets independently. Common bands
require a common reference. Keep the original reference when propagating
external calibration uncertainty. Saving the view preserves the choice.

For two designated readers, declare selection at fit time. For example, use
`selection="score"` if the first mark affects selection. Retain the
frozen allocation independently of the returned ratings. Include one row
per work with the original person and all non-rater facet keys, FirstScore,
DoubleScore (boolean assignment) and InclusionProbability (0 to 1).
Optional FirstRater and SecondRater must agree with the declared order.

    checked = analysis.with_selection_ledger(ledger, rater="Rater", first="A", second="B")
    print(checked.report("text", kind="intervals"))

The check matches initial marks, assignments and second readings across
all retained works. It cannot detect a work missing from both sources or
prove how probabilities were generated. Under score selection, equal
first scores require equal probabilities. A zero probability prevents full
coverage. Quotas and unknown rules remain distinct. Only summary counts,
rule and reader order travel with the view. Even a perfect match keeps
intervals withheld. Do not substitute the observed return fraction for the
planned probabilities. Review missing readings separately with
`audit_double_ratings`.

For the writing example with measures, choose the unit shared by a pair.

    analysis.plot("rater_network", units="Person")             # 30 people
    analysis.plot("rater_network", units=["Person", "Task"])  # 60 works
    analysis.plot("rater_network")                             # 240 distinct cells
    analysis.plot("pathway", view="panels")
    card = analysis.report("html", rater="R2")

Repeated ratings on one work can be dependent. Check shared works before
interpreting agreement, use `check_rater_contrast(..., compare_methods=True)`
for sensitivity to the estimator and review residual structure before
treating criteria as independent. Network edges do not fit a testlet model.
The card uses the qualified measures row and omits the roster and settings.
Check labels and notes before sharing. HTML and explained editable tables
group identical qualifications. Raw tables and CSV retain per-row fields.

### Public output API

For a requested ordinary JMLE contrast, `analysis.jmle_bias_check()`
returns a separate point-sensitivity table. By default it uses the
original fit. Pass `refit_repeated=True` to request a
[second calibration](#when-most-people-have-one-rating). For
`compare_raters` only the severity target accepts `estimator`. See
[short records](#short-person-records) for the sign conventions.

For a fitted result, use `analysis.tables("interval")` or
`analysis.plot("interval")` to inspect a requested comparison.
Both also accept `"intervals"`. The plot list in `analysis.summary()`
describes the fitted result. If Matplotlib is missing, `PlotRequirement`
explains how to enable figures. Tables still work with the core install.

Use `compare_raters` for a named pair, `review_rubric` for grade boundaries
and `plan_workshop` for practice. Experimental comparisons are available in
`mfrmpy.experimental`. The package includes type stubs and `py.typed`. Internal
modules such as `mfrmpy._core` are outside the supported API.

For [prompt-specific design checks](#can-the-plan-separate-between--and-within-prompt-differences),
import `check_prompt_contrast` from the separately typed public module
`mfrmpy.explanatory`. It returns a `PromptContrastCheck` dictionary.
The same module provides [`check_prompt_separation`](#can-a-paired-comparison-have-a-finite-solution)
for scored pairs. It returns a `PromptSeparationCheck` dictionary.
Use [`estimate_prompt_contrast`](#how-much-does-relative-severity-change) from
that module for point estimates. It returns a `PromptContrastEstimate`
dictionary with the diagnostic and the requested changes.
The two scored-pair functions accept [`steps="rater"`](#allow-rater-specific-category-steps)
for stable differences in category use and
[`steps="rater_feature"`](#when-category-use-changes-with-the-feature)
for feature-dependent differences on a declared rubric. The default is `"common"`.
All three functions accept an optional [`PromptAllocation`](#compare-allocation-and-recording-conditions)
mapping. When supplied, the additional `allocation` entry is a
`PromptAllocationCheck` dictionary.

| Module function | Purpose |
|---|---|
| `fit(data, *, outputs=(), **settings)` | Fit a many-facet model, run a G/D study or smooth rater drift on calibrated works |
| `load_project(path)` | Validate and reopen a saved analysis without refitting |
| `load_example()` | Read a fresh copy of the bundled writing ratings |
| `check_design(data, **settings)` | Check MFRM connectivity, rank and categories or G/D balance. Use `mfrmpy.types.DesignSettings` for typed keyword dictionaries. |
| `compare_raters()` | [Compare a prespecified pair](#choose-one-reader-question) |
| `review_rubric()` | [Inspect boundary decisions](#review-prompts-and-rubric-boundaries) |
| `plan_workshop()` | [Select practice work](#choose-a-scoring-workshop-focus) |
| `check_rater_contrast(data, **settings)` | Check assignment evidence or [plan extra readings](#choose-additional-readers-for-one-difference) |
| `allocate_double_ratings()`, `audit_double_ratings()` | [Plan and reconcile double scoring](#plan-and-audit-independent-double-ratings) |
| `paired_task_contrast()` | [Test a change in relative severity](#exact-changes-in-relative-severity) |
| `calibrated_group_contrast()` | [Estimate a group difference for calibrated tasks](#compare-populations-using-calibrated-tasks) |
| `plan_calibrated_contrast()` | [Compare calibrated task designs](#compare-designs-before-data-collection) |
| `plan_group_contrast()` | [Plan precision, power and allocation](#plan-a-group-difference-before-collecting-scores) |
| `conditional_rater_contrast()` | [Condition on work totals](#conditional-severity-with-several-raters) |
| `parallel_group_contrast()` | [Assess a practical mean difference](#parallel-ratings-and-practical-group-differences) |
| `check_reader_step_ties()` | [Check ties within reader and task](#separate-reader-steps-and-display-effects) |
| `prepare_second_criterion()` | [Show or conceal a locked grade](#separate-reader-steps-and-display-effects) |
| `compare_reader_experiment()` | [Compare measurements and grade conversion](#separate-reader-steps-and-display-effects) |
| `check_within_reader_ties()` | [Fix both reader totals and the two marks for each criterion](#check-ties-and-separate-criterion-steps) |
| `compare_criterion_ties()` | [Check two scoring procedures at the same total](#compare-criterion-ties) |
| `plan_scoring_experiment()` | [Randomize rubric and display](#randomize-rubric-and-display) |
| `compare_scoring_experiment()` | [Check the two interventions separately](#randomize-rubric-and-display) |
| `plan_overlap()` | [Exchange assignments at fixed cost](#exchange-assignments-at-fixed-cost) |
| `plan_replay()` | [Compare reference budgets](#replay-planning-with-two-windows) |
| `bootstrap_residual_pca()` | [Check axes and subspaces under refitting](#refit-residual-pca-on-resampled-people) |
| `paired_rater_interval(data, *, work, difference, rating_levels=None, missing_codes=None, selection=None, level=.95, retention_ratio=1, additional_raters=(), cluster=None, method="conditional")` | [Compare two raters directly](#two-raters-on-the-same-works), [on repeated works](#repeated-works-by-the-same-person), [under selective omissions](#selective-omissions-on-repeated-works) or [through other raters](#a-comparison-through-other-raters) |
| `prepare_rater_dff_data(data, *, rater, group, cell_facet)` | Copy data with composite rater-by-group levels |
| `generate_rating_schedule(works, **settings)` | Create a seeded schedule and optional reference presentations |
| `check_rating_schedule(schedule, **columns)` | Check identification by unit and work, including speakers and recordings |
| `compare_rating_schedules(candidates, **settings)` | Compare detection and false positives on selection and confirmation allocations |
| `compare_assumptions(ratings, scenarios, **settings)` | Compare posterior summaries and rating evidence across measurement assumptions |

Use `print(analysis)` for a brief overview. The interactive representation
also omits raw ratings. The following methods belong to results returned by
`fit()` and `load_project()`. Assign the return value when adding diagnostics or
comparisons. Reading saved tables does not refit the model. Adding diagnostics
can run separate analyses when you explicitly request bias cells, a joint
interaction model or alternative anchoring scenarios.

| Result method | Return value and options |
|---|---|
| `analysis.diagnose(outputs="standard", ...)` | Analysis with selected diagnostics or supplementary requests |
| `analysis.with_rater_dff(**options)` | Analysis retaining the prespecified group contrast and assignment evidence |
| `analysis.with_anchor_sensitivity(**options)` | Analysis with fits for the named anchoring scenarios |
| `analysis.category_design(levels=..., theta=0.0, joint=False)` | Category weights and probabilities for one facet profile |
| `analysis.summary()` | DataFrame of design counts, run status, requested interval checks and available outputs |
| `analysis.tables(kind=None)` | List of `(title, DataFrame, note)` tuples. Select one kind or a list such as `["measures", "steps"]`. Use `"quadrature"` for automatic MML attempts. |
| `analysis.plot(kind=None, **options)` | Matplotlib figure. Defaults to the Wright map for MFRM and a D-study plot for standalone G/D. For PCM step offsets, choose a step owner with `level` |
| `analysis.report(format="text", ...)` | String. Text accepts `kind`. HTML includes all tables and accepts `plots`, presentation and pathway options. HTML needs the figures extra |
| `analysis.export(path, *, format, kind=None, plots=None)` | CSV directory (`format="csv"`) returns a list of paths. Text (`"out"`), ZIP, [Word, LaTeX, SVG and PDF](#editable-tables-and-vector-figures) each return a path. ZIP, SVG and PDF accept `plots` |
| `analysis.save(path, compress=True, include_extra_data=False)` | Atomically save a validated `.mfrm` project, returning `None` |

Use the table names in `analysis.summary()` under `AvailableTables`. The
following aliases select the same tables. Combining a group, a member or an
alias in one selection returns each matching table once.

| Table name | Accepted aliases |
|---|---|
| `measures` | `estimates`, `fit` |
| `categories` | `category` |
| `steps` | `step`, `thresholds` |
| `connectivity` | `linking`, `anchors` |
| `reliability` | `separation` |
| `intervals` | `interval`, `jmle_contrasts` |
| `joint` | `joint_interaction` |

For example, `analysis.tables("agreement")` selects both the summary and
pairwise tables when available. Use `"agreement_summary"` or
`"pairwise_agreement"` to select one part. Similarly, `"gd"` selects all
available G/D sections and `"gd_variance"` selects the variance components.
To add a calculation use `diagnose()`. To choose from existing results
use `tables()`, `report()` or `export()`.

### Read the status of a requested interval

Read `FitStatus`, `Use` and `RequestedIntervals` first. A completed fit
can have `SupportsFormalInference=False`. The comparison may still be
available for exploratory use. `FormalHoldReason` records the limit on
formal inference. Its code alone does not mean the optimizer failed.

`HigherCoefficients` reflects the signs in this fit. With the default
rater coding and other terms fixed, a higher coefficient predicts a lower
rating. The direction reverses for a rater listed in `positive_facets`.
A higher Fair Average always means a higher predicted score in points.
In conditional bias tables, positive `ObsExpAvg` means the observed
average exceeded the expected average for the selected combination.

`OptimizerTerminated` concerns the fit. Even when it is true and
`ScreeningBlockReason` is `none`, the joint information for a difference
can fail a separate check. Read `RequestedIntervals` in `analysis.summary()`
for the number of targets withheld, available for exploratory use or fixed
by constraints. A fixed quantity has no sampling interval. The field is
absent when no intervals were requested.

A pair counts once, even when its MML table lists the component levels.
A named request counts each contrast, and a level-only request counts each
level. For a single target, check `IntervalTarget`. When its interval is
withheld, `IntervalPointEstimate` tells you whether the table retains the
point. `IntervalHoldReason` describes the hold or directs you to the rows.
`IntervalCaution` flags dependence on a population assumption, an unverified
assignment check or numerical sensitivity near zero.

For each target read `analysis.tables("intervals")` with its notes.
Individual bands in the measures and rescaled tables cannot replace a
withheld difference interval. Conversely, a reviewed structural interval
does not establish precision for individual person scores. Reopening an
archive checks the retained data and results without fitting again.
If the JMLE score check fails, follow the [refitting guidance](#which-jmle-contrasts-can-be-reported). Keep the original project and review the new result before using it.

`analysis["result"]` and `analysis["diagnostics"]` retain raw MFRM output;
`analysis["gd_analysis"]` retains G/D results. The nested implementation
schema is internal; use `.mfrm` files to retain analyses across sessions rather
than serializing or modifying this dictionary yourself. For reporting, use
`analysis.tables()` or `analysis.export(..., format="csv")`, keeping the notes and `SEUse`/`CIUse`/`Use`/`StatusReason`
fields:

- **Distinct run qualification states:** `stat.jmle.identifiability_audit_size_limit`
  (rank audit still exceeds its size limit after person elimination), `stat.jmle.eta_rank_deficient`
  (proven structural rank deficiency / disconnected subsets), and
  `stat.estimation.optimizer_termination_unverified` (non-convergence) are reported
  separately rather than merged under one hold code.
- **JMLE score separation** (`stat.jmle.no_finite_structural_mle`) can occur
  even with a full-rank design. Inspect the ratings on linking works. A
  failed separation check (`stat.jmle.separation_check_unavailable`) also
  withholds results. Both states keep terminal values in the technical record.
- **Exploratory SEs and intervals (`screening_only` / `SupportsFormalInference = False`):**
  Eligible JMLE and numerically reviewed MML fits display finite
  `ModelSE`, `RealSE = ModelSE * sqrt(max(Infit, 1))`
  and exploratory normal bands with explicit `Basis`, `SEUse = "screening_only"`,
  `CIUse = "screening_only"` and `SupportsFormalInference = False`. Non-converged,
  structurally rank-deficient, separated, fixed-constraint and extreme-endpoint
  rows withhold SEs and intervals (blank cells). For estimated-SD MML,
  `Observed info (estimated-SD)` includes the fitted SD's contribution to
  uncertainty. Older archives containing only conditional fallback errors
  withhold those errors. Refit the original ratings with the same settings
  to obtain the reviewed output. The same joint covariance supports requested
  levels and contrasts after a successful estimated-SD review.
- **Four-series reliability and counts:** `Separation and Reliability by Facet`
  reports all four combinations of `SEMode` (`model` vs `fit_adjusted`) and
  `DistributionBasis` (`sample` ddof=1 vs `population` ddof=0), alongside `Levels`,
  `EstimateAvailable`, `SEAvailable`, `ExcludedLevels`, `AggregationTarget`,
  `Use` and `SupportsFormalInference = False`.
  For MML facets with n levels, the error variance is the trace of the
  centered level covariance divided by n − ddof, matching the observed variance.
  The structural covariance includes fitted SD uncertainty where applicable.
  Fit adjustment adds the excess of RealSE squared over ModelSE squared
  as independent errors before centering. Without qualified covariance the
  index is withheld. These are screening assumptions. For JMLE the conventional
  mean squared SE remains in use. Person EAP summaries are unchanged.
  Rater separation describes how distinguishable the fitted severity levels
  are relative to their SEs. Strata, `(4 * Separation + 1) / 3`, is a
  continuous conversion of that index. Use the agreement table to describe
  matching observed ratings. Dependence between ratings of the same work can
  make person separation and empirical EAP reliability look higher than the
  accuracy obtained on such data.
- **Observed-score agreement:** `analysis.tables("agreement")` reports exact
  and adjacent agreement, model-expected exact agreement, ordinal, nominal
  and interval Krippendorff's alpha, and a table of shared contexts and score
  differences for each element pair. Alpha uses the pooled score distribution
  and only contexts with two or more distinct elements (`PairableUnits`).
  For eligible JMLE RSM and PCM fits, `ExpectedExactPct` conditions on each
  shared context's total across its observed panel. This removes the person
  parameter while retaining fitted facet and step effects. Each observed
  pair contributes once. The total determines agreement for two binary ratings,
  leaving no test of fit. `PlugInExactPct` retains the older independent product
  of fitted probabilities for comparison. Reusing person scores can inflate it.
  Both columns respect calibration holds. Neither estimates repeat scoring
  accuracy for new work.
  Each person and combination of facet levels must identify a single
  rating. Otherwise the agreement table gives a reason for withholding
  observed and expected agreement and alpha, including in reopened projects.
  For example, scores 0 and 2 from one rater and 1 and 1 from another
  have equal means but no matching ratings. Include a recorded occasion
  as a facet when appropriate, or select one rating per cell using a
  prespecified rule. For a five-category
  example, including pairwise Cohen's kappa calculations and the effect of
  concentrated scores, see the [agreement validation](https://github.com/Ryuya-dot-com/mfrmpy/blob/ebe355c1476e5de94a41cc0de9f5a55ac04c56d3/validation/m5_rater_agreement.md).
  For partially double-rated data, report the rule used to select the
  double-rated works, the number eligible and double-rated, and score counts
  for both samples. The selection rule can change alpha and kappa substantially
  even when the number of matched ratings and the exact agreement are similar.
- **Fit and boundary safeguards (`FitStatus` / `FitReason` / `ObservedCategories`):**
  Following `mfrmr` 0.3.0, ZSTD is withheld (`""`) when degrees of freedom are
  below 1 (where the Wilson–Hilferty approximation is unstable) or when a scope includes
  JMLE extreme-score boundary proxies. Infit and Outfit exclude these free
  endpoint-only responses from the sums and the denominators. Fixed benchmarks
  remain eligible. In affected detailed tables compare `FitResponseRows`,
  `FitBoundaryRows` and `FitAvailableRows`. Missing residuals among the remaining
  rows still prevent reporting. Saved observations allow the reader to
  recalculate mean squares without changing the fit. Single-observation free JMLE levels
  withhold zero-d.f. mean squares (`unavailable_zero_df`); unbounded endpoint
  facet levels and zero-count internal/boundary score categories (`stat.category.*`)
  can restrict estimates, SEs, specified intervals, joint interactions and bias.
  For disconnected MML cohorts, check [which locations can be compared](#reading-disconnected-rating-groups).
  `ObservedCategories`, agreement notes and G/D metadata flag constant-score
  levels explicitly.
- **Shared re-display and saved provenance:** `tables()`, `plot()`, `report()` and
  `export()` apply the same qualification rules to fresh and reopened `.mfrm`
  projects while retaining original archived values and save-time reasons (`Saved*`
  columns, `00_manifest.csv` and HTML archive notes).
- **Cross-package numerical alignment (`mfrmr` 0.3.0 / `TAM` / `ConQuest`):** Fixed-SD
  MML defaults to `quad_points=31`. Each requested interval or joint interaction has its own gradient and quadrature sensitivity checks at the fitted point. A converged fit can still have withheld intervals, including in the bundled writing example. Earlier archives retain their fitted quadrature count. `fit` /
  `check_design` accept `noncenter_facet` (e.g. `noncenter_facet="Task"` to match
  `TAM` `constraint="cases"` and `ConQuest` `lconstraints=cases`) and
  `positive_facets`. `Step Thresholds` (`analysis.tables("steps")`) reports centered
  adjacent-category thresholds, observed transition counts, disorder flags, and
  exploratory `screening_only` SEs/bands (full observed-information delta-method SEs
  including the sum-to-zero final step for MML; analytical conditional step-information
  SEs for JMLE). `Specified intervals` includes explicit `SupportsFormalInference = False`
  and `Reason` columns, and conditional `Bias` (`analysis.tables("bias")`) reports
  `ObsScore`, `ExpScore`, `ObsExpAvg`, `BiasSize`, `SE`, `Z`, `LR_ChiSq`, and 1-d.f.
  conditional likelihood-ratio `LR_Prob` under `Use = "screening_only"`
  (`SupportsFormalInference = False`). Calibration holds suppress shifts and
  uncertainty. Only interior solutions can supply a conditional shift. Fixed-SD MML facet SEs propagate full joint observed-information
  covariance `sqrt(diag(J I^{-1} J^T))` across all levels including constrained
  sum-to-zero levels (matching `mfrmr` 0.3.0, whereas `TAM::tam.se()` and `ConQuest`
  `stderr=quick` compute diagonal curvature `1 / sqrt(diag(I))`, and `ConQuest`
  5.47.5 `stderr=empirical` matches on free coordinates but repeats the preceding SE
  on `*`-constrained levels); and MML Person reliability uses empirical EAP variance
  `Var(EAP) / (Var(EAP) + mean(SD^2))` (matching `TAM::EAP.rel` under
  `DistributionBasis = "population"`).

With the optional figures dependency installed, `plot()` returns an English-labelled
figure with axes, units, legends and any panel labels. Figures use a white
background and sans serif text. The palette samples Matplotlib's viridis,
the same palette family as [ggplot2 option D](https://ggplot2.tidyverse.org/reference/scale_viridis.html).
Lines use its darker range for contrast on white. A signed heatmap uses
two hues centered on zero. Category curves use markers and line patterns
so that readers can distinguish them in grayscale. The default is
`presentation="manuscript"`. Add your own title with
`figure.suptitle("Your title")`, or use `presentation="explained"` for the
package title and brief reading cues. Interval plots put the direction on
the axis and any precision warning beside the estimate. Both modes keep
the reason for a withheld comparison in the graphic.

In HTML, open **Figure notes** below a plot to see its full caption and
reading guide when available. HTML honors an explicitly saved presentation
setting. SVG and PDF metadata and the ZIP manifest retain the full caption.

**Pathway map.** Pathway and bubble charts default to `"PostInfit"` for
MML and `"Infit"` for JMLE. The MML default integrates squared residuals and
variances over the posterior. The older plug-in measure reuses each rating
in the EAP estimate. With few ratings its mean square can fall well below 1
even when the model fits. Neither statistic supplies a universal cutoff.
Use `statistic="Infit"` to reproduce the older MML view. If posterior fit
was never stored, choose the plug-in statistic explicitly or refit. The
ordinary columns remain available for comparison. See [Müller (2020)](https://doi.org/10.1186/s40488-020-00108-7).

**Bubble chart.** The legend names the variable used for marker size. If
every displayed point has a positive exploratory `ModelSE`, size increases
with that value. Otherwise size reflects the number of ratings used for
fit (`N_Fit`) for every point. If those counts are incomplete, all markers
have the same size. Sizes are scaled within a plot. The centers give the
fit statistic and the location in logits.

#### Reading disconnected rating groups

When groups of raters have no common ratings or anchors linking them,
the MML fit may still place their coefficients on one axis through the
assumed population distribution. A point on that axis does not establish
a comparison between unlinked groups. A warning appears in standalone
Wright maps, rater and facet profiles, pathway maps,
bubble charts and fair-average plots when they display these locations.

Check the requested pair with `check_rater_contrast` and read the
`Status`, `Reason` and `CIUse` columns of `analysis.tables("intervals")`.
For `stat.mml.population_assumption_linked`, the general measures table
can retain technical estimates while the requested difference and its
interval are blank. Do not subtract those coefficients to replace the
withheld difference. Check which works have scores from both groups.
Reopening an rc2 project and exporting the figure again restores the
warning without refitting.

**Residual PCA.** With `compute_pca=True`, `plot("pca")` shows a scree plot.
Each distinct combination of facet levels gets its own residual column.
Stability now evaluates every column for deletion and uses all columns
in each row bootstrap. Rerun older analyses with more than 40 columns
from the original ratings before interpreting stability. Calling
`diagnose()` can reuse an already computed PCA. These screens do not establish unidimensionality.
When joining labels with underscores would give the same name to two
columns, the loadings show tuples of levels. If a saved matrix merged
columns, rerun the analysis to obtain the corrected overall PCA.
Pairwise correlations must be defined and jointly positive semidefinite.
An original minimum eigenvalue below minus 64 times the matrix dimension
times machine epsilon triggers a hold, including on reopening. A technical
sensitivity calculation shrinks off-diagonals uniformly toward zero just
enough to preserve a positive semidefinite matrix with unit diagonal. It
cannot recover missing correlations. Check overlap before interpreting
loadings. The percentages use all retained eigenvalues, including those beyond the
15 displayed bars. `plot("pca_loadings", top_n=10)` draws a correlation
circle inspired by [FactoMineR variable maps](https://rdrr.io/cran/FactoMineR/man/plot.PCA.html).
The axes are the first two components of the fitted residual matrix.
Coordinates divide each loading by the square root of the corresponding
matrix diagonal, which can exceed one after a positive-definiteness
correction. Arrows label the columns with the largest sum of squared
coordinates. Gray points retain the others. Interpret angles cautiously
when vectors are short or observations barely overlap. Axis signs are
arbitrary. Use `view="pc1"` for the signed loading plot or `view="circle"`
to require two components. The default falls back to PC1 when necessary.

**Interaction cells.** `plot("bias")` shows descriptive conditional shifts
in panels on the first facet's measure scale. Use `view="heatmap"` for
the matrix. `plot("joint", style="halfeye")` shows the jointly fitted
predictor shifts by cell. The whiskers are retained pointwise intervals.
Shading uses a normal approximation with the retained SE and equal peak
heights. The default `style="forest"` omits the shading. Positive joint
shifts raise expected scores. Squares identify [cells with no ratings](#read-the-same-missing-pair-in-the-diagnostic-and-joint-plots).
A requested cell contrast remains available
in `tables("joint")` and is excluded from the panels. Dedicated contrast
plots for requested intervals, group DFF and anchor sensitivity retain
their original estimands.

```python
from pathlib import Path

step_facet = analysis["fit_settings"].get("step_facet")
level = str(data[step_facet].iloc[0]) if step_facet else None
figure = analysis.plot("wright", level=level)
figure.savefig("wright.png", dpi=300)
Path("report.html").write_text(analysis.report("html"), encoding="utf-8")
```

Other figure kinds include:
- Core maps & curves: `"pathway"` (alias `"fit_pathway"`; `statistic="PostInfit"|"PostOutfit"|"Infit"|"Outfit"|"InfitZSTD"|"OutfitZSTD"`), `"category"` (alias `"ccc"`), `"expected"` (alias `"tcc"`), and `"information"` (category Fisher information and conditional SE).
- Facet & rubric profiles: `"facet"`, `"rater_severity"`, `"rater_network"`, `"step"` (alias `"thresholds"`), `"bubble"`, and `"fair_average"` (`statistic="FairM"|"FairZ"`). The rater profile uses the retained anchor comparison's rater facet or the column `Rater`. For other names specify `facet=` explicitly.
- Residual & supplementary diagnostics: `"unexpected"`, `"residual_qq"`, `"pca"` (alias `"residual_pca"`), `"pca_loadings"`, `"bias"`, `"bias_ranked"`, `"interval"`, `"joint"`, and `"gd"`.

PCM Wright maps with step offsets and category curves require `level` (a step-facet level), while `"step"`, `"expected"`, and `"information"` accept `level` for a single step-facet level or `level=None` to overlay all step-facet levels; supplementary requests use their
zero-based `index`. Retained results are reused; plotting and reopening must
not recompute estimation. Unsupported requests can produce a reason-bearing
figure rather than a numerical result.

#### Read the person histogram on a Wright map

```python
details = analysis.diagnose(outputs="measures")  # only if measures are missing
fig = details.plot("wright")  # for PCM, also pass level= for the step offsets
```

Read the vertical axis in logits. Each horizontal bin extends left from zero.
Its width counts people with reportable locations. With a **Fair Average**
legend, each tile represents one person. Colour shows that person's `FairM`
at the fitted means of the other facets. The colour scale uses the full rating
range. For explicitly coded grades it shows ordinal stages, not `RawFairM`.
In PCM the colour uses the [chosen person reference](#compare-references-and-verify-second-readings). Selecting a step
level changes the dotted lines only. Within a bin, tiles run from lower to
higher FairM starting at the right. The order does not identify people.

A grey tile counts a person whose FairM is unavailable. Without retained
measures or any reportable FairM, only the counts appear. Plotting never
refits the model or runs the missing diagnostics. Read the person scores or
Fair Average table for exact values. The colours do not establish fairness.

#### Read Fair Average bands and inspect a large rater panel

```python
# Use labels from your own measures table.
details = analysis.diagnose(outputs="measures")  # only if measures are missing
fig = details.plot("wright", view="panels", statistic="FairM")
focus = details.plot("wright", view="panels", facet="Rater", levels=["R1", "R2"])
```

Higher positions on the left mean higher person measures. On the right, higher
locations lower predicted scores. For a positively coded facet the map reverses
both the coefficient and its interval endpoints. The measures table retains
the original coding. Use a contrast to assess a difference between raters.

The panels keep a fixed width. Crowded facets use counts for all displayed
locations. Select up to four IDs for a separate detail panel. The counts still
include the selected raters. Wide labels may require a smaller selection.
Vertical lines show available 95% screening intervals. A point without a line
does not establish zero uncertainty. See the measures table for fixed or
withheld values. For ordinary maps with up to five short facet names, a facet
with more than ten levels activates the distribution layout automatically.

Omit `statistic` for locations only. With `"FairM"`, each band labels the expected
rating rounded to the nearest integer at the other facets’ unweighted fitted
means. Choose `"FairZ"` for zero reference locations. A boundary between 2 and 3
is where the predicted mean is 2.5. These are display bands, not category
thresholds, pass marks or individual score intervals. Inspect the unrounded
Fair Average table for decisions. PCM uses mean steps for the person reference
and takes no single `level` in this view. No new fit is run to draw a map.

#### Rating networks, peer assignments and group effects

For a fitted MFRM, use `analysis.plot("rater_network", facet="Rater")`.
Each edge counts distinct combinations of the person and **all** remaining
modeled facets scored by both raters. For example, two raters may share
a writer but score different tasks and thus have no edge. The usual rater
facet can be omitted. Use the actual facet name for a custom column.

To choose a different key or inspect a planned assignment before fitting,
pass a DataFrame to `mfrmpy.plots`. Each function returns a Matplotlib
figure and uses the same `presentation` options as `Analysis.plot`.

```python
import pandas as pd
from mfrmpy import plots

roster = pd.DataFrame({
    "Rater": ["A", "B", "C", "A"], "Speaker": ["C", "C", "A", "B"],
    "Performance": ["C1", "C1", "A1", "B1"], "Item": ["Content"] * 4,
    "Panel": [1, 1, 2, 1], "Score": [3, 4, 2, None],
})
options = dict(rater="Rater", units=["Performance", "Item"], group="Panel")
network = plots.rater_network(roster, **options)
matrix = plots.peer_matrix(roster, target="Speaker", **options)
observed = plots.peer_matrix(roster, target="Speaker", score="Score", **options)
network.savefig("network.svg", bbox_inches="tight")

estimates = pd.DataFrame({"Team": ["G1", "G2"], "Estimate": [.2, -.3],
                          "Lower": [-.2, -.7], "Upper": [.6, .1]})
effects = plots.group_effects(estimates, group="Team", estimate="Estimate",
                              lower="Lower", upper="Upper")
```

- Omit `score` to count assignments. Supply it to exclude missing scores.
  Repeated ratings count once per unit. Include an occasion in `units`
  when occasions should count separately. Provide one home group per
  rater for grouped layouts. Dashed edges cross groups. A connected graph
  alone cannot establish identification or precision for a contrast.
- In the matrix, rows give and columns receive ratings. Both axes share
  the same person IDs. Blanks mean no matching record. A and B both
  rate C in the example, yielding one undirected edge and two directed
  cells. A's planned rating of B disappears when `score` is supplied.
- For group effects, supply one estimate per group or one per group
  and `method`. Optional `lower` and `upper` columns give actual interval
  endpoints. Describe their construction in the caption. Omit both for
  points alone. Use `reference` for a known value per group in a simulation
  and `xlim` for a shared range across figures. All series must use the same
  scale and target. The plot fits no model. A shared effect cannot identify
  an individual student's contribution.

#### Saved analysis files

Saved `.mfrm` projects use the existing desktop/Web archive schema with
deterministic outer gzip compression (`\x1f\x8b`) by default; `load_project`
automatically reads both gzip-compressed and earlier uncompressed `.mfrm`
archives without changing `content_fingerprint` (up to 128 MiB on disk and
512 MiB uncompressed). Older `0.1.0` releases read uncompressed archives only.
New source or dependency versions can cause current qualification checks to
withhold old interval output without altering the archived estimates. Record
`mfrmpy.__version__` and `analysis["source"]` when reporting an analysis.
The package API version and the shared engine version are distinct.

## API and compatibility policy

The supported API includes the functions and methods above, `Analysis`, `RatingDesign`, `ProjectError`
and `__version__`. `fit` accepts the settings and workflows documented in
this guide. `ProjectError` is a `ValueError` subclass for invalid/unsupported
project contents; filesystem errors such as a missing file remain normal
Python I/O errors.

Within a stable minor line (**0.4.x** or **0.5.x**), patch releases preserve these public names, documented
arguments and return types. Additive options and bug fixes are allowed. Before
1.0, an incompatible public API change requires a new minor release, such as
0.4.0, with migration instructions in the changelog. Private `mfrmpy._core` helpers,
nested raw-result fields, table display order and exact wording are outside
this compatibility promise. Keep interpretation notes with exported results.

Version 0.2.1 reads the supported schema-1 RSM/JMLE and schema-2 `.mfrm` archives,
including those written by 0.1.0a2 and the corresponding Web/desktop workflows.
The 0.2.x series retains read compatibility with these supported archives;
malformed or unsupported records are rejected without refitting. Future archive
changes will be documented, and older applications may not read newer formats.

Numerical bug fixes or updated qualification rules can change reported results
or withhold an output; such changes belong in the changelog. For reproducible
research, retain the original `.mfrm` file and record the package, source and
dependency versions. Reopening preserves archived estimates and applies current reporting rules.
When a legacy fit used different score categories or different `score_k` facet IDs than the retained input, loading warns and `summary()` explains how to refit. Numerical tables, figures and exports from such a fit require a new analysis.
Use the numeric `Estimate`, `SE`, `Lower` and `Upper` columns of available
specified intervals for calculations. The compact `Interval` text is for
reading. Keep `IntervalLevel`, `CIEligible`, `CoverageQualified` and `Reason`
with the results. Numerical eligibility gives no assurance of finite-sample
coverage. Extremely small or large levels that collapse a two-sided normal
quantile to the midpoint or endpoint in floating point are rejected.

Stored specified intervals and joint interactions verify their numerical source and runtime.
A mismatch withholds the corresponding output. [Recheck a fixed-SD interval or explicitly refit a joint interaction](#recheck-a-saved-fixed-sd-interval) when needed.
New fits record `positive_facets` in design order to keep the analysis ID
stable across Python processes. Older projects keep their saved IDs, so a
new fit can have a different ID even with identical estimates.
For an older unavailable G/D result with zero object variance, rerun the G/D study to obtain the corrected coefficients.

Cell density counts unique person-by-facet cells. Repeated ratings count toward the total number of ratings. A size-limited rank check reports unknown nullity. In designs with disjoint rater pools, fixing one rater anchors only estimable levels; a group mean supplies one constraint. Inspect the status of the requested level or contrast.

For a CSV export, read `00_manifest.csv` and resolve each `File` relative to its directory. The manifest identifies the analysis, archived content, exporting version, and SHA-256 of each table. A table keeps its original column names and values when an export metadata name collides with a data column. The manifest always supplies `AnalysisID`, `ContentFingerprint`, `Title` and `Note`. Its `CIEligible` flag records whether any row of that table presents an interval. `CoverageQualified` records the separate coverage assessment. Re-export switches the manifest after all new tables have been written. If the selection contains no tables, `analysis.export(..., format="csv")` returns `[]` and preserves the previous export. Files added by the user are preserved.

## Analyze published fluency ratings from OSF

**Which speakers and which gap?** Set both values at the top of the block.
The worked example uses native speakers at zero gap. Change the two inputs
for your question. The experiment label identifies the **speakers**, while
`ppid` identifies listeners.

| Speakers in the question | `speakers` (exact `expt` label) | Study |
|---|---|---|
| Non-native speakers | `"nonnative"` | Experiment 2 |
| Native speakers | `"native"` | Experiment 1 |

Use `gap_ms` in milliseconds. A positive value is a gap, a negative value an
overlap. Each step of `delay_c` is 300 ms. The example uses data from [van Os, de Jong and Bosker (2020)](https://doi.org/10.1111/lang.12416).
The paper used linear mixed models. This exercise fits a separate ordinal
rating scale model to the same ratings.

1. Open the [authors' OSF project](https://osf.io/b465y/) and download
   `alldata.csv` from Files. Keep the original file and its name. The example
   needs neither the audio nor the R script.
2. Put the CSV in your notebook's working directory, or replace the filename
   below with its location. Use the core install and run the block together.
3. Compare the printed selection with your question. Both experiments
   contain 3,456 ratings from 48 listeners on 72 scripts. Counts alone
   cannot detect a swapped experiment. Each listener rates each script once.

Read the first condition minus the second, fast minus slow. A **lower**
condition coefficient predicts **higher** ratings for the same script and
listener. `CIUse` describes each condition separately. It does not tell
you the uncertainty of the difference.

```python
import pandas as pd
import mfrmpy as mf

speakers = "native"  # "nonnative" for Experiment 2
gap_ms = 0          # choose from -600, -300, 0, 300, 600, 900
if speakers not in ("native", "nonnative") or gap_ms not in range(-600, 901, 300):
    raise ValueError("Check speaker group and gap in milliseconds.")
pair = [f"{speed}_{int(gap_ms) // 300}" for speed in ("fast", "slow")]
source = mf.read_ratings("alldata.csv")
print(source.groupby("expt").size())
fields = ["Aid", "ppid", "ButtonPressed", "rate", "delay_c"]
selected = source.loc[source["expt"].eq(speakers)]
scope = f"Speakers {selected['expt'].unique().tolist()}, gap {gap_ms} ms, {pair}"
print(scope)
ratings = selected[fields].reset_index(drop=True)
ratings["ButtonPressed"] = pd.to_numeric(ratings["ButtonPressed"], errors="raise")
ratings["Condition"] = ratings["rate"] + "_" + ratings["delay_c"]

if (len(source) != 6912 or len(ratings) != 3456
        or ratings["ppid"].nunique() != 48 or ratings["Aid"].nunique() != 72
        or ratings.duplicated(["ppid", "Aid"]).any()
        or ratings[fields].eq("").any().any()
        or not ratings["ButtonPressed"].isin(range(1, 10)).all()
        or set(ratings["Condition"]) != {
            f"{speed}_{delay}" for speed in ("fast", "slow") for delay in range(-2, 4)
        }):
    raise ValueError("Check the original OSF file and the experiment selection.")

ratings = ratings.drop(columns=["rate", "delay_c"])
observed = ratings.groupby("Condition")["ButtonPressed"].agg(["count", "mean"])
print(observed.loc[pair])
print("Fast minus slow in points", observed.loc[pair[0], "mean"] - observed.loc[pair[1], "mean"])

columns = dict(person="Aid", facets=["ppid", "Condition"],
               score="ButtonPressed", rating_min=1, rating_max=9,
               interval_requests=[dict(facet="Condition", difference=pair)])
check = mf.check_design(ratings, **columns)
if not check["ok"]:
    raise ValueError(check["summary"])
print(check["summary"])
fit = mf.fit(ratings, **columns, method="JMLE", maxit=2500, reltol=1e-13)
print(scope)
print(fit)
details = fit.diagnose(outputs="measures")
_, measures, note = details.tables("measures")[0]
conditions = measures.loc[measures["Facet"].eq("Condition")].set_index("Level")
print(conditions.loc[pair, ["Estimate", "CIUse"]])
print(note)
```

| Reply at zero gap | Ratings | Observed mean (1–9 points) | Condition coefficient (logits) |
|---|---:|---:|---:|
| Fast | 288 | 6.927 | −0.420 |
| Slow | 288 | 5.455 | +0.299 |

The observed difference is about **1.47 rating points**. The lower coefficient
for fast replies also indicates higher predicted ratings with script and
listener held constant. Fast minus slow is about **−0.72 logits**. These are
different scales. Read the requested difference and its exploratory interval
from `print(fit)`. The individual coefficient rows cannot supply that interval.
Shared scripts link the conditions, but no listener heard both versions of the
same script. This is a model adjustment across recordings. It cannot establish
a change in a speaker's underlying ability.

Here `person="Aid"` identifies the script being rated. Each script has one
speaker in this experiment, so the model cannot separate their contributions.
`ppid` identifies the listener. `delay_c` counts 300 ms units, with zero at
no gap. All 12 combinations of speed and timing enter the fit. The model
assumes a common condition effect across scripts and common category steps.
Listeners share scripts but may hear different recordings. Using individual
recordings as the linking unit would split these listeners into 12 groups.
Keep the experiments separate and avoid ranking listeners across these groups.

## Privacy, license and citation

Calculations run locally. Saved projects include the entire input table.
[Check columns, row labels and metadata](#choose-what-goes-into-a-project)
and remove unnecessary personal details before fitting.
Projects and exported reports can retain
ratings and person/rater IDs; store and share them according to your research
requirements. Use synthetic data for bug reports.

MIT licensed; see
[LICENSE](https://github.com/Ryuya-dot-com/mfrmpy/blob/main/LICENSE)
and the
[responsible-use notice](https://github.com/Ryuya-dot-com/mfrmpy/blob/main/LICENSE_NOTICE.md).
Cite Ryuya Komuro, *mfrmpy*, the installed package version, and
the statistical methods used. See the [Python source](https://github.com/Ryuya-dot-com/mfrmpy) and [package issue tracker](https://github.com/Ryuya-dot-com/mfrmpy/issues).

## Archived decision studies

The [research protocols](decision_studies.md) are retained for reproduction.
The package does not establish a general 5% near-cut error guarantee.
The earlier section titles below link to the archived procedures.

<details>
<summary>Earlier study titles</summary>

### [Decide whether another reader could resolve a hold](decision_studies.md#decide-whether-another-reader-could-resolve-a-hold)

### [Read and reconcile the plan](decision_studies.md#read-and-reconcile-the-plan)

### [Specify the measurement errors](decision_studies.md#specify-the-measurement-errors)

### [How decisions and priorities differ](decision_studies.md#how-decisions-and-priorities-differ)

### [Choose a second reader or a new task](decision_studies.md#choose-a-second-reader-or-a-new-task)

### [Why the choice is included in the error calculation](decision_studies.md#why-the-choice-is-included-in-the-error-calculation)

### [Check local calibration and errors among decided cases](decision_studies.md#check-local-calibration-and-errors-among-decided-cases)

### [Confirm a decision on a small roster](decision_studies.md#confirm-a-decision-on-a-small-roster)

### [Measure the local severity shift](decision_studies.md#measure-the-local-severity-shift)

### [Return independent evidence](decision_studies.md#return-independent-evidence)

### [Require a local audit of selective error](decision_studies.md#require-a-local-audit-of-selective-error)

### [Validate proposals when probe calibration is independently established](decision_studies.md#validate-proposals-when-probe-calibration-is-independently-established)

### [Plan independent confirmation one task at a time](decision_studies.md#plan-independent-confirmation-one-task-at-a-time)

### [Who takes which task, and when to stop](decision_studies.md#who-takes-which-task-and-when-to-stop)

### [Choose inputs and account for burden](decision_studies.md#choose-inputs-and-account-for-burden)

### [Why repeated looks can be used](decision_studies.md#why-repeated-looks-can-be-used)

### [Validate errors among people who receive decisions](decision_studies.md#validate-errors-among-people-who-receive-decisions)

### [Choose the next rubric task from earlier responses](decision_studies.md#choose-the-next-rubric-task-from-earlier-responses)

### [Start on independent validation panels](decision_studies.md#start-on-independent-validation-panels)

### [Choose tasks and stop](decision_studies.md#choose-tasks-and-stop)

### [Plan for a correct decision and the remaining cost](decision_studies.md#plan-for-a-correct-decision-and-the-remaining-cost)

### [Confirm against local benchmark performances](decision_studies.md#confirm-against-local-benchmark-performances)

### [Cross scoring routes and plan an interim decision](decision_studies.md#cross-scoring-routes-and-plan-an-interim-decision)

### [Estimate a local slope bound](decision_studies.md#estimate-a-local-slope-bound)

### [Calibrate tasks with different slopes](decision_studies.md#calibrate-tasks-with-different-slopes)

### [Check dependence and drift in a live roster](decision_studies.md#check-dependence-and-drift-in-a-live-roster)

### [Estimate conditional errors from a local study](decision_studies.md#estimate-conditional-errors-from-a-local-study)

### [Stop early for a registered finite portfolio](decision_studies.md#stop-early-for-a-registered-finite-portfolio)

### [Check decisions with fallible records](decision_studies.md#check-decisions-with-fallible-records)

### [Compare original and revised tasks](decision_studies.md#compare-original-and-revised-tasks)

### [Independent near-cut audit](decision_studies.md#independent-near-cut-audit)

### [Screen task variants near the cut](decision_studies.md#screen-task-variants-near-the-cut)

### [Plan shared standards and check transfer](decision_studies.md#plan-shared-standards-and-check-transfer)

### [Reuse records across schools and years](decision_studies.md#reuse-records-across-schools-and-years)

### [Authorize live decisions](decision_studies.md#authorize-live-decisions)

### [Certify one policy across four decision strata](decision_studies.md#certify-one-policy-across-four-decision-strata)

### [Choose a validation design before sampling](decision_studies.md#choose-a-validation-design-before-sampling)

### [Validate scheduled cases without administering every pilot task](decision_studies.md#validate-scheduled-cases-without-administering-every-pilot-task)

### [Use calibration points when the slope between them is unknown](decision_studies.md#use-calibration-points-when-the-slope-between-them-is-unknown)

### [What the sequential test computes](decision_studies.md#what-the-sequential-test-computes)

### [Check for local contradictions](decision_studies.md#check-for-local-contradictions)

### [Broaden the grade screen separately](decision_studies.md#broaden-the-grade-screen-separately)

</details>
