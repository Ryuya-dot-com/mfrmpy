# Analyses, interpretation and reporting limits

[Start here](../README.md) · [Windows guide](https://github.com/Ryuya-dot-com/MFRM_Python_Application/blob/main/docs/desktop_user_guide.en.md) · [日本語の操作・結果の読み方](https://github.com/Ryuya-dot-com/MFRM_Python_Application/blob/main/docs/desktop_user_guide.ja.md#分析を選ぶ)

Use this page to choose an analysis and understand what its results can support.
The current Python package supports RSM/PCM, bias diagnostics, selected
intervals, joint interactions, calibrated rater drift and G/D studies. Linked Web/desktop applications
have their own release state, controls and validation; package verification
does not certify those applications.

## Choose the analysis for your question

| Question | Analysis | What to distinguish |
|---|---|---|
| What scores might a known rater give next? | [One-step prediction](python_library.md#predict-the-next-rating-occasion) | Only ratings before the target are allowed. Supply calibrations and prior scales known before forecasting. Persistent and temporary changes can have identical histories and different outcomes. |
| How did severity change on a calibrated panel? | [Rater drift](python_library.md#track-rater-drift-on-calibrated-works) | The Gaussian random walk uses past and future ratings. Its pointwise credible intervals condition on known locations, steps and prior SDs. Interpolated or extrapolated states have no direct observation. |
| Does this assignment identify a contrast in a specified Q/A design? | `RatingDesign.check_contrast()` | The rank check allows free continuous abilities for each person. Estimation precision, population assumptions and skill classifications require separate evidence. [Essay example](../examples/qa_essay/README.md) |
| Which additional ratings would identify my rater contrast? | `RatingDesign.compare_assignments()` | Compare named additions to the same planned roster. Inspect a sufficient set of assignments for each contrast and check actual participation after scoring. [Score-free API and example](python_library.md#compare-proposed-assignments-before-collecting-scores) |
| Can these raters be compared across schools or peer panels? | `RatingDesign.rater_model()` and optional PyMC | Declare which units share each trait. The same severity contrast reports structural location support and, after sampling, a model-conditional credible interval. [API and assumptions](python_library.md#compare-rater-severity-across-groups-with-pymc) |
| Which assumptions link ability distributions across groups? | `RaterModel.group_scale()` | An observed reference group fixes the mean origin. Shared rater and rubric effects can link locations. Group variances are population-model quantities. [Scale specification and report](python_library.md#estimate-group-means-and-variances-on-a-linked-scale) |
| How much does this comparison change if I choose a different anchor or allow performances of one script to differ? | `compare_assumptions()` | On the same observations, compare the change in the posterior mean, each scenario's interval, and which ratings identify the target under its measurement assumptions. [API and examples](python_library.md#compare-assumptions-on-the-same-observed-ratings) |
| How do person measures, rater severity and task difficulty compare? | Many-facet RSM or PCM | RSM shares category steps. PCM allows separate steps for levels of the chosen step facet. A main rater effect is not a rater-by-task interaction. |
| Does a particular combination of facet levels differ from the main-effects pattern? | Conditional bias diagnostics | These hold the original calibration fixed. They identify patterns to investigate, without confirming the presence or absence of bias. |
| What is the uncertainty in a facet level or a planned difference? | Specified structural intervals for MML with fixed or estimated population SD | Only targets passing the checks receive intervals. A difference uses the full covariance, including dependence between levels. |
| Does a particular JMLE severity difference have a finite estimate? | [Named contrasts](python_library.md#which-jmle-contrasts-can-be-reported) | The check uses scores, assignments, centered steps and fitted constraints. Eligible contrasts have exploratory model-based intervals. |
| What happens when an interaction is fitted together with main effects and steps? | Joint interaction analysis | This refits a separate model. It does not turn the fixed-calibration diagnostic into a joint test. |
| How would numbers of raters or tasks affect score reliability? | G study and D study | These use observed scores and a declared random-facet design, not the MFRM logit scale. |

The Web interface also provides advanced workflows such as bounded GPCM,
latent regression, anchors and linking review, residual PCA, prediction and
simulation. Their availability does not establish that every displayed
statistic can support inference. Read the explanation for the selected output.

## Estimation and standard errors

JMLE jointly estimates person and facet parameters. A shared work may connect
two panels even when their scores permit an ever-increasing severity gap.
For unpenalized RSM and PCM fits, the package checks whether a
direction consistent with the anchors and centering constraints improves
at least one observed category against an alternative without worsening any
such comparison. The check uses positive-weight rows. Unrestricted persons
scoring only at one endpoint have their own boundary check. Fixed benchmarks
continue to constrain calibration.

**Calibration rank after extreme person scores.** For a person with an
independently free ability, let category *k* start at zero. The RSM or PCM
probability is proportional to `exp(k θ + bᵢₖ)`, where the finite offsets
include all facet and step terms for rating *i*. If every rating equals
the maximum, the person's likelihood tends to 1 as θ tends to +∞. For
minimum scores the corresponding limit is −∞. In both cases the profiled
log likelihood is zero for every finite choice of offsets. Such ratings
cannot identify a relative panel location. Fixed abilities and abilities subject to
group means remain in the check. MML integrates over a population
distribution and has a different likelihood.

For unpenalized JMLE, suppose the ability sum is zero and another facet
has a free origin. Write its signed contribution as `s b`, with `s = ±1`.
Replacing `b` by `b − mean(b)` and `θ` by `θ + s mean(b)` preserves every
predictor and every within-facet difference. This gives independent
person intercepts for the rank check and requested additive contrasts.
A fixed value or group mean on either block prevents this change of
origin. The joint separation check keeps the fitted coordinates because
individual coefficients in those coordinates can diverge.

For the calibration check, keep every original level and the equivalent
constraints. In
the additive case let *X* contain the signed location rows remaining after
the above exclusions, *C* the homogeneous constraint rows, *p* the original
number of location columns and *e* the number of independently free persons
removed. The remaining nullity is `p − rank([X; C]) − e`. The subtraction
removes only the empty person columns. A facet level that lost all its
ratings still counts. Interaction designs use the full constrained design,
including the zero-margin interaction columns, and subtract the same *e*.
This audit covers linear predictor locations. Threshold support, separation
and numerical convergence require separate checks.

A positive remaining nullity blocks general standard errors, intervals,
reliability and common-scale rankings. For affected fits, general tables
and plots hide any free location that can move along a flat or improving
likelihood direction. The numerical values remain in the technical record.
An inconclusive location check withholds free locations. An inconclusive
rank check also withholds general uncertainty. A requested additive contrast
has its own estimability check. Reopening an earlier file uses its retained
ratings, score bounds and constraints without re-estimating parameters.

The distinction between flat and strictly improving likelihood directions
follows [Geyer (2009), Theorem 4](https://www.stat.umn.edu/geyer/gdor/phase3.pdf#page=13).
The [FACETS Xtreme specification](https://www.winsteps.com/facetman64/xtremescore.htm)
describes the finite score adjustment. The rank calculation and withholding
rules above are implementation decisions in mfrmpy. The adjustment supplies
no additional calibration observations.

When separation is detected, general intervals are withheld for the
calibration as a whole. The location check uses the original centering
and anchor constraints. Even a rater who used both categories can move
when another rater used only one. A joint linear program finds which
category inequalities can become strict. The remaining equalities define
the space of invariant linear combinations. Fixed anchors keep their
specified values. For unpenalized RSM and PCM fits, the check
includes every fitted two-way interaction. Each observation uses its signed
cell effect. Row sums and column sums of each interaction direction must
be zero. A strictly improving direction or a failed check also withholds
the interaction estimates. Reopening earlier projects with these interactions
rechecks their retained ratings. Penalized models remain outside this check.

For a requested JMLE contrast, a flat likelihood direction that changes the
target means it is unidentified. Otherwise, the check maximizes both signs
of the target over the directions allowed by the scores and constraints.
If separation changes the target, there is no finite estimate. If separation
leaves it invariant, the covariance remains unverified and the result is held.

When the only problem is a flat alias, an identified contrast can still
be reported. For example, disconnected panels may support differences
within each panel. The calculation uses all informative ratings, profiles
independent free person effects and inverts the joint information on its
identified subspace. It checks numerical rank against the category design,
retains positive eigenvalues above 10⁻¹⁰ of the largest absolute eigenvalue,
and requires a squared Newton decrement at most 10⁻⁶. Failed checks withhold
the estimate and interval. The exploratory intervals condition on the anchors
and model. They have no adjustment for multiple comparisons, rater dependence,
anchor uncertainty or incidental parameter bias. Coverage has not been established.

MML fixes the normal population SD at one by default. Set
`population_sd="estimate"` to estimate it in ordinary MML. Unanchored
MML defaults to EM and population mean zero. With structural anchors, auto
estimates the mean using Direct optimization; `population_mean="fixed_zero"`
explicitly retains the former anchored model. Calibration metadata changes
uncertainty propagation, not the fitted model.
For eligible estimated-SD fits the exploratory facet and step standard errors
use the structural block of the inverse joint information, including log SD.
The numerical review does not establish interval coverage.

A standard error must be interpreted for its stated target and method.
Conditional-information errors hold other parameters fixed. Structural
observed-information errors use a covariance calculation for the model
parameters. An MML person's EAP posterior SD describes a posterior distribution
with calibration fixed; it is not the ML standard error of a structural effect.
Do not treat these quantities as interchangeable because each is labelled SE.

Reporting an EAP requires a stable calibration at both quadrature orders
and an individual posterior mean change within 1% of the original posterior
SD. A passing check on the maximum change in an older file covers everyone.
A failed maximum without individual evidence cannot identify a safe subset.
See [person scores](python_library.md#read-person-scores) for interpretation.

Repeated ratings of one person at the same combination of all modeled
facet levels block general uncertainty and requested intervals. Review
the [observational unit](python_library.md#check-the-observational-unit-before-using-intervals)
before interpreting the remaining points.

The application does not support inferential use of general MML tables,
Person-score uncertainty, estimated population-SD uncertainty or automatic
equivalence conclusions. Selected structural intervals have the separate,
limited scope below. An available selected interval does not remove the
restrictions on other outputs.

In ordinary estimated-SD MML, the joint information calculation assumes
an interior estimate of log SD. A constrained optimizer can terminate
successfully at 0.05 or 10 even when a finer quadrature rule gives the
same result. At either limit mfrmpy withholds screening uncertainty,
including requested contrasts and reliability. These numerical bounds and
this reporting rule are implementation choices. They do not apply to a
prespecified fixed SD.

General MML SEs and reliability summaries additionally require retained
analytic information, stationarity, doubled-order quadrature and posterior
score-stability evidence. Failed or missing evidence withholds SEs and
uncertainty bars; no regularized or conditional-SE fallback is displayed.
The review runs when diagnostics are requested or when fitting with
[`quad_points="auto"` or `"adaptive"`](python_library.md#check-and-refine-mml-quadrature).
Adaptive quadrature uses person-specific modes and curvature. Its information
review uses a separate grouped sum on those grids with a per-row memory guard.
The common-grid block calculation below applies to fixed grids.
Saving, loading or displaying an analysis never triggers a refit.
Existing archives lacking the review retain point estimates
where structurally reportable and explain the uncertainty hold. General
anchored-model covariance is currently outside this review's supported scope.
Anchor-sensitivity intervals use their own estimated-mean calculation.
For [shared calibration](python_library.md#use-a-calibration-project-with-shared-works),
the two stages contribute to a single variance per work. The signed
cross term can raise or lower the SE. The event reuse count describes
the data and does not determine which work contributions are paired.

The MML information calculation groups identical facet patterns, stores
observed counts sparsely and processes quadrature nodes in blocks. Within-
and between-block score covariance is combined separately for each person.
The final information includes cross-facet, step and applicable log-SD
terms. Fixed-SD intervals exclude the SD coordinate before inversion.
Dense information, posterior and structural identification arrays still
have size limits. Exceeding a limit leaves uncertainty unavailable.

Shared-calibration propagated uncertainty also requires saved doubled-order
checks of individual influences, the cross term and final covariance. Older
shared archives retain their points and conditional results, but propagated
intervals without that evidence are withheld across tables and figures.
Neither two-order agreement at the same fitted coordinates nor a successful
optimizer proves continuous-integral accuracy or finite-sample coverage.

## Short record bias

For a [prespecified reader comparison](python_library.md#short-person-records),
the target below is R3 minus R1 severity, positive for stricter scoring by R3.
We simulated 60 independent people, three readers, four tasks and four
categories under a shared-step additive RSM. Each pair shared eight people.
A normal ability distribution generated the grades. Each row uses 500 samples.
The four-mark condition reuses the dev57 samples. Follow-up conditions
share random draws. Errors use returned estimates only.

| Records and true gap | Ordinary JMLE | Adjusted JMLE point | Estimated-SD MML | Person-total CML |
|---|---:|---:|---:|---:|
| Four marks, +1.2 | +0.523 / 0.763 | −0.001 / 0.383 | +0.045 / 0.328 | +0.067 / 0.412 |
| Four marks, zero | +0.005 / 0.525 | +0.003 / 0.368 | +0.009 / 0.304 | +0.004 / 0.388 |
| Four marks, single-reader assignments sorted by ability, +1.2 | +0.487 / 0.751 | −0.014 / 0.400 | All held | +0.052 / 0.426 |
| Two marks, +1.2 | +1.745 / 2.289 | −0.147 / 0.487 | +0.116 / 0.512 | +0.214 / 0.743 |

Entries give mean signed error / root mean square error in logits.
With two marks the counts were 495, 495, 496 and 497. On the common
491 returns the respective root mean square errors were 2.298, 0.487,
0.494 and 0.733. All other numerical entries used 500 returns. In the
first condition adjustment increased absolute error in 136 samples.
Its mean error had Monte Carlo SE 0.017. The near-zero average cannot
establish unbiasedness. In the sorted case all common-population MML
intervals were held for assignment review.

Ordinary JMLE, MML and CML intervals contained +1.2 in 400, 480 and
475 of 500 four-mark samples. For two marks the counts were 282/495,
478/496 and 468/497. With zero true gap the intervals excluded zero in
46, 32 and 32 of 500 cases. These are model-specific simulation results.
They do not establish 95% coverage or a formal test. Shared errors,
person-specific task effects and outcome selection require separate checks.

**First-order point sensitivity.** For a canonical log likelihood
`b'T − A(b)`, let `U = T − A'` and `I = A''`. A quadratic expansion of
the score equation around the true parameter starts with `I⁻¹U`. Its
second term is `−I⁻¹ D³A[I⁻¹U, I⁻¹U]/2`. With the model covariance
`E[UU'] = I`, the resulting leading mean term is
`−I⁻¹ grad(log det I)/2`. The implementation adds the opposite term at
the ordinary solution, using the full joint information, including free
person locations, in independent coordinates. This is a local expansion
with fixed parameter dimension. With one nuisance parameter per person
and short records, higher terms may remain large. This calculation does
not maximize a penalized likelihood or justify reusing the ordinary SE.

The sensitivity check requires an eligible contrast in an unanchored
unit-weight additive RSM, free person locations, distinct cells and
full structural rank after removing free endpoint-only persons.
The conditional route instead normalizes the likelihood over compatible
patterns at each person total. The common person factor cancels.
It profiles remaining nuisance parameters, uses inverse conditional
information for the SE and an approximate one-degree-of-freedom
likelihood-ratio cutoff. Enumerating patterns does not give exact coverage.

## Single ratings and sign reversals

The first-order adjustment is a sum over observations. For a centered
category design vector `z` and its probability `p`, each term contributes
`I⁻¹ p z (z′ I⁻¹ z) / 2`, projected onto the requested contrast.
The full information stays fixed in this decomposition. For a person
with one grade, changing the reader effect can be offset by changing
that person's free location. After eliminating that location the row has
zero direct reader component. An interior grade can still affect the
shared steps. The inverse information couples those steps to the reader
effects. Conditional on the one grade's total, the pattern is fixed.

We revisited five criteria in `sirt::data.ratings1` separately. Each had
135 people, 89 with one mark and 46 with two or more, and seven readers.
These 105 pair-by-criterion comparisons share observations. Planned
selection and independent allocation were sensitivity assumptions.
After raising the JMLE iteration cap from 400 to 4,000, four criteria
gave 84 usable contrasts. The third criterion still failed the check.
The adjusted point crossed zero 40 times. Relabeling and reordering
preserved all reversal flags. A full-matrix calculation and numerical
log-determinant derivatives reproduced the shifts.

At the full fit, leaving out the single-mark terms removed all 40
original reversals but introduced four others. Isolating the component
transmitted by the steps gave 35 reversals, including 33 of the 40.
The first step was between −8.04 and −7.53 logits. Its implied local
change was +15.23 to +18.06. Changes this large make the linear
approximation unreliable. A separate fit on the 46 people gave one
reversal in 84. The true signs in this data set are unknown.

**TAM 4.3-25.** With matching endpoint exclusions and `tam.jml`
(version 3, `adj=0`, `bias=FALSE`), the largest absolute discrepancy
from ordinary JMLE was 0.000017 logits across 84 contrasts. The remaining
criterion reached the iteration cap. Turning on only TAM's bias option
multiplied contrasts by 6/7 in this seven-column design, preserving signs.
Its usual endpoint adjustment also changes the analysis. With a common
normal population and estimated SD, the maximum gap between adaptive
MML and `tam.mml` on 961 nodes was 0.000386 logits across all 105
contrasts. This checks numerical agreement under specified assumptions.
It cannot validate the assignment record or the first-order correction.

**Simulated severity gap.** We held the assignment pattern fixed, drew
conditionally independent grades on a 0–3 scale and shared random draws
across four conditions with 500 replications each. For the ordinary
condition the person SD was 1 and steps were −0.9, 0, 0.9. For wide steps
the SD was 3 and steps were −3.6, 0, 3.6. Seven equally spaced severities
gave a gap of +1.2 except in the last condition, where all were zero.

| Condition | Both JMLE fits returned | Adjusted RMSE, all | Adjusted RMSE, multiple only | Reversals, all / multiple only | MML RMSE | CML RMSE |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 500 | 0.396 | 0.397 | 0 / 0 | 0.374 | 0.430 |
| Wide steps | 435 | 1.001 | 0.544 | 43 / 0 | 0.597 | 0.651 |
| Wide, singles sorted by ability | 435 | 1.064 | 0.544 | 52 / 0 | held | 0.651 |
| Wide, zero gap | 399 | 0.272 | 0.568 | 19 / 6 | 0.566 | 0.628 |

RMSE uses returned points in logits. MML and CML used all 500 trials
where shown. JMLE failures can select easier cases. Reversals compare
adjusted and ordinary points on the same sample. At zero there is no
true direction. With wide steps and a +1.2 gap, the multiple-rating
refit reduced absolute error in 400 of 435 trials, with mean change
−0.438 (Monte Carlo SE 0.022). At zero, error increased in 385 of 399.
Sorting only the single ratings sent stronger writers to stricter
readers. Full MML was held in every sorted trial. The multiple-rating
data were identical across the two nonzero wide-step conditions.
There is no general rule to drop single ratings or pick a method
after inspecting signs. See the [worked example](python_library.md#when-most-people-have-one-rating).

## Step distance and local dependence

**What makes the JMLE adjustment overshoot?** Keeping the same 46
multiply rated people, we added 0, 45 or 89 single ratings from different
people. The fractions were 0%, 49.5% and 65.9%. The number of ratings rose
from 185 to 230 and 274. The experiment estimates the effect of adding
these records. It cannot isolate a fraction at constant cost.

Seven readers had equally spaced severities from −0.6 to +0.6. We crossed
normal person SD with steps −h, 0, h using the same 500 draws in each
cell. Entries below concern a true severity gap of +1.2 logits with
independent marks. Each JMLE count is the number returned per roster.
A reversal compares the adjusted and ordinary points on the same roster.

| SD | h | JMLE returned | Reversals with 0 / 45 / 89 singles | Adjusted JMLE bias with 89 | MML RMSE with 89 | MML returned with 89 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.9 | 500 | 0 / 0 / 0 | +0.051 | 0.374 | 500 |
| 1 | 3.6 | 468 | 0 / 4 / 70 | −0.988 | 0.496 | 499 |
| 3 | 0.9 | 496 | 0 / 0 / 1 | −0.008 | 0.583 | 500 |
| 3 | 3.6 | 435 | 0 / 7 / 43 | −0.871 | 0.597 | 500 |

With 89 singles, widening steps changed the adjusted estimate by
−1.034 (Monte Carlo SE 0.036, 468 paired returns) at SD 1 and −0.864
(SE 0.033, 431 returns) at SD 3. Changing only SD gave −0.059 and
+0.077 at the two spacings. Some draws were withheld. The observed
interaction and the [zero-gap result](#single-ratings-and-sign-reversals)
argue against a universal cutoff on the fraction of single ratings.

**Holding the cost fixed.** We also kept all 135 people, 274 marks,
each reader's workload and the two target readers' assignments fixed.
We moved other readers' marks from heavily rated works to singletons
without using the scores. At SD 1 and h = 3.6 the adjustment reversed
70 of 468, 73 of 429 and 76 of 410 returned JMLE contrasts with 89, 45
and 0 singletons, respectively. Each roster had 500 draws. With no
singletons, 132 people still had only two marks. Conditional on
these 219 reversals, the part of the change transmitted through the
common steps alone would have reversed 203, the direct reader term
alone none. This is a decomposition at the fitted point. It does
not estimate what would happen with externally calibrated steps.

For the same three rosters ordinary CML RMSE was 0.601, 0.586 and
0.547 (all 500 returned). MML RMSE was 0.496, 0.491 and 0.475
(499, 499 and 498 returns). This single reallocation also changed the
links among readers. A low singleton fraction by itself cannot justify
the JMLE adjustment or establish an optimal design.

**Conditional sensitivity.** For each person total let z be the
centered structural design of a possible pattern, p its conditional
probability, I the sum of conditional information, and c the requested
contrast. The change is `c′ I⁻¹ Σ p z (z′ I⁻¹ z) / 2` over people and
patterns, evaluated at ordinary CML. The [score expansion](#short-record-bias)
now has fixed structural dimension for a fixed set of facets. A single
mark gives z = 0. The point check requires full rank, no reduced support
and stable information. It has no coverage guarantee. In the four rows
above, ordinary and adjusted CML RMSE on common returns were 0.430 and
0.395, 0.602 and 0.552, 0.631 and 0.552, and 0.655 and 0.597. Even in
the first row absolute error increased for 235 of 500 samples.

**Adaptive MML.** Of 316 withheld intervals across these rosters and
the two previous zero-gap rosters, 307 passed after finer optimization
and a new two-order review. Six lacked a boundary category and three
reached an SD bound. These checks were developed on the same draws.
On a fresh 250 draws with SD 3, h = 0.9, 89 singles and gap −1.2,
MML returned 250 intervals, 234 containing the truth. At zero, 229
of 249 returned intervals contained zero. Ordinary CML returned 250
in each case, containing the truth 234 and 231 times. With gap −1.2
the CML sensitivity point reduced RMSE from 0.669 to 0.568 on 249
common returns, with larger absolute error on 112 draws.

**Dependence within a work.** We generated two marks per reader on one
work for each of 60 people with two readers and two criteria. In the
second condition each reader independently reused the first uniform
draw for the second mark with probability 0.65. This preserves each
mark's conditional probabilities. In the third, a normal reader-by-work
effect of SD 1 enters both logits for that reader. It changes marginal
probabilities as well. This is a stress test against the generating
effect, which can differ from the marginal paired target.

| Condition | True gap | Pooled MML | Pooled CML | Person-deletion paired | Within-work flags |
|---|---:|---:|---:|---:|---:|
| Independent | 0 | 479 | 479 | 484 | 16 |
| Shared draws | 0 | 434 | 430 | 481 | 369 |
| Reader impression | 0 | 442 | 440 | 482 | 44 |
| Independent | +1.2 | 477 | 476 | 481 | 15 |
| Shared draws | +1.2 | 355 | 337 | 481 | 268 |
| Reader impression | +1.2 | 249 | 257 | 212 | 31 |

Interval columns count inclusion out of 500 trials **before** applying
design warnings. The last column counts flags separately. With shared
draws and a +1.2 gap the pooled MML interval still missed the truth in
82 of the 232 unflagged trials. Person deletion preserves clusters in
the uncertainty calculation. It cannot repair a misspecified mean model.
Check [reader and criterion assumptions](python_library.md#reader-independence-and-criterion-dependence)
before seeing estimates.

## Reader-by-work effects

The optional [impression comparison](python_library.md#model-a-reader-impression)
with `work_facets=[]` uses one independent work per person. Let t be a mean-zero normal work
location and u a mean-zero normal shift unique to a work and reader.
All shifts are independent of one another and of the works. For category
k starting at zero, the log weight is

`k (t + u − reader severity − criterion difficulty) + category offset[k]`.

Normalize over the declared scale. Both endpoint offsets and the first
criterion difficulty are zero. Estimate the two SDs along with every
reader location, remaining difficulties and interior offsets. Conditional
on t and u, all marks are independent. For a reader, multiply the mark
probabilities **before** integrating u. For a work, multiply those
integrals **before** integrating t. A single reader per work cannot
separate the two normal variances. Repeated marks by the same reader
and cross-reader overlap are design requirements. A connected design
alone cannot ensure stable estimation.

The implementation groups work-reader blocks by reader, observed
criteria and score total while retaining the sufficient statistics for
the individual marks. At a fixed pair total s the weight of the first
grade k is proportional to the exponential of the two category offsets
plus k times the second minus first criterion difficulty. The work,
reader and impression effects cancel. Expected ties sum the resulting
probabilities at k = s/2 over non-extreme even totals. Agreement here
cannot distinguish all dependence mechanisms.

**Numerical checks.** These are implementation choices. We optimize
log(1 + variance) between 0.000001 and log(101), with fixed coefficients
bounded by ±30. Hitting an upper or coefficient bound holds the fit.
Near zero (transformed variance at most 0.00002) there is no Wald
interval. The normal quadrature starts at 13 points per effect. Orders
can rise to 385 for works. For reader SD below 1 the inner order can
remain at 25 or 49 after refinement. Both orders are checked against
twice the order minus one at the same point. The absolute log likelihood
change and maximum projected score divided by the square root of works
must each be at most 0.001. Central differences of analytic scores
(step 0.00001) give joint observed information, including both estimated
variance components. We require a positive minimum eigenvalue above
1e−8 and condition number at most 1e9 on the fine rule. The largest
relative change in curvature must be at most 0.02 and the score step
in information units at most 0.005. These are local checks. The
optimizer uses a single start. Large workspaces, unused categories,
unresolved rosters and unsupported fits can leave no interval.

**Matched simulation.** With 60 works, two readers and two criteria,
work SD 1, criterion difficulties ±0.2, steps −0.9, 0, 0.9, each
condition used 500 draws. The true first minus second severity was
+1.2 logits, hence −1.2 on the higher-score scale. Counts refer to
the numerical intervals before design warnings. Root mean squared
errors use the same draws with intervals from both methods.

| Dependence | Ordinary MML hits / returned | Reader-by-work hits / returned | RMSE ordinary / reader-by-work |
|---|---:|---:|---:|
| Independent marks | 477 / 500 | 226 / 234 | 0.203 / 0.262 |
| Normal shift SD 1 | 249 / 500 | 468 / 494 | 0.387 / 0.313 |
| Shared uniform on 65% of blocks | 355 / 500 | 80 / 497 | 0.482 / 1.862 |

The normal shift model improved absolute error on average in the
matching condition, though 129 of 494 draws got worse. At zero gap
in the same model, RMSE rose from 0.182 to 0.253 on 496 common
returns. The new interval contained zero 475 times. With independent
marks and gap +1.2, 265 fits hit a variance boundary and one failed.
A shared uniform preserves single-mark probabilities but violates the
normal shift model. There the latter overestimated severity by 1.729
logits on average across 498 points. On 500 fresh normal-shift draws
at gap −1.2 the new intervals covered 464 of 497 returns. Two fits
reached a boundary and one failed to converge. These exploratory limits
do not certify nominal coverage or identify a psychological mechanism.

## Crossed reader shifts

The [returning reader analysis](python_library.md#persistent-and-temporary-impressions)
fits one location per reader, fixed task and criterion difficulties
(first levels zero), and shared category offsets (endpoints zero).
For grade k starting at zero, its log weight is k times the sum of four
random shifts minus k times the fixed severity and difficulties, plus
the category offset. Shifts are mutually independent zero-mean normals
with one variance per type. Write P, W, S, T for person, work within
person, stable reader by person, and temporary reader by work variances.

| Within-person pair | Shared latent variance |
|---|---|
| Different reader and different task | P |
| Different readers of one work | P + W |
| Returning reader on different tasks | P + S |
| Different criteria within one reader and work | P + W + S + T |

These are covariances of latent locations. Subtracting observed grade
covariances would change the calculation. The implementation requires
all four patterns, full fixed-effect rank and observed categories.
With no returning reader, S and T enter only through their sum.
A stable reader-by-person pattern could also reflect a consistent
response to writing style. There is no inferred time of formation.

The objective sums the **average log pair probability per person**.
A singleton contributes a univariate marginal. Gaussian quadrature
integrates independent remaining shifts before the shared shift.
This is composite likelihood. Its value is unsuitable for likelihood
ratio comparisons against full MML. Independent people supply scores
for the sandwich covariance. The sensitivity matrix is the numerical
derivative of the summed analytic gradient. The variability matrix is
the sample covariance of person scores times the number of people.
The SD standard errors use a delta approximation. The working severity
interval uses 1.96 SE on either side of the estimate.

Orders start at 13 and grow to twice the previous order minus one.
The next rule checks objective change and maximum projected score
divided by the square root of the person count (both at most 0.001).
For interior fits the information-scaled score step must be at most
0.005 and relative curvature change at most 0.02. Size, convergence,
conditioning and rank checks can stop estimation. A log of one plus
variance at or below 0.00002, just one person supporting a pair type,
or insufficient independent scores prevents an interval. The boundary
point remains a sensitivity result. A sandwich SE cannot correct a
wrong joint response model.

In 500 runs per plan, 120 people completed two tasks. Two of four readers
gave two marks per work (960 marks). Person and work SDs were 1 and
0.65. The first reader was 1.2 logits more severe. The table gives
mean estimated SDs and root mean squared error for the severity contrast.
The last columns count intervals returned and those including truth
among returns. Widths are means over returns.

| Readers retained | True S, T as SDs | Estimated SDs | RMSE | Returned | Included | Width |
|---|---|---|---:|---:|---:|---:|
| Both | 0.8, 0.4 | 0.791, 0.361 | 0.267 | 411/500 | 389/411 | 1.023 |
| One | 0.8, 0.4 | 0.763, 0.370 | 0.225 | 353/500 | 340/353 | 0.916 |
| Both | 0.4, 0.8 | 0.361, 0.778 | 0.249 | 404/500 | 379/404 | 0.950 |

With only a stable reader shift (SD 0.8) in 60 people and two readers,
the mean estimated work SD moved from 0.268 under the three-shift model
to 0.586. Severity RMSE increased from 0.230 to 0.236. Interval returns
fell from 324 to 232 of 500. Under dependent grade draws preserving
single-mark probabilities, the four-shift severity estimate overshot
by an average 1.437 logits. Only 6 of 234 returned intervals included
truth in 500 trials. Avoid automatic selection by estimated SD or fit.

## Incomplete reader panels

A [planned roster](python_library.md#missing-marks-and-unequal-panels)
distinguishes a lost grade from a deliberately thin assignment.
Incomplete panels can preserve fixed reader contrasts but lose the
same-reader, different-task pairs needed for a persistent variance.
Check the number of independent people and the concentration of
their repeated ratings across readers.

The default person weight is one. The optional rating weight is the
observed count divided by its mean over observed people. Multiply the
mean log pair probability and its score by this weight. A singleton
uses its univariate log probability. People with no grades contribute
to the loss report only. The person-cluster covariance uses these same
weights in the score and sensitivity matrix. Neither analysis estimates
a missingness process or the inverse probability of returning a grade.

For wide panels the implementation projects each conditional grade
probability onto orthonormal Hermite polynomials under the standard
normal distribution. For two standardized Gaussian locations with
correlation r, the joint probability sums products of coefficients at
the same degree j times r raised to j. Here r is the shared variance
divided by total variance. Only observed pairs enter the sparse score
calculation. The numerical checks use successively finer rules for the
objective, gradient and curvature. Small panels retain nested integration.
Agreement of the integrals cannot establish the response assumptions.

**Checks on two distributed example datasets.** In immer 1.5.13
(`data.immer04a` and `data.immer05`), retain people with two tasks
and one or two scoring records per task. Treat all four criteria as
using grades 0–7. Choose the pair with the most directly shared work
before inspecting grades. Documentation available for these examples
does not establish allocation, sampling, the meaning of zero or the
independence of the two datasets. With unknown allocation the model
comparison is held. The following results assume independent allocation
for sensitivity analysis only.

| Example | People | Grades | People with a returning reader | Persistent SD | Temporary SD |
|---|---:|---:|---:|---:|---:|
| 04a | 9,727 | 93,928 | 404 | 0.466 | 0.597 |
| 05 | 9,631 | 83,636 | 277 | 0.745 | 1.047 |

In each example remove the most frequent returning reader outside the
selected pair and every fifth vocabulary mark in source order. The
returning counts fall to 362 and 238. The persistent SDs fall to
0.348 and 0.649. In a separate check, excluding records with four
zeros changes the second example's persistent SD to 0.358. This
score-based exclusion serves only to show sensitivity to coding.

In the first example 47,814 eligible pairs of criteria tied, compared
with 38,622 expected at the fitted settings. A stable numerical result
can coexist with serious model misfit. Extra dependence, category use
and assignment require investigation before interpreting these shifts.

## Interpreting excess ties

For the four-component [reader comparison](python_library.md#check-ties-and-separate-criterion-steps)
let the unnormalized log mass of grade k on criterion c be
`k * (z - location_c) + offset_c[k]`. Both endpoint offsets are zero.
With shared steps each criterion uses the same offsets. Criterion steps
add a distinct set of interior offsets to each criterion. Adjacent step
locations relative to the center are the negative successive differences
of the offsets. This choice preserves a common unit and does not force
the steps into increasing order. The separate fit supports at most 96
parameters including the four variances.

**Fix one reader's total for two criteria.** If their sum is t and the
first grade is x, its conditional log weight up to a constant is
`offset_c[x] + offset_d[t-x] + x * (location_d - location_c)`.
The shared person, work, reader-by-person and reader-by-work shifts
cancel. An excess can remain even after fitting separate steps. On the
two [example panels](#incomplete-reader-panels), the observed counts
are 47,814 and 43,595. Expected counts with common steps are 38,622
and 40,169. With separate steps they are 40,109 and 40,149.
These are fitted checks. Do not use a binomial test on overlapping pairs.

**Fix two readers' totals on one work.** Also preserve the two grades
seen on each criterion, ignoring which reader gave which. Under the
stated assumptions each reader's total fixes their location term and
each grade pair fixes its criterion terms. Every remaining allocation
has the same probability. Exchanging a subset of criteria preserves
totals precisely when their signed grade differences sum to zero.
`check_within_reader_ties` counts such subsets, including identical
grades with constant multiplicity. It compares observed ties with
their conditional mean only when the count can vary. The calculation
supports up to 32 criteria. Above 16, the number of criteria times
the grade range must not exceed 4,096.

For GR and VOC the first panel gives 355 ties against 214.83 expected
on 325 informative works out of 4,028 double readings. The second gives
140 against 91.92 on 132 of 1,647. These checks are descriptive.
Reader-specific category use, differential severity by criterion,
selection, and dependence can all matter. Dependence on another mark
cannot be uniquely identified by fitting steps or counting ties.

**What the table cannot separate.** With grades 0, 1 and 2, doubling
the weight of a tie within a fixed total gives the same conditional
probabilities as multiplying both middle-category weights by the square
root of two. Only the total 2 has a choice between a tie and a non-tie.
More generally, incomplete data identify the product of the full
cell probability and its probability of being reported. Multiple
combinations can produce the same observed marks and return counts.
Record withdrawals and reasons, preserve initial marks and obtain
an independent check of unreturned work where possible.

**Variance boundaries.** The optimizer uses log of one plus the variance
with a numerical floor of 0.000001. `AtFloor` allows 1% numerical
tolerance and `NearZero` uses the existing cutoff of 0.00002 on that
scale. When an SD is below 0.1 logits we fit with at least 49
quadrature points, check against at least 97 and require the maximum
projected absolute score divided by the square root of the number
of people to be at most 0.00001. These are numerical safeguards.
The extra precision can move estimates onto or off the boundary.
The slope divides the finer-rule gradient by one plus the
variance to return to variance units. Its magnitude depends on sample
size and weighting. A floor is consistent with either a small true
variance or limited information. A positive estimate also need not
indicate the proposed psychological mechanism. Retain the interval
hold near zero. Avoid selecting a model by the interval it returns.

## Reader-specific steps and display effects

The [two-stage design](python_library.md#separate-reader-steps-and-display-effects)
asks where an observed change occurs. The conditional count and the
pre-conversion comparison are development diagnostics. Neither is a
test for a psychological mechanism.

**Grades alone.** In each reader and task, suppose independent works
have conditionally independent grades with joint log mass equal to
a work intercept plus a work location times `x+y`, plus arbitrary
separate category effects for X and Y. Each reader can use different
steps for each criterion. Fix each sum, both grade histograms and cells
outside a six-cell move. With grades numbered 0 through 3 locally, move
one count each from A = (0,2), (1,3), (2,1) to B = (0,3), (1,1), (2,2).
Each move preserves the sufficient counts and adds two ties. For shift
`k` from `-min(B)` to `min(A)`, the number of allocations is proportional
to the reciprocal of the product of factorials of `A_i-k` and `B_i+k`.
The reported mean uses these weights. The reverse orientation exchanges
X and Y. Comparisons overlap and have no combined p-value.

An additional log weight proportional to `xy` cancels too, because
`2xy = (x+y)^2 - x^2 - y^2`. An association can raise the overall tie
rate and leave the conditional diagnostic unchanged. Different slopes,
criterion-specific strengths of a work, drift and selected omissions
can break the reference calculation.

**Calibration.** Suppose the grade reaches boundary k exactly when the
recorded measurement reaches a fixed threshold. Each reader, criterion
and rubric yields the interval (largest measurement below grade k,
smallest measurement at or above grade k]. Missing sides are unbounded.
An empty interval stops analysis. Both endpoints are open for differences
of thresholds. These are feasible values given the records and the rule,
without sampling coverage. The compatibility columns check intersections
with hidden, shown and pooled records. Two individually feasible grades
may contradict each other. A conflict may reflect rounding, drift or
a stochastic conversion.

**Measurements.** For each preassigned reader pair form the two
reader differences on each work. Within each condition estimate half
their sample covariance. Reversing both differences preserves the result.
If both readers have identical additive work contributions, constant
offsets and mutually independent reader errors, this estimates the
average of their two within-reader error covariances. A change common
to both readers cancels. If differences include a shared work feature
with loadings a and b, half the product of those loadings times its
variance remains even with independent errors. A change in the statistic
can then arise with no change in errors. Check equal sensitivity and
stable measurement units externally. The statistic does not identify
either reader's individual contribution.

**Assignment and uncertainty.** Each work gets one of four combinations
with arm counts differing by at most one within each reader pair.
Estimates weight pairs by their planned shares of all works. With
verified randomization, hold the other factor and cell sizes fixed,
permute whole works within pair and compare absolute simple effects.
The two-sided Monte Carlo p-value adds one to both the extreme count
and draw count. Holm adjustment spans four simple contrasts for each
of four quantities. These tests concern sharp nulls of unchanged relevant
work-level outcomes, including the rubric-specific conflict indicator
where used. Equal average effects or equal covariances alone do not
justify exchangeability. The display effect on the first grade checks
a pre-display outcome. Preselect the comparison family and draw count.

The interaction is estimated directly without a permutation p-value.
SEs combine independent cell variances from deleting one work at a
time, conditional on the calibration, reader pairs and fixed weights.
A covariance SE needs at least three works per contributing cell.
Small groups can yield unstable or zero SEs. Repeated writers, dependence
between works, contamination, selective attrition or uncertain allocation
require a different analysis. Hiding a prior grade cannot erase memory.

## Rubric and display experiment

[Randomize rubric and display](python_library.md#randomize-rubric-and-display)
independently of the work. For each planned comparison use two-sided
Fisher tests for each marginal probability at each boundary. For the
association use two preselected boundaries. Estimate each arm's two
thresholds from its margins and solve the bivariate standard normal
CDF for the correlation matching the low-low probability. A multinomial
delta variance accounts for estimation of both thresholds. Independent
arm variances add for differences and their interaction. Two-sided
normal tests are approximate. Holm adjustment includes all contrasts
and all scheduled checks (22 on a 0–3 scale). Screening cannot certify
invariance or absence of an effect.

In 500 synthetic experiments per condition, the reference latent
correlation was 0.25. The display manipulation increased it to 0.73
when active. A rubric change moved all three boundaries of each
criterion. Each arm had 240 people. With no changes, any adjusted
p at most 0.05 occurred in 13 runs. With a rubric change alone,
500 runs flagged a hidden-display margin and 4 and 2 flagged a
display association effect under the original and revised versions.
When both changed, 494 runs flagged a revision margin and at least
one display association. With 60 per arm in a separate series, this
fell to 59. With a display effect confined to the revised version,
the direct association interaction was flagged in 182 and 29 runs
respectively. These rates depend on effect size and cutoffs.

**Why grades alone can fail.** Fix the old Y threshold at 0.15 in
a bivariate normal example and increase correlation from 0.25 to
0.73 when X is visible. Alternatively keep correlation at 0.25 and
use Y thresholds of 1.244, 0.533, −0.123 and −0.841 for reaching
grade 2 when X is 0, 1, 2 and 3 respectively. For each X grade,
choose all Y boundaries by matching the conditional cumulative
probabilities. Both accounts give the same entire grade table up
to rounding. The display comparison can detect a change in association
without determining which process changed. Nonlinear dependence can
also disappear at a particular cut.

**A separate design with more information.** If the rubric converts
a genuinely recorded continuous measure to a grade by a known rule,
lock the measure before conversion. Randomly assign display by person,
reveal the condition only after X is locked and use the same two
independent readers on every work. Compare deviations from the locked
rule by arm. For each criterion subtract the two readers' continuous
measurements on each work. The association of these two differences
removes common work effects under unit additive loadings and stable
reader offsets. It recovers the within-reader error correlation when
the readers have equal error covariance matrices and independent errors.
Any effect common to both readers cancels as well. Transcription errors
can mimic a change in conversion. This simulation design requires extra
observations and assumptions. Never substitute fitted scores or grades
for the original continuous measurements.

## Repeated works and protocols

With [one named task facet](python_library.md#several-works-per-person),
replace t in the one-work model by person + work deviation − task
difficulty. Fix the first task difficulty at zero. Each person, each
person-task and each person-task-reader has a separate independent
mean-zero normal intercept. Each type has its own estimated variance.
Marks are conditionally independent given these intercepts and the
fixed effects. Work variation includes any person-by-task interaction.
A reader-by-work effect includes any common shift at that level.
Psychological causes and timing are unidentified.

The latent locations for two tasks by the same person share the
person variance. Two readers of one work also share the work variance.
Two criteria by one reader on that work further share the reader-by-work
variance. Observed grade covariances depend on the category probabilities.
A single work per person leaves only the sum of person and work variances
in the likelihood. A single reader per work similarly merges work and
reader-by-work effects. The fit also requires multiple criteria within
a block, full rank of the fixed design and all categories observed.
These checks cannot ensure precision or rule out omitted effects.

Multiply the reader integrals for each work. Integrate that product
over the work deviation, multiply work integrals within a person and
integrate over that person. Differentiate the same quadrature sum.
Apply the numerical criteria above using independent people for score
scaling. Start at 13 points per axis and check against 25. If a common
order exceeds the array limit, allocate fewer points to smaller
components and check each axis again at twice its order minus one.
The main block and work arrays each have a six-million-entry limit.
Read `orders` and `check_orders` in the history. `sd_step` estimates
SD movement from a Newton step on the finer rule, for diagnosis only.
Model SEs for SDs use the derivative (1 + SD²)/(2 SD) on the
log(1 + variance) scale. Numerical limits are implementation choices.

**Recovery in 500 samples per condition.** Sixty people each completed
two tasks. Two readers gave two grades per work, 0 to 3 with category
offsets 0, 0.9, 0.9, 0. Reader severity A minus B was 1.2 (−1.2 toward
higher grades) except in the zero condition. Person, work and
reader-by-work SDs were 1, 0.65 and 0.8. The sparse design retained
two readers on one third of works and one criterion on one fifth.
Means include sensitivity points at the variance floor. Interval
counts exclude those points. The maximum Monte Carlo SE for a rate
over 500 draws is 2.24 percentage points.

| Condition | Mean person / work / reader-by-work SD | Severity bias | Intervals containing truth / returned | Boundary |
|---|---|---:|---:|---:|
| Planned model | 0.991 / 0.605 / 0.791 | +0.001 | 445 / 476 | 24 |
| Person and work SDs swapped | 0.605 / 0.972 / 0.783 | −0.0004 | 439 / 465 | 35 |
| Equal readers | 0.986 / 0.605 / 0.785 | −0.0002 | 454 / 475 | 25 |
| Sparse plan | 0.995 / 0.566 / 0.755 | +0.032 | 348 / 375 | 125 |
| No reader-by-work effect | 1.018 / 0.618 / 0.153 | +0.031 | 229 / 241 | 259 |
| Reader-by-person carryover | 1.144 / 0.268 / 0.765 | +0.003 | 301 / 324 | 176 |
| Correlated draws, no reader shift | 2.195 / 1.351 / 2.060 | +1.477 | 10 / 487 | 13 |

For the last row, uniforms came from normal scores correlated 0.65.
Each individual grade retained its intended probabilities. The normal
shift fit severely exaggerated severity. In the planned model, joint
and separate task fits both returned intervals in 462 cases. Severity
RMSE was 0.205 for the joint model and 0.213 for the equal-weight
average of task estimates. The joint model returned fewer intervals
overall (476 versus 485). Treating task estimates as independent
ignores shared people.

On eight identical inputs, the independently fitted R package
mfrmr 0.4.4 two-stage testlet RSM agreed within 0.000009 logits for
severity, 0.000002 for its model SE and 0.00015 for SDs. Reoptimizing
on 25 nodes per axis reduced all eight SD discrepancies below
0.000001. This comparison checks computation. It cannot verify coverage.

**[Randomized procedure comparison](python_library.md#compare-criterion-ties).**
At each pair total, condition on arm counts and pooled ties. With
independent rows and equal tie probability across arms within the
total, ties in the first arm follow a hypergeometric law. Convolve
these laws over totals. Report twice the smaller inclusive tail,
capped at one. A common additive location cancels whatever its
distribution. Conditioning on a post-assignment total precludes a
direct causal interpretation. Exclude paired regrades, multiple rows
per person and residual reader clusters.

With 240 people per arm and 500 draws each, the two-sided tail was
at most 0.05 in 20 draws when only one arm had a common normal shift
(SD 1.4), 482 when only one had correlated draws, and 14 when both
had the same correlated draws. Changing only the interior offsets
from 0.9 to 2.3 produced 493 signals. Increasing only the criterion
difficulty gap from 0.4 to 2.4 produced 498. Absence of a signal
does not validate independence.

## Fixed budget exchanges

[Exchange whole reader assignments](python_library.md#exchange-assignments-at-fixed-cost)
before scoring. For a work with reader incidence vector x and m readers
the planning matrix adds `diag(x) − xx′/m`. This profiles a separate
location for every work from a unit-variance linear model. Pair
resistance is the quadratic form of the contrast in the pseudoinverse
of the sum. The planning unit is one reader on one work regardless of
how many marks that reader supplies. Use the proxy for planning only. The ordinal model estimates
its own uncertainty.

In a four-reader design, each of 120 works kept two readers and two
criteria. Each reader graded 60 works (480 marks overall). The starting
counts were 6 each for AB and CD, 48 each for AC and BD and 6 each
for AD and BC. Both objectives attained their constrained minima
over 1,888 connected count configurations in this example.

| Priority | AB works | Mean resistance | AB resistance | AB RMSE | Mean width | Hits / returned |
|---|---:|---:|---:|---:|---:|---:|
| Original | 6 | 0.08025 | 0.10185 | 0.339 | 1.294 | 477 / 500 |
| All pairs | 20 | 0.05000 | 0.05000 | 0.315 | 1.216 | 474 / 500 |
| AB only | 48 | 0.08025 | 0.03704 | 0.311 | 1.157 | 472 / 500 |

The last three columns use the reader-by-work model with normal shift
SD 1, severity gap +1.2 and the same potential scores on each plan.
At zero gap, intervals contained zero 465/500, 468/500 and 463/499
times. More overlap did not reliably improve coverage. Optimizing one
pair displaced the strongest earlier link. Other panels, restrictions,
costs or error structures may change these comparisons.

## Assignment support for a rater comparison

`check_rater_contrast` traces shared works and checks whether the observed
allocation identifies a specified severity contrast. With a planned roster
it also reports missing cells and whether a specific cell would restore
structural support. In group comparisons, the same work ID across groups
requires an explicit decision to share its modeled location. The check uses
unit-weight ratings. Conditional likelihood information, finite estimates,
interval precision and coverage require separate checks. An anchor-dependent
result assumes the supplied fixed values. A size-limited result leaves
estimability unknown.
Large designs use person-column elimination and a bounded SVD of the reduced
system. This preserves the distinction between confounding and an unverified
rank. It does not establish finite estimates or interval coverage. Saving a fit
before diagnostics and selecting outputs do not relax inference holds.
[Examples and returned statuses](python_library.md#which-ratings-support-a-rater-comparison)

## Annual rater comparisons in the Python API

An explicit calibration facet and level map can reuse a previous rater estimate
across years while retaining its covariance. Keep work IDs, rating-event IDs,
and rating occasions distinct. The report separates overlap with calibration
from works rescored across years, and compares the recording-linked estimate
with conditional and shared-calibration intervals. Shared calibration does
not correct bias from raters whose severity actually changed. These intervals
remain model approximations with `CoverageQualified=False`; annual coverage
findings cannot be borrowed from single-year calibration. If occasion and
rating mode are confounded, common works alone do not identify a mode-adjusted
annual contrast. [API, assumptions and examples](python_library.md#compare-a-returning-rater-across-years)

The Python comparison display defaults to a color-coded forest of individual
rater levels, separated by scenario and origin. Their pointwise intervals retain
the joint covariance, including estimated-origin and calibration terms. Interval
overlap is not a test of the difference, and validation of a contrast does not
qualify individual-level coverage. The difference display and normal-approximation
half-eyes require explicit selection. Older files without individual evidence
show recoverable points and hold reasons without refitting.
[Display choices](python_library.md#choose-the-comparison-display)

## Specified structural intervals

In Python, use [interval requests](python_library.md#which-jmle-contrasts-can-be-reported)
for a pair of fitted coefficients or a named, zero-sum contrast of severity
levels. JMLE checks each contrast as described above. In a simulation of
60 persons, three raters, four tasks and four ratings per person, the true
rater difference was 1.2 logits. Each design used 500 replications of the
same generating model with a separate ability fitted for each person.

| Persons double rated and pairing | JMLE intervals returned at `reltol=1e-6` | Returned at `reltol=1e-10` | True value inside returned 95% intervals at `1e-10` | Mean estimate minus truth when returned at `1e-10` |
|---|---:|---:|---:|---:|
| 6, balanced | 14/500 | 383/500 | 353/383 (92.2%) | +0.565 |
| 24, balanced | 44/500 | 496/500 | 398/496 (80.2%) | +0.519 |
| 24, indirect link | 35/500 | 488/500 | 406/488 (83.2%) | +0.562 |
| 60, balanced | 72/500 | 497/500 | 322/497 (64.8%) | +0.522 |

These two tolerances describe the historical experiment. The current
default for JMLE with intervals requested at fit time is `1e-11`. This
table does not estimate coverage at that tolerance.

Tighter optimization helped more fits pass the score check. In these
designs even the most connected assignment still had only four ratings
per person, and the narrower intervals frequently missed the true value.
These results concern this JMLE simulation only. They give no general
coverage guarantee or correction factor.

For supported unit-weight RSM/PCM MML analyses, the request can also
include individual levels of a non-person facet. For estimated population
SD, the calculation inverts the joint observed information including
log SD before selecting the structural covariance. Failed or missing
numerical evidence withholds the requested intervals. With estimated
population SD, named contrasts require the general numerical review,
including the posterior checks. With fixed population SD, a named contrast
uses a separate, target-specific structural review. Its interval can pass
even when posterior SDs are withheld. The reverse is also possible.

For eligible explicit MML comparisons, the assignment check projects each
contrast onto the row space of the observed location design with a free
intercept for every work. A comparison outside that space depends on the
population assumption. A shared-work path alone cannot resolve confounding
with a task. This check leaves the fitted parameters and intervals unchanged.

The calculation checks termination, identification, parameter boundaries,
observed information and sensitivity to quadrature settings. These checks
assess numerical suitability. They do not prove that the response model fits
the population, give a strict quadrature error bound, or guarantee
finite-sample coverage.

The MML approximation assumes the specified response model and normal
population model, independent persons, ignorable assignment/missingness, an
identified interior parameter and growing information. It does not provide
simultaneous intervals, Person-score intervals or a test of equivalence.

The [English](https://github.com/Ryuya-dot-com/MFRM_Python_Application/blob/main/docs/fixed_sd_quadrature_check.en.md) and
[Japanese](https://github.com/Ryuya-dot-com/MFRM_Python_Application/blob/main/docs/fixed_sd_quadrature_check.ja.md) Web guides explain selecting,
saving and rechecking these intervals. In Desktop, register the requests in
**Settings → Bias / intervals** before running the analysis.

## Bias diagnostics and joint interactions

Conditional bias diagnostics describe cells with the original calibration
held fixed. [Cell shifts and their uncertainty](python_library.md#check-a-rater-on-a-particular-task)
require a supported calibration, including optimizer termination and,
for MML, a successful saved numerical review. Reopening a project checks
the retained evidence. Sparse cells, extreme scores and disconnected rating designs can
limit what can be estimated or compared. Displayed diagnostic values do not
establish statistical significance, absence of bias or assessment fairness.

The desktop joint-interaction option fits main effects, steps and one selected
structural-facet interaction together in a separate RSM/PCM model. It uses
unit weights and a normal person population fixed at mean 0 and SD 1.
Eligible requested cells and prespecified contrasts receive pointwise
approximate Wald intervals and p values. Holm adjustment applies to the
recorded family of requested tests; it does not make the intervals simultaneous.

This model assumes independent persons, the stated response/population model,
ignorable assignment/missingness and an identified interior solution with
growing information. Numerical checks are not a finite-sample error-rate
guarantee. An interaction is evidence about the fitted model, not a verdict
about fairness or a person. The original main-effects results remain separate.

## G studies and D studies

The default ANOVA design is completely crossed and balanced, with one or two
random facets besides the object of measurement, at least two levels of each
factor, one observation per cell and unit observation weights. Missing or
repeated cells and unsupported designs produce a reason rather than an
unsupported coefficient.

G describes relative decisions and Phi describes absolute decisions. The D
study changes planned numbers of observations under the stated design and
population assumptions. Negative estimated variance components are shown
alongside the zero-clipped components used for the coefficients. A coefficient
alone does not establish an acceptable assessment or validate a future design.

The desktop G/D entry uses the original observed scores without requiring an
MFRM fit. The Python API
can explicitly request pointwise logit-delta intervals for G/Phi under independent
normal random effects in the supported balanced crossed designs. This includes
the full component covariance and random-facet uncertainty; it is a plug-in
approximation, not exact or distribution-robust inference. Relevant nonpositive
raw components and boundary coefficients withhold the corresponding interval.
Few facet levels can still give poor coverage. The old person-only bootstrap
remains withheld. The same conditions apply alongside an MFRM analysis; the
MFRM fit does not validate the normal model for the original scores.
[Interval assumptions and statuses](python_library.md#approximate-gphi-intervals)

The multivariate entry accepts multiple outcomes on the same complete
balanced crossed cells and explicit nonnegative composite weights. It retains
raw covariance components and PSD diagnostics, then projects each score/composite
component before clipping negative scalar variances for G/Phi. This agrees with
directly forming the specified composite, but it does not repair the joint
covariance matrices or qualify estimated correlations. G/Phi and SEM are reported
separately for each outcome and the composite. Multivariate intervals, different
facet counts by outcome are not supported. Missing/unbalanced/nested designs require
the separate explicit MINQUE(0) method described below. Fixed-facet conditioning retains its existing elementary-cell checks.
[Multivariate assumptions and weights](python_library.md#multivariate-scores-and-a-weighted-composite)

The option `method="minque0"` supports one or two random facets, crossed or
with one non-object facet nested in the other. It estimates single-score variance
components or covariance components for the same retained rows of multiple scores.
`missing="error"` is the default; `missing="omit"` explicitly removes rows missing
any selected score or identifier, including outcomes with zero composite weight.
Absent cells need no placeholders. Duplicated cells, nonfinite/nonnumeric scores,
non-unit observation weights and invalid labels remain unsupported.

Identification uses the normalized Gram matrix of covariance kernels after removing
the intercept. Its numerical rank, tolerance, condition number and component support
are retained. Full rank supports component separation under the declared model; it
does not establish precise estimates or ignorable missingness. Independent random
effects with the same component covariance across levels are assumed conditional on
the assignment. Informative missingness can violate these assumptions; omission is
not a correction for selection. Negative and non-PSD component estimates are retained
and scalar projections are clipped as in the balanced multivariate entry.

An unbalanced design has no automatic observed G/Phi in this implementation. Its
pooled level counts are not replication counts. Without `selected_plan`, components
and diagnostics are available while D projections remain absent. An explicit plan
specifies the common counts for a future balanced mean; a nested child's count is
**per parent**, not its total across parents. These projections do not describe
the heterogeneous observed means. MINQUE(0) intervals, arbitrary or person-nested
layouts, cell replication and fixed-facet aggregation are not supported. Point
calculations have been checked against mfrmr 0.3.2 and independent dense-kernel
algebra; interval coverage and estimator efficiency have not been qualified.
[MINQUE(0) example and retained audit](python_library.md#missing-unbalanced-and-nested-designs)

## When a result cannot support inference

Read the message for the particular table or figure.

- **Input or design problem:** correct the indicated column mapping, score
  range, missingness or design problem. For example, unrelated rating groups
  may lack a common scale. Keep the original data and document any change.
- **Numerical or boundary problem:** review the stopping reason, identification
  and extreme scores. A finite displayed estimate or an optimizer stopping
  flag does not establish valid inference.
- **Unsupported uncertainty method or use:** the application has not
  established that use for this output. Repeatedly changing the data or
  rerunning the same settings does not resolve that limitation.
- **Changed settings or a saved result from another implementation:** check
  which analysis the displayed output belongs to. Reopened results retain the
  saved values but are checked against current output-specific rules.

A blank SE or interval means it is unavailable, not zero. Do not infer equality,
absence of bias or a reliable ranking from missing uncertainty or a
non-significant result. Use an eligible dedicated output only within its
stated scope.

## Evidence for selected examples

### When a finite limit can be misleading

Suppose raters A and B disagree on 64 independent binary ratings, each
from a different work. On prompt `j` the log odds that A gives the lower
score are `a_j + D W / 2`. Here `W` is −1 or +1 for the low or high
feature group. Set the two prompt intercepts to 1.6 and 2.4 logits and
the true change in A minus B severity to `D = +0.8` logits.

The [exact probabilities](https://github.com/Ryuya-dot-com/mfrmpy/blob/ebe355c1476e5de94a41cc0de9f5a55ac04c56d3/validation/evidence/prompt_limit/risk.csv)
enumerate all possible counts of which rater gave the lower score.
Look at `negative` in the `finite_limit` rows. This is the probability
of a wrong sign **among the extra estimates** one would release by
accepting finite limits under separation.

| Low / high counts on prompt 1 | Low / high counts on prompt 2 | Wrong sign among extra estimates |
|---|---|---:|
| 16 / 16 | 16 / 16 | 14.56% |
| 58 / 2 | 2 / 2 | 99.9992% |

The total number of disagreements is identical. Their allocation changes
which results get through the rule. The [paired comparison](python_library.md#can-a-paired-comparison-have-a-finite-solution)
withholds these limiting values. The calculation conditions on disagreement
and does not model numerical failures.

### When all anchor raters change together

In this binary example, a target rater T and one of four reference raters
score each of 800 works. Each reference rater scores 200 works. The true
work distribution has mean +0.30 and SD 1. T becomes 0.40 logits stricter.
We hold the reference raters' mean severity at its previous value and fix
the population SD at 1.

In the [fitted values](https://github.com/Ryuya-dot-com/mfrmpy/blob/ebe355c1476e5de94a41cc0de9f5a55ac04c56d3/validation/evidence/prompt_anchors/estimates.csv),
select `load=balanced`, `truth_T=0.4` and `method=mean`. With stable reference
raters the estimated change in T is +0.399 logits. When all four reference
raters also become 0.40 logits stricter (`uniform`), it is −0.002 logits
and the fitted population mean drops to −0.098. A common shift in severity
can be absorbed by the population mean because the scores depend on the
difference between work location and severity.

The example uses rounded expected counts in one synthetic design. It
illustrates an identification problem. It does not estimate repeated-sample bias.

## Comparing programs and reporting results

Match the model, data, weights, constraints, population distribution, scoring
method and numerical settings before comparing software.

In particular, this application's non-person PTMEA/PtMeaCorr correlates
observed scores with person measures. FACETS PtMea uses the signed sum of
measures for each observation. They are different diagnostics. The application's
RSM/PCM fit ZSTD follows a FACETS-style fourth-moment/Wilson–Hilferty convention
with an absolute cap of 9; the GPCM adaptation is approximate. Agreement in one
diagnostic does not establish equivalence of the programs.

Infit and Outfit describe squared residuals. Evaluate their magnitude alongside
the number of observations, category use and the person scoring method. The
fixed-SD MML fit table plugs EAP person measures estimated from the same ratings
into the category predictions. With few ratings per person, this reuse can lower
the mean squares even in data generated by the fitted model. The ZSTD
calculation carries that effect into the standardized value. Use fit statistics to
select ratings for inspection and use signed residuals or an explicit contrast
for questions about the direction of a rater effect.

AIC/AICc/BIC, model-choice LR values and automatic model recommendations remain
restricted to technical review. Residual PCA is a diagnostic requiring attention
to sparse observations, overlap and stability, not an automatic dimensionality
decision. Simulations describe their specified data-generating conditions;
they do not validate a different empirical design.

When reporting, retain the model, estimator, constraints, scoring rubric,
population-SD treatment, analysis version, uncertainty method and relevant
limitations. Preserve captions and notes with exported figures and tables.
Software citation does not replace citations for the statistical methods.

Implementation references for technical readers:
[output rules](../mfrmpy/_core/output_qualification.py),
[structural intervals](../mfrmpy/_core/structural_intervals.py),
[joint interactions](../mfrmpy/_core/joint_interaction.py),
[G/D calculations](../mfrmpy/_core/generalizability.py).
The [FACETS comparison](https://github.com/Ryuya-dot-com/MFRM_Python_Application/blob/main/validation/FACETS_WINDOWS_DESKTOP_REVIEW_20261029.md)
states the conditions and limits of its numerical checks.
