# When to request a second rating in two schools

## Findings across 240 fits

All 240 fits passed the existing diagnostic screen, yet the interval missed the
true difference more often when the severity prior was tight or the spread of work
quality in school B was underestimated. A sampling check alone could not reveal
either problem.

### Estimating a fixed difference in severity gaps

| Condition | True value | Mean estimate | RMSE | Mean interval width | 95% interval coverage | 95% Wilson interval |
|---|---:|---:|---:|---:|---:|---:|
| Equal gaps | 0.0 | −0.012 | 0.309 | 1.274 | 59/60 | 91.1–99.7% |
| Reference | 1.2 | 1.173 | 0.318 | 1.312 | 58/60 | 88.6–99.1% |
| Tight prior | 1.2 | 0.803 | 0.449 | 1.080 | 42/60 | 57.5–80.1% |
| Wider B population | 1.2 | 0.826 | 0.494 | 1.261 | 44/60 | 61.0–82.9% |

The first four numeric columns use logits. Under equal gaps, one interval lay
below zero. In the other three conditions, 58, 52 and 42 intervals lay above
zero, respectively. Excluding zero concerns direction. Including the true value
concerns accuracy of the interval. The two counts can differ.

Relative to the reference, the tight prior shifted the estimate by −0.370 logits
(paired Monte Carlo SE 0.014) and reduced coverage by 26.7 percentage points
(SE 6.2). Increasing the spread of work quality in B shifted the estimate by
−0.348 logits (SE 0.017) and reduced coverage by 23.3 points (SE 6.0).
These magnitudes depend on the chosen fixed parameters. They are not estimates
for a particular school. See [all fitted results](evidence/school_review/fits.csv)
and [counts with denominators](evidence/school_review/rates.csv).

### Selecting eight works for a second rating

In the reference condition, R1 and R3 differed by at least two points on
696 of 2,400 works, or 11.60 per group of 40. All methods had the same budget.

| Information used to select works | Mean found | Mean missed | Binary Brier score |
|---|---:|---:|---:|
| First score and joint model | 4.20 | 7.40 | 0.1664 |
| First score and training frequencies | 2.84 | 8.76 | 0.1953 |
| First score and R3 marginal prediction | 4.23 | 7.37 | 0.1914 |
| Joint model before the first score | 2.75 | 8.85 | 0.1992 |
| Uniform random selection | 2.32 | 9.28 | — |

The conditional model found 1.35 more discrepancies than the historical rule
per eight second ratings (paired Monte Carlo SE 0.20). It also improved the
Brier score relative to using R3's marginal distribution (difference −0.0250,
SE 0.0025). The change in the number found against this latter rule was only
−0.032 (SE 0.087). There is no clear gain in selection yield over that rule.
Both predictions use the same fitted model. Comparing them does not establish
that fitting the model is necessary.

Under the tight prior the mean yield barely changed (−0.006, SE 0.027),
despite the drop in interval coverage. With wider variation in B the joint rule
expected 11.87 large discrepancies per 40 works and 10.00 occurred. The paired
mean overprediction was 4.68 percentage points (SE 0.87). The number of
discrepancies available to find also changed between populations.

See the [paired comparisons](evidence/school_review/metrics.csv),
[per-work risks and inclusion probabilities](evidence/school_review/works.csv.gz)
and [joint score probabilities](evidence/school_review/joint.csv.gz).
The 9,600 work records include matched conditions. Use replicate IDs for
uncertainty estimates. Eight slots cannot recover every disagreement, and
agreement does not imply a correct score.

### Predicting a score from a new rater or item

In the reference condition, averaging over the assumed new item difficulty
reduced log loss by 0.1317 nats per rating (paired Monte Carlo SE 0.0354)
and the ranked probability score by 0.00976 (SE 0.00285) relative to setting
difficulty to zero. For a new rater the reductions were 0.0111 (SE 0.0071)
and 0.00054 (SE 0.00045). For raters the gains are uncertain. The
[4,800 scores](evidence/school_review/unseen.csv.gz) come from 60 independent
datasets. Each contains one new rater per school and one new item shared
across schools, with distributions matching the prediction assumptions.

### Checks

No fits failed or were withheld. There were no divergences or maximum tree
depth hits. Maximum R-hat was below 1.010. Minimum bulk and tail effective
sample sizes exceeded 803 and 1,273. Quadrature stabilized at 61 nodes for all
pairs and 121 for the first-use predictions. Four checks against adaptive
integration, one per condition including the reference pilot, agreed within
6 × 10⁻¹³ in absolute probability. R reconstructed the intervals from severity
draws and recalculated training frequencies, risks, tie weights, losses and
paired differences. These are numerical checks of one synthetic design.

## Protocol fixed before fitting on 23 December 2026

Use the [two-school allocation](../examples/peer_pymc/school_ratings.csv) with all
scores replaced, and the [same PyMC model and diagnostic rules](../examples/peer_pymc/workflow.py).
This is a fixed-parameter stress test. The earlier [calibration study](school_sbc.md)
averaged over priors. Keep the four shared steps (−1.5, −0.5, 0.5, 1.5), item
difficulties (0, −0.9, 0.55, 1.2), and school A severities (−0.2, 0, 0.2)
fixed in logits. Estimate (R3 − R1 in B) − (R3 − R1 in A).
All fitted work distributions are standard normal.

| Condition | B severities | True gap difference | B work SD | Fitted severity prior SD |
|---|---|---:|---:|---:|
| Equal gaps | −0.2, 0, 0.2 | 0 | 1 | 1 |
| Reference | −0.8, 0, 0.8 | 1.2 | 1 | 1 |
| Tight prior | −0.8, 0, 0.8 | 1.2 | 1 | 0.25 |
| Wider B population | −0.8, 0, 0.8 | 1.2 | 2 | 1 |

Preserve all 60 independent IDs per condition, 240 fits in total. Each fit uses
four sequential chains with 1,000 tuning and 1,000 retained draws per chain,
target acceptance 0.92. No replacement of failed or withheld fits. Pilot 0
is separate. Share work draws and uniforms across conditions within ID.
Use independent sampler seeds. The reference and tight prior use identical data.
Report coverage before and after screening, 95% Wilson intervals, mean width,
bias, RMSE, exclusions of zero by direction and failures. At 95% coverage, 60
replicates give a Monte Carlo SE of 2.8 percentage points. Treat differences
as approximate and report paired changes with Monte Carlo SE over matched IDs.

### Eight second ratings for forty new works

For each dataset generate 5 independent new works per school and item.
R1 scores first. Use only the school, item, training data and this first
score to rank the probability that R3 will differ by at least two points.
R3 scores are hidden until evaluation. Allocate 4 slots in each school.
Compare the conditional joint prediction to an unconditional prediction
for the pair before R1, the product of predictive marginals conditional on
R1, a simple score-based rule using paired training frequencies by school
and R1 score (add half an event and half a non-event), and the exact
expected yield under uniform random selection. Split ties at the boundary
uniformly in expectation. The primary comparison is the conditional rule
against the training frequency rule. Report expected discrepancies found
and missed, and binary Brier scores for estimated probabilities. Use
reported fits for prediction. This measures disagreement, not scoring error.
Do not treat 8 as an optimal budget.

### New raters and items

Separately evaluate single-score prediction in the reference condition.
For each ID simulate one previously unseen rater per school from Normal(0, SD 1)
scoring 40 new works across the four known items, and one new item shared
by both schools with difficulty from Normal(0, SD 2), scored by R3 on
another 40 works. Integrate the unknown effect at its assumed population
distribution and compare with setting it to zero. Do not update from any
of the new scores. Report average log loss and ranked probability score
(mean over the four cutpoints) by ID. The comparison concerns first use
under the stated distributions. It cannot establish cross-school transfer.

## Reproducing the analysis

The [fitting script](school_review_fit.py) uses NumPy SeedSequence with base seed
2026122319, replicate ID and stream index. Index 0 generates training ratings,
1 generates the review set, 2 generates the two first-use sets, and 10–13 seed
the sampler in table order. The [prediction script](school_review_predict.py)
integrates a common work effect over each pair and averages over all fitted
parameter draws. For first score x, divide the sum of the joint probabilities
of (x, y) with |x − y| ≥ 2 by the marginal probability of x. Conditioning after
averaging also accounts for uncertainty about the parameters. The marginal
comparison replaces the conditional distribution of R3 by its individual
predictive distribution. Each school's four highest risks receive slots.
If five works tie for two remaining slots, each contributes 2/5 of a review.

For first-use predictions the location includes work quality minus a new
independent normal effect. Its variance before subtracting known parameters
is 2 for a new rater and 5 for a new item. Zero substitution gives variance 1.
The same new effect is shared within its group when generating scores.
The loss measures predictions for individual scores without adaptation.
For both studies, compare 31 and 61 Gauss–Hermite nodes, then double the
order less one as needed up to 481. Require maximum absolute changes below
0.000005 for probabilities and 0.0001 for log probabilities. These checks
use no held-out scores.

### Check the saved results without sampling

From the full development source tree, use Python with NumPy, SciPy, pandas
and Matplotlib, plus base R. The [summary script](summarize_school_review.py)
checks the saved tables. The [R calculations](check_school_review.R) use the
joint probabilities, original first and second scores and recorded predictions.
The optional binary export below adds a check of the raw severity draws and
the training frequencies. R performs no new Bayesian estimation.

```bash
python -m validation.summarize_school_review
Rscript --vanilla validation/check_school_review.R validation/evidence/school_review
python -m validation.plot_school_review report.html
```

### Fit a new set of synthetic data

Use a separate writable directory for each new study, with the PyMC extra
installed. The pilot precedes the main run. Each worker runs the four chains
sequentially. To resume, use the same fit directory and matching environment.
Failed records are preserved. Do not run two writers against one directory.
Use fresh paths for the collected tables and optional export.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m validation.school_review_fit fits --pilot
python -m validation.school_review_predict fits scores --pilot
python -m validation.school_review_fit fits --workers 1
python -m validation.school_review_predict fits scores
python -m validation.summarize_school_review --collect fits scores results
python -m validation.summarize_school_review --export fits severity.bin
Rscript --vanilla validation/check_school_review.R results severity.bin
python -m validation.plot_school_review report.html --evidence results
```
