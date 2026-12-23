# Calibration of a two-school severity contrast and prediction for new work

## What the experiment found

For each school we estimated how much stricter R3 was than R1 in logits. We then
subtracted the gap in A from the gap in B. Positive values indicate a larger signed
gap in B. In this simulation the true value changed across datasets, with the same
priors used for generation and fitting. All works and scores were synthetic.

### How often did the 95% credible interval include the true difference?

| Basis for counting | Covered | Proportion | 95% Wilson interval |
|---|---:|---:|---:|
| All completed fits, before screening | 189/200 | 94.5% | 90.4–96.9% |
| Intervals reported after screening | 187/198 | 94.4% | 90.3–96.9% |
| Both reported and covered, per attempt | 187/200 | 93.5% | 89.2–96.2% |

The [diagnostic records](evidence/school_sbc/trials.csv) show no failed fits, divergences
or tree depth limits. In runs 95 and 200, maximum R-hat across parameters was 1.0120 and
1.0107. Both intervals covered the truth, but the screen withheld them. For the contrast
alone, R-hat was below 1.004 in every run. The [Wilson intervals](evidence/school_sbc/rates.csv)
describe uncertainty across simulated datasets. The credible intervals describe
uncertainty about the difference within a single dataset.

Across all 200 fits, mean interval width was 1.636 logits, mean estimation error was
−0.046 logits (Monte Carlo SE 0.031), and root mean squared error was 0.436 logits.
Predicting zero gave a root mean squared error of 2.019 logits. The paired change in
mean squared error was −3.888 (Monte Carlo SE 0.426) in squared logits.

### Would the checks detect an implementation error?

* Reversing only the estimated difference while keeping the target fixed reduced
  coverage to 35/200. Reversing the target as well preserves coverage.
* The five [rank counts](evidence/school_sbc/ranks.csv) were 31, 40, 42, 36, 51 for
  the contrast and 41, 43, 34, 48, 34 for the log likelihood (exploratory chi-square
  p = .235 and .455). Each rank has an expected count of 40 under calibration.
  With just four draws per fit, these checks have limited resolution.
* Ignoring all ratings still gave plausible contrast ranks (45, 31, 39, 41, 44).
  For the same calculation, the generating parameters fit the observed scores
  better than all four prior draws in **200 of 200** datasets. This is why
  the check also uses a quantity that depends on the observed data.

### How well did the model predict a pair of scores on the same new work?

The 198 reported fits supplied 7,920 pairs. Lower scores are better.
The [paired comparisons](evidence/school_sbc/metrics.csv) use datasets as independent units.

| Mean loss | Joint | Product of marginals | Smoothed frequencies |
|---|---:|---:|---:|
| Log loss in nats per pair | 1.6364 | 1.6996 | 1.8276 |
| Brier score over 25 outcomes | 0.6447 | 0.6521 | 0.6740 |
| Ranked probability score per rating | 0.1120 | 0.1120 | 0.1163 |

Joint prediction reduced mean log loss by 0.0632 nats per pair (Monte Carlo SE 0.0039)
relative to multiplying the two marginals, and by 0.1912 (0.0071) relative to frequencies.
The first comparison includes dependence through shared work quality and uncertainty
in the fitted parameters. It leaves the individual predictions unchanged. Quadrature
stabilized at 61 nodes in 167 fits and 121 nodes in 33.

**Exploratory analysis added after inspecting the principal results.** We applied the
school example's two-point discrepancy to the [held-out scores](evidence/school_sbc/new_work.csv.gz).
The two raters differed by at least two points on 1,940 of 7,920 works (24.5%).
Predictions averaged 23.6% jointly, 30.8% from the product and 35.3% from frequencies.
The joint prediction was low by 0.93 percentage points (Monte Carlo SE 0.44).
The mean squared error of this binary probability was 0.1484 jointly and 0.1574
for the product (paired difference −0.0090, Monte Carlo SE 0.0011).
The simulation assesses rates of disagreement. It does not establish which rater
is correct, how to select individual works for review, or performance with new raters.

The independent generator and the PyTensor graph agreed on all 482,400 category
probabilities across the 200 datasets and pilot (maximum absolute difference below
1 × 10⁻¹⁵). R recomputed the contrasts and interval endpoints from saved severity
draws and checked the losses on all 8,000 pairs, including the two withheld fits.
These results concern the baseline prior and this assignment. Coverage at a fixed
true value and behavior under a different scoring process remain open.

## Design specified before simulation, 23 December 2026

The pilot is replicate 0. The study uses independent replicates 1–200, counting all attempts.
No stopping on interim results, rerunning difficult fits, or reusing pilot draws.
At 95% coverage, Monte Carlo SE for 200 independent datasets is about 1.54 percentage
points. The experiment can expose large errors. It cannot certify small deviations
from nominal coverage. Report 95% Wilson intervals for proportions and paired
differences with Monte Carlo SE across datasets. Preserve computational failures
and separate diagnostic holds. Show coverage both before screening among complete
fits and after screening among returned intervals, plus returned and covered per attempt.

Use the 480-row assignment in the [school example](../examples/peer_pymc/school_ratings.csv).
Replace all scores. Sample 120 independent standard normal work effects, 6 independent
standard normal school–rater severities, and 4 shared step and 3 item coefficients
independently from Normal(0, SD 2). I1 has zero difficulty. For scores 1–5, each adjacent
log odds of a higher score equals work effect minus difficulty, severity and step.
Implement generation separately from the model. The target in logits is
(R3 − R1 in B) − (R3 − R1 in A). The baseline prior SD on this contrast is 2.
Use NumPy SeedSequence([2026122307, replicate]) with independent child streams
for training, PyMC, a prior control, and new work. Only the original assignments are used.
Fit the [unchanged graph](../examples/peer_pymc/workflow.py) at severity SD 1 with
four sequential PyMC chains, 1,000 tuning and 1,000 retained draws each, target acceptance
0.92. Apply the example's existing diagnostics, including all parameters. Do not replace
a hold with another fit. Verify the sign and interval against the labelled public contrast.

For [simulation-based calibration](https://arxiv.org/abs/1804.06788), use one
last draw per independent chain for a five-cell rank of the truth (0–4).
Check the contrast and the [joint training log likelihood](https://arxiv.org/abs/2211.02383)
including all work effects. Randomize ties. Report counts and exploratory goodness of fit
without declaring validation from a large p value. Compare against two deliberately
faulty calculations on the same datasets, sign reversal and ignoring scores by drawing
fresh parameters from the prior. The latter can look calibrated on a marginal rank.
Compare the mean squared error against predicting the prior mean of zero.
Use all available draws for equal-tailed 95% limits and posterior means.

Separately generate 20 new works per school, five per item. R1 and R3 score the same
item on each work. Hold out all 80 scores. Predict the ordered pair using a shared
new standard normal effect integrated over the posterior and normal quadrature.
Compare mean log loss and Brier score (sum over 25 outcomes) to the product of
the two posterior predictive marginals, and to smoothed training frequencies by
school, item and rater (add 0.5 per category, independent product). For marginal
ordinal predictions use mean RPS over the four cutpoints. The two model predictions
share marginals. Use the same held-out scores for each method. Evaluate primary
prediction comparisons on returned fits. Check integration at higher order before
interpreting differences. These are synthetic new works, with known raters and items.
The design cannot establish generalization to new raters or robustness to prior misspecification.

## Reproduction

The directions below use a source checkout with the PyMC extra, Matplotlib and R.
Run them in the development directory. The first two checks use the saved summaries.
The graph check uses the PyTensor likelihood at the known generating values. It does
not sample a posterior. The fourth command regenerates the standalone report.

```bash
python -m validation.summarize_school_sbc
Rscript --vanilla validation/check_school_sbc.R validation/evidence/school_sbc
python -m validation.check_school_graph
python -m validation.plot_school_sbc calibration.html
```

The following commands **run a new simulation**. Choose a private, writable run
directory with room for compilation and retained draws. The example uses one process.
The results directory for collection must be new. Parallelism changes only the
order of completion. To resume, reuse the same settings and run directory. The
fit command checks saved records and preserves failed attempts. Do not run two
copies against the same directory. Use the matching source and package versions
when replaying a saved run.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m validation.school_sbc fits --pilot
python -m validation.school_sbc_predict fits scores --first 0 --last 0
python -m validation.school_sbc fits --workers 1
python -m validation.school_sbc_predict fits scores
python -m validation.summarize_school_sbc --collect fits scores results
python -m validation.check_school_graph --export fits severity.bin
Rscript --vanilla validation/check_school_sbc.R results severity.bin
python -m validation.plot_school_sbc calibration.html --evidence results
```

The [generator and fit](school_sbc.py) save the diagnostic record and all ordered
severity and coefficient draws. The last work effects per chain are sufficient
for the prespecified likelihood ranks. Full individual posteriors are not retained.
[Prediction](school_sbc_predict.py) uses 31 then 61 normal quadrature nodes, with
121 and 241 available if successive probabilities change by at least 0.000005
or mean log loss changes by at least 0.0001. No new works enter the likelihood.
[Aggregation](summarize_school_sbc.py) checks the 200 replicate keys and regenerates
the scores from the case-level prediction arrays. [Independent R calculations](check_school_sbc.R)
check coverage, ranks, paired losses and Monte Carlo errors, optionally including the
raw contrasts and interval endpoints. R performs no new posterior estimation.

The rank check follows [Talts et al.](https://arxiv.org/abs/1804.06788) and the
data-dependent checks of [Modrák et al.](https://arxiv.org/abs/2211.02383).
One final draw per chain gives coarse sensitivity to calibration errors.
The R-hat, ESS and energy screens are those of the
[original workflow](../examples/peer_pymc/workflow.py). The simulation size,
negative controls, target, allocation and prediction comparisons are specific
to this study.

