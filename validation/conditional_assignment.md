# When ability differs across two rating teams

Can a pairwise comparison through two other raters distinguish a real severity
difference from a difference in who was assigned? With very little overlap,
the conditional model rarely excluded zero even when the true difference
was 0.5 logits. The width and the frequency of unbounded intervals matter.

[Reproduce the experiment](conditional_assignment.py) with
`python -m validation.conditional_assignment` from the source checkout.
See [the model assumptions and a worked example](../docs/python_library.md#a-comparison-through-other-raters).

## Design

For each of 2,000 replications we generated 30 independent abilities from
a standard normal population. A noisy placement score had a population
correlation of 0.5 with ability. We either put the top 15 in one group,
or randomized one member of each adjacent pair in placement order to each group.
The two groups were rated by R1 and R3, and by R2 and R4, respectively.
We exchanged R3 and R2 on one or seven works in each group. The selection
within each group used the original work order. R1 and R4 never scored a
common work. Each person had just one work with scores from two raters.

Each comparison used one prespecified task and criterion, 60 ordinal
ratings from 0 to 5. Conditional on ability the ratings were independent,
with common step thresholds, the same task and criterion effects and fixed
rater severities. Assignment preceded scoring. We compared R4 minus R1,
with R2 and R3 as additional raters, at the nominal 95% level. The true
difference was either zero or 0.5 logits. Conditions shared draws.
This follow-up reuses the assignment simulation's random numbers. It does
not independently replicate the earlier study or compare methods on the
full 480 ratings.

## Results

Each count is out of 2,000 trials. Returned intervals include those with
an infinite endpoint. Width is the median in logits for intervals with
both endpoints finite. Coverage is conditional on returning an interval.

| Assignment | Exchanged per group | Truth | Returned | Both ends finite | Missed truth | Excluded zero | Median width | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Sorted | 1 | 0 | 1,804 | 487 | 1 | 1 | 6.13 | 99.94% |
| Sorted | 1 | 0.5 | 1,787 | 473 | 0 | 6 | 6.19 | 100% |
| Sorted | 7 | 0 | 2,000 | 1,967 | 59 | 59 | 2.92 | 97.05% |
| Sorted | 7 | 0.5 | 2,000 | 1,934 | 55 | 172 | 3.05 | 97.25% |
| Random within pairs | 1 | 0 | 1,803 | 456 | 1 | 1 | 6.07 | 99.94% |
| Random within pairs | 1 | 0.5 | 1,807 | 458 | 0 | 6 | 6.07 | 100% |
| Random within pairs | 7 | 0 | 2,000 | 1,958 | 58 | 58 | 2.93 | 97.10% |
| Random within pairs | 7 | 0.5 | 2,000 | 1,935 | 50 | 166 | 3.00 | 97.50% |

For sorted assignments with seven exchanges, the estimated probability of
excluding zero was 2.95% at zero and 8.60% at 0.5 logits. Corresponding
Monte Carlo standard errors were 0.38 and 0.63 percentage points.
A withheld comparison contributes to neither the numerator of those
rates nor the count of returned intervals. The results do not justify a
universal minimum number of shared works. Do not infer equivalence when
zero is inside an interval. With repeated outcomes per person, check the
independence assumption before applying this procedure.
