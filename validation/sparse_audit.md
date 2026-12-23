# Audit of sparse rater comparisons

## Independent estimation plan, 15 December 2026

This is a retrospective numerical check of the frozen Python study. The 13 designs and IDs 1 through 500 are already known. Run every ID in mfrmr 0.4.4 (testlet-speed source SHA-256 d2209cd80e353e2e563c6c6b02a0ba0ff7d733e743ac64c35f3f5ee965b9080c). Use the original generator for the category draws, reconstruct the assignments independently in R and check every assignment, omission and rating count before fitting. Use a four-category RSM, mean zero, estimated population SD, unanchored severity contrast R01 minus R00 in logits, fixed 121-point Gauss–Hermite integration, relative tolerance 1e-11 and 400 iterations. Python used adaptive integration. Record convergence, warnings, score support, availability, the two hold codes and any differences in estimates, SD, SE, limits, coverage or exclusion of zero. Retain failures. The negative control must have a structural hold in each engine. Report maximum absolute differences and flag values above 0.001 logits for investigation. This is a local numerical review threshold. No conclusions about comparative coverage follow from reusing the same samples.

## Interpretation

The original Wilson screen is retained for historical replay only. Use design-specific rates, uncertainty and denominators. The target of the panel comparison is the difference between complete assignment designs. In the original generator the partner graph and nonfocal severities also vary. No universal workload, panel size or estimator ranking follows.

## Matched extension plan, 15 December 2026

Freeze 500 fresh replicate IDs (1–500, seed 2026121504) before estimation, with the original installed Python wheel and the same adaptive MML settings. Four conditions cross 60 or 90 raters with 20 or 30 works each. The outcome is the R01 minus R00 difference at +1.2 logits. Shared works remain at five. Across panel sizes hold fixed all ratings for both focal raters, the partners on those works, partner severities and responses. Insert 30 raters halfway around the cycle. Add zero-sum pairs of severities to a common 60-rater panel. Randomly permute the nonfocal severity vector within each block per replicate. At a given panel size the 20-rating data are nested in the 30-rating data. More ratings also mean more people. The network away from the focal pair changes with panel size.

Report the five paired changes (two workload increases, two panel expansions, and the equal-budget comparison from 90 × 20 to 60 × 30). The primary outcome is mean interval width change with paired Monte Carlo SE. Also report availability, conditional coverage, bias, RMSE and rejection. At 95% coverage the anticipated marginal Monte Carlo SE is 0.97 percentage points. Use 500 for comparability and this precision target. There is no pass/fail test. This follow-up is exploratory and specific to this assignment family.

## Matched extension results

All [2,000 attempts](evidence/sparse_matched.csv.gz) returned intervals. The [design summaries](evidence/sparse_matched_summary.csv) show coverages of 94.6% to 95.6% and positive mean errors of 0.053 to 0.107 logits at the true difference of +1.2. The [paired changes](evidence/sparse_matched_paired.csv) use the second assignment minus the first for each replicate.

| First assignment | Second assignment | Mean width change in logits | Paired Monte Carlo SE |
|---|---|---:|---:|
| 60 × 20 | 60 × 30 | −0.4008 | 0.0040 |
| 90 × 20 | 90 × 30 | −0.3968 | 0.0035 |
| 60 × 20 | 90 × 20 | −0.0096 | 0.0029 |
| 60 × 30 | 90 × 30 | −0.0056 | 0.0020 |
| 90 × 20 | 60 × 30 | −0.3912 | 0.0038 |

At an equal budget of 1,800 ratings, the smaller panel yielded narrower intervals. The coverage change was +0.8 percentage points (paired Monte Carlo SE 1.06 percentage points). These data provide little precision for ranking coverage. Even after matching the focal works within each workload, the rest of the network differs. The observed advantage in width applies to these assignments and cannot identify a pure effect of panel size. A positive mean error also remains in all four conditions.

## Numerical agreement in the original 6,500 data sets

The [R refits](evidence/sparse_mfrmr.csv.gz) retained every attempt. Both engines returned 6,000 intervals and withheld 500. Every unavailable Python interval had the reason `stat.mml.population_assumption_linked`. Each corresponding R status was `cross_subset_link_unverified`. R recorded 500 warnings about the last linking person and 500 about disconnected panels. The first 500 still had a link. Neither implementation experienced a fit failure. Among returned intervals, coverage and exclusion of zero agreed in every pair.

| Quantity | Maximum absolute difference in logits |
|---|---:|
| Severity difference | 0.00012642 |
| SE | 0.00004022 |
| Lower limit | 0.00011308 |
| Upper limit | 0.00015075 |
| Population SD | 0.00004586 |

[Per-design discrepancies](evidence/sparse_refits.csv) use all jointly available contrasts and all converged SD pairs. No difference reached the local review threshold. Agreement under shared assumptions does not establish nominal coverage. The comparison is between two MML implementations. FACETS uses different estimation conventions and was not fitted to these data.

## Evidence and choices

- [Wind and Jones (2018)](https://pubmed.ncbi.nlm.nih.gov/30147122/) motivated varying the amount of linking information. [Wind and Ge (2021)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8377343/) studied extra common performances and differential rater functioning. The present panel assignments, effect sizes, workload and fixed-budget comparison are local choices.
- The rating probabilities obey `log(P(k)/P(k−1)) = ability − severity − step[k]`. Conditional independence and a shared normal ability distribution are generating assumptions. The adaptive integration uses the mode and local curvature of each posterior, following the principle of [Liu and Pierce (1994)](https://doi.org/10.1093/biomet/81.3.624). The observed information subtracts the conditional score covariance from the expected complete-data information, following [Louis (1982)](https://doi.org/10.1111/j.2517-6161.1982.tb01203.x). The SE is the square root of the contrast variance based on the inverse joint information, including log SD.
- [Morris, White, and Crowther (2019)](https://pmc.ncbi.nlm.nih.gov/articles/PMC6492164/) motivate recording failures and Monte Carlo uncertainty. For coverage p among m returned intervals the estimated Monte Carlo SE is `sqrt(p(1−p)/m)`. At 95% coverage, 1,900 returns would target 0.5 percentage points. This study did not target that precision. For paired changes use the sample SD of the within-ID differences divided by the square root of the number of complete pairs.
- The 80% availability limit and 92–98% coverage band belong to the old project protocol. Conditional on 500 returns and independent replicates with true coverage .95, its Wilson rule accepts 472 to 483 covered intervals. The exact probability is `Pr(472 ≤ Binomial(500, .95) ≤ 483) = .734032`. This illustrates the instability of grading designs using the entire Wilson interval. The original CSV retains the historical label. New summaries omit it. A conditional coverage of zero and an undefined coverage have distinct meanings.
- The [continuous integration check](check_adaptive_coverage.py) now forms the contrast in the sum-to-zero basis even when one member is the eliminated level, and indexes PCM steps by their owner. The first replicate in each original design reproduced the saved [continuous integration file](evidence/sparse_continuous.csv) byte for byte. The maximum relative SE difference was 0.000211% or less for 12 available intervals. The thirteenth was withheld. A relative discrepancy over 0.0001 now stops this diagnostic. This engineering tolerance is separate from sampling uncertainty.

## Reproduction

Keep the original Python wheel (SHA-256 `26f124d3a6c07fd1cbb409345c5600fa4347df5c7414407599f0126eab646cec`) for both simulation datasets. Development changes to reporting were validated separately. Use the [recorded environment](evidence/sparse_coverage.json). Run these commands from the parent of `validation` with Python 3.12.6 and the study wheel installed. For rendering, install Matplotlib 3.11.2, python-docx 1.2.0, ReportLab 5.1.3 and pypdf 7.4.0.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python -I validation/summarize_sparse_coverage.py validation/evidence/sparse_coverage.csv.gz --check validation/evidence
Rscript --vanilla validation/check_sparse_summary.R validation/evidence/sparse_coverage.csv.gz validation/evidence
python -I validation/summarize_sparse_audit.py validation/evidence
python -I validation/render_sparse_coverage.py validation/evidence/sparse_coverage.csv.gz new-report --audit
```

The first three commands verify stored records. To refit, use new paths, an empty dedicated R library and the source identified above. R 4.6.2 was used on macOS arm64. Set the final worker count to one on platforms without forking. The transfer encodes a missing second score as 9 outside the rating range. R verifies the omission mask and removes the missing rows before fitting. Its SHA-256 is `ec88f426ecd5e89b32a8f00d9a178ceb3a23be26934a07e00a7b5ffdcfc15c05` for the original transfer.

```sh
python -I validation/export_sparse_ratings.py transfer.csv
mkdir r-library
R CMD INSTALL --library=r-library mfrmr_0.4.4.tar.gz
Rscript --vanilla validation/refit_sparse_mfrmr.R r-library transfer.csv refits.csv 7
python -I validation/matched_panels.py matched.csv --workers 7
```

Do not overwrite historical evidence. The audit compares unrounded records by design and replicate. Counts of successful fits, returned intervals and pairs with both intervals are distinct. Results concern a specific population and assignment family with no rater-by-group interactions, informative omissions or person misfit.
