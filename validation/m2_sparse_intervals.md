# M2 疎な評定設計での95%区間の評価

## 中規模実験の事前仕様

対象は単年度の加法RSMによる評価者の厳しさの差 R3 − R1。能力母集団は標準正規分布、評価者の厳しさは (−0.6, 0, 0.6)、4課題の難度は (−0.75, −0.25, 0.25, 0.75)、共通ステップは (−0.9, 0, 0.9)。既存の0.2.1実験と同じ母数を用いる。真値は1.2 logit。能力を所与として評定を独立に生成する。各反復の能力と完全交差の潜在評定は共通とし、得点を参照せずに各設計の評定を取り出す。アンカーは指定しない。

どの割付も60人、240評定、評価者1人当たり80評定とする。1人採点の受験者には4課題を割り当て、2人採点の受験者には無作為に選んだ同じ2課題を2人が採点する。二重採点人数を変えると、受験者1人当たりの異なる課題数も変わる。同じ24人の2設計では二重採点者とその課題を共有する。評価者対の組合せを変え、1人採点の担当人数を調整して評価者ごとの総評定数をそろえる。

| 設計 | 二重採点人数 | R1–R2 | R1–R3 | R2–R3 |
|---|---:|---:|---:|---:|
| balanced6 | 6 | 2 | 2 | 2 |
| balanced24 | 24 | 8 | 8 | 8 |
| chain24 | 24 | 12 | 0 | 12 |
| balanced60 | 60 | 20 | 20 | 20 |

- 各設計500反復を新規生成する。乱数は NumPy `SeedSequence([2026112002, replicate])`。同一反復内で受験者順・二重採点課題・潜在評定を共有する。既存の30反復は探索結果として参照する。
- 両設定とも公開APIのEM、標準偏差1固定、GH31、95%指定区間。主解析は既定の `reltol=1e-6`、感度分析は全データに `reltol=1e-10` を事前指定して適用する。求積次数や区間判定のしきい値は同じ値を使う。
- 500回を分母とする返却率、返却された区間の条件付き被覆率、返却区間の幅の中央値、保留理由を報告する。率には95% Wilson区間を添える。400区間が返り真の条件付き被覆率が95%程度なら、モンテカルロ標準誤差は約1.1ポイント。返却ゼロでは条件付き被覆率も幅も算出不能とする。
- この実験で報告範囲として採用する条件は、返却率のWilson下限が80%以上、条件付き被覆率のWilson区間全体が名目95%の±3ポイント（92–98%）に入ること。80%は500反復で約400区間を確保し、利用可能性も評価するための実験上の目安。推定幅は併記し、用途別に必要な実用精度はこの基準に含めない。
- R3が他の2人と共通作品を持たない配置を負の対照として1例調べる。この例は性能集計に加えない。

## 代表例での勾配診断

保存済みの二重採点6人の第1・第2反復で、求積次数とEM停止許容差を変更した。表の値は、当該求積次数での情報行列で基準化した勾配の大きさ。基準は0.01。各適合で、適合時の次数とその約2倍の次数で勾配を確認する。

| 適合時の求積点数 | `reltol` | 第1反復の勾配 | 第2反復の勾配 | 95%区間 |
|---|---:|---:|---:|---|
| 31 | 10⁻⁶ | 0.012810 | 0.020430 | 両方保留 |
| 61 | 10⁻⁶ | 0.012810 | 0.020434 | 両方保留 |
| 31 | 10⁻¹⁰ | 0.000186 | 0.000144 | 両方返却 |
| 61 | 10⁻¹⁰ | 0.000186 | 0.000145 | 両方返却 |

61点へ増やしたときの変化は小さく、EMの停止許容差を厳しくしたときに勾配が低下した。今回の2例で保留を左右したのは、適合点が尤度の停留点にどこまで近づいていたかだった。完全交差の第1反復も既定では保留され、31点のまま停止条件を厳しくすると区間が返った。これらの例は、数値診断と報告範囲の検証条件を選ぶために使った。[元の反復データと分析設定](evidence/mfrmpy-0.2.1-evidence.zip)

## 500反復の結果

4設計×500データを両方の停止条件で適合した計4,000件。Wilson区間は、この生成設計での返却率・条件付き被覆率のモンテカルロ不確実性を表す。個々の評価者差の95%区間は反復別出力に収録した。[4,000適合の出力（gzip CSV）](evidence/m2_sparse_intervals.csv.gz)

| 設計 | EM停止許容差 | 返却／500（95% Wilson） | 被覆／返却（95% Wilson） | 幅の中央値（logit） | 事前基準 |
|---|---:|---:|---:|---:|---|
| balanced6 | 10⁻⁶ | 0/500（0.0–0.8%） | 算出不能 | 算出不能 | 条件未達 |
| balanced6 | 10⁻¹⁰ | 500/500（99.2–100.0%） | 463/500（90.0–94.6%） | 1.414 | 条件未達 |
| balanced24 | 10⁻⁶ | 276/500（50.8–59.5%） | 265/276（93.0–97.8%） | 1.185 | 条件未達 |
| balanced24 | 10⁻¹⁰ | 500/500（99.2–100.0%） | 481/500（94.1–97.6%） | 1.184 | 適合 |
| chain24 | 10⁻⁶ | 9/500（0.9–3.4%） | 5/9（26.7–81.1%） | 1.393 | 条件未達 |
| chain24 | 10⁻¹⁰ | 500/500（99.2–100.0%） | 470/500（91.6–95.8%） | 1.317 | 条件未達 |
| balanced60 | 10⁻⁶ | 500/500（99.2–100.0%） | 470/500（91.6–95.8%） | 0.948 | 条件未達 |
| balanced60 | 10⁻¹⁰ | 500/500（99.2–100.0%） | 470/500（91.6–95.8%） | 0.948 | 条件未達 |

採用基準を満たしたのは、24人を二重採点し各評価者対に8人ずつ置き、EMの停止許容差を10⁻¹⁰にした条件だった。対象のR1・R3を間接経路だけでつないだ24人の設計では、同じ反復の区間が500件中496件で広くなり、幅の差の中央値は0.131 logitだった。全60人を二重採点した設計では幅が最も狭かった。被覆率のWilson下限が91.6%で事前基準の92%を下回り、この反復数で基準内に収まることの確認は保留となった。

M1の判定では2,000データすべてで観測から対比を識別できた。既定設定の保留1,215件の理由はすべて31点・61点での基準化勾配だった。停止条件を厳しくすると全2,000件で区間が返り、同一データの対比点推定の変化は最大0.00771 logitだった。停止条件は、この実験では点推定の差よりも区間返却の判定に強く影響した。

R3を孤立させた負の対照では、M1は `common_location_only` を返した。厳しい停止条件で勾配が両次数で0.00020未満になっても、区間は評価者・受験者の連結性を理由に保留された。この検証で報告範囲に採用した条件は、標準正規母集団と加法RSMから生成した、アンカーのない設計での事前指定対比に限る。

## Sparse binary ratings with 60 raters

[Simulation and summary](large_sparse_coverage.py) · [All 1,500 replicates](evidence/large_sparse_coverage.csv.gz)

For the 0.4.0 common-grid candidate, each replicate drew standard normal abilities and independent binary scores conditional on ability and severity. The target was the prespecified severity difference R01 minus R00, equal to 1.2 logits. The fitted RSM used a fixed standard normal population, Direct MML, tolerance 1e-11 and `quad_points="auto"`. Every fit passed at 31 points checked against 61. The distributions of fitted severity differences below use the unrounded interval records.

| Persons × ratings | Assigned rater offsets modulo 60 | Returned | Covered (95% Wilson limits) | Median width | Mean estimate minus truth (MCSE) |
|---|---|---|---|---|---|
| 1,500 × 2 | 0, 1 | 500/500 | 479/500 = 95.8% (93.66–97.24%) | 1.857 | +0.007 (0.021) |
| 1,500 × 2 | 0, 7 | 500/500 | 477/500 = 95.4% (93.19–96.92%) | 1.943 | +0.060 (0.022) |
| 10,000 × 3 | 0, 1, 7 | 500/500 | 476/500 = 95.2% (92.96–96.75%) | 0.588 | −0.013 (0.007) |

The two smaller designs reuse abilities and primary scores within replicate. They have equal workloads of 50 ratings per rater. The target pair shares 25 persons directly in the first design and none in the second. The larger design changes both sample size and ratings per person. Its narrower intervals cannot be attributed to either change alone. All designs met the prespecified criteria of a lower Wilson limit of at least 80% for availability (observed 99.24%) and coverage limits entirely inside 92–98%. The positive bias in the indirect design warrants scrutiny even though coverage met the criterion. These checks apply only to the named contrast and generating assumptions. Estimated population SD, adaptive integration, polytomous scores, changing severity and rater selection require separate evaluations.

To inspect the retained evidence from the source tree, use an installed package and run

```sh
python -I validation/large_sparse_coverage.py validation/evidence/large_sparse_coverage.csv.gz --summary
```

For a new simulation supply a fresh uncompressed CSV path in a writable directory, omit `--summary` and use one BLAS thread per worker. A partial CSV resumes with the missing design and replicate pairs. Keep the same code, settings and runtime when resuming.

## Adaptive quadrature for a prespecified rater contrast

[Simulation](adaptive_coverage.py) · [Paired comparisons and figure](summarize_adaptive_coverage.py) · [Independent integral](check_adaptive_coverage.py) · [Unrounded interval records](evidence/adaptive_coverage.csv.gz) · [Continuous-integration results](evidence/adaptive_continuous.csv)

The estimand is severity R01 minus severity R00, with true value +1.2 logits. Every interval is pointwise. We used the installed 0.4.0 development wheel, Direct MML with mean zero, no anchors, `reltol=1e-11`, and `quad_points="adaptive"`. The calculation starts at 15 points per person and checks a finer rule at the fitted coordinates. Review failures and unavailable intervals count against availability. Coverage and width use returned intervals only, at full precision.

The decision rule was set before simulation. The 95% Wilson lower limit for availability must reach 80%, and the entire 95% Wilson interval for conditional coverage must lie in 92–98%. Each design has 500 independent replicates. Designs share random numbers within replicate, so the seven rows must not be pooled as independent draws.

- Binary ratings use the preceding direct and indirect panels of 60 raters and 1,500 persons. These are paired reanalyses of the same data previously fitted on a common grid. The target raters score 25 persons together in the direct design and none in the indirect design.
- Four-category ratings have 900 persons, each rated twice, by rater i and rater i+1 modulo the panel size. With 60 raters each scores 30 persons, 15 shared by the target pair. With 90 raters those counts fall to 20 and 10. Increasing panel size at constant total workload also changes per-rater information.
- R00 and R01 have severities −0.6 and +0.6. Other severities are evenly spaced from −0.75 to +0.75. Each person has a normally distributed ability with the indicated generating SD. Scores are conditionally independent given ability. Four-category designs share standard normal draws and uniforms from two child streams of `SeedSequence([2026121502, replicate])`. The 60-rater RSM with SD 1.5 uses identical ratings for fixed and estimated SD.
- Four-category RSM steps are (−0.9, 0, 0.9). The PCM has two criteria with difficulties −0.2 and +0.2 and steps (−1.2, 0, 1.2) and (−0.6, −0.2, 0.8). Every person has one rating per criterion. Criterion assignments alternate between raters by block of 60 persons. This condition changes both rubric structure and model.

![Coverage with Wilson limits and median interval width by design](evidence/adaptive_coverage.png)

### Results

Every design returned 500/500 intervals (95% Wilson limits 99.24–100%). All seven met the prespecified criteria. Each row uses 60 raters unless indicated. Width, mean error, its Monte Carlo standard error (MCSE), empirical SD and mean model SE are in logits. The last column counts intervals wholly below and wholly above the true difference.

| Design and generating SD | Covered | Wilson limits | Median width | Mean error (MCSE) | Empirical SD / mean SE | Below / above |
|---|---|---|---|---|---|---|
| Binary, direct | 479/500 (95.8%) | 93.66–97.24% | 1.857 | +0.007 (0.021) | 0.473 / 0.476 | 9 / 12 |
| Binary, indirect | 477/500 (95.4%) | 93.19–96.92% | 1.943 | +0.060 (0.022) | 0.495 / 0.498 | 11 / 12 |
| RSM, SD 1.5 fixed | 476/500 (95.2%) | 92.96–96.75% | 1.633 | +0.018 (0.018) | 0.405 / 0.418 | 13 / 11 |
| RSM, SD 1.5 estimated | 476/500 (95.2%) | 92.96–96.75% | 1.683 | +0.058 (0.019) | 0.422 / 0.431 | 11 / 13 |
| RSM, SD 1.5 estimated, 90 raters | 481/500 (96.2%) | 94.14–97.55% | 2.093 | +0.108 (0.023) | 0.517 / 0.537 | 3 / 16 |
| RSM, SD 2.5 estimated | 477/500 (95.4%) | 93.19–96.92% | 2.099 | +0.097 (0.024) | 0.529 / 0.539 | 10 / 13 |
| PCM, SD 1.5 estimated | 475/500 (95.0%) | 92.72–96.59% | 1.700 | +0.058 (0.019) | 0.429 / 0.435 | 13 / 12 |

The 90-rater condition had the highest coverage but also the largest positive mean error. Sixteen of its 19 misses were above the target. Its average estimated population SD was 1.622 for a true SD of 1.5, compared with 1.578 in the 60-rater RSM. Mean fitted SD was 2.684 in the wide condition and 1.585 in the PCM. These discrepancies warrant checking bias even when coverage meets the criterion. More raters here also meant less overlap, fewer ratings per rater and more parameters.

**Paired checks.** For the same 1,000 binary datasets, adaptive and common grids agreed on every coverage decision. The maximum absolute endpoint difference was 2.84 × 10⁻⁸ logits or less. Their agreement leaves the indirect design's mean error of +0.060 essentially unchanged. In the four-category 60-rater RSM with SD 1.5, fixed and estimated SD each covered 476 times. Both covered in 474 pairs, only the fixed fit in two and only the estimated fit in two. On the same ratings, estimating SD increased the mean contrast by 0.0406 logits (paired MCSE 0.0028). The median within-pair width increase was 0.0496 logits.

**Numerical checks.** All fits outside the wide condition passed at 15 points checked against 29. For SD 2.5, 181 fits passed at 15 points and 319 (63.8%) were refitted at 29 and passed against 57. Order is selected from the data. The coverage of this procedure does not describe forcing 15 points on every dataset. We separately integrated the likelihood and observed information on the real line at the fitted coordinates for replicate 1 of each design and the first successful refinement (wide replicate 4). With estimated SD we included the log-SD row and column before inversion. The largest relative SE difference across the eight checks was 0.00103%. Two disconnected controls with rater offsets 0 and 2 withheld the interval with both fixed and estimated SD. They were excluded from the simulation counts.

The results concern one prespecified contrast, correctly specified normal populations, known assignment mechanisms and conditionally independent scores. They do not qualify simultaneous comparisons, selected extreme raters, anchors, drift, other missing-data mechanisms or arbitrary data in the package. The earlier 10,000-person experiment used the common grid only.

### Reproduction

The wheel SHA-256 was `ca87d150bb2c358933563801c74fbd4dcfffb43b5744073fb11619c70fb6bc71`. The run used Python 3.12.13, NumPy 2.5.5, pandas 3.1.1 and SciPy 1.18.1 on macOS. From the development checkout with this package installed, summarize the retained data without fitting any models. Omit `--out` for text only. Rendering the figure requires Matplotlib.

```sh
python -I validation/summarize_adaptive_coverage.py validation/evidence/adaptive_coverage.csv.gz --out results
```

For a new run choose an unused CSV path. Resume with the same path, companion fingerprint, source and environment. The final check refits only the selected examples and two disconnected controls.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -I validation/adaptive_coverage.py run.csv --workers 11
python -I validation/summarize_adaptive_coverage.py run.csv --out results
python -I validation/check_adaptive_coverage.py run.csv results/continuous.csv
```

## Sparse rating designs and limits of identification

[Generate the 60 designs](sparse_scenarios.py) · [One trial per design, including withheld intervals](evidence/sparse_scenarios.csv)

The question is whether a specified severity contrast survives the loss of common ratings, and how informative its interval remains when it does. The earlier 1,800-rating comparison changed panel size, workload and direct overlap together. Median width increased from 1.683 to 2.093 logits even though coverage was close to nominal in both designs. The new conditions separate those questions. **Replicate zero tests the implementation. It does not estimate coverage, detection power or a minimum sample size.**

### Which boundaries matter?

1. **Observed links.** Each work belongs to one person. `shared` counts works both target raters scored. `cut` is the smallest number of whole works whose removal disconnects them in the rater–work graph. A work scored by 60 raters counts once. Zero means no path, one means that losing a single specific work can sever every path, and two or more means any one work can be lost without disconnecting this pair. These are assignment properties. They ignore tasks, groups, score directions and precision. The columns with the prefix `planned_` include scheduled ratings with missing scores.
2. **The contrast in the fitted design.** A separate check removes a work intercept by centering the design within each work. Adding the target as a row must leave the matrix rank unchanged. The group check uses rater-by-group levels and common task effects. This checks identification from the observations without relying on a common population location. The public assignment check distinguishes a contrast requiring that assumption (`common_location_only`) from a contrast still confounded with another facet (`unsupported`).
3. **Score support.** `after_endpoints` repeats the observation check after excluding works scored entirely at the minimum or maximum. Extreme scores, one-way differences, an unused category within a rater and an unused category across the entire scale are different probes. [Fischer (1981)](https://doi.org/10.1007/BF02293919) gives a directed-graph result for dichotomous Rasch estimation. The present polytomous marginal model needs its own numerical and interval checks.
4. **Inference.** Record the adaptive numerical review, interval availability, conditional coverage and width separately. In group analyses, distinguish false positives at zero from detection at +0.5 logit. For example, in a [previous three-rater experiment](m5a_direct_overlap.md), 20 common works per school gave 479/500 coverage and 147/500 detection at +0.5. That design used five score categories.

### Simulation conditions

The ordinary target is R01 minus R00 in severity logits, usually +1.2. The reference panel has 60 raters, 30 ratings each and 900 persons. In five rounds, rater i shares a work with i+1. In ten further rounds the partner is i+7, modulo the panel size. Each rater serves once in each position in a round. The default population is normal with mean zero and SD 1.5. Rater severities are −0.6 and +0.6 for the focal pair in ascending ID order, with the others evenly spaced from −0.75 to +0.75. The rating scale has scores 0–3 and thresholds −0.9, 0 and +0.9. Scores are conditionally independent before the specified perturbations. Direct MML estimates the population SD unless fixed, with no anchors, adaptive Gauss–Hermite quadrature and tolerance 1e-11.

| Design question | Cases | What changes and what stays fixed |
|---|---:|---|
| Panel size and workload | 4 | Cross 60 and 90 raters with 20 and 30 ratings each, always five direct common works. Total persons range from 600 to 1,350. Two cells have 1,800 ratings. |
| Low and high workload | 2 | 10 or 50 ratings per rater at 60 raters and five common works. |
| Direct overlap | 8 | 0, 1, 2, 3, 6, 8, 10 or 15 common works plus the reference value of 5 above. The remaining rounds use offset 7. Changing the mix also changes indirect routes. |
| Weak links between panels | 9 | Split by rater ID parity. Exchange partners to create 0, 2, 4 or 10 cross-panel works. At 2, omit one or both second ratings, omit two within-panel second ratings, force both crossing works to the maximum, or make every crossing favor the same side. |
| Common works rated by everyone | 14 | Use 0, 1, 3, 5, 6, 8, 10 or 20 common works with single scoring elsewhere. Repeat 5, 10 and 20 with double scoring elsewhere. At 5 with single scoring, also use fixed normal quantiles in the middle (40–60%), upper range (81–99%) or across the scale (5–95%). Total cost is 1,800 ratings. The number of distinct persons changes. |
| Tasks | 3 | Pair tasks by scoring position, confound task with rater parity, or reverse task assignments for a single work in the confounded design. Task difficulties are ±0.4. All three have 15 direct common works. |
| Category use and centrality | 4 | Collapse 2 into 1 for R00 alone or globally. Fit the R00-only data again with rater-specific PCM steps. Separately increase R01's two middle category logits by 1.5. |
| Missing second ratings | 3 | Remove exactly 180 of 900 second ratings at random, by lowest observed first score, or by lowest unobserved second score. Break ties at random. |
| Unequal exposure and population assumptions | 5 | Move ten assignments from each focal rater to two peers, generate standardized t(5) abilities, sort persons by ability across primary raters, fix SD to its true value, or increase the generating SD to 2.5 and estimate it. |
| Ordinary effect size | 2 | Zero and +0.5 logits supplement the reference +1.2. |
| Group differential facet functioning (DFF) | 6 | Cross zero and +0.5 with direct overlap in both groups, a disconnected second group, or two indirect links in that group. The target is (R01 − R00) in B minus the same difference in A. A has 480 persons and B has 420. Two shared tasks have difficulties ±0.25. Fit rater-by-group cells with SD fixed at 1.5. |

`links` denotes crossing works in the split-panel designs and all-rater works in the common-set designs. `operational` gives the planned number of ratings per ordinary work. `adjacent` counts offset-one rounds when that allocation applies. Double scoring outside the common set can add direct overlap. `effect` is the generating contrast before any score manipulation. Deliberate recoding, forced extremes and selective assignment are stress tests. Under misspecification the fitted scale can differ from the generating scale.

**Why these values?** [Wind and Jones (2018)](https://pubmed.ncbi.nlm.nih.gov/30147122/) found greater sensitivity to smaller link sets for rater estimates than for examinee and task estimates. [Wind and Ge (2021)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8377343/) compared 5, 10 and 20 additional shared performances and single versus double scoring elsewhere. Their differential rater functioning index differs from our group contrast. We hold rating cost fixed. [Wind (2022)](https://doi.org/10.1080/15366367.2021.1942672) motivates varying the pairing of raters as well as their workload.

The most informative common set depends on the population and model. [Myford and Wolfe (2000)](https://www.ets.org/research/policy_research_reports/publications/report/2000/hsdy.html) found stable linking with high-scoring recordings in a speaking test. [Wind and Jones (2018)](https://doi.org/10.1111/jedm.12173) found no systematic precision effect of range mismatch in a classroom study. [Casabianca et al. (2023)](https://www.ets.org/research/policy_research_reports/publications/article/2023/kgum.html) found a benefit from larger sets covering the score scale in a different response model. The three quantile conditions vary latent ability, so the realized scores can overlap.

### Matched checks and interpretation

With two ratings per work and even workloads, the number of cross-panel works must be even. The sum of workloads on one side counts each internal work twice and each crossing once. Losing one second rating creates a single surviving link. If exactly 180 of 900 second ratings are selected uniformly for deletion, the probability that all k specified crossing works lose their second rating is C(180,k) / C(900,k). It is 3.982% for two and 0.156% for four. This is an analytic lower bound on disconnection under that deletion mechanism. Targeted losses can behave differently.

| Matched designs in the dry run | What the contrast check found |
|---|---|
| 1,798 ratings, both focal raters still at 30, no direct overlap | Two missing within-panel ratings left two crossing works. Losing both crossing ratings instead left no path and the interval was withheld. |
| 15 common works, the same two tasks | Rater and task were inseparable under complete nesting. Reversing tasks on one work restored rank. One work then carried the distinction. |
| Same recoded ratings, with R00 missing category 2 | Shared RSM steps allowed an interval. Rater-specific PCM steps did not. A global gap also blocked the RSM interval. |
| Eight pooled direct overlaps, all in group A | With no route in B, the difference of differences was withheld. Two indirect links in B restored observation support at both effect sizes. |
| Two crossing works, both scored at the maximum | Removing endpoint works erased the connection. The marginal fit still returned an interval. |

On the disconnected assignment, fixing R02 alone left the contrast dependent on the common-location assumption. Fixing R02 and R03, one per panel, made the contrast anchor-dependent. Fixing R01 and R00 determined the contrast by construction. These are design checks with arbitrary zero values. No adaptive fit used these anchors. [Wind, Jones and Wesolowski (2026)](https://doi.org/10.1111/jedm.70053) also distinguish student and rater stability under group anchoring.

Of the 60 dry runs, 54 had observation support and 52 returned an interval. Five contrasts required the population assumption, one was confounded with task, and two failed category support. Four of the eight withheld intervals passed numerical review. Checks of the independent design matrix agreed with the assignment audit for all 60 designs at both replicate IDs 0 and 1. Only replicate zero was fitted. These heterogeneous controls should never be pooled into an availability estimate.

### Reproduction and planned evaluation

Use the installed development build and versions specified in the preceding section. Keep the three validation scripts together. Give each invocation a new output path. The first command audits all designs without a fit, the second reproduces the saved trial, and the last selects a matched comparison.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -I validation/sparse_scenarios.py assignments.csv
python -I validation/sparse_scenarios.py trial.csv --fit
python -I validation/sparse_scenarios.py matched.csv --case cut_lose_internal --case cut_lose_both --rep 1
```

Seed 2026121503 and the replicate number determine separate streams for abilities, potential ratings, omissions and heavy tails. Common person and rater indices share draws across conditions. Reserve replicate IDs 1 onward for performance evaluation. Keep the structural and score controls separate from correctly specified coverage experiments. Start with the four panel cells and matched overlap and bridge designs. Compare paired outcomes by replicate and report each design separately. Static group DFF and [longitudinal severity drift](https://doi.org/10.3758/s13428-022-01997-z) have distinct targets.

For a first experiment with 500 independent replicates per selected design, retain every failed fit and withheld interval in the availability denominator. The existing project criterion requires the lower 95% Wilson limit for availability to reach 80% (at least 418/500). Compute coverage among returned intervals with its actual denominator. The entire 95% Wilson interval must lie within 92–98% (472–483 covered **only if 500 are returned**). Zero returns leave conditional coverage undefined. These are project criteria for individual designs. They provide no simultaneous guarantee across a grid.

Also report signed bias, RMSE, empirical SD, average SE, interval width, both directions of noncoverage, false positives, power, numerical retries and reasons for withholding. At 95% coverage, 500 returned intervals imply about 0.97 percentage points of Monte Carlo standard error. A separate study aiming at 0.5 percentage points needs about 1,900 returns at that coverage. Choose the repetition count in advance, following [Morris, White and Crowther (2019)](https://doi.org/10.1002/sim.8086).

## Matched sparse rating experiment

**Audit update.** See the [independent R fits, controlled follow-up and numerical checks](sparse_audit.md).
The old screen is reproduced to document the original plan. Current summaries use rates
and Wilson limits. The original `decision` column is historical and does not qualify
an interval, certify a method or define a minimum workload.

The first replication study uses 13 of the 60 designs. The choices of 60 and 90 raters, workload, generating SD, step values, effect sizes and seed are local design choices. Each design has 500 attempts, with replicate IDs 1 to 500 and seed 2026121503. The four-category RSM has thresholds of -0.9, 0 and 0.9 logits. Each person contributes one work, with two planned ratings. Person abilities follow a common normal distribution with mean zero and SD 1.5. The analysis uses direct marginal maximum likelihood with estimated SD, a fixed zero population mean, adaptive quadrature and relative tolerance 1e-11. The estimand is severity R01 minus R00, with a pointwise 95% interval. The true difference is +1.2 logits except for the zero and +0.5 conditions.

- **Panel size and workload.** Cross 60 and 90 raters with 20 and 30 ratings per rater. The focal pair shares five works in all four conditions. The 60-by-30 and 90-by-20 conditions each cost 1,800 ratings.
- **Direct overlap.** At 60 raters and 30 ratings each, compare zero and 15 shared works against the reference of five. Indirect paths change with the assignments.
- **Links between panels.** Two or ten works connect the panels. Under the two-link design, remove one or both second ratings on the linking works, or two second ratings within a panel. The latter two conditions both retain 1,798 ratings and the focal raters retain 30 each. Losing both links is a negative control.
- **Detection.** The reference design is repeated at true differences of zero and +0.5 logits. The proportion of returned intervals excluding zero is a false positive rate at zero and power otherwise. Also record the number of rejections divided by all attempts.

Across designs the same replicate ID shares ability draws and potential response uniforms for common person and rater indices. [Matched comparisons](evidence/sparse_paired.csv) use the second design minus the first, pairing by ID and counting one-sided returns separately. For estimate, width and coverage changes, only replicates with both intervals enter the calculation. The median of paired width changes can differ from the difference of design medians. Monte Carlo SEs for mean changes use the sample SD of within-replicate differences. The [endpoint diagnostic](evidence/sparse_endpoint_support.csv) groups results by whether an observed path would remain after removing works scored entirely at one endpoint. These are descriptive strata selected on realized scores. No works were removed from the primary fits on this basis.

### Results across 6,500 attempts

All fits completed. Each of the 12 connected designs returned 500 intervals. Ten met both prespecified criteria. For each design, the lower 95% Wilson bound for availability had to reach 80%, and the entire 95% Wilson interval for coverage among returned intervals had to fall within 92–98%. Both 90-rater designs had lower coverage bounds below 92%. Both intervals still include 95%. These results provide no general cutoff for panel size or workload.

| Raters | Ratings per rater | Covered / returned | Coverage (95% Wilson) | Bias | RMSE | Median width | Power |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 60 | 20 | 478/500 | 95.6% (93.43–97.08) | +0.144 | 0.584 | 2.223 | 65.2% |
| 60 | 30 | 483/500 | 96.6% (94.62–97.87) | +0.083 | 0.455 | 1.829 | 81.2% |
| 90 | 20 | 470/500 | 94.0% (91.56–95.77) | +0.145 | 0.621 | 2.212 | 66.2% |
| 90 | 30 | 467/500 | 93.4% (90.88–95.26) | +0.085 | 0.495 | 1.825 | 78.0% |

*Note.* The focal pair shared five works. Bias, root mean squared error (RMSE) and width are in logits. Power is the proportion of intervals excluding zero when the true difference is +1.2 logits.

At the same cost of 1,800 ratings, the 60-by-30 design had narrower intervals than the 90-by-20 design. The paired mean change in width was −0.395 logits (Monte Carlo SE 0.005), the change in bias was −0.062 (SE 0.023) and power rose by 15.0 percentage points (SE 2.3). Within each panel size, increasing workload from 20 to 30 reduced mean width by about 0.40 logits. At either fixed workload, moving from 60 to 90 raters changed mean width by less than 0.007 logits.

![Coverage and median interval width by workload, shared works and cross-panel links at +1.2 logits](evidence/sparse_coverage.png)

**Shared works and missing links.** For 60 raters scoring 30 works each, median width was 2.003, 1.829 and 1.692 logits with zero, five and 15 shared works, respectively. Bias rose from +0.072 to +0.116 across these assignments. At 1,798 observed ratings, losing two within-panel ratings preserved both links and yielded 500 intervals. Losing both cross-panel links left the contrast dependent on the common population assumption. All 500 intervals were withheld and conditional coverage is undefined. In the two-link and one-link designs, removing endpoint works in the diagnostic would break the path in 44 and 136 of 500 replicates, respectively.

**Detection.** With five shared works in the 60-by-30 design, the false positive rate was 4.0% (20/500, 95% Wilson interval 2.60–6.10%). Power was 20.0% at +0.5 logits (100/500, 16.73–23.73%) and 81.2% at +1.2 logits (406/500, 77.54–84.38%). An interval containing zero does not establish equivalent severity.

**Verification and limits.** A second score calculation and a graph check agreed for all 6,500 data sets. For replicate 1 of each connected design, the maximum relative difference between the adaptive and continuous-integration SEs was 0.000211%. Base R independently reproduced the primary summaries and paired comparisons from the Python records. The study evaluates one correctly specified MML model. It does not establish performance under misspecification or compare estimators.

### Reproducing the matched study

[Unrounded records](evidence/sparse_coverage.csv.gz) · [Runtime and source hashes](evidence/sparse_coverage.json) · [Per-design results](evidence/sparse_summary.csv) · [Reasons for withholding](evidence/sparse_reasons.csv) · [Continuous integration](evidence/sparse_continuous.csv)

The study uses the installed mfrmpy 0.4.0 development wheel with SHA-256 `26f124d3a6c07fd1cbb409345c5600fa4347df5c7414407599f0126eab646cec` on macOS arm64. Python 3.12.6, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1 and PyArrow 26.0.1. The commands below run from the directory containing `validation/`. Leave files in their original relative locations. Use a dedicated environment with this wheel installed.

```sh
python -I validation/summarize_sparse_coverage.py validation/evidence/sparse_coverage.csv.gz --check validation/evidence
Rscript --vanilla validation/check_sparse_summary.R validation/evidence/sparse_coverage.csv.gz validation/evidence
```

The frozen archive contains the original runner. The development runner has additional error checks and a different source hash. Reuse the archived scripts to resume an original run. These two checks only recalculate summaries. The second uses base R and stats. The following optional audit regenerates scores by adjacent-category odds, checks graph connectivity after removing endpoint works and refits replicate 1 for each design. It integrates over the real line to check the observed-information SE at the fitted point, including the log SD coordinate. A missing second rating contributes a likelihood factor of one.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -I validation/check_sparse_coverage.py validation/evidence/sparse_coverage.csv.gz continuous.csv --all-scores
```

To generate fresh results, choose a new CSV path. Resume with the same path and matching JSON file. Changes to the study sources, engine or recorded runtime prevent mixing runs. The last command is optional and uses the wheel's figures and word extras, ReportLab and pypdf. The script reuses the candidate's internal table writers for the aggregate results.

```sh
python -I validation/sparse_coverage.py new-run.csv --workers 8
python -I validation/summarize_sparse_coverage.py new-run.csv --out new-tables
python -I validation/render_sparse_coverage.py new-run.csv new-report
```

## TAM・ConQuestとの比較

M2の2,000データを同じ乱数から再生成し、両ソフトに同じ評定を渡した。母平均0・分散1を固定し、課題・評価者・共通ステップをそれぞれ和ゼロとする7自由座標を使う。TAM 4.3.25は `A` 配列、ConQuest 5.47.5は `lconstraints=items` と母集団係数・分散の固定で表す。ConQuestのこの版では母平均の固定ファイルで切片にインデックス1を指定し、各適合で出力の母平均と分散を確認する。両者は−8〜8の等間隔161点で積分する。比較に使うmfrmpyの区間は、既存の厳しいEM停止条件・GH31の保存結果。[TAMマニュアル](https://alexanderrobitzsch.github.io/TAM/reference/tam.mml.html)・[ConQuestコマンドリファレンス](https://conquestmanual.acer.org/s4-00.html)

R3は−R1−R2なので、評価者の自由係数に対する R3 − R1 の重みは (−2, −1)。両ソフトの点推定で全共分散を使い、同じ点ごとの95% Wald区間を再構成する。TAMはカーネルで個人別の周辺尤度を再計算し、数値微分した観測情報の逆行列を用いる。ConQuestは `stderr=empirical` の `estimatecovariances` を使う。比較指標は再構成できた区間数とその被覆、同じデータに対する点推定と区間端点の差とする。mfrmpyの既定設定での返却判定はM2の結果表に示した。[TAMの再現コード](m2_external_tam.R)・[ConQuestの再現コード](m2_external_conquest.py)

両ソフトとも全2,000データで区間を再構成できた。真値1.2 logitを区間に含むかどうかは、データごとに3実装で一致した。

| 設計 | 各実装の被覆／500 | 被覆率（95% Wilson） | 各実装の区間幅の中央値（logit、小数3桁） |
|---|---:|---:|---:|
| balanced6 | 463 | 92.6%（90.0–94.6%） | 1.414 |
| balanced24 | 481 | 96.2%（94.1–97.6%） | 1.184 |
| chain24 | 470 | 94.0%（91.6–95.8%） | 1.317 |
| balanced60 | 470 | 94.0%（91.6–95.8%） | 0.948 |

厳しい停止条件のmfrmpyとの最大絶対差は、TAMが点推定0.0000992、区間端点0.0001315 logit未満、ConQuestが点推定0.0001001、区間端点0.0001351 logit未満だった。TAMとConQuestの対比標準誤差の最大絶対差は0.00000831 logit未満。既定のmfrmpyで勾配基準により保留した1,215データでも、両ソフトの厳しい適合設定で区間を再構成できた。同じWald区間の照合として、M2の被覆率と割付による区間幅の違いを確認した。[両ソフトの4,000適合の出力](evidence/m2_external_intervals.csv.gz)

ConQuestで初回のプロセス起動時に停止した4件は、同じデータ・設定で1件ずつ再実行して回復した。初回の終了状態は `first_attempt_reason` に残した。1,659件でカテゴリの観測範囲が組合せごとに異なるという警告があり、ConQuestは共通ステップでの適合を続けた。全件で240評定・60ケースと、固定した能力母平均0・分散1を確認した。

### 開発版での再推定と ConQuest の出力精度

[第1反復の再推定](evidence/m2_engine_refits.csv)は各設計の同じ240評定に限定した。mfrmpy 0.4.1.dev23 の固定標準正規 MML（GH31、`reltol=1e-10`）と、TAM 4.3.25、ConQuest 5.47.5・5.72.3 の差を比較した。3実装とも同じ向きの R3 − R1 を使い、評価者を自由座標から復元した。4設計での最大絶対差は次のとおり。区間端点から復元した Python の SE は元の Wald 区間と同じ情報である。

| 比較対象 | 点推定 | 対比の SE | 95%区間の端点 |
|---|---:|---:|---:|
| TAM 4.3.25 | 0.0000320 | 0.0000023 | 0.0000364 |
| ConQuest 5.47.5 | 0.0000325 | 0.0000042 | 0.0000366 |
| ConQuest 5.72.3 | 0.0000327 | 0.0000020 | 0.0000365 |

単位はロジット。各設計の1例では被覆率を評価できない。両版の ConQuest でカテゴリ数の警告が出た。共通段階の指定、60人・240評定と固定母平均・分散を確認した。

5.72.3 の実行では CSV の推定値と共分散が小数2桁になり、既定の共分散出力には行ラベルがなかった。[ACER の PRINT 仕様](https://conquestmanual.acer.org/s4-00.html)で画面用の桁指定はファイルに適用されない。推定後の係数と共分散をそれぞれ100万倍して別の CSV に出し、読み込み時に同じ倍率で戻した。これは出力の丸め対策であり尺度換算ではない。列順、行番号、6桁表示との一致、対称性、正定値を確認する。5.47.5 の結果は元の手順で再推定した。

開発用ツリーから[保存値の照合](m2_engine_check.py)を実行する。引数なしでは過去の2,000組の保存値だけを使う。2行目は実行環境の ConQuest 5.72.3 と R の TAM 4.3.25 で各設計の第1反復を新たに適合する。実行ファイルと新規の出力先を指定する。

```bash
python -m validation.m2_engine_check
python -m validation.m2_engine_check --refit /Applications/ConQuest/ConQuest --output fitted-intervals.csv
```

## mfrmr・rasch・eRmとの比較

同じ2,000データで、mfrmr 0.2.4の固定標準正規MMLと正確なCML、rasch 1.12.1のPCMLを適合する。mfrmr MMLはGH31と `reltol=1e-11` を指定し、公開APIのモデルベース区間を照合する。CMLは各受験者の観測済み評定の合計点を条件とし、PCMLは同じ人の応答対の合計点を条件とする。両者とも校正で能力の母集団分布を指定しない。CMLはmfrmrの条件付き情報、PCMLはraschが返す参加者単位のサンドイッチ共分散から、R3 − R1 の点ごとの95%正規近似区間を作る。各割付で返却数、条件付き被覆率、区間幅中央値、点推定のRMSEを報告する。既存のM2と同じ採用基準を使う。[mfrmrの公開仕様](https://cran.r-project.org/web/packages/mfrmr/index.html)・[raschのモデルと共分散](https://drjoshmcgrane.github.io/rasch/reference/rasch_mfrm.html)

PCMLには共通ステップを指定するために `Rubric` を単一水準にし、ItemとRaterを加法的な相に指定する。校正に使った得点と0〜3の尺度を全適合で照合する。PCML区間は各課題・段階でR3−R1を取り、その平均の分散に仮想項目閾値の全共分散を使う。eRm 1.0-10の `LRSM` は各設計の第1反復で独立にCMLを照合する。観測されない尺度端点がある場合、全セルが0点または3点の行を加えて適合前の自動変換を防ぐ。それぞれ合計点を条件とした応答パターンが一通りなので、CMLへの尤度寄与は1。元の得点行列を適合後にも確認する。[eRmの公開仕様](https://cran.r-project.org/web/packages/eRm/index.html)・[再現コード](m2_external_conditional.R)

| 割付 | R実装・推定法 | 返却／500 | 被覆／返却（95% Wilson） | 区間幅中央値 | 点推定RMSE |
|---|---|---:|---:|---:|---:|
| balanced6 | mfrmr MML | 500 | 463/500（90.0–94.6%） | 1.414 | 0.393 |
| balanced6 | mfrmr CML | 493 | 474/493（94.1–97.5%） | 3.254 | 0.922 |
| balanced6 | rasch PCML | 493 | 409/493（79.4–86.0%） | 2.486 | 0.955 |
| balanced24 | mfrmr MML | 498 | 479/498（94.1–97.5%） | 1.184 | 0.309 |
| balanced24 | mfrmr CML | 500 | 478/500（93.4–97.1%） | 1.620 | 0.412 |
| balanced24 | rasch PCML | 500 | 467/500（90.9–95.3%） | 1.554 | 0.418 |
| chain24 | mfrmr MML | 498 | 468/498（91.5–95.7%） | 1.317 | 0.370 |
| chain24 | mfrmr CML | 500 | 468/500（91.1–95.4%） | 2.203 | 0.609 |
| chain24 | rasch PCML | 500 | 456/500（88.4–93.4%） | 2.105 | 0.618 |
| balanced60 | mfrmr MML | 497 | 468/497（91.7–95.9%） | 0.948 | 0.255 |
| balanced60 | mfrmr CML | 500 | 467/500（90.9–95.3%） | 1.072 | 0.296 |
| balanced60 | rasch PCML | 500 | 468/500（91.1–95.4%） | 1.071 | 0.298 |

区間幅とRMSEの単位はlogit。RMSEの分母は点推定が得られた反復。CMLとPCMLが二重採点6人で推定値を得た同じ493データに限定しても、厳しい停止条件のmfrmpy MMLのRMSEは0.394 logitだった。CMLはこの割付で96.1%を被覆して事前基準に適合した。区間幅中央値はMMLの約2.3倍だった。raschのPCMLと参加者単位サンドイッチの組合せでは、この割付で被覆率が83.0%だった。24人の設計では、両条件付き推定法とも、対象のR1・R3に直接の重複がある均等割付で区間が狭かった。[6,004適合と負の対照の出力](evidence/m2_r_comparison.csv.gz)

mfrmr MMLと厳しい停止条件のmfrmpyの点推定の最大差は0.000075 logit未満で、両者が区間を返した1,993件の被覆判定はすべて一致した。mfrmrはカテゴリ情報を弱いと判定した7件で区間を保留した。二重採点6人ではCMLとPCMLが同じ7反復を保留した。CMLでは有限な最尤解の存在検査が境界方向を検出し、PCMLでは情報行列が特異だった。R3が孤立した負の対照ではCML・PCMLとも非識別を報告し、mfrmr MMLの区間も保留された。

eRmで独立に照合した4例では、mfrmr CMLとの最大差は点推定0.000012、区間端点0.00020 logit未満だった。この照合は尺度と条件付き尤度の実装を確認するもの。Rパッケージ間の性能結果は、この加法RSM・標準正規の生成条件と指定した区間法に対応する。

## eRmでの4相・5相とM2全反復の照合

受験者を1相と数えると、M2は受験者・課題・評価者の3相。eRmでは1受験者を1行、課題×評価者×採点基準などの観測された組合せを1列として、未採点を `NA` にする。設計行列 `W` の各行を組合せと評点に対応させ、その評点までの対数オッズに課題難度、評価者の厳しさ、採点基準の難度などが加法的に入るよう符号と制約を指定する。受験者能力は各受験者の観測済み評定の総点に条件づけて消去する。共通ステップには `LRSM`、採点基準ごとに異なるステップには `LPCM` を使う。[LRSMの仕様](https://search.r-project.org/CRAN/refmans/eRm/html/LRSM.html)・[LPCMの仕様](https://search.r-project.org/CRAN/refmans/eRm/html/LPCM.html)

60人の合成評定で、同一の尺度・制約を用いたmfrmr CMLと評価者差 R2 − R1 を照合した。各例の差の生成値は0.9 logit。

| 相とモデル | 評定数 | eRmの推定（logit） | eRmの95% Wald区間 |
|---|---:|---:|---:|
| 受験者・課題・評価者・採点基準、4相RSM | 480 | 0.924 | 0.665–1.182 |
| 同じ4相、採点基準別ステップのPCM | 480 | 0.838 | 0.585–1.092 |
| 採点時点を加えた5相RSM | 960 | 0.917 | 0.734–1.100 |

3例の最大絶対差は、点推定0.0000014、区間端点0.0000091 logit未満だった。CMLで必要なのは、追加した相の効果が条件付きデータで識別できること。例えば全評定で学校が受験者ごとに一定なら、学校の主効果は受験者能力と一緒に条件づけで消える。相の組合せが増えると応答行列が広くなり、条件づけで残る応答パターンに応じて計算負荷も増える。上の検証は加法的な位置効果と単位傾きで行った。[4相・5相の照合結果](evidence/erm_multifacet.csv)

既存のM2全2,000データにもeRm 1.0-10を適合した。有限なCML解を比較できた1,993件で、mfrmr CMLとの点推定の最大差は0.000090 logit未満、区間端点の最大差は0.00290 logit未満で、被覆判定は全件一致した。4割付の被覆数は順に 474/493、478/500、468/500、467/500 だった。

残る7件は二重採点6人のデータだった。mfrmrの保留を受けて元の評定の条件付き応答パターンを列挙し、線形計画による凸支持の検査で全件に有限なCML解が存在しないことを確認した。eRmの4件はヘッセ行列から区間を計算できず、3件は20.6〜38.5 logitの評価者差と大きい標準誤差を返した。これらは元の数値と保留理由を保存し、区間の被覆率の分母から除いた。eRmはCMLの比較実装として使い、疎な設計では有限解の存在確認を併用する。[eRm全2,000件](evidence/m2_erm_intervals.csv.gz)・[有限解の照合コード](m2_erm_qualification.py)

## 再現

リポジトリのルートで実行する。計算環境は macOS arm64、Python 3.12.13、NumPy 2.5.5、SciPy 1.18.1、pandas 3.1.1、PyArrow 26.0.1。エンジンは `ad3748f` の共有実装で、割付の判定はM1の開発版 `check_rater_contrast()` を使った。

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -m validation.m2_sparse_intervals run /tmp/mfrmpy-m2.csv --workers 8
python -m validation.m2_sparse_intervals summarize /tmp/mfrmpy-m2.csv
python -m validation.m2_sparse_intervals control
python -m validation.m3_anchor_sensitivity /tmp/mfrmpy-m3.csv
```

保存済みの集計は `summarize validation/evidence/m2_sparse_intervals.csv.gz` で再計算できる。実験を途中から続けるには、同じコード・依存バージョンで同じCSVを指定する。保存済みの反復を読んで不足分を計算する。M3のコマンドは0.2.1の反復を読み、3種のアンカー条件を追加する。[M2の再現コード](m2_sparse_intervals.py)・[M3の再現コード](m3_anchor_sensitivity.py)

TAMとConQuestを再実行する場合は、R 4.6.1・TAM 4.3.25と、利用環境のConQuest 5.47.5を用いる。

```sh
python -m validation.m2_external_conquest generate /tmp/m2_ratings.csv
Rscript --vanilla validation/m2_external_tam.R /tmp/m2_ratings.csv /tmp/m2_tam.csv 4
python -m validation.m2_external_conquest /Applications/ConQuest/ConQuest /tmp/m2_ratings.csv /tmp/m2_conquest.csv 6
python -m validation.m2_external_conquest combine /tmp/m2_tam.csv /tmp/m2_conquest.csv /tmp/m2_external.csv.gz
python -m validation.m2_external_conquest summarize /tmp/m2_external.csv.gz validation/evidence/m2_sparse_intervals.csv.gz
```

ConQuestで一時的に失敗した行は、その合成データを抽出し、別のCSVに再実行結果を保存する。成功を確認したCSVは `combine` の末尾に追加でき、初回の失敗理由も出力に残る。

mfrmr・rasch・eRmも同じ `m2_ratings.csv` を使用する。各パッケージの指定版をRのライブラリから読み込める状態で実行する。

```sh
Rscript --vanilla validation/m2_external_conditional.R /tmp/m2_ratings.csv /tmp/m2_conditional.csv 8
Rscript --vanilla validation/m2_external_conditional.R /tmp/m2_ratings.csv /tmp/m2_erm.csv 8 erm
python -m validation.m2_erm_qualification /tmp/m2_erm.csv validation/evidence/m2_r_comparison.csv.gz /tmp/m2_erm_checked.csv.gz
Rscript --vanilla validation/m2_external_conditional.R multifacet /tmp/erm_multifacet.csv
```
