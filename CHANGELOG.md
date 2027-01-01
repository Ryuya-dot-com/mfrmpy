# Changelog

## 0.5.0 development preview

### 0.5.0.dev70

- [Check MML constraints, PCM weights and second readings](docs/python_library.md#compare-references-and-verify-second-readings).
  Retain the requested MML location choice on new fits. Old projects keep
  the resolved constraints. No fitting or selection defaults changed.
- Analysis.with_fair_average selects a person score reference.
  Analysis.with_selection_ledger checks a two-reader allocation without
  lifting holds. Both return a saveable analysis without refitting.
- Count shared people or works in a network, split Pathway maps by facet,
  and use a single-rater HTML card. Shared qualifications appear together
  in HTML and explained editable tables. Numerical exports keep all fields.

### 0.5.0.dev69

- [Read person Fair Averages on the Wright map](docs/python_library.md#read-the-person-histogram-on-a-wright-map).
  Histogram bins count reportable person locations. Tile colours show retained
  FairM scores when available. The explicit panel view keeps its dot and band options.
- Long Wright and Pathway labels now keep distinguishing text next to the
  points. Full labels remain in the data and measures table.

### 0.5.0.dev68

- Use a visible level key on crowded maps. Compare anchor scenarios at a
  common origin without magnifying negligible differences.
- Keep selection restrictions on detached figures, tables and exports.
  Wide HTML tables print with repeated labels. Regular two-level comparisons
  fit one editable panel in explained mode. [Choose a report](docs/python_library.md#share-a-comparison-without-losing-its-scope).
- Show the fitted MML location setting and link repository-only examples
  and validation records to the matching archived sources.

#### Upgrading from 0.4.1

**Refitting the same data can reverse an MML contrast.** Opening a project
keeps the saved calibration. Preserve your original project before updating.
For ordinary unanchored additive MML with automatic population mean and no
dummy facets or joint fit, the mean is still fixed at zero. The first selected
facet now has a free overall location. In 0.4.1 the facet means were constrained
to zero. This changes the model. It is independent of the sign convention
used by `compare_raters`. The default tolerance for the new fit is 1e-11.

For example, let B rate 1,000 people and A rate the first 10 in each block
of 100. Within every ten, B gives 1 to the first eight and 0 to the rest.
A gives 1 to all but the eighth. With fixed population SD 1 and tolerance
1e-11 the severity contrast A minus B changes from +2.364 to −0.901 logits.
These conditional results do not establish which assumption is appropriate.
Choose constraints for your design before inspecting the contrast.

- To reproduce the former automatic fit, use `noncenter_facet="Person"`
  with the original data, coding, population and numerical settings.
  For other fits check `NoncenterFacet` in `analysis.summary()` first.
- [Recheck a saved fixed-SD interval](docs/python_library.md#recheck-a-saved-fixed-sd-interval)
  at the stored point. A failed review still withholds the interval.
  Refit a joint interaction explicitly when a new fit is required.
- Keep rating selection, estimate direction, units, use and any hold reason
  with shared results. Use short unique pseudonyms before distribution.

### 0.5.0.dev67

- [Selection and reporting](docs/python_library.md#decide-whether-a-comparison-can-be-used).
  Apply declared selection holds to requested intervals, joint interactions,
  group differences and anchor sensitivity, including reopened analyses.
  Missing or unexpected assignments flag the comparison direction even
  when no work columns were specified.
- Check numeric person IDs across calibration and scoring files. Accept
  empty hidden display cells after a CSV round trip. Reject selected
  column names that would overwrite the row audit.
- Use stable upper tails for G/D intervals and chi-square probabilities.
  Accept column-name sequences in `read_ratings`, reject duplicate names
  in ZIP exports and link the development wheel to the main guide.

### 0.5.0.dev66

- `check_reader_step_ties` conditions on each reader's category use
  for each criterion and task.
- With `rater`, `plan_scoring_experiment` assigns two readers per work
  to the same rubric and display. `prepare_second_criterion` prepares
  the display after the first grades are locked. `compare_reader_experiment`
  [checks separately recorded measurements and grade conversions](docs/python_library.md#separate-reader-steps-and-display-effects).

### 0.5.0.dev65

- [Check ties within a reader](docs/python_library.md#check-ties-and-separate-criterion-steps)
  with `check_within_reader_ties` on doubly rated work.
- `compare_raters` with `Pairwise-impression` can estimate separate
  criterion steps and show tie counts, variance boundaries, and
  missing-grade bounds. Shared steps remain the default. The four
  comparison tables are available as result properties.
- Refine four-component estimates near zero before reporting intervals.
  This may change the previous boundary decision in either direction.
  To reproduce the earlier numerical settings, use 0.5.0.dev64 with
  shared steps.

### 0.5.0.dev64

- [Check missing marks and unequal panels](docs/python_library.md#missing-marks-and-unequal-panels)
  in `compare_raters` with `estimator="Pairwise-impression"`. Default
  `missing="hold"` and `pair_weighting="person"` retain the earlier
  policy. Independent losses need an explicit declaration and a plan.
  Duplicate planned cells must be resolved first.
- Use sparse calculations for [wide reader panels](docs/analysis_scope.md#incomplete-reader-panels).
  A panel previously beyond the size limit may now yield a comparison.
  Existing `fit` choices and saved projects keep their meanings.

### 0.5.0.dev63

- [Separate persistent and temporary reader responses](docs/python_library.md#persistent-and-temporary-impressions)
  with `compare_raters(..., estimator="Pairwise-impression", target="severity")`.
  This opt-in composite likelihood uses a person-cluster sandwich SE.
  Keep `MML-impression` for the previous model. Existing `fit` settings
  and saved results are unchanged.
- [Plan and check a randomized rubric and display experiment](docs/python_library.md#randomize-rubric-and-display)
  with `plan_scoring_experiment` and `compare_scoring_experiment`.
  The four groups require separate records. Existing two-group tie
  comparisons keep their original interpretation.

### 0.5.0.dev62

- [Separate person, work and reader-by-work variation](docs/python_library.md#several-works-per-person)
  with `compare_raters`, `estimator="MML-impression"` and one named
  task in `work_facets`. Keep `work_facets=[]` with reader and criterion
  facets to reproduce the one-work analysis. Existing `fit` settings
  and saved results are unchanged.
- [Compare ties between planned scoring procedures](docs/python_library.md#compare-criterion-ties)
  with `compare_criterion_ties`. The diagnostic requires a separate design
  and never selects an estimator.

### 0.5.0.dev61

- [Model a reader impression](docs/python_library.md#model-a-reader-impression)
  with `compare_raters(..., target="severity", estimator="MML-impression")`
  for planned scores on one work per person. This opt-in comparison
  estimates work and reader-by-work variation. Other dependence can
  exaggerate contrasts. Existing model selections and saved projects
  retain their meanings.
- [Exchange assignments at fixed cost](docs/python_library.md#exchange-assignments-at-fixed-cost)
  with `plan_overlap`, optionally restricting eligible readers.

### 0.5.0.dev60

- [Distinguish independent readers from independent criteria](docs/python_library.md#reader-independence-and-criterion-dependence).
  `compare_raters` accepts `criterion_errors`. Omitting it retains the
  previous assumption. The evidence includes single-rating share,
  people with multiple readers and work-level counts.
- A full-rank conditional fit can report a first-order point for
  sensitivity. Its original interval stays with ordinary CML. Reversals
  hold the direction. [Numerical and simulation checks](docs/analysis_scope.md#step-distance-and-local-dependence)
- Adaptive estimated-SD MML can retry a failed stationarity check at a
  finer order when the two rules disagree on stationarity or covariance.
  All numerical limits remain in force. Prior saved results open without
  a refit. Use 0.5.0.dev59 to reproduce the earlier stopping rule.

### 0.5.0.dev59

- [Count people with one rating](docs/python_library.md#when-most-people-have-one-rating)
  before choosing a method. The conditional likelihood skips single marks
  before creating nuisance columns. The default estimator is unchanged.
- `analysis.jmle_bias_check()` partitions the point adjustment at the
  original fit. `refit_repeated=True` requests a separate sensitivity
  calculation for planned multiple-rating records. Existing calls keep
  the original estimates and intervals. [TAM comparison and limits](docs/analysis_scope.md#single-ratings-and-sign-reversals)

### 0.5.0.dev58

- [Check ratings per person and choose a primary estimator](docs/python_library.md#short-person-records).
  `check_design` adds `estimator_guidance` for a requested pair with rubric
  endpoints and a work key. `fit` retains the same defaults, estimates and
  ordinary intervals. `summary()` includes the range and median record length.
- `analysis.jmle_bias_check()` returns first-order sensitivity points
  for eligible additive RSM contrasts. There are no adjusted SEs or limits.
  A reversal now holds the overall reader direction. The ordinary JMLE
  result and its interval remain available for inspection.
- `compare_raters(..., target="severity")` retains estimated-SD MML as
  primary and reports the adjustment separately. An allocation hold keeps
  the MML coefficient in the audit table and omits it from the printed answer.
  Explicit `estimator="CML"` conditions on person totals in short planned
  records. It never substitutes a new primary analysis after a failed fit.
  [See the comparison on simulated ratings](docs/analysis_scope.md#short-record-bias).
  To reproduce the earlier table layout and decision rules, use the
  archived dev57 wheel with the same roster, selection and fit settings.

### 0.5.0.dev57

- [Check reader contrasts after anonymisation](docs/python_library.md#check-a-fit-after-relabelling-readers).
  RSM and PCM JMLE now use symmetric search coordinates, including group
  anchors and interaction margins. The objective tolerance is at most
  `1e-13`. Iterations, estimates and eligibility near a numerical limit can
  change. Use the archived dev56 wheel with the original settings to
  reproduce that optimizer path.
- MML facet and step SEs use exact affine derivatives. The audit identifies
  analytic information and includes log SD when jointly estimated.
  [Recheck fixed-SD intervals](docs/python_library.md#recheck-a-saved-fixed-sd-interval)
  after the engine update. Refit separate joint interactions explicitly.
- Read descriptive Infit and Outfit when fourth-moment degrees of freedom
  are undefined. ZSTD remains blank. Direct MML and JMLE now record the
  initial log likelihood. Earlier Direct logs can show zero change from
  a single recorded endpoint. Existing saved logs retain their original values.
- The internal population regression retains the first factor's full set
  of indicators without an intercept. Preparation retains fractional
  weights in the total. These settings remain outside `fit()`.

### 0.5.0.dev56

- Read `compare_raters(...).coverage` to separate shared people, works and
  matched marks. Planned and completed counts use the original assignment
  keys. Reader labels in the result follow the validated order.
- With score selection, quotas or an unknown rule, a valid sample median
  stays descriptive. Population bounds and severity remain on hold.
  The comparison now suppresses median bounds for unresolved matching
  or a roster discrepancy. See [the example](docs/python_library.md#what-was-actually-paired).
- Work and person means are kept as fractions through the median. Exact
  cancellation can remove an apparent direction due only to rounding.
  Logit estimators are unchanged. For the previous reporting rules use
  the archived dev55 wheel.

### 0.5.0.dev55

- Use `compare_raters` for one prespecified question. The evidence table
  uses positive values for higher scores by the first reader. Stored
  coefficients, native severity signs and estimation formulas are unchanged.
- Use `review_rubric` and `plan_workshop` directly. Prior review calls remain
  available for compatibility. Individual decision studies are archival.
- Use `mfrmpy.experimental.compare_with_reference` and `compare_with_pilot`.
  **Migration for multiple readers** affects the older dictionary calls too.
  Designate `primary_reader` or `pilot_reader` before scoring. Otherwise
  the corresponding contrast or calibration stays on hold. Without
  `reader_groups` and `person_order` the span uses joint pairwise bounds only.
  To reproduce dev54, use its archived wheel, or explicitly restore its
  busiest reader (first sorted ID on ties), first sorted pilot reader,
  sorted half-panels and original sorted person IDs as the historical plan.
  Preserve those roles when renaming. Never derive a new plan from grades.
- A copied criterion still blocks the paired interval. Its count of people
  with unequal grades is now computed before the hold.

### 0.5.0.dev54

- Pass an independent reference table to `check_rater_contrast` to compare
  two readers through a common blind reader. Check relative benchmark
  locations and observed group spans separately. Existing settings,
  estimates and saved results are unchanged. See the
  [blind rating example](docs/python_library.md#check-benchmark-groups-with-blind-ratings).

### 0.5.0.dev53

- Use a separate local pilot inside `check_rater_contrast` to assess threshold
  spacing and transfer. The review distinguishes incompatible spacing,
  agreement within the chosen tolerance and insufficient information.
  A second reader on the same benchmark work enables a separate exploratory
  comparison when each bank has a supported location span.
- Existing `step_spacing=None` and pairs of fixed limits retain their numerical
  behavior. Fixed limits carry a sensitivity warning. Existing saved estimates
  do not change. See [local calibration](docs/python_library.md#calibrate-threshold-spacing-locally).

### 0.5.0.dev52

- Check prespecified grade changes in a separate pilot with `check_rater_contrast`.
  A pilot result never sets `parallel_tasks=True`.
- Use matched readings and supported threshold spacing limits for an exploratory
  severity range when people perform differently across tasks. Without limits,
  describe the grade gap. Spread extra readings across people with
  `plan={"difference": ("A","B"), "crossover": "spread"}`.
- Existing comparisons, calibration and saved results retain their previous behavior.

### 0.5.0.dev51

- Plan both task orders with `plan={"difference": ("A", "B"), "crossover": True}`.
  Keep the full randomized roster, including primary assignments.
- Use `check_rater_contrast(..., compare_methods="crossover")` to inspect the
  observed grade gap. With documented parallel tasks, `parallel_tasks=True` also
  estimates an exploratory severity difference allowing shared errors on one work.
  Withhold the previous paired interval when readers share errors. Existing
  calibrations, model intervals and saved analyses are unchanged.

### 0.5.0.dev50

- Use `check_rater_contrast(..., work_facets=..., compare_methods="paired")` to inspect a
  matched logit difference with an exploratory delete-one-person interval.
  With a work key, `compare_methods=True` now includes this check and may hold a
  directional comparison that formerly passed. Older paired sensitivity decisions
  can be reproduced with 0.5.0.dev49. Calibration and saved model estimates are unchanged.
- Keep identical profiles, selection, assignment and missing-return warnings separate
  from the uncertainty check. A matched comparison cannot release a held model result.

### 0.5.0.dev49

- Plan a total number of extra readings before scoring with `allocate_double_ratings(..., plan=...)`.
  Reconcile the full plan and a separate log with `audit_double_ratings`.
  Keep missing returns separate from optional, grade-selected practice work.
- Omitting `plan` preserves the existing random assignment and review routes.
  Existing estimates, saved projects and `check_rater_contrast(..., additional=...)` use the previous rules.

### 0.5.0.dev48

- Read CSV headers before selecting columns with `read_ratings`. Existing DataFrame inputs remain supported.
- Declare `work_facets` on pair requests. Record `allocation`. Unknown allocation with different rosters or proficiency-based routing holds the MML interval. Inspect matched work counts, person-level median gaps, profile holds and sensitivity to estimator choice.
- Reopen prior fits without refitting. A newly detected identical rubric profile can withhold an earlier exploratory interval. Use the original wheel for historical output.
- Inspect comparator weights in coaching. Composition-sensitive confirmation is held.

### 0.5.0.dev47

- [Prepare original ratings](docs/python_library.md#start-with-the-original-records)
  and retain the selected group and occasion in the analysis output.
  `check_design` now accepts the optional `model` keyword used by `fit`.
  Existing settings still work. Pair checks distinguish shared IDs from
  matches on all other declared facets. Check the roster when only the
  requested two levels remain. Custom unit names replace “persons”
  in short MFRM summaries and overlap counts. Estimators and public function count are unchanged.

### 0.5.0.dev46

- [Choose an extension by question](docs/python_library.md#choose-an-extension-by-question).
  Thirteen exercises accompany the source distribution. Short summaries distinguish
  structural support, sampling holds, grade positions, population SDs, interaction
  directions, calibrated smoothing and selected scoring plans. Bayesian design
  checks also flag input issues before saving. Public signatures and inference
  rules are unchanged.

### 0.5.0.dev45

- [Check each CSV and keep its outcome](docs/python_library.md#from-csv-to-a-report).
  Design summaries flag project input issues before fitting and show an indirect
  path or an action for unlinked groups. G/D summaries distinguish observed
  coefficients from selected projections. Estimators and public signatures are unchanged.

### 0.5.0.dev44

- [Find a missing practice example](docs/python_library.md#find-a-missing-practice-example)
  with `additional` inside `review["coaching"]`. The facilitator sees one
  proposed reading, a request for new work or a reason to stop. Use
  `Material` for related versions and `observed` for the separate grade log.
  Omit this option and column to keep the previous three-table result.
  The public function signatures and independent comparison are unchanged.

### 0.5.0.dev43

- [Read the workshop decision](docs/python_library.md#choose-a-scoring-workshop-focus)
  with `print(workshop)`. The same three tables remain available.
  Reader practice now uses exact adjacent grades for location, both ends
  for range and disagreement examples for extra splits. A missing example
  is a reason to collect appropriate work. Only location and boundary rows
  suggest a grade step.
- For independent confirmation, supply a stable `Source` column from
  one register in both initial and fresh grades. Without it the new
  `source_missing` status withholds the check. `source_overlap` and
  `source_conflict` also withhold it. Direct work or unit reuse still
  raises an error. Reproduce older unchecked results with 0.5.0.dev42.
  Public functions, estimates and the direction test are unchanged.

### 0.5.0.dev42

- [Choose a scoring workshop focus](docs/python_library.md#choose-a-scoring-workshop-focus)
  through `allocate_double_ratings(..., n=0, review={"coaching": {"levels": 4}})`.
  Check the same pattern on independent works with `confirm`. The existing
  `rubric` summaries, other calls, public functions and estimators are unchanged.

### 0.5.0.dev41

- [Choose additional readers for one difference](docs/python_library.md#choose-additional-readers-for-one-difference)
  with `check_rater_contrast(..., additional=4)`. The proposed cells are kept
  separate from observed support. Omit `additional` for the earlier result.
  No estimator, interval rule or public function name changed.

### 0.5.0.dev40

- Reuse ordered facet pairs in [design checking and fitting](docs/python_library.md#first-analysis).
  Omit `interval_requests` from `check_design` for its original whole-design screen.
- In [double-rating audits](docs/python_library.md#plan-and-audit-independent-double-ratings),
  inspect `summary` and the score-free `follow_up` before checking the log.
- Selected diagnostic table names now work directly as [output requests](docs/python_library.md#save-the-fit-before-diagnostics).
  Fair Average and reliability previously raised an error as output names.
  Existing output groups, stored analyses and interpretation restrictions still apply.
- [Individual decision studies](docs/decision_studies.md) are archived for
  reproduction. Their modules load only when requested. Ordinary allocation
  and the existing research calls retain their arguments. No public functions
  were added or removed.

### 0.5.0.dev39

- Use [local evidence](docs/decision_studies.md#estimate-conditional-errors-from-a-local-study)
  with `allocate_double_ratings` to bound conditional errors, distance
  to a panel model and risk on a fixed roster. Use the separate
  [finite portfolio](docs/decision_studies.md#stop-early-for-a-registered-finite-portfolio)
  option only for a prespecified performance-count criterion.
  Existing panel settings and public exports are unchanged.

### 0.5.0.dev38

- Add [sequential corroboration](docs/decision_studies.md#check-decisions-with-fallible-records)
  through `allocate_double_ratings` with `review["panel"]`. Validate
  disagreement, bound common errors and inspect forecasts against
  fallible references. Existing study and audit settings are unchanged.

### 0.5.0.dev37

- Use [paired form comparisons](docs/decision_studies.md#compare-original-and-revised-tasks)
  in `allocate_double_ratings` with `review["revision"]`. The research
  workflow compares separate performances and reports outcomes before
  and after independent near-cut verification. Other modes are unchanged.

### 0.5.0.dev36

- Inspect [prompt and rubric revisions](docs/python_library.md#review-prompts-and-rubric-boundaries)
  through the existing `allocate_double_ratings` review argument. For
  pilot-selected layouts an optional `min_separation` can end a weak
  field study after two fresh rounds. Omit both options to keep the
  existing plans, IDs and decision rules.

### 0.5.0.dev35

- Use [pilot screening](docs/decision_studies.md#screen-task-variants-near-the-cut)
  inside `allocate_double_ratings` to choose variants, protect required
  units and verify slopes on independent fixed pairs. The optional
  `grade_limit` reserves diagnostic and masked control costs. Omit
  the new options to reproduce earlier plans.

### 0.5.0.dev34

- Use [prospective layouts and common standard checks](docs/decision_studies.md#plan-shared-standards-and-check-transfer)
  in `allocate_double_ratings`. Keep fresh local risk panels in linked mode.
  Omit `field.design` and `history.link_spread` to keep existing behavior.

### 0.5.0.dev33

- Use `matched["field"]["history"]` in `allocate_double_ratings` to
  [reuse independent school-year records](docs/decision_studies.md#reuse-records-across-schools-and-years).
  Register transfer bounds and the number of planned approvals. Keep
  fresh local standards, risk checks and blinded controls. Omit `history`
  and `screens` to retain the previous workflow.

### 0.5.0.dev32

- Opt into independent performance units, same-route local calibration,
  residual checks and blinded controls in the live scoring batch with
  `matched["field"]` in `allocate_double_ratings`. Keep the original
  settings without `field` to reproduce prior plans. Review the
  [assumptions for live decisions](docs/decision_studies.md#check-dependence-and-drift-in-a-live-roster).

### 0.5.0.dev31

- [Calibrate tasks with different slopes](docs/decision_studies.md#calibrate-tasks-with-different-slopes)
  through `matched["floor"]["adaptive"]`. Use earlier waves to plan
  the next standards, then validate the complete rule with simultaneous
  task-specific lower bounds. Earlier settings, public functions and
  dependencies are unchanged.

### 0.5.0.dev30

- [Estimate a local slope bound](docs/decision_studies.md#estimate-a-local-slope-bound)
  with a mapping in `matched["floor"]`. Use local standards per task,
  or a supported range across tasks to include validation grades.
  The matched audit accounts for uncertainty before release.
- Numeric floors keep the earlier rule and identifiers. Public
  functions and dependencies are unchanged.

### 0.5.0.dev29

- [Cross scoring routes and plan an interim decision](docs/decision_studies.md#cross-scoring-routes-and-plan-an-interim-decision)
  through the existing matched settings. Lock the scoring routes, optional
  paired controls and the stopping rule before independent validation.
  A change requires a new policy ID and new validation data.
- Earlier calls without the new columns and settings use the same rule
  and identifiers. There are no new public functions or dependencies.

### 0.5.0.dev28

- [Confirm against local benchmark performances](docs/decision_studies.md#confirm-against-local-benchmark-performances)
  through the optional sequential `matched` setting of `allocate_double_ratings`.
  The new design allows either direction and requires separate matched
  validation before release. The benchmark grades and the candidate's
  performances have separate counts.
- Earlier calls, including `rubric` with `selection="decision"`, retain
  their original behavior. Public functions and dependencies are unchanged.

### 0.5.0.dev27

- [Plan for a correct decision and the remaining cost](docs/decision_studies.md#plan-for-a-correct-decision-and-the-remaining-cost)
  in `allocate_double_ratings`. The optional rubric setting
  `selection="decision"` evaluates task choice and early stopping,
  rechecks each rule against the original passage allowance, and returns
  planned correct confirmations and remaining costs. Its default
  `cost_weight` is .005. Live decisions still require independent validation.
- Existing information, fixed and binary settings retain their original
  defaults and result layouts. No new public functions or dependencies.

### 0.5.0.dev26

- [Use independent multilevel confirmation](docs/decision_studies.md#choose-the-next-rubric-task-from-earlier-responses)
  in `allocate_double_ratings`. Add `rubric` to the sequential settings
  for adaptive or fixed task choice, cost reservations, calibration and
  transfer bounds, and an independent local audit. Pilot outcomes are
  separate from live decisions. Keep the route ID on returned scores.
- Omit `rubric` to keep binary plans and tables unchanged. Public
  functions and dependencies are unchanged.

### 0.5.0.dev25

- [Certify one policy across four decision strata](docs/decision_studies.md#certify-one-policy-across-four-decision-strata).
  In `allocate_double_ratings`, the optional audit criterion can use a
  fixed joint test or sequential evidence. Integrated validation requires
  an independently justified conditional response envelope. Use a
  lower slope or independent calibration counts at known distances.
  Inspect best-case sample requirements before collecting data. Separate
  local controls can block approval. The optional direction screen
  can increase both confirmation workload and releases.
- Omit the new settings to retain the original simultaneous limits,
  grade proposals, result tables and plan identifiers. No new public
  functions or dependencies.

### 0.5.0.dev24

- [Plan independent confirmation one task at a time](docs/decision_studies.md#plan-independent-confirmation-one-task-at-a-time).
  In `allocate_double_ratings`, supply `review["release"]["sequential"]`
  instead of fixed probes to reserve a budget and request the next blind
  task for each active person. The number of holds and releases can
  change. Return cumulative evidence and stop at the first exit.
  Validate the locked policy locally when limiting errors among releases.
- Omit the new settings to retain prior behavior and identifiers.
  No new public functions or dependencies.

### 0.5.0.dev23

- [Check local calibration and errors among decided cases](docs/decision_studies.md#check-local-calibration-and-errors-among-decided-cases).
  Use `review["transfer"]` to adjust simultaneous step bands with paired
  bridge ratings. Unsupported readers can prevent decisions or dispatch.
  Use `review["release"]` to require independent confirmation. Its optional
  audit checks local errors among releases on both sides of the cut.
  Missing evidence or failed checks can increase holds. Fix settings
  before the first score and use the final decision column. Validation
  uses confirmed cases by default. With independently established probe
  calibration, predeclare `method="probe_bound"` in the audit and include
  wrong proposals even if the confirmation stopped them.
- Omit both settings to keep prior calls, output columns and plan IDs.
  No additional public functions or dependencies.

### 0.5.0.dev22

- [Choose a second reader or a new task](docs/decision_studies.md#choose-a-second-reader-or-a-new-task)
  in the existing `review` settings. Include `new_tasks` to compare
  eligible readers and independent performances, with a common error
  allowance and budget. Keep `Action` on returned assignments. Omit the
  new table to keep the previous review rules, columns and plan IDs.
- Bayesian facet fits now use float64 with PyTensor's Numba fast math
  disabled. Cached and newly compiled kernels previously produced
  different rounding during NUTS adaptation. A refit can change draws
  and diagnostic holds. Diagnostic limits are unchanged. Load a saved
  analysis for its original results. The previous candidate retains the
  old compiler behavior, which depended on the cache and workload.
- No new public functions.

### 0.5.0.dev21

- [Fit Bayesian random facets and hierarchical raters](docs/python_library.md#fit-crossed-random-facets-and-hierarchical-raters).
  With `method="Bayes"` give `random`, `hierarchy` or both. Use the same
  design settings in `check_design()`. PyMC is optional. Save the
  diagnostic state and results, including a hold on unsupported designs.
  A hierarchical reader shift is measured in grade positions.
- No public functions were added. Omit the new settings to reproduce
  existing calculations. Earlier saved files contain no Bayesian facet
  estimates. Refit from ratings only to request the new models.

### 0.5.0.dev20

- Plan [one blind review per held person](docs/decision_studies.md#decide-whether-another-reader-could-resolve-a-hold)
  with `allocate_double_ratings(review=...)`. External simultaneous
  calibration, a shared performance error model and a fixed eligible
  roster are required. Inspect all decisions, eligible pairs, possible
  outcomes and the capacity-constrained dispatch table. Reconcile an
  additional score with the original plan before updating the decision.
- Omit `review` for the previous prospective randomization and DataFrame
  result. Existing fits and saved analyses are unchanged. The public
  function list stays the same. Calibration-only prediction intervals still do not give
  individual pass probabilities.

### 0.5.0.dev19

- [Propagate independent anchor uncertainty](docs/python_library.md#allow-for-uncertain-anchors)
  through `fit(anchor_calibration=...)`. Inspect the calibration component
  of person predictions and its limits separately from individual precision.
- [Allow for external variance and task calibration uncertainty](docs/python_library.md#use-an-external-variance-sample)
  in one-task analysis and planning. A dictionary in `max_population_variance`
  supplies independent reference data. The new `task_calibration` option
  accepts a simultaneous rectangle. External evidence activates the adjusted
  binomial bands. Numeric ceilings alone retain the earlier calculation.
- All public function and method names are unchanged. Omit these new inputs
  to reproduce dev18 settings. Reopening older projects keeps their
  conditional results. Refit with external evidence to request propagation.

### 0.5.0.dev18

- [Anchored MML predictions](docs/python_library.md#predict-with-fixed-anchors)
  retain fixed locations and check all free parameters. Omitted integration
  orders now refine automatically for supported anchored fits. The default
  tolerance is 1e-11. Specify the former engine, order and tolerance to hold
  those settings constant. Keep dev17 and the original settings for exact
  historical output. Reopening does not refit a saved analysis.
- [One-task group comparisons](docs/python_library.md#use-all-three-rating-frequencies-for-one-task)
  use category bounds by default. Linear score diagnostics remain specific
  to the bounded-score method. An independently justified
  `max_population_variance` also returns the comparison without the bound.
  Use `score_margin` to request a separate decision in rating points.
  Planning uses the same rules. No public functions added.

### 0.5.0.dev17

- [Declare grades and selection](docs/python_library.md#keep-the-original-grades-and-the-sampling-rule)
  on existing functions. Use `rating_levels` for every rubric grade,
  including empty stages, and `missing_codes` for nonresponse.
  Previously a gap such as 0, 1, 99 could enter a paired comparison.
  Check source records before treating a code as missing.
- Save `first` on the roster or specify it in the audit. Without this
  information, an unplanned single mark has an unresolved role.
  Use `selection="planned"` on incomplete pairs only with justified
  exchange symmetry. A known directional bound yields sensitivity
  limits. Fixed score quotas require a separate design analysis.
- Binary two-rater JMLE intervals retain the complete-pair comparison
  with single ratings. Review counts, selection, and disagreement about
  zero before reporting. Reopening an old project applies current
  display rules. Refit from original scores to change coding or selection.
- The editable table for one binary two-rater coefficient difference
  places both methods, evidence counts and holds together. For declared
  grades, editable person tables show RawFairM. CSV retains the details.
- Conditional profile estimates now check the Newton step after initial
  convergence. Refit from the same data for the additional precision.
  Saved fits retain their existing numbers.
- [Single-task population comparisons](docs/python_library.md#compare-populations-using-calibrated-tasks)
  include distribution sensitivity when a normal core is specified.
  With external grounds for the previous assumption, set
  `sensitivity_bound=contamination` in both estimation and planning.
  For exact historical reproduction use dev16 and the original settings.
  No public functions added.

### 0.5.0.dev16

- [Calibrated group comparisons](docs/python_library.md#compare-populations-using-calibrated-tasks)
  invert the expected score for a normal population with known SD and
  no contamination. Check the method and actual width. Linear-score
  fields now apply only to mixtures. Incompatible score distributions,
  pattern conflicts and empty model intersections withhold decisions.
  Planning accounts for possible holds.
- Discrete grid sensitivity adds outer numerical bounds and a two-node solver.
- Group models choose free or centered means from the observed design.
  Use `group_scale(..., origin="reference")` for earlier priors and traces.
- Residual PCA checks every column. Recompute stability above 40 columns.
  Because the PCA implementation shares a source file with MML, saved
  fixed-SD comparisons may need a [repeat of the original interval
  request](docs/python_library.md#recheck-a-saved-fixed-sd-interval).
  This reuses the saved calibration. Keep the original file.
  To reproduce earlier calibrated intervals and diagnostics, use dev15
  with the original data and settings.

### 0.5.0.dev15

- [Calibrated task batteries](docs/python_library.md#compare-populations-using-calibrated-tasks)
  support discrete marginal maximum likelihood on multiple prespecified
  grids with three starts and equal-fit ranges. The separate interval
  allows a bounded fraction of departures from a normal core or an
  arbitrary population on a known finite interval.
- [Plan a calibrated comparison](docs/python_library.md#compare-designs-before-data-collection)
  under a fixed rating budget. Compare identification, coverage,
  practical power and withholding across tasks and populations.
- These two new standalone functions require external task calibration.
  Existing analyses, defaults and saved projects remain unchanged.

### 0.5.0.dev14

- [Group comparisons](docs/python_library.md#check-the-two-raters-and-the-population-distribution)
  now check directional disagreement. Strong asymmetry can withhold an
  earlier result. Profiles without common works include a comparison
  of fitted and observed response frequencies. For two fixed raters, a new normal profile estimates
  opposite offsets around an assumed common midpoint. With equivalent
  ratings, arbitrary latent distributions on a stated bounded interval
  have a separate conservative analysis.
- [Conditional severity](docs/python_library.md#conditional-severity-with-several-raters)
  uses exact conditional limits where feasible after removing auxiliary
  totals. Separation can return a one-sided interval. Use
  `interval="likelihood_ratio"` to request the previous calibration.
  Ordinal `method="shared_steps"` pools category counts under ignorable
  retention. The previous `rater_totals` conditioning remains available.
- [Planning](docs/python_library.md#plan-a-group-difference-before-collecting-scores)
  maximizes approximate decision probability at the current budget.
  Compare `minimum_variance` and the minimum cost under `required`.
  Simulation includes the symmetry check.
- Rerun these standalone analyses on the original ratings. For the exact
  previous screening, allocation and simulation rules use 0.5.0.dev13
  and the original settings. Ordinary JMLE, MML and saved projects retain
  their existing formats.

### 0.5.0.dev13

- [Conditional severity](docs/python_library.md#conditional-severity-with-several-raters)
  now conditions on auxiliary totals by default for binary scores.
  For ordinal scores use `method="rater_totals"` with shared offsets to
  condition on unordered scores. The profile method can retain a finite
  target on a reduced face. Unavailable nuisance estimates may be null.
  Ordinal profile fits share offsets across separate origins by default.
  Use `step_groups` to specify distinct scales.
- [Group planning](docs/python_library.md#plan-a-group-difference-before-collecting-scores)
  now discounts power and rejection probability for count failures.
  Inspect `normal_power` and `normal_reject_zero` for the previous formulas
  at a given allocation. Optional simulation includes all failed draws.
- [Linked population comparisons](docs/python_library.md#link-the-two-scoring-panels-with-common-works)
  check joint support when a population category is absent. Some previously
  withheld intervals are available. The unlinked count checks are unchanged.
- Rerun these analyses and design checks on the original ratings. For
  earlier binary profile estimates use `method="profile"` on regular panels.
  To reproduce all previous filtering, allocation and support rules, use
  0.5.0.dev12 with the original settings. Ordinary JMLE and MML calibration
  and the saved project format are unchanged.

### 0.5.0.dev12

- [Link scoring panels](docs/python_library.md#link-the-two-scoring-panels-with-common-works)
  with independent common works in `parallel_group_contrast`. The profile
  interval includes uncertainty in the link. Use `severity_bound` to allow
  a residual shift without reporting a unique point estimate. Omitting both
  options retains the dev11 shared-origin analysis.

### 0.5.0.dev11

- [Parallel group comparisons](docs/python_library.md#parallel-ratings-and-practical-group-differences)
  now use the full marginal likelihood and asymptotic profile limits by default.
  Point estimates, limits, group details and decisions can change. Use
  `method="legacy"` to recover the earlier moment calculation.
- Plan power, width, minimum costs and allocation with `plan_group_contrast`.
  Estimate severity with `conditional_rater_contrast` on incomplete panels.
  The design screen can suggest this option. Existing JMLE fits are unchanged.

### 0.5.0.dev10

- [Allocate and audit double ratings](docs/python_library.md#plan-and-audit-independent-double-ratings)
  and invert exact conditional tests of a binary rater-by-task contrast.
- Inspect retained ratings per person with `check_design()` and compare
  the binary two-rater conditional and profile JMLE gaps where available.
- Compare population means under an explicit parallel three-category
  model with a practical margin and conservative uncertainty bounds.
- Plan two-window reference budgets and inspect actual reference pairs.
- Refit person bootstrap samples to assess residual axes and subspaces.
  These opt-in analyses leave previous estimates and project files intact.

### 0.5.0.dev9

- Separate location linkage from local evidence for a population mean
  contrast with unknown group SDs. Neither establishes a global ordering.
- Integrate MML cell shifts jointly over each person's responses. Run
  `diagnose(outputs=[], bias_requests=...)` again for saved plug-in cells.
- Use joint information for JMLE facet-level screening intervals. The
  former fixed-nuisance error remains in `ConditionalSE` where available.
- Count earlier presentations of each recording in playback order. The
  schedule audit retains the previous check as `estimable_without_replay`.
- Suppress numerically unresolved residual PCA axes in tables and plots.
  Inspect the projection onto the tied subspace where available.

The base calibration is unchanged. Reopen saved results to refresh derived
tables and rerun design checks from the original rows. Use 0.5.0.dev8 and
the original settings to reproduce earlier displays.

### 0.5.0.dev8

- Report population variance ratios by median and equal-tailed limits on
  the log scale. Recompute from draws to replace earlier divergent means.
- Record fixed or external rater scales with PyMC draws. Symbolic scales
  and unmarked draws only support a conditional design audit.
- Require stable MML calibration at both integration orders before returning
  conditional score probabilities, including after reopening a project.
  For fixed-SD fits, check invariant combinations separately when score
  separation makes the full information matrix unstable.
- Center MML facet error covariance using the same denominator as the
  observed variance. Person EAP and conventional JMLE summaries are unchanged.
- Condition expected JMLE agreement on each observed panel total. The old
  fitted-person calculation is available separately as `PlugInExactPct`.

### 0.5.0.dev7

- Withhold ordinary MML locations and requested contrasts that move along
  score separation directions. This can affect predictions even if every
  facet level has mixed scores. Reopening a project checks the retained data
  without re-estimating parameters. Invariant points can still lack intervals.
- Check integer rating assignments and proposed repairs by exact elimination.
  Long chains can change the answer to whether a comparison is supported.
- Resolve small MINQUE(0) components before clipping. A zero relative
  denominator gives an undefined G, even when Phi is defined. Refit flagged
  older studies from the original ratings.
- MML pathway and bubble plots use posterior-integrated Infit. To reproduce
  the prior horizontal coordinate pass `statistic="Infit"`. JMLE plots and
  the names and formulas of the fit columns are unchanged.
- Resolve the stored score column for binary comparisons even when a facet
  is called `score_k`. For the original output use dev6 and the original
  settings in a separate environment with an unmodified project copy.

### 0.5.0.dev6

- Ordinary unanchored MML with the automatic mean setting now leaves the first
  selected facet uncentered. The normal mean remains zero. This changes the
  model and can reverse differences in unbalanced designs. For that new default
  the relative tolerance is 1e-11. To reproduce dev5 pass
  `noncenter_facet="Person"` with the original numerical settings.
  Existing projects retain their calibration. Recheck saved fixed-SD intervals
  with `analysis.diagnose(outputs=[], interval_requests=...)` when the
  recorded implementation differs. This evaluates the saved point without refitting.
  Check [location constraints](docs/python_library.md#location-and-scale-in-mml).
- Withhold aliased locations. Report conditional probabilities only where the
  profile is identified. Reject structurally saturated binary singletons
  before optimizing a free SD. Withhold SD and dependent estimates
  when binary singletons cannot identify it or joint information is unverified.
- Preserve unit variances in residual PCA. Withhold plots and tables if
  the input correlations are indefinite beyond roundoff or undefined.
- Show an exact conditional comparison with eligible two-rating binary JMLE
  requests. The original JMLE columns and their exploratory status remain.
  The additional columns require independent works, conditional independence
  and exchange-symmetric retention. See [the comparison](docs/python_library.md#two-binary-ratings-per-work).

### 0.5.0.dev5

- Check finite, identified, unpenalized JMLE point estimates against the
  score and joint information. Use the remaining iteration budget to refine
  an early stop. Review `JMLEPointCheck` in the summary.
- Compute multivariate G/D components directly from the weighted score
  and check them against the covariance projection. A constant composite
  has undefined G and Phi, including in future designs.
- Center prompt features before scaling. Withhold changes when shared work
  cannot separate the between-prompt and within-prompt slopes.
- Reject nonfinite numeric IDs before constructing rating links or
  exporting event and TAM inputs. Text labels keep their original meaning.
- Remove free endpoint-only JMLE persons from both mean-square numerators
  and denominators. Report the affected row counts. Fixed benchmarks stay.
- Keep the original data and project. Reproduce previous estimates and
  displays with 0.5.0.dev4 and the original settings. The current reader
  checks retained results without optimizing and can require a new fit.
  Save new results under a different filename.

### 0.5.0.dev4

- Check JMLE positions against the fitted constraints and informative
  ratings. Hide locations that can move along flat or improving directions.
  JMLE terminal values stay in the saved analysis. The public measures
  table no longer includes a separate `SavedEstimate` for endpoint raters.
  Request a within-panel contrast separately.
- Retain person-specific MML posterior mean checks. Withhold unverified
  EAPs in person tables, measures, rescaled output and location plots.
  Existing archives are read without re-estimation.
- Withhold general uncertainty and requested intervals for unresolved
  repeated rating cells. Check scoring occasions before interpreting a fit.
- Retain disconnected-group warnings even when repeated ratings also block
  a Wright map. The grouped writing example uses the same reportable
  locations as the standard map and rejects unresolved repeats in its HTML data.
- Flag unused categorical labels before saving. Review or remove unused
  identifiers before fitting, or explicitly retain all input data.
- These changes affect reporting and saving. To reproduce the old display,
  open the original project with its original version. Keep that file and
  use a new filename for any new fit or export.

### 0.5.0.dev3

- Warn when `tables("person_scores")` is requested on unsupported models
  instead of suggesting `diagnose(outputs="measures")`. Exclude dummy
  facets and estimated population means from `person_scores`, report
  unlinked-group holds directly in `HoldReason`, list `person_scores` and
  `quadrature` in table ordering and hints, and place `person_scores` in
  Table 7 of text reports.
- Format `person_scores` as a single publication panel in Word and LaTeX
  and disable mid-number `\allowbreak{}` wrapping for numeric columns in
  LaTeX tables.
- Fix singular wording (`"1 shared person"`), populate `PersonOverlap` for
  two-level named `contrasts`, and retain a neutral sign-convention cue
  when levels cover different people.
- Add `save_input_issues` to `check_design()`, validate input before
  serializing in `save()`, and treat `anchor_sensitivity` calibration
  `rating_id` columns as used inputs.
- Detect PyArrow `time32` and `time64` score columns in G/D checks and
  fingerprint them safely before rejecting them as `invalid_scores`.
- Update the README quick-start output, use relative doc links on the
  development branch, and note the 0.5.0 preview in the guide header.

### 0.5.0.dev2

- Withhold free JMLE locations and calibration plots when a missing rubric
  category coincides with separation or a failed separation check.
- Withhold agreement and alpha for repeated cells until scoring occasions
  are distinguished. Keep all rater labels in pairwise comparisons.
- Keep distinct facet combinations separate in residual PCA. Refit older
  analyses if their saved matrices combined columns.
- Require explicit numeric units for temporal G/D scores. Older projects
  with computed results based on time columns require a new analysis.
- Store positive facets in design order for reproducible IDs on new fits.
  Reopened projects keep their IDs. After a numerical source change,
  [recheck fixed-SD intervals or refit joint interactions](docs/python_library.md#recheck-a-saved-fixed-sd-interval).

### 0.5.0.dev1

- **Check inputs before saving.** If a project contains extra columns,
  custom indexes or input metadata, `save()` raises `ProjectError` before
  writing. [Choose the input before fitting](docs/python_library.md#choose-what-goes-into-a-project).
  Existing projects still open. To intentionally retain all reviewed input,
  use `analysis.save(path, include_extra_data=True)` even when resaving.
- Inspect the direction of a requested pair in the printed analysis. For a
  supported MML pair covering different people, the interval table includes
  overlap counts and assignment advice. Estimation and interval rules are unchanged.
- [Read individual EAP, conditional posterior SD and reference points](docs/python_library.md#read-person-scores)
  together with reasons for withholding a value. Select tables by name
  because the set of available tables can grow.

## mfrmpy 0.4.1

**Upgrading from 0.3.x requires changes to scripts.** Use `mf.fit()` in
place of `mf.analyze()` and call methods on the returned `Analysis`.
See the [migration table](#migrating-from-03x) before running an older script.

- Compare two raters and inspect the signed estimate, the interval and
  the reason for withholding a result. [Trace the supporting ratings](docs/python_library.md#which-ratings-support-a-rater-comparison)
  when the raters have no work in common.
- [Check who was assigned to each rater](docs/python_library.md#compare-assignments-and-estimators).
  `check_rater_contrast()` counts the writers needed to break all links and
  optionally compares pre-assignment scores or fits both MML and JMLE.
  Eligible MML comparisons flag different sets of people. No interval
  eligibility rules change.
- Check IDs and correct unreadable scores before fitting. The
  [quick start](README.md#quick-start) and [OSF fluency example](docs/python_library.md#analyze-published-fluency-ratings-from-osf)
  run with the core installation.
- Save a fit, reopen it and add diagnostics with `a.diagnose()`. Keep
  the original project when migrating. Some saved results need an
  [interval recheck](docs/python_library.md#recheck-a-saved-fixed-sd-interval)
  or an explicit refit of the joint interaction model.
- Use [editable tables and vector figures](docs/python_library.md#editable-tables-and-vector-figures)
  for publication. Check the [reporting limits](docs/analysis_scope.md)
  for the current design before sharing results.

### Migrating from 0.3.x

Omit `rater` to keep the original one-row-per-person experiment.
The new paired design requires a separate calibration and first-grade
record. No refit is required for existing analyses.

The [within-reader tie check and separate criterion steps](docs/python_library.md#check-ties-and-separate-criterion-steps)
are optional. They do not change existing `fit` calls.

The 0.3.0 quick start reported four rater coefficients. To repeat that
analysis, keep JMLE and request the measures when fitting.

```python
import mfrmpy as mf

data = mf.load_example()
columns = dict(person="Person", facets=["Rater", "Task", "Criterion"],
               score="Score", rating_min=0, rating_max=5)
check = mf.check_design(data, **columns)
if not check["ok"]:
    raise ValueError(check["summary"])
analysis = mf.fit(data, **columns, method="JMLE", outputs="measures")
title, measures, note = analysis.tables("measures")[0]
raters = measures.loc[measures["Facet"].eq("Rater"), ["Level", "Estimate", "CIUse"]]
print(raters.to_string(index=False))
print(note)
```

R4 still has the largest coefficient (+0.467 logits) and R1 the smallest
(−0.726). These are individual, exploratory estimates. The [0.4.1 quick start](README.md#quick-start) asks a different question. It requests the
R1 minus R2 difference and its interval under MML.

To reproduce the former JMLE tolerance for a comparison requested in
`fit()`, pass `reltol=1e-6`. JMLE without interval requests still uses
that value. Adding a comparison to a saved result does not refit it.
To reproduce intentional exclusions, verify each nonnumeric score against
the original records and mark confirmed missing entries explicitly before
fitting. See [checking scores and identifiers](docs/python_library.md#first-analysis).
Select summary rows by `Field` because their order has changed.
The [new design checks](docs/python_library.md#plan-and-audit-independent-double-ratings)
use original rating rows and a separate roster. Reopen old projects
with `load_project()`. A saved calibration alone cannot recover unlogged
assignments or establish parallel scoring.

For [one-step prediction](docs/python_library.md#predict-the-next-rating-occasion),
import `predict_next` from `mfrmpy.drift`. Pass raw ratings strictly before
the target and the drift settings. This returns a DataFrame of score
probabilities and conditional severity forecasts. The existing
`fit(workflow="drift", ...)` still smooths over all supplied occasions.

Use `a.plot("rater_network", facet="Rater")` for shared ratings in a fitted
MFRM. For drift analyses, `a.plot("drift", view="network", level="R1")`
adds the assumed transitions and rating counts to the smoothed estimates.
Omit `view` for the trajectory alone. For data frames, import
`from mfrmpy import plots`. Use `plots.rater_network` and `plots.peer_matrix`
for assignment coverage, and `plots.group_effects` for supplied estimates
and optional intervals. See the [plotting examples](docs/python_library.md#rating-networks-peer-assignments-and-group-effects).

The 0.4.1 plotting defaults use viridis, Infit mean square for pathway
maps, a two-component correlation circle for residual loadings when
available, and separate panels for interaction cells. To draw a single
component, use `plot("pca_loadings", view="pc1")`. For a conditional heatmap
use `plot("bias", view="heatmap")`. A requested joint contrast is retained
in `tables("joint")`. Use `plot("joint", style="halfeye")` to add normal
approximation shading to eligible cells.

Manuscript figures and editable tables omit printed titles and notes by
default. Request `presentation="explained"` in `plot()` or in a Word or
LaTeX `export()` to print them. For SVG and PDF exports, pass this option
inside the corresponding entry in `plots`.

This release consolidates analysis and reporting around `mfrmpy.Analysis`.
The old module functions in the left column have been removed. In these
examples `mf` is `mfrmpy` and `a` is the result of `mf.fit()` or
`mf.load_project()`.

| Previous call | 0.4.1 call |
|---|---|
| `mf.analyze(data, **settings)` | `mf.fit(data, outputs="standard", **settings)` |
| `mf.diagnose(a, **options)` | `a.diagnose(**options)` |
| `mf.with_rater_dff(a, **options)` | `a.with_rater_dff(**options)` |
| `mf.with_anchor_sensitivity(a, **options)` | `a.with_anchor_sensitivity(**options)` |
| `mf.category_design(a, **options)` | `a.category_design(**options)` |
| `mf.summary(a)` | `a.summary()` gives run status and, for requested intervals, a separate `RequestedIntervals` field |
| `mf.tables(a, kind)` | `a.tables(kind)` |
| `mf.plot(a, kind, **options)` | `a.plot(kind, **options)` |
| `mf.report_text(a, kind=kind)` | `a.report(kind=kind)` |
| `mf.report_html(a, **options)` | `a.report("html", **options)` |
| `mf.export_csv(a, directory, kind=kind)` | `a.export(directory, format="csv", kind=kind)` |
| `mf.export_out(a, path, kind=kind)` | `a.export(path, format="out", kind=kind)` |
| `mf.export_bundle(a, path, plots=plots)` | `a.export(path, format="zip", plots=plots)` |
| New editable table outputs | `a.export(path, format="docx", kind="design")` or `format="latex"` |
| New vector figure outputs | `a.export(path, format="svg", kind="category")` or `format="pdf"` |
| New FACETS-style person scoring | `mf.fit(data, method="FACETS", **settings).tables("facets")` |
| New prompt design diagnostic | `from mfrmpy.explanatory import check_prompt_contrast`, then `check_prompt_contrast(plan, work="Work", prompt="Prompt", rater="Rater", feature="X", difference=("A", "B"))` |
| Check sensitivity to category use | Pass `steps="rater"` to `check_prompt_separation()` or `estimate_prompt_contrast()`. Omit it or use `steps="common"` for the original analysis and result format. |
| Allow category use to vary with features | Specify `steps="rater_feature"`, `rating_min` and `rating_max` on either paired function. Use the full rubric in all subsets. Inspect `step_feature_confounded` before interpreting the contrast. |
| New paired separation diagnostic | `from mfrmpy.explanatory import check_prompt_separation`, then `check_prompt_separation(plan, work="Work", prompt="Prompt", rater="Rater", feature="X", score="Mark", difference=("A", "B"))` |
| New paired point estimates | `from mfrmpy.explanatory import estimate_prompt_contrast`, then `estimate_prompt_contrast(plan, work="Work", prompt="Prompt", rater="Rater", feature="X", score="Mark", difference=("A", "B"), within=(-1, 1))` |
| Compare prompt allocation and recording conditions | Pass `allocation={"randomized": "Random", "recording_guaranteed": "Required"}` to any prompt function. With `score`, optionally include `"missing_reason": "Reason"`. See `result["allocation"]` for counts and contrasts. |
| `mf.save_project(path, a, compress=False)` | `a.save(path, compress=False)` |
| `mf.check_presentation_order(plan, played="Heard")` | `mf.check_rating_schedule(plan, unit="Speaker", work="Recording", observed="Heard")` |

- The new `mf.paired_rater_interval` takes one row per work with two score columns and optional `additional_raters` or `cluster`. Omit both for independent works. Keep the default `method="conditional"` to reproduce earlier comparisons. Existing direct comparisons, `fit` and `check_rater_contrast` calls need no changes.
- For audio schedules, replace `speaker`, `recording` and `played` arguments
  with `unit`, `work` and `observed`. Omit the last argument for planned
  schedules only. Output keys now use `observed`, `position_counts`,
  `ordinary_units`, `reference_works`, `shared_ordinary_units` and `units`.
  A contrast's `unit` value is `"unit"` for a speaker or `"work"` for a recording.
- Existing `mf.fit(data, **settings)` calls still stop before observation
  diagnostics by default. If an old `analyze` call specified `outputs`, keep
  that selection. For a standalone G/D study use
  `mf.fit(data, workflow="gd", gd_settings=...)`.
- `print(a)` and the interactive representation show a brief overview. Use
  `a.summary()` for the full summary DataFrame. The default plot is the Wright
  map for MFRM and the decision study for standalone G/D.
- Results support dictionary indexing. An exact `type(a) is dict` test now
  fails. Use `isinstance(a, mf.Analysis)` for methods or `isinstance(a, dict)`
  for dictionary access. Converting with `dict(a)` loses the methods.
- Open supported 0.3.x archives with `mf.load_project(path)`. The on-disk
  representation remains a plain dictionary. Current reporting rules still
  apply. For example, a joint interaction table is withheld when its recorded
  numerical source or runtime differs. To update it, explicitly request the
  separate joint fit again with `a.diagnose(outputs=[], joint_settings=...)`.
  Save the result returned by each additional diagnostic or comparison.

The following entries describe earlier builds and their validation at the
time. Use the current guide for available outputs and reporting limits.

## mfrmpy 0.4.1.dev26 (earlier development build)

- Run the first analysis and the OSF example with the core install.
  The guide explains how to read the sign of a difference and why
  predicted scores alone cannot justify a comparison.
- Link the examples to their supporting tables and describe the assumptions
  behind selected simulations. Estimates and saved results are unchanged.

## mfrmpy 0.4.1.dev25 (earlier development build)

- Keep all CSV IDs as text in the first analysis. The
  [OSF fluency example](docs/python_library.md#analyze-published-fluency-ratings-from-osf)
  uses the authors' CSV and reports an exploratory ordinal comparison.
- Use `"interval"` or `"intervals"` for both tables and plots. With the core
  install, the summary and plotting error explain how to enable Matplotlib.
- The typed fit options omit three stored flags. Use `population_sd="estimate"`
  to request estimation. Legacy runtime validation and saved projects are unchanged.

## mfrmpy 0.4.1.dev24 (earlier development build)

- A JMLE fit with one or more interval requests now uses `reltol=1e-11`
  when omitted. This includes FACETS-style scoring. Iteration counts, estimates
  and which comparisons pass the score check may change. The estimator, score
  check, iteration limit and exploratory status are unchanged.
- Nonblank scores that cannot be converted to numbers now stop MFRM fitting.
  The design check reports the column and input rows. Correct the original
  ratings and refit if an older project excluded such scores.
- Requesting a table for a pending diagnostic warns with the call to compute
  it. Results still contain only available tables. G/D settings errors list
  the unknown and accepted keys.
- The MFRM summary leads with fit status, permitted use and requested
  comparisons. Existing diagnostic fields remain available by name. The
  summary and Fair Average notes explain the fitted coefficient directions.

## mfrmpy 0.4.1.dev23 (earlier development build)

- Tables and plots share the rules for displaying person and facet estimates,
  Fair Average scores and requested comparisons. Rescaling uses the unrounded
  values. Available plots and report choices use the same diagnostic requirements.
- The public API, estimators and project format are unchanged from 0.4.1.dev22.
  This update does not require a new fit or interval check for that build.

## mfrmpy 0.4.1.dev22 (earlier development build)

- [Wright panels](docs/python_library.md#read-fair-average-bands-and-inspect-a-large-rater-panel) support
  FairM and FairZ expected-score bands, counts and up to four selected levels.
  Positive score coefficients are reversed on the map so higher facet locations
  predict lower ratings. Unconverged maps are withheld and terminal person
  values are excluded from the distribution.
- New JMLE fits check whether a mean constraint supports a finite estimate
  for an extreme score. Refit earlier analyses to apply this check.
- MML can estimate the population SD when all other coordinates are fixed.
  A model without a free parameter returns an explicit input error.
- After the engine change, [recheck saved fixed-SD intervals](docs/python_library.md#recheck-a-saved-fixed-sd-interval)
  and explicitly refit saved joint interactions before using them.

## mfrmpy 0.4.1.dev21 (earlier development build)

- Check for inconsistent numeric ID labels across planned and observed
  assignments and between calibration and receiving samples. A missing ID
  can change an integer column to floats. Verify the work IDs before
  comparing groups or propagating calibration uncertainty.
- Check the original rater and group IDs before creating composite levels
  and before reporting saved group comparisons. Correct nonfinite IDs
  in the original ratings and refit.
- Use the same input snapshot for estimation and storage, including when
  progress callbacks run. Reopened fits that disagree with the original
  IDs require verification and refitting.

## mfrmpy 0.4.1.dev20 (earlier development build)

- Check numeric person and facet IDs before converting them to text. An
  unmasked NaN or an infinity could falsely link two groups of raters.
  Check the indicated column and row positions in the original assignments.
  If the saved fit used such an ID, correct the data and refit before reporting.
  Ordinary missing IDs still exclude rows. Literal text IDs retain their meaning.
- Reject complex category scores and flag selected columns named `InputRow`
  or `OriginalIndex`. Rename these columns before fitting to protect the
  row positions and original index in the audit.

## mfrmpy 0.4.1.dev19 (earlier development build)

- When the same severity contrast name refers to different weights on one
  facet, show the subtraction order or weights in the printed analysis and
  interval plots. Saved requests, table labels and numerical results are unchanged.

## mfrmpy 0.4.1.dev18 (earlier development build)

- Reopen projects containing unmasked NaNs alongside missing values in
  pandas Float32 and Float64 columns, or complex NumPy arrays in DataFrame
  attributes. Older files with these values can be read without refitting.
  The same NumPy dtype checks now apply when writing and reading a project.
  Unsupported array types are rejected before replacing an existing file.

## mfrmpy 0.4.1.dev17 (earlier development build)

- Explain disconnected groups in the Word and LaTeX rows for withheld
  coefficients. Keep the original reason in the data table and CSV.
  Preserve existing interval notes for saved numerical records. Explicitly
  mark unavailable fixed-SD checks as unqualified for coverage.

## mfrmpy 0.4.1.dev16 (earlier development build)

- Keep the facet, ordered target and requested level when the fixed-SD
  MML interval check is unavailable. A request for all levels now lists
  one withheld row per fitted level. The original reason remains in the
  data table. For an anchored fit with an estimated intercept alone, the
  note explains why this check is unavailable.
- Show the requested level on [interval plots](docs/python_library.md#plot-the-requested-comparison)
  even when every interval is withheld. Word and LaTeX keep the target,
  requested level and reason together for coefficient requests with no
  estimates. Saved fits reopen without refitting. Estimates, limits and
  the rules for returning them are unchanged.

## mfrmpy 0.4.1.dev15 (earlier development build)

- Mark [joint interaction estimates for unrated cells](docs/python_library.md#fit-a-joint-interaction-model)
  with squares and a label. Flag a requested difference involving such a
  cell in the table note. Preserve the requested interval level in the
  figure note, including levels such as 99.99%.
- Keep full level names in facet and rater profiles. Distinguish fixed
  values from point estimates without intervals. Show the direction of
  coefficients in [interval plots](docs/python_library.md#plot-the-requested-comparison).
  Estimates, interval endpoints and eligibility are unchanged.
- Select interval requests with a zero-based integer `index`. Boolean,
  negative, noninteger and out-of-range positions now raise `ValueError`.
  Previously ignored `facet` and `level` selectors also raise `ValueError`
  for these plots. Use the position in `analysis.tables("intervals")`.

## mfrmpy 0.4.1.dev14 (earlier development build)

- Keep full rater and task labels in [ranked conditional shifts](docs/python_library.md#select-the-same-pair-in-several-figures).
  Distinguish missing ratings from withheld shifts in the panels. Retain
  the selected pair and the reason when calibration prevents a plot.
- For `bias` and `bias_ranked`, select a saved pair by its zero-based
  integer `index`. Boolean, negative and out-of-range positions and
  previously ignored `facet` or `level` selections now raise `ValueError`.
  Ranked plots require a positive integer `top_n`. ZIP export accepts
  NumPy integers for both options. Estimates and eligibility are unchanged.

## mfrmpy 0.4.1.dev13 (earlier development build)

- Distinguish [pairs with no ratings from unavailable conditional shifts](docs/python_library.md#match-a-conditional-shift-to-the-heatmap)
  using an open circle and a cross. Show the direction of a positive
  shift on the color bar, and preserve literal level labels.
- Split the estimate and interval heading across two lines to fit the
  manuscript-width example. Estimates, interval levels, reporting rules
  and public call signatures are unchanged.

## mfrmpy 0.4.1.dev12 (earlier development build)

- Keep the ordered group contrast, uncertainty and result together in
  [Word and LaTeX tables](docs/python_library.md#reporting-a-group-contrast-and-conditional-shifts).
  Separate score totals from exploratory conditional shifts. Retain the
  reason for withholding a comparison or a failed calibration.
- Format eligible probabilities before rounding at .001. Estimates,
  qualification rules, `tables()` and CSV output are unchanged.

## mfrmpy 0.4.1.dev11 (earlier development build)

- Keep near-zero [conditional shifts](docs/python_library.md#check-a-rater-on-a-particular-task)
  near the reference line. Omit signs on labels that round to zero and
  distinguish these cells in the ranked plot. Coordinates, estimates and
  tests are unchanged.

## mfrmpy 0.4.1.dev10 (earlier development build)

- Recheck the shared works in each group before reporting a
  [prespecified severity contrast](docs/python_library.md#estimate-a-prespecified-two-school-rater-contrast).
  When the saved evidence conflicts, keep the requested interval level
  and signed reference while withholding the estimate and interval.
- Suppress [conditional bias shifts](docs/python_library.md#check-a-rater-on-a-particular-task)
  in tables and figures when calibration is blocked, including on reload.
  Missing likelihood-ratio method evidence leaves the LR columns blank.
- Updating a bias pair now replaces its previous settings in the returned
  analysis. Keep separate results to compare settings or orientations.
- Count sparse cells even when inference is unavailable. Keep distinct
  facet and level names containing colons separate in the connectivity check.

## mfrmpy 0.4.1.dev9 (earlier development build)

- Check shared work IDs before fitting anchor scenarios, even without
  rating IDs. Align numeric and text IDs deliberately before linking projects.
- When both `occasion` and `rating_id` are supplied, check reused events
  across occasions for matching rater names as well as explicit level maps.
  [Recheck older direct links](docs/python_library.md#use-a-calibration-project-with-shared-works)
  to recover an unverified reuse count. Work-based standard errors are unchanged.
- Verify the saved shared-work path and the quadrature orders of both fits
  when reading anchor sensitivity results.

## mfrmpy 0.4.1.dev8 (earlier development build)

- Ordinary MML now respects `maxit` when estimating population SD. Earlier
  builds silently used at least 300 iterations as the limit. Set `maxit=300`
  to reproduce the former budget for smaller requests. Hybrid shares the
  budget between its EM warm start and Direct optimization. Short runs may
  now stop without convergence.
- Withhold general uncertainty and requested intervals at either optimization
  bound of estimated population SD, including when reopening saved fits.
  [Check the numerical review](docs/python_library.md#check-and-refine-mml-quadrature)
  separately from optimizer termination. Fixed SD is unaffected by this rule.
- The estimator source changed. For older projects,
  [recheck fixed-SD intervals and explicitly refit joint interactions](docs/python_library.md#recheck-a-saved-fixed-sd-interval)
  before using those outputs. Keep the original files.

## mfrmpy 0.4.1.dev7 (earlier development build)

- Correct the JMLE [calibration rank check](docs/analysis_scope.md#estimation-and-standard-errors)
  when a free facet sets the origin and a work receives only minimum or
  only maximum scores. Reopen saved projects to recheck requested additive
  differences. Individual locations can still lack finite estimates.
  Fitted values, constraints and fitting defaults are unchanged.
- `check_design()` now flags the same missing links as `fit()` for
  [in-model interactions](docs/python_library.md#specify-the-facet-design-with-a-formula-string).
  Summaries distinguish observed links from model constraints.

## mfrmpy 0.4.1.dev6 (earlier development build)

- Correct false evidence of identification with fractional Q loadings.
  Earlier builds could describe a rater difference as observed even when
  the two raters scored separate works. Recheck [planned assignments](docs/python_library.md#compare-proposed-assignments-before-collecting-scores)
  and observed contrast or group reports from the original design.
  The likelihood, posterior trace identifiers and fitting defaults are unchanged.
- Group DFF tables now handle repeated row indexes named `Group`, `Rater`
  or `Work`. Reopen the saved project to see the counts without refitting.

## mfrmpy 0.4.1.dev5 (earlier development build)

- Check score coverage even when the rubric spans 1,000 or more steps.
  In previous builds a 0–1,000 scale with only endpoint scores could
  show rater standard errors and intervals despite a recorded JMLE
  separation. Reopen saved results to apply the current checks. Original
  ratings, fitted parameters and estimation defaults are unchanged.
- Keep the recorded JMLE separation or unavailable-check reason when
  the category audit cannot run.

## mfrmpy 0.4.1.dev4 (earlier development build)

- Show the retained iteration limit and tolerance in MFRM `summary()`.
  For MML, show the engine, SD mode, quadrature rule and final point count.
  The guide shows how to [reuse settings for one project](docs/python_library.md#reuse-your-own-fit-settings)
  and override them for a single fit. Estimation defaults are unchanged.
- Preserve the requested percentage in interval labels. Fixed-SD MML
  captions could round 99.999999% to 100%. HTML, Word and LaTeX tables
  now preserve the corresponding `IntervalLevel` value of 0.99999999.
  Interval limits are unchanged.
- Check named contrasts and contrasts derived from the fitted model before
  `diagnose()` computes extra diagnostics or fits bias models. A fixed-SD
  MML pair with a missing level still returns an unavailable comparison.

## mfrmpy 0.4.1.dev3 (earlier development build)

- Process identical interval requests once per `fit()` or `diagnose()` call.
  The last occurrence still determines table order. A later call can
  [recheck a saved interval](docs/python_library.md#recheck-a-saved-fixed-sd-interval).
  Progress callbacks now receive one interval notification per distinct request.
- Warn when a G/D design check ignores a conflicting column argument in favor
  of `gd_settings`. The same columns still determine the result.
- Use the same table names and groups for selection and summaries. Existing
  aliases, public signatures, estimates and saved project formats are unchanged.

## mfrmpy 0.4.1.dev2 (earlier development build)

- Show requested interval status separately from optimizer termination in
  `summary()`. A held comparison can have a retained or a withheld point.
  Summaries count all requested targets and flag assignment and numerical
  cautions, including after reopening a project.
- Estimation, interval limits, reporting criteria and the archive format
  are unchanged. See [how to read each check](docs/python_library.md#read-the-status-of-a-requested-interval).

## mfrmpy 0.4.1.dev1 (earlier development build)

- The design check, fit, and rater comparison now accept named and
  hierarchical row indexes, including repeated labels. Saved input
  preserves the original index. Boolean score columns use 0 and 1.
- Reject dates and durations as scores. Check the rubric before converting
  scores to signed integers. With no rubric supplied, the connectivity check
  works independently of the distances between category codes.
- Warn when an unused `Weight` column contains missing or non-unit values.
  The public MFRM workflow continues to count each retained rating once.
- Reject facet names that collide with parameter blocks or fitted interaction
  names before invoking the optimizer. Rename the affected columns to fit.
- Add independent checks of constrained RSM and PCM likelihoods and their
  derivatives under JMLE and fixed-grid MML.

To reproduce prior input handling, use the original data and saved settings
with 0.4.1.dev0. Check the source and coding of any date-valued scores before
refitting. The estimator defaults and archive format are unchanged.

## mfrmpy 0.4.1.dev0 (earlier development build)

- Check score separation for unpenalized RSM and PCM JMLE with two-way
  interactions, including earlier projects. A full-rank fit can now withhold
  free locations, interaction estimates and uncertainty.
- Show assignment support for eligible MML pairs and named contrasts.
  The table and CSV include `AssignmentSupport`. Summaries and plots flag
  dependence on a common population or an unverified assignment check.
  Estimates and interval endpoints are unchanged.
- Select composite levels for group DFF even when a named contrast has
  the same confidence level. A missing level review leaves the point
  estimate and a reason.
- Reject selected facet names that collide with diagnostic or report fields.
  If an earlier project reports a conflict, rename the facet and refit
  using the original ratings.
- Clarify the separate fixed-SD structural review for named contrasts.
  A passing contrast does not release withheld person precision.

To reproduce earlier behavior, use the saved 0.4.0rc3 wheel, the original
ratings and the recorded settings in an isolated environment. Keep the
original projects and compare their current reporting status after reopening.

## mfrmpy 0.4.0rc3.dev0 (earlier development build)

- While measures are pending, `summary()` shows how to add Fair Average
  and reliability. Use the returned analysis for tables and plots.
  Short comparison summaries distinguish a missing point estimate from
  an unavailable interval and warn against comparing unlinked groups.
  Estimates, eligibility rules and saved projects are unchanged.
- [Check conditional bias](docs/python_library.md#check-a-rater-on-a-particular-task)
  on a saved fit or [fit joint interactions](docs/python_library.md#fit-a-joint-interaction-model)
  with the example's task labels.
- Figures can use locally installed Noto Sans JP, IPAexGothic and IPAGothic
  for [Japanese labels](docs/python_library.md#japanese-labels-in-figures).
  Reopen a saved project and export the figures again to use a newly
  installed font.
- Type checkers can flag unknown `check_design()` keywords. For dictionary
  expansion, annotate the dictionary with `mfrmpy.types.DesignSettings`.
  Existing column aliases and runtime behavior are unchanged.
- Standalone figures that place disconnected MML groups on one scale
  keep a [visible comparison warning](docs/python_library.md#reading-disconnected-rating-groups).
  Reopen saved projects and export the figures again. Estimates, reporting
  eligibility and the project format are unchanged.
- The bubble chart legend identifies the size variable. If any displayed
  point lacks an eligible SE, the chart uses rating counts throughout,
  or equal sizes when counts are incomplete. Missing SEs previously
  appeared as small as the smallest available SE. Labels move independently
  of their points.

## mfrmpy 0.4.0rc2 (earlier trial build)

- MML person-score and reliability tables now report
  `stat.mml_estimated_sd` in screening reasons when the population SD was
  estimated. Fixed-SD fits keep `stat.mml_fixed_sd`. The estimates, uncertainty,
  reporting limits and project format are unchanged. Reopen saved analyses
  and export the tables again to update the labels in existing reports.
- **Opening an rc1 project.** The change to `engine.py` invalidates the
  stored source check for fixed-SD structural intervals and joint interactions.
  [Recheck each interval](docs/python_library.md#recheck-a-saved-fixed-sd-interval)
  with its original request. Restoring a joint interaction requires explicitly
  fitting that separate model again. Preserve the original file.
- The [installation guide](docs/python_library.md#choose-dependencies-for-your-analysis)
  lists requirements for core analysis, figures, Word tables and PyMC.

## mfrmpy 0.4.0rc1 (earlier trial build)

The 0.4.0 trials tested compatibility before the API transition.
See [scope of analysis](docs/python_library.md#scope-of-analysis) and
[migration from 0.3.x](#migrating-from-03x).

- Forecast one occasion from earlier ratings with `mfrmpy.drift.predict_next`.
  A drift fit smooths over all supplied occasions, including later observations.
- Inspect shared ratings, directed peer assignments, supplied group estimates
  and the time structure of a calibrated drift model with the
  [network and group plots](docs/python_library.md#rating-networks-peer-assignments-and-group-effects).

- Compare [feature-dependent category steps](docs/python_library.md#when-category-use-changes-with-the-feature) on a declared rubric. The paired diagnostic and estimator distinguish a loss of identification under varying steps from a loss under stable rater steps.

- Allow [rater-specific category steps](docs/python_library.md#allow-rater-specific-category-steps) in the paired prompt diagnostic and estimator. The new `step_confounded` status explains why a change identified under shared steps can become unavailable.

- Opt into [allocation and recording checks](docs/python_library.md#compare-allocation-and-recording-conditions) on the three existing prompt functions. Keep prompt means fixed across strata and trace missing marks back to the planned assignments. Calls without `allocation` retain their return format.

- Estimate [changes in relative severity](docs/python_library.md#how-much-does-relative-severity-change) between specified prompt means or within-prompt deviations. The paired conditional fit reports supported finite point estimates in logits. A work-level holdout flag can exclude evaluation works before averaging and fitting.

- Check [complete and quasi-complete separation](docs/python_library.md#can-a-paired-comparison-have-a-finite-solution) for two planned raters per work. Separate the existence of a joint finite solution from the behavior of each requested slope contrast.
- Correct a false loss of prompt contrast support when the two feature columns are nearly proportional but the design has maximal rank after removing the three common rater shifts. Exactly confounded slopes still fail the rank check. Fitted models are unchanged.
- Check [between- and within-prompt rater differences](docs/python_library.md#can-the-plan-separate-between--and-within-prompt-differences) before scoring and on discordant ratings. Inspect the effect of removing each prompt separately.
- For two raters and repeated works, [assess selective omissions](docs/python_library.md#selective-omissions-on-repeated-works) with `method="marginal"`, `cluster` and a retention bound. Keep all planned rows. This option returns sensitivity limits only.
- Use `cluster` for [repeated works](docs/python_library.md#repeated-works-by-the-same-person) to allow dependent directions of disagreement within people. The conservative interval requires two raters and the conditional sign model.
- Add [paired intervals](docs/python_library.md#two-raters-on-the-same-works) for two raters using a common rubric. An optional bound on selective retention gives a sensitivity interval for direct comparisons. [Additional raters](docs/python_library.md#a-comparison-through-other-raters) can link the pair under symmetric retention.
- Apply the same fixed-SD MML checks to requested differences and named severity contrasts. For older projects, [repeat the original request](docs/python_library.md#recheck-a-saved-fixed-sd-interval) if the interval lacks current evidence. The fit stays unchanged.
- Release cached grouping arrays when their input indices are discarded.

- Reduce temporary memory use in fixed and adaptive MML quadrature. The independent adaptive information check now builds the integration grid directly.

- Speed up integrity checks for analysis settings and data while preserving analysis IDs and saved project fingerprints.

- Recheck JMLE identification when persons with only minimum or only maximum scores link otherwise separate panels. General uncertainty and common-scale rankings are withheld if identification is lost. Requested differences retain their own checks. With both scale endpoints supplied, `check_design()` reports the additional rank check in `jmle_calibration`. Earlier saved analyses are rechecked without refitting.

- Identify unknown columns and fitted levels in input errors. For one facet, write `facets=["Rater"]`. A multi-character string such as `facets="Rater"` previously selected individual letters as column names. The fit now rejects that input. The design check reports missing scores separately for the full scale and for individual PCM step levels.

- Shorten figure notes and group detailed explanations under **Figure notes** in HTML. Interval figures keep the direction, precision notices and reasons for withholding a result next to the data. SVG and PDF metadata and the ZIP manifest retain full captions.

- Keep numerical cautions on interval plots and identify the direction of a coefficient difference. An MML pair plot now focuses on the requested difference. Use `analysis.plot("interval", view="levels")` to include the individual coefficients. The same request still returns the full table.

- Show up to three requested differences or named contrasts in the analysis summary. Interval tables retain all comparisons. For MML, flag sensitivity near zero when a finer numerical check at the same estimates changes whether an interval includes zero. Identify an unavailable check separately. Existing estimates, interval limits and eligibility are unchanged.

- Align FACETS-style scoring with the requested JMLE stopping tolerance. For the earlier development candidate use `reltol=1e-11` explicitly. The default is now the regular JMLE value of `1e-6`. Adjustments are fractions of a point in (0, 1), with a stricter ordering check for a single binary rating. Existing saved fits retain their settings.
- Keep calculation precision in fixed-SD MML interval tables. Numeric limits, level, eligibility, coverage flag and reason accompany the existing display columns. Select columns by name when importing exported results.
- Add [estimator guidance](docs/python_library.md#choosing-an-estimator) and opt-in `method="FACETS"` for JMLE with a separate conditional extreme-person table. Existing JMLE and MML requests keep their statistical defaults.
- Export editable APA-style tables to Word (the `word` extra) or LaTeX, and standalone SVG or PDF plots (the `figures` extra).

- Group text reports by related FACETS topics (Tables 2, 7, 8.1 and 13). Other outputs keep their mfrmpy headings. Scripts that parse text headings should use `Analysis.tables()` or the CSV manifest for stable table identifiers.
- Use APA-style defaults for figures and offline HTML, including white backgrounds, distinguishable series, separate table and figure numbering, and horizontal table rules. Public table fields and fitted values are unchanged.
- Add `quad_points="adaptive"` for Direct MML with fixed or estimated population SD. Review the person-specific Gauss–Hermite rule and retry at a finer order when needed.
- Add `workflow="drift"` and `drift_settings` to `fit` for calibrated works. Use `tables("drift")` and `plot(level=...)` to inspect smoothed severity and the table for joint-posterior changes. Reports distinguish observations, interpolation and extrapolation.

### MML uncertainty and quadrature

- Store grouped response counts sparsely and accumulate observed information
  in blocks of quadrature nodes, including between-block score covariance.
  This extends standard errors and intervals to larger rating designs while
  retaining identification and numerical checks.
- `fit(..., method="MML", quad_points="auto")` can refit ordinary unanchored
  RSM and PCM models at increasing orders. `analysis.tables("quadrature")`
  shows the decisions and failed checks. Numeric orders and single-fit
  defaults remain available. The highest reviewed fit uses 241 points.
- The optional essay example checks pgmpy posterior probabilities against
  direct enumeration for two raters and three scores.

### Rater comparisons and figures

- The DFF support table and figure now include raters with no ratings
  in one group. Use `min_ratings` in `with_rater_dff()` to flag low counts
  without filtering the fit. Use `top_n` and zero-based `index` to page
  through support and restoration plots. Score colors share one scale.
- DFF now counts only rows used for calibration. A missing composite ID
  could previously inflate score counts and block an otherwise valid
  comparison. A composite facet fixed at zero now withholds the estimate.
- EM could stop during the first M-step on a large rater panel even when
  the caller requested more iterations. The inner optimizer now allows
  up to `max(50, maxit)` iterations. Failed steps still block inference.
- Set `leave_one_out=True` in an anchor scenario to compare the full
  calibration with each constraint omitted in turn. The result records
  the omitted anchor and signed change from the full scenario. Levels
  that reuse the same source estimate are omitted together.
- With a planned roster, `a.plot("rater_dff", view="restoration")`
  identifies missing ratings that could restore the contrast individually.
  The coverage table counts sufficient, insufficient and unchecked cells.
- Use `view="support"` in `a.plot("anchor_sensitivity", ...)` to check
  shared works, constraints and the assignment status of each scenario.
  The default remains the forest plot of the selected rater levels.
- For `a.plot("rater_dff", ...)`, the default view is `"difference"`.
  Select `style="halfeye"` for a normal approximation based on the retained
  SE. The `"support"` view compares planned and observed works for the
  requested pair when a roster was supplied.
- `a.with_rater_dff(..., important_difference=...)` checks a signed difference
  and zero against the reported interval. If multiple composite-facet
  intervals are saved, use `interval_level` to select one. Previously the
  first record won. An ambiguous selection now withholds the interval.
- `a.report("html", plots=...)` accepts the same list as ZIP export.
  The rater profile uses the anchor comparison's rater facet or `Rater`.
  Otherwise specify `facet=` explicitly. The first facet could be a task.

### Statistical fixes carried forward from the unreleased 0.3.1 candidate

- Extend `interval_requests` in `mf.fit()` and `a.diagnose()` to JMLE and estimated-SD MML. Keep `difference` for ordered pairs and use `contrasts` for named zero-sum severity weights, including panel means. Preserve the existing fixed-SD MML level and pair output. JMLE distinguishes unidentified differences, separation, invariant contrasts with unverified covariance and values fixed by design. Intervals are exploratory.
- Add group and rater totals, distinct works and overlap counts to the group DFF category table. Use `a.plot("rater_dff", view="support")` for counts by score.
- Detect score separation across linked panels in unpenalized additive RSM and PCM JMLE. Withhold free locations and uncertainty for the affected calibration, including when reopening older projects. A connected assignment and optimizer termination alone cannot establish finite estimates.
- Use the retained joint observed information for facet and step standard errors after a successful estimated-population-SD MML review. Label these results as exploratory. Withhold legacy conditional approximations when the joint standard errors were never saved.
- Include fixed benchmark abilities in the FairM reference even when their scores are all at a rubric endpoint. Free extreme-score persons still block an unbounded reference mean.

## mfrmpy 0.3.0

- Fix CSV export to relative directories on Python 3.12 and later. Paths in `00_manifest.csv` remain relative to the export directory.

- Add `RatingDesign.compare_assignments()` for comparing proposed additions to a roster before scoring. It reports newly estimable rater contrasts and the works and raters sufficient for each comparison. The 40-student example includes both equal-cost proposals and their source rows.

- Add `compare_assumptions()` to compare a signed severity contrast, population mean difference or variance ratio under named assumptions on the same ratings. Reports retain the source rows and can replay saved posterior summaries. The two-school and peer examples include the original synthetic ratings.

- Add `RaterModel.group_scale()` to compare normal group means and variances on a fixed-loading scale with optional invariant raters. Reports distinguish population location links, observed-unit mean contrasts, and relative rater severity.

- Add `RatingDesign.rater_model()` for declaring shared latent units and rater or group-specific severity. The same observed design supports a contrast audit, inspection of directly matched ratings and an optional PyMC likelihood. The two-school and peer examples cover comparisons that depend on population assumptions.

- Add `RatingDesign(q_matrix=..., a_matrix=...)` for named, pre-fit ordinal designs. Inspect probabilities, audit a coefficient contrast against planned or observed ratings, and hand the aligned arrays and responses to TAM. The [essay tutorial](examples/qa_essay/README.md) compares two rating assignments with the same budget.
- Add `RatingDesign.event_inputs()` for event-level likelihoods with shared role IDs. The [optional PyMC example](examples/peer_pymc/README.md) checks the ordinal peer-grade likelihood and estimates rater and performance parameters on synthetic ratings.

- Reject ambiguous rating IDs and flag affected saved fits for refitting. Preflight reports retained rows, exclusions and unused categories when scores have insufficient variation.
- Restore array-valued DataFrame attributes. Scalar timestamp attributes retain the recorded instant and UTC offset, including for time zones without a region key. Reading a stored region key or sub-minute offset requires the updated reader.
- Validate analysis integrity before plotting. CSV exports preserve colliding data columns and the manifest reports interval availability across MFRM and G/D tables.

- Add `compare_rating_schedules()` to compare single-rater presentation orders at equal cost, calibrate a detection threshold, and confirm rankings on independent simulated allocations.

- Add `generate_rating_schedule()` and `check_rating_schedule()` for a single rater working with submissions in any medium. Configure work IDs, optional tasks, window sizes and reference budgets. The listening-session interface uses the same checks.

- Add `check_presentation_order()` for score-free audits of a single rater's audio schedule. It lists shared speakers and recording paths across windows and tests contrasts with optional production positions and missed playbacks.

- Development source now defaults to `presentation="manuscript"` for Matplotlib plots and their PNG/SVG exports. HTML renders the caption outside the graphic unless a different presentation was requested or saved. Use `presentation="explained"` for the previous labelled view.

- Include every fitted JMLE interaction in profile category probabilities and use the same signed cell estimates as the interaction table.
- Preserve previous CSV exports for empty table selections and allow subsequent exports into directories with a legacy newline-only manifest.
- Honor the selected score column in G/D design checks with explicit methods. Preserve Arrow-backed rating columns and their missing values across fitting and project save/load.

- Correct anchor-sensitivity reporting for zero-fixed rater facets, either facet orientation, formula fits and occasion labels with surrounding whitespace. Enforce fixed population SD for the reference and shared calibration. Older archives display the current holds without refitting.
- Preserve timezone-aware timestamps, elapsed times and interval categories when saving session data. Render only the requested anchor tables and export each available level covariance once per scenario and interval basis.

- Build signed rating-design rows directly in compressed sparse row format for large structural rank audits and prespecified rater contrasts, including group interactions and anchor constraints.

- Expose fitted JMLE interaction estimates and cell support in `tables(kind="interactions")`, text, HTML and CSV. Public estimates are additive logit contributions. A positive value raises the expected score. The retained fit and its native coefficients can be reopened directly. Estimates are withheld when full structural rank cannot be confirmed, and interaction SEs remain withheld.
- Support `check_design(design=...)` using the same formula parser and include interactions and zero-fixed dummy main effects in the structural rank check.
- Require a fixed mean of zero and fixed SD of one for `joint_settings` in both `analyze()` and `diagnose()`.
- Include the PEP 561 marker and the full test directory in source distributions, and record SHA-256 hashes for every Python module in `mfrmpy._core`.

- Align 0.3.0 diagnostics, tables, G/D-study inputs, archive metadata and user guidance with mfrmr 0.4.0 (`Ryuya-dot-com/mfrmr` commit `a0b10d2b4d836f382312bcc0ad9f5295d29f09a7`):
  - **Cell bias `BiasSize` sign convention**: express cell `BiasSize` (and `Z`, profile CI bounds, `Target Measure`, public `Bias:` / DFF screening tables, and `"bias"` / `"bias_ranked"` figures) on `FacetA`'s local measure scale (`BiasSize = FacetA_Sign * b_eta`, `TargetMeasure = FacetA_Measure + BiasSize`) while retaining `Eta Shift` (`b_eta`) internally. For subtractive facets (`FacetA_Sign = -1`, e.g., Rater severity or Task difficulty), stricter/harder cells with `ObsExpAvg < 0` now report `BiasSize > 0` matching mfrmr 0.4.0 and FACETS; positive-oriented facets (`positive_facets=["Rater"]`) retain `BiasSize` in the same direction as `ObsExpAvg`. `calc_bias_pairwise()` preserves exact contrasts without double-flipping, and pre-`0.3.0.dev5` `.mfrm` archives convert legacy eta-shift bias tables automatically on read without refitting or altering `content_fingerprint`.
  - **MML posterior-integrated fit statistics**: compute `PostInfitMnSq`, `PostOutfitMnSq`, `PostInfitZSTD`, and `PostOutfitZSTD` by integrating squared residuals, variances, and conditional fourth central moments over each person's Gauss-Hermite quadrature posterior (matching mfrmr 0.4.0 and `TAM::msq.itemfit`, with Wilson-Hilferty ZSTD safeguards). Expose `Post*` columns in public `Measures and Fit` for MML runs (omitted on JMLE; left blank with an explicit note on older MML `.mfrm` archives without refitting) and support `statistic="PostInfitMnSq"|"PostOutfitMnSq"|"PostInfitZSTD"|"PostOutfitZSTD"` in `plot()` / `report_html()`. `RealSE` continues to use plug-in `InfitMnSq`.
  - **Public fit column names and primary review band**: rename public `Measures and Fit` columns from `Infit` / `Outfit` to `InfitMnSq` / `OutfitMnSq` (`plot()` and `report_html()` accept both canonical `InfitMnSq` / `OutfitMnSq` and legacy `Infit` / `Outfit` aliases), and unify the default MnSq screening band across `decision_stability`, `"pathway"` / `"bubble"` reference lines, and reporting notes to `[0.70, 1.30]` (`> 2.00` priority distorting tier; custom `mnsq_range` remains configurable).
  - **Repeated-cell unused-column warning**: emit a `UserWarning` in `prepare_mfrm_data()`, `analyze()`, `fit()`, and `check_design(workflow="mfrm")` when `(Person, *facet_cols)` has repeated rating cells, naming unused discrete columns in `data` (such as `Occasion`) that distinguish the repeated rows, and expose `repeated_cell_rows` and `omitted_facet_candidates` in `check_design()`.
  - **Population covariate `Inf` diagnostics**: check `population_formula` terms in `build_population_model()` for `Inf` / `-Inf` and report the offending covariate name and affected `Person` IDs instead of falling through to a generic matrix error.
  - **G/D `selected_plan` key aliases**: accept plural (`Raters`, `Tasks`, `Criteria`, `Categories`, etc.) and `n_<Facet>` (`n_Rater`, `n_Task`, etc.) keys in `gd_settings["selected_plan"]` with one-to-one ambiguity validation, normalizing to canonical `random_facets` names across univariate ANOVA, multivariate G/D, and `method="minque0"`.
  - **Saved `.mfrm` package version and schema error guidance**: record `mfrmpy.__version__` as top-level `"package_version"` in serialized `.mfrm` archives and `"mfrmpy_version"` in `source` metadata (preserving `app_version` and `analysis_id` / `content_fingerprint` compatibility, and keeping legacy 3-key archives readable), and include the archive's producer version, current `mfrmpy` version, supported schema versions, and upgrade/refit instructions in `ProjectError` messages.

- Add population-SD estimation to ordinary MML: `population_sd="fixed" | "estimate"` on `analyze()` / `fit()`, mirroring `population_mean` and mfrmr 0.4.0, which estimates both the population mean and SD. The default `"fixed"` keeps the population at `population_prior_sd` (default 1.0) and is numerically unchanged. With `"estimate"`, log-SD becomes an estimated coordinate of the same marginal likelihood in every ordinary engine -- EM through its Bock-Aitkin variance M-step, Direct and Hybrid (and Auto through them) through a log-SD optimizer coordinate whose Gauss-Hermite nodes rescale with the current sigma; the pre-existing forced EM override for the legacy engine flag is removed. EAP/posterior scores, separation and reliability use the estimated SD, which is recorded in the summary (`PopulationSDMode = "estimated"`, `EstimatedPopulationSD`), threaded into the fitted configuration's `population_prior_sd` with the caller's input preserved as `population_prior_sd_input`, and survives save/load (project validation accepts estimated-SD archives and still rejects mismatched ones). The legacy `estimate_population_sd=True` request keyword remains an error and now points to the new setting. Numerical qualification is extended to the sigma coordinate: a dedicated same-point review (`mfrmpy/_core/mml_estimated_sd_review.py`) checks the fitted point against the grouped reference with the full joint (structural + log-SD) gradient and Louis information, so doubled-order quadrature comparison and stationarity cover sigma (including an explicit per-coordinate SD stationarity check); when the review passes, general tables receive the structural block of the joint inverse -- the nuisance-adjusted covariance -- and the review record retains the joint matrices and the SD's own same-point SE. Where the review cannot cover sigma it fails closed with the failing checks named and general SEs stay withheld: this includes anchored facets and group anchors (the fit proceeds, the review's reference excludes them), an estimated population mean combined with an estimated SD (both coordinates are estimated by Direct/Hybrid; general SEs withheld because the review's reference excludes latent regression; EM keeps its existing error for an estimated mean), and quadrature regimes where the doubled rule moves the log-SD score beyond the retained limits, as happens at GH31 on SD-1.5 data. Specified (user-named contrast) intervals remain fixed-SD-only in this phase, and anchor-origin refits keep the recorded fixed population scale exactly as they did before the setting existed. The grouped free-SD joint kernel path is untouched, and combining `joint_settings` with `population_sd="estimate"` is an explicit error (joint interactions require a fixed N(0,1) population).
- Give estimated-SD fits cause-informed defaults: with `population_sd="estimate"`, an unspecified `mml_engine` defaults to Hybrid and unspecified `quad_points` to GH61, recorded in the fit settings as `mml_engine_defaulted` / `quad_points_defaulted` (project validation checks the flags against the fitted result, and archives written before they existed still load); explicit engine and quadrature choices are always honored, and fixed-SD defaults (EM, GH31) are unchanged. Evidence: in a 60-dataset gate (sigma in {0.6, 1.0, 1.5} x N in {200, 500}), EM estimated-SD fits passed the numerical review 0/60 against Hybrid's 40/40 at sigma <= 1.0, and at sigma = 1.5 the GH31 optimum proved displaced from the exact marginal-likelihood optimum by at most 0.067 SE -- concentrated in the log-SD coordinate -- because the global grid theta = sigma*z_k resolves each person's posterior with only ~2 nodes, while fits native to GH61 (reviewed against GH121) passed the full review on every sigma = 1.5 dataset tested, with sigma-hat moving at most 0.0024 and fit time growing by a factor of ~1.1-1.4. Explicit-EM estimated-SD fits still withhold general SEs: the quadrature escalation does not cure the EM stopping rule.
- Add in-model two-way facet interactions to the JMLE engine. `facet_interactions=[("Rater", "Group")]` fits an interaction block inside the single model under two-way zero margins with row-major cells, matching mfrmr's `facet_interactions`; multiple pairs are allowed. The exact eta identifiability audit now covers the interaction coordinates (interaction designs use the dense audit path and report its size limit instead of the one-hot sparse path), and fitted cells are reported in a new interactions table whose standard errors are withheld pending qualified machinery (`SE_Status = "interaction_se_withheld"`); a retained support table flags cells below 10 observations as a reporting status, with the rank audit remaining the hard identification gate. The public workflow now forwards `dummy_facets` (a facet whose main effect is fixed at zero), so mfrmr's headline formula case -- a facet appearing only inside an interaction -- is fittable end to end. In-model interactions are JMLE-only in this phase: MML requests raise an explicit error pointing to the separate fixed-SD joint interaction fit (`joint_settings`), and the free-SD joint MML path rejects interaction configurations outright. A member facet that splits into disconnected Person components while varying within Person gates the fit with the reason named (a Person-nested facet splits by construction and is left to the rank audit); combining a DFF composite facet with the same pair's in-model interaction is rejected as double-counting, and the GPCM step/slope facet cannot join an interaction. FairM/FairZ reference predictions hold interaction contributions at zero -- the marginal mean implied by the two-way zero margins -- recorded in the fit configuration as `interaction_fair_reference`. Facet regularization continues to penalize facet main effects only; interaction blocks are unpenalized by construction.
- Add a formula-style facet design specification, `design="Rater + Task + Rater:Group"` (an optional leading `~` is accepted), to `analyze()` and `fit()`, mirroring the grammar of mfrmr 0.4.0's `fit_mfrm(formula = ...)`: one-sided, `+` between terms, and two-way `:` interactions only (`.`, `*`, three-way interactions, intercept terms, function calls, duplicate terms and self-interactions are rejected with the offending term named). The string is a thin specification layer over the existing structures: main effects resolve to `facet_cols`, interactions resolve to the in-model `facet_interactions` arguments, and a facet appearing only inside an interaction resolves to `dummy_facets`, so the design form and the explicit form return identical parameters and log-likelihoods. Supplying `design` together with `facet_cols`/`facets`, `facet_interactions`, `dummy_facets` or `joint_settings` is an error ("Specify the facet design once"). Because in-model interactions are JMLE-only in this phase, a design naming an interaction under MML is an error pointing to `joint_settings`. The original string and its resolved terms are retained in `fit_settings` as `design` and `design_terms`.
- Withhold unidentified contrasts for disconnected facets at the `params` level in JMLE fits, aligned with mfrmr 0.4.0 (reference: Ryuya-dot-com/mfrmr, commit `b002309e81c189ab9007c0312d2c3c6a008a6049`). When a plain sum-to-zero facet's Person x facet graph splits into several connected components, each component is centered on its own origin and the matching Person estimates are shifted by the same amount, so linear predictors and within-component contrasts are unchanged; `params` gains `facet_components` and `unidentified_contrasts` records naming the withheld cross-component contrasts instead of leaving them silently readable from a single arbitrary origin. Connected designs are numerically unchanged, and MML fits are unaffected.
- Review corrections: separate G/D numerical interval availability from formal inference and coverage, and use the reduced system's tolerance for both rank and contrast membership. Retain a roundoff allowance independent of repeated observations.
- Ordinary MML uncertainty now requires saved analytic observed information, stationarity, doubled-order quadrature and posterior-score checks. Failed or missing checks withhold general SEs, uncertainty bars and separation/reliability; no regularized or conditional-SE fallback is displayed. These same-point checks do not certify continuous integration or coverage. Shared-calibration influence and cross terms also receive doubled-order checks.
- Connect `fit()` / `diagnose()` to interval, bias and joint requests. Defer the general numerical review until diagnostics are requested. Bias cells and joint models retain their separate documented fits; the base model is never silently refitted. Numerical review limits now use working-array sizes instead of a 64-coordinate cutoff.
- Add `population_mean="auto" | "fixed_zero" | "estimate"` and explicit `mml_engine`. Auto estimates the mean for structural anchors with a Direct fit; calibration metadata no longer switches the model. General anchored-model SEs remain withheld without supported numerical evidence; specified anchor intervals retain their own checks.
- Distribute the public implementation under `mfrmpy._core`, excluding the legacy `mfrm_app` namespace and research/UI modules. Keep source-checkout bridges for research scripts. Add `py.typed`, request types and public stubs; nested estimator dictionaries remain private.
- Use English package reports and figure choices, including the legacy `language="ja"` alias. Preserve user-provided labels. Add `export_csv(..., kind=...)` and consistent destination-directory creation. Vectorize grouped diagnostic sums and expected-agreement aggregation.
- Support pandas 2.2.3 and separate source tests from installed-candidate tests (`pytest --installed`). Archives using pandas 3 NaN-string semantics still require pandas 3 for lossless reopening; unsupported dtypes raise an explicit error.
- Broaden computable group DFF beyond the original 1–5 / SD=1 / two-facet validation design, while retaining fixed-SD unanchored MML RSM requirements and `CoverageQualified=False`. Reject incompatible models at request creation.

- Default anchor-sensitivity figures to color-coded individual-level forests in the Python API, HTML and ZIP. Retain native level estimates and full joint covariance, including estimated-origin and shared-calibration terms. Keep differences and labelled normal-approximation half-eyes as explicit choices; allow selecting three or more retained levels. Old archives show recoverable baseline points and explicit holds without refitting. Individual interval coverage is not inferred from contrast validation.

- Extend shared anchor calibration with an explicit source facet and receiving-to-source level map. Reusing a prior estimate across years retains its covariance. Validate matching rating events and distinguish calibration overlap from cross-occasion overlap. Add an anchor-sensitivity interval plot and ordinary API annual examples with preserved confounding holds; coverage qualification remains conditional on existing annual evidence.

- Add `report_text`, `export_out` and disk-backed `export_bundle` for qualified UTF-8 text, CSV and selected PNG/SVG plots. Preserve the previous destination on failure; retain provenance and plot options in the ZIP. `.mfrm` remains the optional format for reopening an analysis.
- Expose `tables(..., "fair_average")` with observed averages, FairM/FairZ and availability reasons. Share prediction holds with plots and rescaled tables; retain score-scale versus logit and reference-location distinctions. Fair-score intervals remain unsupported; DFF's existing model scope and coverage qualifications are unchanged.
- Withhold nonperson FairM when its reference mean includes unbounded JMLE person estimates, even if finite optimizer proxies were retained. Keep FairZ distinct and preserve saved raw values.

- Include both public-workflow and G3 tests in package CI. Run core tests without optional plotting dependencies, then figures/HTML tests with them. Keep G3 persistence and boundary checks in the core test set.
- Add explicit `method="minque0"` for one-/two-facet crossed designs and one random facet nested in the other, for single or multiple scores. Record listwise omission, centered-kernel identification and raw covariance components. Withhold observed G/Phi for unbalanced data; require an explicit future balanced D plan. Keep unsupported intervals and confounded components withheld, with reasons retained through save/load, tables, CSV, HTML and figures.
- Add balanced crossed multivariate G/D studies using `score_cols` and explicit `composite_weights`. Retain raw covariance components and PSD diagnostics; report individual and composite G/Phi, error variances and SEMs by projecting before scalar clipping. Save the targets, weights, holds and diagnostics without recalculation. Multivariate intervals remain unsupported.
- Add opt-in pointwise logit-delta G/Phi intervals for complete balanced crossed observed-score designs under explicit independent normal random effects. Propagate full component covariance to observed and planned counts; retain boundary holds, assumptions and confidence levels in saved projects, tables, CSV, figures and HTML. Legacy person-only bootstrap bounds remain withheld.
- Add `fit()` to save calibration before diagnostics and `diagnose(outputs=...)` to add measures, agreement, scorefiles or PCA without refitting. Partial schema-3 archives retain computed sections; complete analyses continue to use schema 2 and old archives remain readable.
- Reuse observation diagnostics and probabilities within an output operation, and select requested table families before building them.
- Stream archive encoding and content hashing by column; read compressed and uncompressed files in bounded chunks while retaining the existing size limits and content fingerprints.
- Audit large JMLE designs and specified rater contrasts by eliminating person columns and testing the remaining distinct-row system. Fixed/group constraints, confounding and unknown rank remain distinct; a reduced-system size limit is retained.
- Compute a shared-calibration interval for one prespecified rater difference in a fixed-SD additive MML RSM. The saved report pairs calibration and receiving contributions by sampling unit, shows both variance terms and their signed cross term, and can identify reused ratings by event ID.
- Add optional conditional and independent-calibration 95% intervals to anchor sensitivity, plus scenario-level fixed population SD. Retain the labelled anchor covariance, shared-work checks, interval or hold reason, and optional signed difference in the saved report.
- Compare a prespecified rater severity difference with and without fixed or group-mean anchors using `with_anchor_sensitivity`. The saved project and its tables, CSV and HTML retain point estimates, assignment support or hold reasons, the observed links and the origin of the fixed values.
- Retain one prespecified group DFF contrast with `with_rater_dff` on an eligible composite-facet fit. The ordered target, links to shared works, model-based uncertainty or hold reason appear in the saved project and the qualified table, CSV, figure and HTML report. The displayed note explains how to interpret a model-based interval that spans zero.
- Build the composite facet with `prepare_rater_dff_data`. An optional planned roster in `check_rater_contrast` and `with_rater_dff` reports missing and unexpected cells and checks whether scoring a missing cell would restore structural support.

- Add `check_rater_contrast` to trace the works shared by two raters and check whether observed assignments support their severity difference or its change between two groups. The preflight reports dependence on external anchors, confounded facets and size-limited calculations.
- In group comparisons, flag work IDs used across groups in the ratings or planned roster and require an explicit `shared_work_locations=True` to use a single location per repeated ID.
- With explicit rubric endpoints, `check_rater_contrast` reports observed category use and checks assignment support after excluding works scored entirely at a rubric endpoint. New group DFF requests retain the category counts and the number of endpoint works on each shared-work link.
- Add `category_design` to inspect score-specific weights, coefficient signs, anchor constraints and conditional probabilities for a selected RSM or PCM profile. Separately fitted interactions use their own main effects and steps.
- Show the target type and per-cell rating count in the joint interaction table, including when reopening a saved result. A zero count identifies a cell whose estimate depends on model constraints.
- Match agreement and Krippendorff's alpha by the full tuple of context identifiers, preserving distinct contexts when an identifier contains a pipe character.

## mfrmpy 0.2.2

- Add `check_rater_contrast` to check whether observed assignments identify a prespecified rater severity contrast and to show the works linking the raters.
- Compare planned and scored cells, identify missing and unplanned ratings, and show when scoring a single missing cell would restore structural support.
- In group comparisons, reject work IDs shared across groups in ratings or the planned roster by default. Use `shared_work_locations=True` for an intentionally shared location per repeated work ID.

## mfrmpy 0.2.1

- Preserve `score_k` facet labels, round accepted near-integer scores, and report invalid scores and ambiguous IDs before estimation. Cell density uses unique observed cells. Large unverified design ranks have unknown nullity.
- Apply individual and group-mean anchor constraints to the affected levels when assessing cohort linkage. Rater profiles label the fitted direction. G and Phi each use their own denominator, including when object variance is zero.
- Reopen older archives without refitting. If original ratings and fitted categories or `score_k` IDs disagree, retain the archive, explain the mismatch and require a fresh fit for reporting. Historical intervals may be withheld after numerical source changes.
- Withhold the measure table and explain missing facet or level identifiers when reporting incomplete saved diagnostics.
- Commit CSV table sets through one manifest with file digests and the analysis content fingerprint. Open files using paths in that manifest.
- Direct PyPI project links to the Python repository and list the related Web/Desktop repository separately. The development-status classifier is Beta.

## mfrmpy 0.2.0 — 2026-11-18

- Separate JMLE size-limited dense rank audits (`stat.jmle.identifiability_audit_size_limit`),
  proven structural rank deficiency (`stat.jmle.eta_rank_deficient`) and
  unverified optimizer termination (`stat.estimation.optimizer_termination_unverified`)
  across qualification snapshots, tables, figure cautions, HTML reports and CSV
  manifests.
- Surface finite conditional and fixed-SD MML `ModelSE`, fit-adjusted `RealSE`
  and exploratory normal bands with explicit `Basis`, `SEUse = "screening_only"`,
  `CIUse = "screening_only"` and `SupportsFormalInference = False`, while keeping
  non-converged, rank-deficient, free-SD, fixed-constraint and extreme-endpoint
  cells withheld.
- Expand `Separation and Reliability by Facet` to the four `SEMode` (`model` /
  `fit_adjusted`) × `DistributionBasis` (`sample` / `population`) series with
  `Levels`, `EstimateAvailable`, `SEAvailable`, `ExcludedLevels`,
  `AggregationTarget` and `SupportsFormalInference = False`.
- Adopt `mfrmr` 0.3.0 fit safeguards (`df >= 1` ZSTD guard on both engine and
  FACETS conventions, JMLE extreme-person boundary-proxy ZSTD guard, and complete
  row variance/residual checks) with explicit `FitStatus` and `FitReason` columns.
- Add `mfrmpy.export_csv(analysis, directory)` and apply one shared qualification
  contract across `tables`, `plot`, `report_html`, `export_csv` and `.mfrm`
  reload, preserving raw archived values and save-time reasons (`Saved*` columns
  and `qualification_at_save`) without refitting or altering archive fingerprints.
- Compress newly written `.mfrm` archives with deterministic outer gzip (`\x1f\x8b`,
  single-pass serialization, ~6x smaller output) while reading both gzip-compressed
  and earlier uncompressed `.mfrm` archives with bounded streaming decompression
  guards, and generate Web `.mfrm` downloads on demand.
- Expand `mfrmpy.plot` and `.mfrm` report/viewer figures with zero-refit `mfrmr`
  diagnostic plots (`"facet"`, `"rater_severity"`, `"step"`/`"thresholds"`,
  `"bubble"`, `"expected"`/`"tcc"`, `"information"`, `"fair_average"`,
  `"unexpected"`, `"residual_qq"`, `"pca_loadings"`, `"bias_ranked"`, plus
  `"Outfit"`/`"OutfitZSTD"` on `"pathway"`), preserving qualification holds and
  `presentation="explained"|"manuscript"` caption separation.
- Harden boundary and degenerate-input safeguards in alignment with `mfrmr` 0.3.0:
  gate zero-count internal/boundary score categories and single-category PCM
  step-facet levels (`stat.category.*`), unpenalized MML endpoint recession
  levels (`stat.mml.extreme_free_facet_location`), disconnected MML rating
  cohorts across general SEs, specified intervals, joint interactions and bias
  (`stat.mml.population_assumption_linked`), single-observation free JMLE fit
  mean squares (`unavailable_zero_df`), `ObservedCategories` / G/D and agreement
  zero-variance notes, and `SavedReliability` provenance hygiene.
- Consolidate the public `mfrmpy` API and shared internal renderers: add
  optimization-free `mfrmpy.check_design`, one-screen `mfrmpy.summary`, and
  `mfrmpy.tables(analysis, kind=...)` selectors; accept `numpy.integer` /
  `numpy.bool_` scalars, `person`/`facets`/`score` column aliases on `analyze`
  and `check_design`, and `facet`/`statistic` aliases on `report_html`; and
  unify table/category-curve helpers across `basic_analysis`, `desktop_analysis`,
  `visual_maps` and `desktop_outputs`.
- Align defaults, step/bias tables, and scale-orientation options with 4-engine
  verification (`mfrmpy` / `mfrmr` 0.3.0 / `TAM` 4.3.25 / `ConQuest` 5.47.5):
  raise the default fixed-SD MML quadrature order in `analyze` to `quad_points=31`
  (retaining archived `quad_points` in reopened `.mfrm` projects) and surface
  `SupportsFormalInference = False` and `Reason` in `Specified intervals`; add the
  zero-refit `Step Thresholds` table (`kind="steps"` / `"thresholds"`) with MML
  full observed-information delta-method SEs, JMLE conditional step-information SEs,
  transition counts and disorder flags; expose `noncenter_facet` and `positive_facets`
  across `analyze`, `check_design`, `summary` and `.mfrm` validation/portability; and
  enrich the `mfrmpy` conditional `Bias` screening table (`ObsScore`, `ExpScore`,
  `ObsExpAvg`, `BiasSize`, `SE`, `Z`, `LR_ChiSq`, `LR_Prob`, `Use="screening_only"`,
  `SupportsFormalInference=False`) while preserving the Web APA publication contract.

## mfrmpy 0.1.0 — 2026-11-15

- Release the first stable Python library; normal installation uses
  `python -m pip install mfrmpy` without `--pre`. Existing installations can
  update with `python -m pip install --upgrade mfrmpy`.
- Define the supported public API and patch-release compatibility within
  0.1.x, including saved-project read compatibility. Document how incompatible
  API changes and numerical corrections will be communicated.
- Retain the 0.1.0a2 calculations, dependencies, public call signatures and
  archive format. Earlier alpha and hosted Web projects keep their analysis
  identities, qualified tables and notes when restored without refitting.

## mfrmpy 0.1.0a2 — 2026-11-15

- Include PyArrow >=16.0 and require pandas >=3.0 / NumPy >=1.26 so a normal
  installation can restore the exact string storage and missing-value types
  saved by the hosted Web app. The first package's numeric-only dependencies
  could not restore Arrow-backed projects; pandas 2 also lacks the required
  string missing-value constructor argument.
- Add installed-package checks for Python/Arrow string storage with both
  `pd.NA` and NaN, preserving leading-zero identifiers, literal `"nan"` text,
  saved fingerprints and zero-refit restoration. Calculations and the archive
  format are unchanged.

## mfrmpy 0.1.0a1 — 2026-11-15

- Publish [`mfrmpy` 0.1.0a1](https://pypi.org/project/mfrmpy/0.1.0a1/) as an initial
  pre-release Python library sharing the existing
  desktop/Web calculation engine. Add a documented public interface, bundled
  synthetic data, qualified tables, .mfrm save/reload, and optional figures/HTML.
- Package shared reporting text without depending on a repository checkout.
  Numerical algorithms and statistical interpretation boundaries are unchanged.
- Add wheel/source-distribution validation and installed-package CI, with
  publication available only through an explicit manual request on main.
- Update the Web workflow control budget for the existing saved-project entry.
- Check Web archive interoperability through completion instead of treating
  a 45-second AppTest limit as a functional failure. Statistical assertions
  and the application runtime remain unchanged.

## Unified macOS & Windows Desktop preview — 2026-10-31

The [macOS (Apple Silicon) and Windows 11 (x64) preview release](https://github.com/Ryuya-dot-com/MFRM_Python_Application/releases/tag/desktop-20261031)
hosts both standalone ZIP archives directly on GitHub Releases (retaining displayed app version `0.2.19-beta`):

- Embed custom MFRM application icons (`.icns` / `.ico`), Windows `VSVersionInfo` metadata, uncompressed binaries (`upx=False`), and GitHub Actions Sigstore SLSA build provenance on the Windows archive.
- Vectorize core `mfrm_app/engine.py` sufficient-statistic and Hessian calculations with exact numerical equivalence, and unify univariate `G/D-Study` computation under `mfrm_app/generalizability.py` (closed-form arbitrary integer D-Study projections, centered-tensor orthogonal ANOVA residual sums of squares, fixed-facet conditioning for balanced ≥3-facet data, preflight balance checks, and streamlined bilingual result notes).

## Windows Desktop preview — 2026-10-30

The [Windows 11 x64 preview](https://github.com/Ryuya-dot-com/MFRM_Python_Application/releases/tag/desktop-windows-20261030)
includes Python and retains the displayed app version 0.2.19-beta. The dated
desktop tag identifies this distribution separately from the earlier Web release.

- Integrate the complete initial desktop workflow: RSM/PCM with JMLE or fixed-SD
  MML, Wright/Pathway/category figures, conditional bias, specified intervals,
  joint interactions and supported G/D studies in one application.
- Add English/Japanese controls, explanatory/manuscript figures with separate
  captions, and HTML/CSV/PNG/SVG exports. Save extended projects while retaining
  read support for the older basic format. Older applications cannot read the
  extended format; preserve original projects during updates.
- Correct Windows worker completion and failure handling, including pipe EOF
  (`WinError 109`), cancellation and retry. Preserve results until worker exit
  status is known.
- Preserve observation indices in score-probability calculations after score
  rows are excluded, including gapped, permuted, duplicate and text indices.
- Correct FACETS score-file parsing: keep `PtMea`, `PtBis` and `PtBisI` distinct.
  The application's existing PTMEA definition remains different from FACETS
  PtMea; see the [bounded comparison](https://github.com/Ryuya-dot-com/MFRM_Python_Application/blob/main/validation/FACETS_WINDOWS_DESKTOP_REVIEW_20261029.md).
- Correct pandas reporting compatibility without changing numeric values or
  unavailable-output handling. Isolate Streamlit AppTest state so later spawned
  desktop workers use the correct process entrypoint.
- Provide bilingual desktop guides and a self-contained ZIP startup guide;
  distinguish source archives from application downloads, and explain saved
  project compatibility and output-specific interpretation limits.
- Reorganize the public roadmap, release checklist and deployment guidance by
  their reader and purpose. Keep release changes separate from development
  diaries and statistical study records.

The Windows application is an unsigned preview. Its release lists download
details, tested environments and limitations. The macOS package is not yet
publicly released.
Existing inferential restrictions and supported-design conditions remain in
force. A published Web/source version does not establish desktop acceptance.

## 0.2.19-beta — 2026-10-28

This release updates the Web application and Python source; it does not include
standalone desktop binaries.

- Add specified intervals for selected fixed-SD RSM/PCM facet levels and
  prespecified differences, using full structural covariance and target-specific
  termination, identification, boundary, information and quadrature checks.
- Save the same interval record in tables, figures, CSV/JSON/HTML and
  Word/PDF/HTML reports. Reload matching interval records without refitting;
  reject incompatible, stale or inconsistent records.
- Retain intervals computed later in opted-in history for the exact analysis.
  Preserve metadata-only history and access to saved results after inputs change.
- Improve bilingual input, analysis, report and restoration guidance. Preserve
  non-default optional-analysis settings, uploaded inputs and cache identity.
- Use basic reports for the main results and detailed reports for methods and
  writing supplements. Improve table titles, units, notes, pagination and CSV
  selection, and include result-aware reporting guidance.

<a id="unreleased--directory-review-corrections"></a>

### Output and interpretation corrections

- Carry failed-fit, person-boundary and calibration restrictions through live,
  cached and reopened tables, figures, reliability, scoring and report prose.
  Preserve valid structural results without promoting unsupported person values.
- Restrict general MML uncertainty, free-population-SD uncertainty, information
  criteria/model recommendations, conditional bias significance and automatic
  equivalence conclusions to their documented scope. Close report and stale-
  result paths that could bypass those restrictions.
- Preserve the estimator's actual stopping settings and distinguish optimization
  error from quadrature sensitivity. Offer explicit finer-quadrature refitting
  without silently changing the saved original analysis.
- Require comparable data, likelihood bases, constraints and population settings
  when retaining model comparisons. Numerical agreement alone does not establish
  empirical model validity or estimator superiority.
- Restrict G/D ANOVA to supported complete, balanced, unit-weight one-/two-random-
  facet designs; explain unsupported designs and distinguish signed variance
  components from the values used in coefficients.
- Explain Strata, fit statistics, scale direction, fixed anchoring versus joint
  calibration, and interaction diagnostics without equating them with actual
  groups, exclusion decisions or assessment fairness.
- Correct category-curve fallback rendering and preserve interpretation notes
  when saving plots and reports. Hosted static PNG generation depends on the
  renderer; interactive HTML remains the offered fallback when unavailable.

Specified intervals are pointwise model-based approximations, not a finite-
sample coverage guarantee. Their availability does not remove restrictions on
Person-score uncertainty, free-SD inference, equivalence or other held outputs.

## 0.2.18-beta — 2026-09-15

- Improve Japanese guidance across setup, results, diagnostics and exports.
- Add a Home action that preserves data, settings and results.
- Add current-fit comparison exports and optional offline PCM reference scripts.
- Add a read-only fixed-SD PCM returned-point check that distinguishes optimizer
  stationarity from quadrature sensitivity and does not release inference holds.

## 0.2.17-beta — 2026-09-13

- Consolidate the Web application with simpler onboarding, English/Japanese
  guidance, preserved workspace context and clearer report/export routes.
- Keep display-density controls accessible and repair citation preparation.
- Preserve output protections, optimizer-coordinate identification and relevant
  numerical checks. Development-only studies do not establish broad inference.
- Make normal verification work from a clean checkout using synthetic fixtures;
  separately retained study evidence remains outside that test selection.

## 0.2.15-beta - 2026-06-17

- Expand rating-design, G/D planning, model-comparison, parameter-recovery,
  residual-PCA, bias and uncertainty-review outputs. Later interpretation
  restrictions supersede any earlier presentation of those outputs as ready.
- Add claim-to-evidence and manuscript/figure bundles, reference exports,
  publication table styling and result-aware reporting guidance.
- Expand English/Japanese controls and spreadsheet guidance. Add Excel,
  Parquet and JSON inputs, column-role detection and wide-table conversion.
- Improve category information and GPCM fair-average calculations, including
  handling of nonfinite predictors. Retain their method-specific limitations.
- Clarify licensing, external-reference roles and the distinction between native
  computation and optional external code-generation/compatibility surfaces.

## 0.2.14-beta - 2026-04-18

- Add sparse music peer-rating and large-scale writing scenarios and improve
  scenario selection/readiness messages.
- Correct categorical aggregation that expanded unobserved combinations and
  crashed sparse-design agreement calculations.
- Permit singleton-facet input to proceed with an appropriate readiness message
  and avoid selecting singleton columns as default facets.

## 0.2.13-beta - 2026-04-18

- Add a binary reading/testlet-format example and guidance distinguishing fixed
  task effects from random testlet models; core binary score handling already
  existed.
- Prefer exact column-name matches so `Score` is not confused with `Scorer`;
  reject duplicate columns after role mapping.
- Guard singleton variance calculations and improve multi-author citation parsing.

## 0.2.12-beta - 2026-04-18

- Add complete sample-to-results UI checks and small-input boundary cases so
  valid generated data also exercises dependent widgets and output rendering.

## 0.2.11-beta - 2026-04-18

- Fix forest-plot, misfit-ranking and bias-heatmap controls whose bounds could
  crash when facets contained only a few levels.

## 0.2.10-beta - 2026-04-18

- Add Matplotlib fallbacks for publication figures when the Plotly static-image
  renderer is unavailable.
- Simplify one-click Word/PDF/HTML downloads and make figure failure handling
  explicit rather than silently omitting expected report figures.

## 0.2.9-beta - 2026-04-17

- Add ingestion-time outlier review and broaden checks for existing outputs.
- Reduce repetitive sidebar instructions while preserving readiness messages.

## 0.2.8-beta - 2026-04-17

- Simplify data-source selection, add scenario switching and display the active
  dataset's context without requiring a separate expander.

## 0.2.7-beta - 2026-04-17

- Add selectable synthetic assessment scenarios with descriptions, references
  and scenario-specific downloadable CSV names.

## 0.2.6-beta - 2026-04-17

- Expand contextual Help and apply essential/full display selection to Help
  and Report views without removing the detailed routes.
- Make replayable configuration fields explicit and preserve stable tab keys.

## 0.2.5-beta - 2026-04-17

- Add contextual Help popovers and an essential/full display-density control.

## 0.2.4-beta - 2026-04-17

- Add observation-coverage and category-usage plots, forest plots, residual Q–Q
  plots and measure ECDFs. Add posterior diagnostic plots to the historical
  optional viewer; their existence does not qualify the underlying inference.

## 0.2.3-beta - 2026-04-17

- Align readiness and reporting checklists with the outputs actually available.
- Repair outdated navigation references and explain why a diagnostic was skipped.
- Expand Help, troubleshooting and documentation of optional upload/download
  surfaces.

## 0.2.2-beta - 2026-04-17

- Add analysis context, glossary access and consistent measure-table ordering.
- Improve diagnostic reference-line visibility and preserve current analyses
  when visiting the historical posterior viewer.
- Correct column ordering for empty tables and improve generated-code downloads.

## 0.2.1-beta - 2026-04-17

- Add downloadable sample CSVs, upload-size checks, history-deletion confirmation
  and a read-only configuration preview.
- Connect chart-reading guides to plots and show readiness with text as well as
  color. Improve keyboard focus, reduced-motion behavior and narrow layouts.
- Improve output-format guidance, rounding and history memory use.

## 0.2.0-beta - 2026-04-17

- Add historical download-only advanced-model code generators and an optional
  posterior viewer; these were not native inference engines in the application.
- Add publication-document exports, chart guidance, readiness/history controls
  and more specific analysis-failure explanations.
- Extend PCA, bias and reliability diagnostics with explicit unavailable cases.

## 0.1.2-beta - 2026-04-12

- Add broader category-curve exports, synthetic demonstration reports and
  manuscript/interpretation guidance with explicit limitations.
- Add publication figure bundles and HTML fallback when PNG rendering is
  unavailable; align report readiness and displayed interpretation thresholds.
- Preserve uploaded streams during previews and invalidate predictions when
  uploaded content changes rather than relying only on filename and size.

## 0.1.1-beta - 2026-04-12

- Add local/hosted deployment guidance and a contract for optional comparisons
  with external software, distinguishing their targets and methods.

## 0.1.0-beta - 2026-04-12

- Introduce the standalone Streamlit application with RSM/PCM, bounded GPCM,
  JMLE/MML and advanced analysis workflows, subject to their documented limits.
- Include privacy guidance, reproducibility metadata, environment/self-test
  commands, synthetic examples, anchor guidance and MIT licensing.
- Do not claim exact numerical parity with FACETS, TAM, sirt, mirt or mfrmr.
