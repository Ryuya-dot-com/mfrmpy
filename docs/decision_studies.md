# Archived studies of individual decisions

**Research reproduction only.** Work on strict near-cut error guarantees
concluded with 0.5.0.dev39. We found no basis for relying on a few local
records to establish the assumed error bounds. The examples below preserve
the research protocols, including their original conditional language.
Approval within an example does not validate a local pass/fail policy.
Keep personnel, ratings and proposals private.

For routine work, [audit second ratings](python_library.md#plan-and-audit-independent-double-ratings),
[inspect a rubric](python_library.md#review-prompts-and-rubric-boundaries)
or [check a comparison](python_library.md#first-analysis).

## Reproduce a particular study

- [Decide whether another reader could resolve a hold](#decide-whether-another-reader-could-resolve-a-hold)
- [Choose a second reader or a new task](#choose-a-second-reader-or-a-new-task)
- [Check local calibration and errors among decided cases](#check-local-calibration-and-errors-among-decided-cases)
- [Plan independent confirmation one task at a time](#plan-independent-confirmation-one-task-at-a-time)
- [Choose the next rubric task from earlier responses](#choose-the-next-rubric-task-from-earlier-responses)
- [Certify one policy across four decision strata](#certify-one-policy-across-four-decision-strata)

## Decide whether another reader could resolve a hold

Use `allocate_double_ratings(..., review=...)` for an individual standard on
an **externally calibrated logit scale**. Before grading, freeze the complete
initial roster, rubric, standard, error model, eligible readers, capacities,
budget and risk limit. After collecting the planned initial grades, identify
which held scripts to send for **one additional blind reading per person**.
The decision is about the person's latent performance across the specified
tasks. Treat a person at the standard as passing.

This requires more external information than an anchored fit. A person's
performance can vary across tasks even if readers agree perfectly. A second
reader sees the same performance. A single anchor SE, a conditional EAP
interval or a new fit to the current scores cannot supply all these inputs.

```python
import pandas as pd
import mfrmpy as mf

# Synthetic, externally calibrated reading of two scripts per person.
initial = pd.DataFrame({
    "Student": ["P1", "P1", "P2", "P2", "P3", "P3", "P4", "P4"],
    "Script": ["a", "b", "c", "d", "e", "f", "g", "h"],
    "Prompt": ["X", "Y"] * 4, "Reader": ["A", "B"] * 4,
    "Grade": [4, 3, 2, 2, 1, 0, 4, 4],
})
# All eligible readers and capacity limits are fixed before seeing grades.
steps = {(t, r): [(s + d + v - .10, s + d + v + .10)
                  for s in (-1.2, -.4, .4, 1.2)]
         for t, d in [("X", -.3), ("Y", .3)]
         for r, v in [("A", -.6), ("B", -.15), ("C", .25), ("D", .7)]}
review = dict(
    person="Student", task="Prompt", rater="Reader", score="Grade",
    rating_levels=[0, 1, 2, 3, 4], cut=(-.05, .05), steps=steps,
    source="Synthetic calibration", work_ids=["ref1", "ref2"],
    calibration_alpha=.01, work_effects={-.8: .25, 0: .50, .8: .25},
    eligible={w: ["C", "D"] for w in initial.Script}, capacity={"C": 1, "D": 1},
    assume_planned=True, assume_blind=True, assume_calibrated=True,
)
options = dict(work="Script", n=2, seed=43)
plan = mf.allocate_double_ratings(initial, **options, review=review)
print(plan["decisions"][["Person", "Decision", "Reason"]])
print(plan["assignments"][["Work", "Rater"]])
# Simulate the returned log. In practice retain the original PlanID.
log = plan["assignments"].copy()
log["Score"] = log["Person"].map({"P1": 4, "P3": 0, "P4": 4})
result = mf.allocate_double_ratings(initial, **options, review={**review, "completed": log})
print(result["decisions"][["Person", "PassP", "FailP", "Decision", "Reason"]])
```

Here P1's script **b** goes to D and P4's **h** to C. Giving C to P1 would
improve P1's chance of resolution, but cost P4 more. P2 remains on hold
even with the strongest or weakest extra grade. P3 is below the standard
at the initial look. The two returned grades in the example are synthetic.

### Read and reconcile the plan

- `decisions` shows every person, ordinal initial total, two adjusted
  one-sided p-values and a `pass`, `fail` or `hold` decision. Smaller
  `PassP` supports passing and smaller `FailP` supports failing. Neither
  is a probability that the decision is wrong. `Reason` distinguishes
  no available reader, no possible resolution in one reading, budget or
  capacity limits, awaiting a score and still uncertain after review.
- `assignments` identifies the person, work, task, reader and plan.
  Send only the necessary identifiers and script to each reader. Mask
  identities where possible. Keep prior scores, predictions and decisions
  confidential. Preserve IDs as strings in logs, including leading zeros.
- `candidates` gives the possible pairs for held people.
  `outcomes` shows the decision for each possible returned grade.
  The optimizer maximizes the sum of predicted resolutions within the
  constraints. It skips pairs with no possible resolution. `unused` is
  unassigned budget. Inspect access and holds by group before deployment.
  This objective does not equalize opportunities across groups.
- Save initial ratings, settings, seed, package and solver versions,
  dispatch table and returned log. Use the unchanged initial records
  with the **cumulative** completed subset of the original assignments.
  A missing return leaves the person on hold. A duplicate, reassignment
  or mismatched plan is rejected. The plan ID checks consistency on
  replay. It cannot detect unrecorded grades or prove advance registration.
  Do not add completed reviews to the initial roster or repeatedly run a
  new look. If unresolved, arrange fresh evidence under a new design with
  its own error budget. Avoid sending the same script round again.

### Specify the measurement errors

- One row per planned initial reader and script, with a unique script
  for each person and task. Several initial readers can share a script.
  Supply all grade levels in increasing order. The test uses their
  positions starting at zero, including unused categories. Reconcile
  missing scores and undeclared exclusions first. Keys in `eligible`
  are work IDs as strings. Give an explicit list for every work, using
  `[]` when necessary. Exclude conflicts and readers who could recognize
  previous ratings. A listed reader must be new to that work and have a
  declared capacity. Zero capacity removes the option. `n` is a total
  limit. Use `n=0` only for a design fixed to a single look in advance.
- At category transition k the adjacent log odds of k over k−1 are
  ability + shared work effect − step difficulty. `steps[(task, reader)]`
  gives the **combined** thresholds, including task, reader, scale origin
  and category effects. Positive reader severity increases difficulty.
  Use a number for a known value or a (lower, upper) pair for each step
  and for `cut`. All bounds must hold **simultaneously**, including any
  drift since the pilot. If only separate simultaneous bounds for
  components are available, add their endpoints with the proper signs.
  Count a common anchor once in a threshold. If it shifts the standard
  equally, express both on a common relative scale first.
- `calibration_alpha` is the probability allowance for failure of the
  entire external calibration, including the standard and work model.
  For example, a simultaneous 99% envelope uses .01. Marginal 99%
  limits for many parameters do not give that envelope. Use zero only
  for known models or hard bounds. Supply the independent source and
  all external work IDs. Disjoint labels alone cannot prove independence.
- `work_effects` specifies the distribution of independent deviations
  across scripts, conditional on ability. It is shared by **all** readers
  of the script. `work_bound` optionally allows a further absolute
  deviation in logits for every work. For a defensible deterministic
  bound B alone use `work_effects={0: 1}, work_bound=B`. Using zero for
  both requires no residual person-by-task variation. A standard deviation
  is not a hard bound. If a broad bound leaves everyone on hold, a new
  independent performance or a better external study of task variation
  may be needed. Never narrow a bound just to obtain decisions.
  Require blind conditional independence of all
  potential grades given the performances and calibrations. Shared
  scoring sessions, halo, copying and selective retention can violate it.
  Don't assert the three assumptions without supporting evidence.

### How decisions and priorities differ

The default `alpha=.05, scope="person"` limits a specified person's chance
of a wrong direction over the entire plan under the stated assumptions.
It does not limit the error fraction among selected people or decided
cases. Choose `scope="cohort"` in advance for the risk of **any** wrong
decision in the complete roster. The external failure allowance is
charged once. The remaining budget is divided by roster size in cohort
mode. At a fixed ability only one direction is wrong, including at equality.

For passing, the worst null uses the upper cut, lower thresholds and
positive work allowance. Reverse these choices for failing. Conditional
on the shared work effects, increasing an adjacent log odds parameter
moves the grade distribution upward. Coupling the same underlying
uniform draws therefore orders all potential ratings together. Compute
one-sided tail ranks at these endpoints for the initial sum and every
possible augmented sum. Calibrate the minimum rank over **all** these
looks. The rejection event increases in the oriented grades. The
probability for the observed path uses only its observed ranks against
that joint reference, so looking at the initial scores to choose readers
is covered. The computation convolves finite distributions within work,
averaging over the shared effect before combining works. No large-sample
normal approximation is needed for the decision.

Ranking alone uses the calibration midpoints and a working normal ability
distribution centered at the midpoint standard (`planning_sd=1.5` by
default, 41-point quadrature). It conditions on initial grades, sharing
the work effect when predicting the extra reader. `PredictedResolution`
is a planning estimate. Its accuracy depends on those choices. The model
does not learn a population from a few current examinees. The risk test
does not depend on the planning prior. Declaring many possible readers
can reduce initial power. Compare planned alternatives before scoring.

## Choose a second reader or a new task

One more reading can settle a disagreement about the same script. If
performances vary substantially, another task may provide more evidence.
Choose the eligible actions **before any initial grades are known**.
Use the same independent calibration, standard, error allowance and
[measurement assumptions](#specify-the-measurement-errors) throughout.

Pass a long table in `review["new_tasks"]`. Use your original person,
work, task and reader column names, with one row per feasible new
assignment. Reserve a new work ID for each person and new task. Repeat
that ID for different eligible readers. Include only people on the
initial roster. The person must not have attempted the proposed task.
Provide a combined step calibration for every proposed pair, under the
same simultaneous bounds as the initial ratings. Leave out grades.
In `eligible`, give an empty list for any script with no possible
rereading. Omit `new_tasks` to keep the previous review calculation.

```python
import pandas as pd
import mfrmpy as mf

initial = pd.DataFrame({
    "Student": ["P1", "P1", "P2", "P2", "P3", "P3", "P4", "P4"],
    "Script": list("abcdefgh"), "Prompt": ["X", "Y"] * 4,
    "Reader": ["A", "B"] * 4, "Grade": [4, 3, 2, 2, 1, 0, 4, 4],
})
# Reserve work IDs before scoring. Do not include future grades.
future = pd.DataFrame(
    [(p, p + "-Z", "Z", r) for p in initial.Student.unique() for r in ["C", "D"]],
    columns=["Student", "Script", "Prompt", "Reader"],
)
steps = {(t, r): [(s + d + v - .1, s + d + v + .1) for s in (-1.2, -.4, .4, 1.2)]
         for t, d in [("X", -.3), ("Y", .3), ("Z", 0.)]
         for r, v in [("A", -.6), ("B", -.15), ("C", .25), ("D", .7)]}
review = dict(
    person="Student", task="Prompt", rater="Reader", score="Grade",
    rating_levels=[0, 1, 2, 3, 4], cut=(-.05, .05), steps=steps,
    source="Synthetic joint calibration", work_ids=["ref1", "ref2"],
    calibration_alpha=.01, work_effects={-1.6: .25, 0.: .50, 1.6: .25},
    eligible={w: ["C", "D"] for w in initial.Script}, capacity={"C": 1, "D": 1},
    assume_planned=True, assume_blind=True, assume_calibrated=True,
    new_tasks=future,
)
options = dict(work="Script", n=2, seed=43)
plan = mf.allocate_double_ratings(initial, **options, review=review)
print(plan["assignments"][["Person", "Action", "Work", "Task", "Rater"]])
print(plan["decisions"][["Person", "Decision", "Reason"]])

# Synthetic returns. Keep the original action, IDs and plan identifier.
log = plan["assignments"].copy()
log["Score"] = log.Person.map({"P3": 0, "P4": 4})
result = mf.allocate_double_ratings(initial, **options, review={**review, "completed": log})
print(result["decisions"][["Person", "Decision", "PassP", "FailP"]])
```

In this example, assign P3 a fresh task Z, with reader D. Ask C to read
P4's existing script g without seeing the first grade. P1 and P2 stay
on hold under every possible single return. The final grades are
synthetic. Do not tell readers what grade could settle a case.

- The optional new-task columns `Cost` (positive integer) and
  `Completion` (probability between zero and one) both default to one.
  A rereading costs one unit. A new task costing two uses two units of
  `n` and one unit of the assigned reader's capacity. Reserve the cost
  even if the person does not return the work. An unavailable reader,
  a zero completion probability or an unaffordable task removes that
  option before calibration. Use predeclared availability only.
- In `candidates`, compare `PredictedResolution * Completion` across
  actions. The optimizer maximizes the sum of these planning estimates
  across the roster, with at most one action per person. Predictions
  assume completion is unrelated to the unseen grade given the data.
  A gain estimate can be sensitive to the ability prior, costs and the
  model for work variation. It does not guarantee a correct decision.
- Keep `Action` (`blind_review` or `new_task`) and all IDs from
  `assignments` on the returned log. A missing return stays open.
  Do not switch actions after seeing grades, add a third look or
  restart a plan on a selected subset of previously held cases.
  Check the distribution of opportunities and holds across groups.

### Why the choice is included in the error calculation

For an existing script, the prediction updates its shared effect with
the first readings. A fresh script has a new effect drawn independently
given ability. A new task must measure the same construct on the same
scale. Check practice, fatigue, content overlap and transport of the
calibration. A fitted Bayesian credible interval from this cohort does
not supply the simultaneous external bounds required here.

For a person with an available new task, calibrate the smallest
one-sided tail rank over the initial total and **all** possible
one-action totals. At a fixed initial total and existing work effects,
compute the conditional probability of crossing each rank threshold
for each action. Integrate over a fresh work effect for a new task.
The maximum bounds the chance of a hit by any one choice made without
seeing its future grade. Equivalently use one common uniform quantile
for all alternative grades, independent of the first ratings. Only one
alternative can be observed, so this construction preserves the
selected grade's conditional distribution. With the same uniform
quantiles, more favorable ability and step values move all oriented
scores in the same direction. This justifies the endpoint calibration.
The implementation integrates the maximum by finite convolution over
the original works. It does not assume that adding candidates always
improves the number of correct decisions. With no feasible new task the
original reading-only calibration applies.

The error limit covers the preplanned sequence for a specified person
or the entire roster as requested. It does not bound the fraction wrong
among those selected, among those with a decision, or conditional on a
particular initial grade. Near the standard many decisions can remain
open, and the fraction wrong among the few decided cases can be high.

## Check local calibration and errors among decided cases

A low chance of making a wrong decision across all students can coexist
with a high fraction of mistakes among the few decided near the standard.
Keep the original pass rule, including a pass at equality. Fix the checks
before grading. Use `allocate_double_ratings(..., review=...)` throughout.

| Decision to support | Optional setting | What to inspect |
|---|---|---|
| Move reference thresholds to local scoring | `transfer` | Paired severity intervals and unsupported readers |
| Require independent evidence for this roster | `release` | Final `decisions.Decision`, reason and signed bounds |
| Require evidence of low error among releases | `release["audit"]` | Upper limits separately on either side, near and far |

Use the audit when an error limit **among decided cases** is required.
With no audit, `SelectiveRisk` reads `not_assessed`. Independent
confirmation alone protects a different quantity. A hold never counts
as a correct classification. Do not infer a zero error rate from a group
with no releases.

### Confirm a decision on a small roster

In this synthetic example the reader uses the same severity shift on
three prompts. The confirmation instrument uses independent binary
performances measuring the same standard. S1 and S2 obtain confirmed
decisions. S3 has an initially favorable result and stays on hold.
S4 lacks enough evidence for even a provisional decision.

```python
import mfrmpy as mf
import pandas as pd

# Synthetic grades. This design has three works per student.
initial = pd.DataFrame(
    [(p, p + t, t, "A", x) for p, x in zip(["S1", "S2", "S3", "S4"], [0, 4, 4, 2])
     for t in "XYZ"],
    columns=["Student", "Script", "Prompt", "Reader", "Grade"],
)
# Two independent readings on the same bridge scripts, off the live roster.
pairs = pd.DataFrame({
    "Work": [f"B{i}" for i in range(60)], "Rater": "A", "Task": list("XYZ") * 20,
    "Reference": [1, 3] * 30, "Current": [3, 1] * 30,
})
review = dict(
    person="Student", task="Prompt", rater="Reader", score="Grade",
    rating_levels=[0, 1, 2, 3, 4], cut=(-.05, .05),
    steps={(t, "A"): [-1.2, -.4, .4, 1.2] for t in "XYZ"},
    source="External pilot", work_ids=["ref-1", "ref-2"], calibration_alpha=.01,
    work_effects={-.5: .25, 0.: .5, .5: .25},
    eligible={w: [] for w in initial.Script}, capacity={},
    assume_planned=True, assume_blind=True, assume_calibrated=True,
    transfer=dict(pairs=pairs, by="rater", alpha=.01, independent=True),
    release=dict(source="Local benchmark v1", alpha=.05, independent=True,
                 probes=dict(trials=12, cut=(.48, .52))),
)
# No extra rereadings. Confirmation has its own workload.
plan = mf.allocate_double_ratings(initial, work="Script", n=0, seed=43, review=review)
print(plan["transfer"][["Task", "Rater", "Lower", "Upper", "Status"]])
print(plan["decisions"][["Person", "Provisional", "Decision"]])

# At the fixed deadline, return all rows including missing results.
evidence = plan["confirmation"].copy()
evidence["EvidenceID"] = "independent-" + evidence.Person
evidence["Successes"] = evidence.Person.map({"S1": 0, "S2": 12, "S3": 7})
review["release"]["evidence"] = evidence
final = mf.allocate_double_ratings(initial, work="Script", n=0, seed=43, review=review)
print(final["decisions"][["Person", "Provisional", "Decision", "Reason"]])
```

### Measure the local severity shift

Use independent bridge works disjoint from the external calibration
sample, the initial roster and future work. Supply unique string
`Work` IDs and string `Task`, `Rater` matching the declared steps.
Each pair refers to **the same performance** under the original and
local conditions. Use `Reference` and `Current` on the original rubric.
Resolve missingness before running the analysis. Require blind scoring,
independent pairs and retention unaffected by score orientation. The
reference must reproduce the corresponding original thresholds. A pair
of ratings produced by two locally drifting readers cannot establish
a link to an external standard.

Each group's starting model adds a location shift to every step.
Positive shifts indicate greater severity. Use `by="cell"` (default)
for separate task and reader combinations, `"rater"` for a reader
shift across tasks, or `"common"` only with evidence of a common shift.
Do not choose the grouping after seeing which one yields decisions.
No pairs, all ties or a one-sided unbounded interval block dependent
initial judgements and exclude unsupported future actions. Other
students and readers remain available. The transfer table repeats the
same group limits on its covered cells. Count each group only once.

Condition on each unordered pair of category indices. For an absolute
gap d, the odds that Current is lower are exp(d × shift). Performance
quality cancels. Invert both inclusive tails of the weighted sum using
the [paired severity calculation](python_library.md#two-raters-on-the-same-works).
Divide transfer alpha across the planned groups, even those without
information. For a prespecified hard `residual` bound on every shift
around its group center, pair orientation odds lie between the same
endpoints with shift ± residual. Monotonicity of the sum adds one
residual allowance for the bridge and another for the live transition.
The resulting interval is added to every original step band. Inspect
`settings["local_steps"]` and the combined `CalibrationAlpha`.

Reserve both the original simultaneous calibration error and transfer
error within the review alpha. With a bridge, `assume_calibrated` still
requires defensible original bands, a linked standard, the stated
shift model and a valid local work distribution or hard work bound.
Bridge pairs cannot identify changes in how performances vary between
tasks, a new construct or drift of the standard itself. If these cannot
be supported, obtain relevant local evidence before issuing decisions.

### Return independent evidence

Use the same predeclared plan, seed and cumulative scores. At a single
fixed deadline close the reading log. Only then send `confirmation`
for independent assessment. It omits the provisional direction. Return
exactly one row per request with matching string IDs and a unique,
disjoint string `EvidenceID`. A changed score log changes `BatchID`.
No repeated looks, replacement tests after failure or selective deletion.
Record missing results explicitly. A missing, conflicting or uncertain
result keeps the hold. The procedure never reverses a proposal.

- For an independent linked assessment, omit `probes` and supply
  `Lower` and `Upper` for the **signed distance from the standard**.
  Include uncertainty in the standard and linking. Require simultaneous
  coverage of at least 1 − release alpha across the roster including
  selection. Both missing means unavailable. A lower bound of zero
  supports passing. Failing requires a strictly negative upper bound.
- For `probes`, supply `Successes` or a missing value. Require a
  predetermined positive number of independent, equally informative
  Bernoulli trials with the same success probability for the person,
  independent of proposal data given proficiency. The probability
  must increase through the benchmark at the standard. Give a known
  cut probability or hard range inside (0, 1). The code inverts exact
  binomial tails using release alpha divided by twice the full roster
  size. Subtract opposite cut endpoints. These distances are probability
  differences. Do not enter repeated readings of a script as trials.
  Confirmation has its own resource requirements outside `n`.
- `ProvisionalInitial` and `Provisional` track the rating rule.
  `InitialDecision` and all prospective `outcomes.Decision` stay on
  hold. Use only the final `decisions.Decision` for release. Ranking
  estimates the chance of a confirmable proposal. It does not estimate
  the chance the independent test will confirm it. Impossible probe
  directions earn no gain. When neither is possible the plan spends
  no extra ratings and reports `confirmation_unreachable`.

On the simultaneous coverage event every release agrees with the true
side. Thus the probability of any wrong release on the fixed roster is
at most the release allowance under the stated assumptions. Confirmation
can further restrict the rating decision, never enlarge its rejection
event. Neither error allowance by itself gives the error probability
conditional on being released. Do not multiply the allowances.

### Require a local audit of selective error

Use a locked protocol including the scale, selection, roster size,
reader allocation, transfer procedure, confirmation instrument and
missingness rule. Test it on independent local panels before live use.
Nominate one person per panel before seeing results, with sampling
weights that represent the intended population through the sampling
design. Keep every nominated provisional case, including failures to
confirm. Exclude panels with no proposal for that person. The audit
checks the proposed policy before the audit gate is applied. Never
use the current roster to certify itself.

Supply one row per case in `cases` with unique string `Panel`,
`Protocol` matching the release source, `Provisional` (`pass` or
`fail`), and the same confirmation columns as above. Also include
`TruthLower` and `TruthUpper`, defensible hard bounds on the true
signed distance, in the units used to define the near width. The
reference must be independent of both the rating decision and the
confirmation instrument. Use equal bounds for an established value.
Ordinary confidence intervals without accounting for possible misses
do not qualify. If the reference only defines an operational label,
interpret errors relative to that label.

```python
# 'cases' comes from separate, independent local validation panels.
# Use the same fixed protocol as the live plan. Omit all live returns.
settings = {**review["release"]}
settings.pop("evidence", None)
settings["audit"] = dict(
    cases=cases, width=.5, target=.05, alpha=.05, representative=True,
)
checked = mf.allocate_double_ratings(
    initial, work="Script", n=0, seed=43, review={**review, "release": settings}
)
print(checked["audit"])
print(checked["decisions"][["Person", "SelectiveRisk", "Decision", "Reason"]])
```

With the default `method="direct"` and width w, the four true-distance strata are below −w, [−w, 0),
[0, w] and above w. For each stratum count all possible released
errors E and only certain released successes C. This can only increase
the upper limit relative to exact labels. Use the upper quantile at
1 − audit alpha / 4 of Beta(E + 1, C), or one if C is zero. Each
stratum must meet the target. Otherwise no assignment or release is
issued. With zero errors a 5% target and 95% simultaneous confidence
need at least 86 certain successes per stratum. Preplan sample sizes.
Do not keep adding cases until a check passes.

This is a simultaneous confidence statement about four **population**
error fractions among released people, under independent representative
validation and unchanged deployment. It also bounds their mixtures.
It cannot guarantee the error rate at every exact ability, for any
individual or separately by proposed direction within an arbitrary
subset. A shared random calibration, repeated people or group drift
can break independence or transport. Matching IDs alone cannot verify
these assumptions. Revalidate a changed policy on fresh data.

For continuous grade probabilities and a positive probability of release
at the cut, the two one-sided limits of the conditional error at the
cut sum to one. With only finite noisy grades one cannot demand a 5%
conditional bound at every ability arbitrarily close on both sides.
Preserve holds and report the denominators. An unverified policy
cannot be rescued by removing the audit after seeing its results.

### Validate proposals when probe calibration is independently established

A study of rare releases can require many panels. If the probe cut,
conditional independence and one fixed attempt are supported separately,
you can predeclare `method="probe_bound"` inside `release["audit"]`.
Use every nominated provisional case, including rejected and missing
confirmations. Sampling only final decisions invalidates this method.
Require the same independent probe experiment after **each** wrong
proposal in the target population. An uncertain or drifting link,
copying outcomes, dependence on the original performance or trying
again until success can break that requirement. Prefer direct
validation if it is unsupported. Choose one method before validation,
without switching to the more favorable bound afterward.

Within each of the same four strata let W count possible wrong
**proposals**, including those stopped in confirmation, and C count
certain correct releases. Take the same one-sided upper confidence
limit U for W/(W+C). The chance of a wrong proposal clearing the
independent probe check is at most b, its one-sided probability
allowance. Therefore the population odds of an incorrect release are
at most b times the odds of a wrong proposal versus a correct release.
The reported upper bound is bU/(1−U+bU). A stratum without certain
correct releases still fails. Inspect `PossibleWrongProposals`,
`PossibleErrors`, `CertainCorrect` and `ClearanceBound`. The bound
depends on the prevalidated probe model even with ample audit data.
The direct method requires no model for confirmation errors in the
audit. In both cases the validation labels and local population must
remain defensible.

## Plan independent confirmation one task at a time

Use `allocate_double_ratings` with `review["release"]["sequential"]`
when the decision question is whether to **confirm a frozen direction**
using new binary performances. Keep the original grade, a second
reading of the same answer, and these new performances distinct.
For a fixed number of exchangeable trials, retain the
[fixed probe protocol](#check-local-calibration-and-errors-among-decided-cases).

### Who takes which task, and when to stop

The four students below have three graded works each. The bank holds
24 short oral tasks with externally established cut probabilities.
The planning budget covers at most 48 unit-cost attempts across students.
The demonstration deliberately uses simple responses to show both exits.

```python
import mfrmpy as mf
import pandas as pd

# Synthetic grades. This design has three works per student.
initial = pd.DataFrame(
    [(p, p + t, t, "A", x) for p, x in zip(["S1", "S2", "S3", "S4"], [0, 4, 4, 2])
     for t in "XYZ"],
    columns=["Student", "Script", "Prompt", "Reader", "Grade"],
)
# Two independent readings on the same bridge scripts, off the live roster.
pairs = pd.DataFrame({
    "Work": [f"B{i}" for i in range(60)], "Rater": "A", "Task": list("XYZ") * 20,
    "Reference": [1, 3] * 30, "Current": [3, 1] * 30,
})
review = dict(
    person="Student", task="Prompt", rater="Reader", score="Grade",
    rating_levels=[0, 1, 2, 3, 4], cut=(-.05, .05),
    steps={(t, "A"): [-1.2, -.4, .4, 1.2] for t in "XYZ"},
    source="External pilot", work_ids=["ref-1", "ref-2"], calibration_alpha=.01,
    work_effects={-.5: .25, 0.: .5, .5: .25},
    eligible={w: [] for w in initial.Script}, capacity={},
    assume_planned=True, assume_blind=True, assume_calibrated=True,
    transfer=dict(pairs=pairs, by="rater", alpha=.01, independent=True),
)
bank = pd.DataFrame({
    "Probe": [f"Oral-{i:02}" for i in range(1, 25)],
    "Lower": [.35, .50, .65] * 8, "Upper": [.35, .50, .65] * 8,
    "Cost": [1, 1, 1] * 8,
})
review["release"] = dict(
    source="Independent oral assessment v2", independent=True, alpha=.05,
    sequential=dict(bank=bank, budget=48, max_trials=24, cost_weight=.005),
)
options = dict(work="Script", n=0, seed=43)

plan = mf.allocate_double_ratings(initial, review=review, **options)
selected = plan["schedules"].query("Selected")
print(selected[["Person", "First", "Trials", "ExpectedCost", "Reserved"]])

# Send only the current confirmation rows. These responses are synthetic.
current = plan
returns = []
while not current["confirmation"].empty:
    sent = current["confirmation"].copy()
    sent["EvidenceID"] = "attempt-" + sent.Person + "-" + sent.Probe
    sent["Response"] = sent.Person.map({"S1": 0, "S2": 1, "S3": 0})
    returns.append(sent)
    review["release"]["evidence"] = pd.concat(returns, ignore_index=True)
    current = mf.allocate_double_ratings(initial, review=review, **options)

print(current["decisions"][["Person", "Decision", "TrialsUsed", "Reason"]])
print(current["confirmation_spent"], "of", current["confirmation_reserved"])
```

S1 starts with Oral-03 and can take at most 18 tasks. S2 and S3
start with Oral-01 and have limits of 15. In this example S1 confirms
a fail after 13, S2 confirms a pass after 6, and S3 stops on hold
after 5 because even perfect support on the remaining tasks would
fall short. S4 has no provisional direction. Total use is 24 of 48.
Only the final `decisions.Decision` authorizes a release. This example
has no local audit of errors among releases.

1. Before scoring, lock the roster, bank, costs, calibration, decision
   rule, seed and deadline. Use a distinct versioned `release["source"]`.
   Finish all `assignments` and retain the cumulative `review["completed"]`.
   If assigned ratings never returned, set `release["closed"]=True` only
   at the fixed deadline and freeze that exact log. Pending ratings
   otherwise block confirmation for everyone.
2. Keep `schedules`, `stopping` and `decisions` private. Selected rows
   of `schedules` give the first task, maximum number of trials,
   expected and reserved cost, model-based chance of a correct release
   and the worst-case wrong-direction crossing probability.
   `stopping` lists each scheduled task. At trial t count all responses
   supporting the proposal through t (1 for pass, 0 for fail). Confirm
   at or above `ConfirmAtLeast`, stop on hold at or below `HoldAtMost`,
   otherwise continue. A threshold above t or below zero cannot be
   reached on that side. The software applies these rules automatically.
3. Send only `confirmation` to the administrator, one task per active
   person. Score independently and blind to the original grades, direction
   and stopping limits. Append a unique fresh string `EvidenceID` and
   numeric `Response` (0 or 1) to each returned row. An explicit missing
   response consumes the task and ends confirmation on hold. An absent
   row stays pending. Keep the IDs, `Trial`, `Probe` and cost unchanged.
   Rerun with the entire log in `release["evidence"]` until no tasks
   remain. Inspect `TrialsUsed`, `TrialLimit`, `Supporting`, the reason,
   `confirmation_spent` and `confirmation_reserved`.
4. Keep one immutable administrative log. Replaying a prefix rebuilds
   the same plan. The function cannot detect erased attempts, a new
   analysis under another seed, or dependence hidden by different IDs.
   Never refill the budget, replace a task, reverse a decision or start
   another attempt after seeing confirmation responses.

### Choose inputs and account for burden

- Supply a `bank` DataFrame with fresh string `Probe` IDs and
  `Lower`, `Upper` inside (0, 1). These bound **success probability
  at the actual standard**, simultaneously for all uses. They include
  uncertainty in the cut, transfer and local response model. A point
  estimate from a small pilot does not establish a hard bound.
  For a bank with independently justified simultaneous coverage
  1 − γ, set `calibration_alpha=γ` inside `sequential`. Default 0
  requires hard bounds. This is separate from grade calibration.
- Each trial must measure the same proficiency. Given the frozen grades,
  calibration, proficiency and past outcomes, the conditional success
  probability below the cut must be at most Upper. At and above the cut
  it must be at least Lower. Independent fresh performances with monotone
  response curves meeting the bounds suffice. Shared prompts, coaching,
  reader drift, practice, leakage or reuse of the same recording can
  violate this. Without defensible bounds and independent administration,
  retain holds and validate the instrument first.
- Optional `Person` limits availability to the listed person–probe pairs.
  Repeat each shared probe with consistent metadata. Optional `Family`
  groups dependent material. At most one task per family per person is
  scheduled. Use a positive integer `Cost` per task (default 1).
  `max_trials` caps each person's attempts, defaulting to bank size.
  `budget` is the total worst-case cost across the roster, separate from
  the rating budget `n`. Without a cap all available costs are affordable.
  A zero budget or unreachable design can yield no tasks.
- `cost_weight` in [0, 1] expresses how much expected correct release
  probability one cost unit must justify. Default 0 maximizes expected
  correct releases with lower expected cost breaking ties. The example
  values one unit at .005. Set it before use. A higher weight can
  reduce both burden and correct releases. Review who loses access
  under a tight cap. A yield objective does not guarantee equitable access.
- `review["alpha"]` controls only the grade proposal under this protocol.
  A prespecified broader screen can create more proposals and use more
  tasks. `release["alpha"]` controls wrong confirmations across the
  roster. Changing either requires new validation.

### Why repeated looks can be used

Let M be the number of provisional directions frozen before confirmation,
including people subsequently denied a slot. Each has just one direction
to confirm. The default `split="proposals"` assigns (release alpha − γ)/M
per direction. For `split="roster"` divide by all enrolled people instead.
With no proposals there is no test. The implementation requires a per-roster-member
allowance above 1e-12 for numerical headroom.

For a wrong direction use Upper as the probability of support for pass,
or 1 − Lower for fail. For each prefix of a fixed ordering, construct
a terminal threshold or add early thresholds. At look t before the end,
the early rule spends up to t/(2L) of the allowance cumulatively, with L
the available sequence length. The terminal look uses the full remaining
allowance. Convolve only the mass that has never crossed, using each
task's own adverse probability. Choose the smallest count whose first-hit
tail fits the remaining allowance. Stop even earlier if the outcome is
already forced under every remaining response sequence.

Crossing is increasing in the support indicators. Coupling each trial to
a uniform draw shows that replacing conditional support probabilities by
their upper bounds can only increase crossing. The sum of the resulting
bounds covers any wrong release in the roster, plus γ for possible
simultaneous calibration failure. This argument needs no independence
across people. It does need the stated conditional limits at every step
and a plan fixed before confirmation. Do not multiply grade and release
allowances or run an ordinary fixed test after each task.

For planning, order by Bernoulli relative entropy per cost for a one-logit
shift toward the proposal from the midpoint probability, relative to the
adverse bound, scoring zero when that shift fails to clear the bound.
Use the midpoint grade model and the normal planning distribution with
41 quadrature points to average over proficiency. Split the central
quadrature mass equally between directions. For each person compare
feasible prefixes and both stopping rules with doing nothing. A discrete
budget optimization maximizes the sum of predicted correct releases
minus weighted expected costs over that menu. The seed breaks equal
priorities. The ordering is a heuristic. Planning model errors can waste
resources even when the crossing bound remains valid.

### Validate errors among people who receive decisions

The roster guarantee gives no uniform conditional guarantee close
to the cut. Use the [local audit](#require-a-local-audit-of-selective-error)
if a limit among releases matters. For sequential plans submit exactly
`Panel`, `Protocol`, `Provisional`, `Decision`, `TruthLower` and
`TruthUpper` from the locked, independently replayed validation protocol,
including unallocated and stopped holds among nominated proposals.
Keep the complete trajectories for review. A decision must agree with
the proposal or be a hold. The function checks the supplied outcomes
and cannot reconstruct a validation trajectory from its final row.

Use direct validation by default. The optional `probe_bound` audit
requires hard bounds (γ = 0). It uses the largest possible clearance
allowance across panels, release alpha for proposal splitting or release
alpha divided by the fixed roster size for roster splitting. A favorable
realized proposal count cannot be used retrospectively. Insufficient
evidence in any of the four strata prevents dispatch and release.

## Choose the next rubric task from earlier responses

Use this option when one fresh performance gives **one ordered score**.
A five-category performance counts once. Score it blind. Do not treat
several criteria or repeated readings of that performance as independent
performances. The [binary option](#plan-independent-confirmation-one-task-at-a-time)
is unchanged when you omit `rubric`.

### Start on independent validation panels

Use the existing `allocate_double_ratings(..., review=...)` call. The example
below adds a bank to an existing individual review. It assumes known synthetic
step difficulties on the cut scale. In use, justify each bound separately.

```python
bank = pd.DataFrame([
    dict(Stage=i, Probe=f"{key}-{i}", Steps=[b+offset for b in (-1.2,-.4,.4,1.2)],
         Slope=8., Floor=7., Drift=.05)
    for i in range(1, 7)
    for key, offset in (("L", -.8), ("M", 0.), ("H", .8))
])
seq = dict(
    bank=bank, screen="direction", max_trials=6, calibration_alpha=.001,
    rubric=dict(source="Independent task study", independent=True,
                distance=.1, completion=1., selection="information"),
)
review["release"] = dict(
    source="Local protocol A", independent=True, alpha=.005, sequential=seq,
)
trial = allocate_double_ratings(grades, work="Work", n=0, seed=43, review=review)
print(trial["schedules"])
print(trial["confirmation"])
```

- Prepare a **common** bank with consecutive stages starting at 1. Supply a
  unique `Probe`, an optional positive integer `Cost` (default 1) and an
  optional `Family` confined to one stage. Use new IDs. A stage offers
  alternative tasks on the same category range. One task can be administered
  per stage per person. A task may be shared across people. Allow for any
  staffing or exposure limits before registering the bank.
- Enter `Steps` as a list of adjacent difficulties at the true cut, one per
  transition. Each entry is a number or a simultaneous (lower, upper) pair.
  For the planning model at signed distance x, log odds of category k
  versus k−1 equal `Slope` times x minus step k. Scores start at zero. Use
  common units for distances, reference limits and slopes. Include cut,
  examiner and setting uncertainty in the bounds. An initial grade's scale
  interval does not automatically transfer to the independent bank.
- `Drift` is a nonnegative extra allowance in **adjacent log odds** for
  local change in either direction. `Floor` is a defensible lower bound on
  the slope, between zero and the positive planning `Slope`. On the
  positive side, conditional adjacent log odds must be at least
  `Floor*x - upper - Drift`. On the negative side they must be at most
  `Floor*x - lower + Drift`. At zero both limits apply. These conditions
  must hold given assignment, initial grades, previous responses and return.
  For protection only at the cut, use a zero floor with monotonicity.
  Integrated validation then gets no credit for a steeper planning curve.
- Alternatively give `Counts` in place of `Steps`. Each list contains
  positive integer frequencies by category from independent observations
  at the known benchmark for that task. Each adjacent pair, conditional
  on its total, gives a binomial interval for the higher category. The
  function divides `calibration_alpha` across both tails of every transition
  in the bank. Zero cells cannot supply finite bounds. This calculation
  uses the entire external allowance. Other assumptions including drift,
  slope floor and completion must then be hard bounds.
- With `Steps`, use `calibration_alpha` for the joint probability that
  any external limit fails. Zero requires hard limits. Reserve that
  amount within both the release alpha and the integrated audit alpha.
  Use `completion` for a lower bound on return at each stage conditional
  on history. Neither the calibration counts nor the local grade sample
  establish transportability, independence or slope.

### Choose tasks and stop

The default `selection="information"` maximizes planning Fisher information
per unit cost within a stage. Information is the squared slope times the
conditional category variance. Start at the cut. Later, use cumulative
evidence from **prior confirmation tasks only** to locate a planning value
between zero and `distance` in the proposed direction. `selection="fixed"`
uses information at the cut throughout. Ties use sorted probe IDs.
The initial grade chooses the direction before confirmation. The optional
direction screen may use a held grade and never clears a person on its own.

For information and fixed selection, the evidence score adds the planning
log likelihood ratio at the proposed
distance versus the cut, clipped per task to ±32 and rounded to units of
1/32. The routing value interpolates between cumulative expected scores
at zero and the planning distance for the fixed cut choices. It is a
planning heuristic. The package calibrates the actual discrete policy,
including routing and early stopping, by backward recursion. An early hit
needs another 12 score units for each remaining stage. The lowest feasible
threshold protects each person at (release alpha minus calibration allowance)
divided by roster size. When continuation values differ across branches,
the upper calculation uses running maxima over lower or equal supporting
categories. The lower calculation uses running minima from the other end.
These monotone bounds allow the selected next task to depend on responses.
A schedule is unavailable if even its strongest path cannot qualify.

Use `max_trials` (default all stages) to lock the horizon. Before collecting
responses the planner reserves the largest feasible path cost under each
selected rule. The existing `budget` and `cost_weight` can restrict allocation.
Model-based expected cost and correct decisions inform allocation only.
The independently calibrated `CrossingBound` protects against a wrong
passage. The fraction wrong among people who receive a decision requires
the separate four-stratum audit below.

Read `confirmation` for the next assignments. For each completed stage copy
the row unchanged, including `RouteID`, and add a fresh `EvidenceID` and the
raw integer `Response`. Submit all previous returns together as
`review["release"]["evidence"]`. An explicit missing response ends that
person's sequence on hold. Check `stopping` for each possible score at
the current and past stages. It shows task information and whether the
score would confirm the proposal, continue or stop on hold. Only administer
the next assigned task. Keep an append-only local log. Identifiers detect
mismatches but cannot authenticate the original scores.

### Plan for a correct decision and the remaining cost

Set `selection="decision"` inside the same rubric settings to choose both
the next performance and when to stop. Start with the
[bank and pilot setup](#start-on-independent-validation-panels) above.
Choose the design before scoring or examining validation outcomes.

```python
seq = review["release"]["sequential"]
seq["rubric"]["selection"] = "decision"
seq["rubric"]["distance"] = .10
seq["cost_weight"] = .005
seq["max_trials"] = 6
trial = allocate_double_ratings(grades, work="Work", n=0, seed=43, review=review)
print(trial["schedules"][["Person", "First", "Strategy", "DesignCorrect",
                          "DesignCost", "CrossingBound", "Selected"]])
print(trial["remaining"])
print(trial["confirmation"])
```

The weight is the value of one cost unit in units of a correct decision.
With a weight of .005, a one-unit cost needs an improvement of half a
percentage point in planned correct decisions to break even. This is the
development default **only for decision selection**. With all costs set
to 1 the bill counts performances. A weight of zero prioritizes correct
confirmation and breaks ties in favor of lower cost. Larger weights can
leave more people on hold. Lock a defensible price, horizon, budget and
distance before collecting data. The default selection is still
`"information"` and its default cost weight is unchanged.

**How the decision rule works.** The planning calculation gives equal
initial weight to a correct proposal at the chosen distance and an
incorrect proposal approaching the cut from the wrong side. These are
design points. The initial grade sets direction and informs the separate
roster allocation. Only independent responses update the planning odds.
At each stage the planner compares holding, confirming the original
direction and the expected benefit of each task. For a task it subtracts
its price and averages the best future values over possible grades,
accounting for the chance of a return. Missing responses end on hold.
After a price-sensitive stop, the status is `confirmation_stopped`.

For each false-passage penalty the planner works backward on a finite grid
of planning log odds in units of 1/32. The joint search clips the cumulative
log odds to ±32. It uses the same per-task rounding as information selection.
It considers the original information policy, alternative stopping with
the information choices locked, and joint choice of tasks and stopping.
It searches 19 midpoints on the log penalty interval [−4, 32] for each
optimized family. The final comparison recomputes correct passage and cost
from unrounded category probabilities along each proposed policy. The
selected rule maximizes planned correct passage minus weighted mean cost
among the feasible candidates examined. No positive value can lead to
`no_positive_design_value` and no assignment. This search does not establish
a global optimum for every ability distribution or budget.

**Keep planning and validation separate.** The package recomputes the
upper probability of any wrong passage over all reachable branches with
the adverse cut distribution and monotone continuation bounds. Optimized
rules need no single score threshold. A penalty or posterior probability
alone never authorizes passage. A rule that exceeds the per-person
allowance is ineligible. The decision option retains the independent
four-stratum validation requirement and the same transfer assumptions.
Use the actual selected `Trials` and `Rule` from the selected schedules
for integrated validation. Repeat validation if the policy changes.

**Read the results.** Under `selection="decision"`, `Strategy` in
`schedules` identifies the retained policy. The values are `information`
(original), `stopping` (new stopping only) or `joint` (joint search).
`Rule` stays `decision`. `remaining` reports the two-point planning values
before each reached task, including the pending task. `DesignCorrect`
is the chance of eventually confirming correctly and `DesignCost` is
expected cost through termination, including that task. They use the
planning odds at that state. They cannot certify a person's accuracy.
`PredictedCorrect` and `ExpectedCost` in `schedules` use the original
grade-based roster planning distribution. `Information` in the stopping
table is descriptive for joint selection. Follow the assigned route and
return the cumulative log as in the original rubric workflow.

### Confirm against local benchmark performances

Use this optional design when the same local task and rater may shift
the grades of both the candidate and reference performances. You need
fresh independent performances by people at the actual standard, blind
scoring, and independent evidence for a lower slope and a bound on
any remaining differential shift. **If you cannot support these
conditions, keep decisions on hold.** A misspecified external location
in the older integrated method can also lead to false approval.

The matched design uses the entire initial roster. Either final decision
can result from independent performances, even if the initial rating
points the other way. Predeclare the same ordered tasks for everyone.
The first rating, initial cut band and work effects do not enter the new
test. The reference performances must locate the actual standard even
when the initial cut is uncertain. Keep the original review data and
use the existing call with `n=0`.

```python
bank = pd.DataFrame([
    dict(Stage=j, Probe=f"Task-{j}", Steps=[-1., -.6, -.2, .2, .6, 1.])
    for j in range(1, 9)
])
release = dict(
    source="Local blind confirmation", independent=True, alpha=.005,
    sequential=dict(bank=bank, matched=dict(
        source="Independently established cut performances",
        independent=True, anchors=2, levels=7, floor=8., residual=0., by_design=True)))
plan = allocate_double_ratings(grades, work="Work", n=0, seed=43,
                               review=dict(review, release=release))
policy_id = plan["schedules"].PolicyID.iloc[0]
```

The numbers are synthetic. `floor` is a positive lower bound on the
adjacent-logit change per unit of true signed distance from the cut.
`residual` is a nonnegative upper bound on the absolute difference
between the candidate and benchmark logit shifts at the cut. Both are
required. Zero residual asserts exact matching. A common location shift
can be different for every task and panel. If a residual bound or slope
is estimated, its joint uncertainty must be covered independently in
the design and error budgets. This option treats the bounds as given.

**Choose how to support the residual bound before validation.**
The example sets `by_design=True`. This explicitly asserts that independent
design evidence supports the bound, such as indistinguishable randomly
interleaved performances with the same blind scoring procedure.
A nonsignificant shift test cannot justify this assertion.

Otherwise omit `by_design`, predeclare a strictly positive `residual` and
supply `audit["checks"]`. Each row holds `PolicyID`, `CandidateID`,
`AnchorID`, `Candidate` and `Anchor`. Use distinct evidence IDs and two
raw grades on independent comparable performances of the same true
quality, randomly assigned to the two scoring roles. Use independent
pairs in prespecified order. This verification assumes one stable
additive role shift across pairs, tasks and deployment. It cannot establish
that assumption or validate the slope. Keep these records separate from
the four validation strata, calibration data and live evidence.

Use `cases=pd.DataFrame()` with the paired checks for an initial assessment
before recruiting validation panels. Inspect `Matching` and `PairsUsed`.
Only `verified` clears the paired check. For each signed grade gap D and
tolerance r, the two log likelihood ratios add log cosh(rD/2) plus or
minus rD/2. Both must cross together at the reciprocal of the smaller
of the roster and validation error levels. Stop on the first joint
crossing. Keep the same pairs for the subsequent validation call.
If either bound fails, the policy stays on hold. The paired check may
require many observations even when the true difference is zero.

Choose the task model before collecting validation grades.

- With ordered `Steps`, all performances on a task must follow the
  partial credit model with the specified adjacent step spacings.
  Conditioning on their sum removes the unknown common location.
- Omit the entire `Steps` column to condition on the unordered grades
  within each task. At the standard each grade is then equally likely
  to carry the candidate label under exact matching. This permutation
  method allows unknown step spacings. It still requires the stated
  exponential tilt bound and enough distinct grade arrangements.

**Validate before use.** Prespecify width, target, alpha, order of
independent panels, recruitment and stopping. Nominate one person
per panel before seeing their scores. Sample representatively within
each stratum. Keep complete records including would-be holds.
Never share a performance across panels or stages. For each validation
panel and probe, record one `candidate` and exactly `anchors` separate
`anchor` rows in `cases`. Include `Panel`, `Role`, `Probe`, `EvidenceID`,
`PolicyID`, `Response`, `TruthLower` and `TruthUpper`. Use unique string
evidence IDs, integer grades from zero, and the same independent signed
truth interval for the nominee throughout the panel. Use the policy ID
issued above. All validation stages are required, even past early stops.

```python
release["audit"] = dict(method="matched", representative=True, cases=cases,
                        width=.10, target=.05, alpha=.05)
checked = allocate_double_ratings(grades, work="Work", n=0, seed=43,
                                  review=dict(review, release=release))
print(checked["audit"][["Stratum", "CasesUsed", "Qualified", "LocalCheck"]])
```

Add panels in order of first appearance. Each stratum stops on its first
approval or contradiction. An interval crossing a stratum boundary
contributes conservatively to each possible stratum. Each panel
contributes a bound on conditional errors and correct decisions, using
its actual matched grades. A likelihood ratio against the minimum
effect can veto approval at 100. Absence of a veto cannot validate the
assumptions. All four strata must qualify. The approval test controls
false certification of an unsafe population policy under these conditions.
It cannot guarantee individual accuracy, especially at the exact cut.
A policy change requires fresh validation.

**Run the approved policy.** Before opening live responses, attach the
fresh roster's `release["benchmarks"]` table with `Probe`, `EvidenceID`,
`PolicyID` and `Response`. One full set of anchors per probe can serve
the whole roster in a common blind scoring environment. Use a new set
for each roster. Keep the same audit and benchmarks throughout.
Repeat the call and administer only the rows of `confirmation`. Append
`EvidenceID` and `Response` to these rows and return the entire cumulative
log in `release["evidence"]`. Keep IDs and costs intact. Read
`confirmation_spent` and `benchmark_grades` separately. Only
`decisions.Decision` is final. A pilot without an audit can return
`ConfirmationDecision` while all final decisions stay on hold.

The wrong-direction allowance per person is `release["alpha"]` divided
by roster size. The two opposing tails use the least favourable residual
shifts. A fixed-horizon result can be reported early if all completions
agree. With permutations and positive residual the full series is required.
A missing live grade stops that person on hold. The certification assumes
complete performances except for these deterministic early stops.
Missingness, dependent performances, a change of rater mix, or drift
specific to the candidate outside the bound invalidates that assurance.

### Cross scoring routes and plan an interim decision

Use this extension only with independently established, ordered partial
credit steps. A route is a real scoring condition, such as one of two
blinded raters. A candidate and an anchor must be able to use the
assigned route. Relabelling their roles does not remove a role effect.

Start with the matched example above. Replace the bank and settings
**before** issuing IDs or collecting data.

```python
bank = pd.DataFrame([
    dict(Stage=j, Probe=f"Task-{j}", Steps=[-1., -.6, -.2, .2, .6, 1.])
    for j in range(1, 11)
])
bank["CandidateRoute"] = list("ABABA" * 2)
bank["AnchorRoute"] = list("BABAA" * 2)
release["sequential"] = dict(bank=bank, matched=dict(
    source="Independently established cut performances",
    independent=True, anchors=2, levels=7, floor=8., residual=0., interim=5))
plan = allocate_double_ratings(grades, work="Work", n=0, seed=43,
                               review=dict(review, release=release))
print(plan["routing"])
policy_id = plan["schedules"].PolicyID.iloc[0]
```

In each block both assignments A/B and B/A must occur. A/A or B/B
can supplement them. For a nine-task plan the last four assignments
can be A/B, B/A, A/A, A/A. Use the two route columns together and
omit `by_design`. On each probe all anchors take its anchor route.
Record the actual `Route` on every validation and benchmark row.
Keep `Route` in each returned confirmation row, verify the route
used, and submit the cumulative history as in the preceding example.
A route mismatch invalidates the comparison.

Conditioning on the task totals and one route total within each
block removes an unknown additive route contrast. It can change
between blocks. It must act equally on all adjacent logits within
a block. The common task shift can vary across probes. Independent
performances conditional on the design, valid reference intervals,
transportable step spacings and a supported slope floor remain essential.
`residual` now bounds any remaining candidate-specific shift after
conditioning. Zero requires independent justification. A candidate
recognizable to a rater, differential task effects or repeated grades
can defeat this protection. The procedure does not estimate equivalence.

**When the routes cannot swap**, assign all candidates to one route
and all anchors to the other. Set `bridge_pairs` in `matched` to
the positive number of control pairs per block. Each pair needs
independent equal-quality performances randomly sent to the two
routes under the same route contrast. Given their unordered scores,
the direction of each difference helps condition out this contrast.
Supply new pairs for every validation panel in `audit["checks"]`,
and a separate set for the live roster in `release["bridges"]`.
Both tables require `PolicyID`, `CandidateID`, `AnchorID`,
`CandidateRoute`, `AnchorRoute`, `Block` (1 or 2), `Candidate` and
`Anchor` (integer grades from zero). Include `Panel` only for
validation. Use fresh IDs. Keep all blocks fixed throughout. Count
`bridge_pairs` in the result once per roster and `PairsUsed` once for
the entire validation table. Each pair costs two grades. Tied pairs
give no information. Never use this setting for unrelated controls.

**Optional interim decision.** Set `interim` to the last stage of the
first block. The second block contains the remaining stages. Without
routes, this option also works under the original matched assumptions.
At the first look each tail may spend 20% of the original per-person
allowance. Otherwise continue in a direction only if its one-sided
tail is at most .10. If neither qualifies, stop on hold. The final
tail sums the probabilities of earlier passage and continuation to
at least the observed combined score in that direction. It must fit
the original allowance. A block may end early if every completion
agrees. Omit `interim` for a single block. Never restart after a hold.

Use the four-stratum audit above. With an interim and no bridge pairs,
an independent validation panel may end after the entire first block.
The shorter record charges the full wrong-direction allowance and
credits only early correct passage. For example, prespecify stopping
that panel if this contribution suffices for approval and otherwise
collect both blocks. Freeze the record before advancing to the next
panel. Arbitrary missing grades and shorter prefixes are invalid.
Full validation panels include even responses beyond live stops.
The measured risk concerns releases within a representative stratum.
It does not bound the error at an individual ability value or guarantee
that validation will succeed.

### Estimate a local slope bound

For ordered matched tasks, replace the numeric `floor` **before**
getting the policy ID. The estimand is the smallest nonnegative
adjacent-logit slope across the locked probes on one common scale.
Every slope must be stable for the relevant distances, raters,
validation panels and future rosters. Keep the local grades separate
from live responses. Use the registered route design above or
independently established matching by design.

```python
# Start with the crossed example. These numbers are illustrative.
release["sequential"]["matched"]["floor"] = dict(
    spread=0.,  # Only if all tasks have the same slope
    external=dict(source="Separate study", estimate=12., se=1., loss=1.),
)
plan = allocate_double_ratings(grades, work="Work", n=0, seed=43,
                               review=dict(review, release=release))
policy_id = plan["schedules"].PolicyID.iloc[0]
```

- For partial sharing and task-specific bounds, see
  [Calibrate tasks with different slopes](#calibrate-tasks-with-different-slopes).
- Use `floor={}` when the between-task range is unknown. Collect
  independent standards for **every** task. The weakest lower bound
  governs the full bank. A task without evidence has lower bound zero.
- `spread` is an independently supported upper bound on the largest
  slope minus the smallest. Zero asserts equality. An optimistic range
  can conceal a weak task. With this option, pool the standards and
  the matched validation panels. Omit standards if panels suffice.
  Set `panels=False` only within this option to use standards alone.
- The optional external forecast uses the study estimate minus 1.645
  standard errors and a planned downward transfer loss in the same
  units, truncated at zero. This working reference determines a
  likelihood ratio increment. Its normal approximation and the loss
  need not be correct for the local lower bound to be valid. Freeze
  these inputs independently of all local observations. Increasing
  the forecast cannot supply missing evidence.
- A positive `reference_alpha` within `floor` reserves a joint
  failure probability for uncertain reference intervals and any
  other independently bounded calibration assumptions. Supply
  intervals with simultaneous coverage for the whole planned study,
  including all looks. Pointwise error bars do not suffice. The
  default zero treats the bounds as given.

**Local standards.** Put one row per independent pair in
`release["audit"]["standards"]`. The columns are `PolicyID`, `Probe`,
`HighID`, `LowID`, `High`, `Low`, `DistanceLower` and `DistanceUpper`.
Use fresh string IDs. Score two different performances on the same
probe under one blind scoring route. Identify the higher reference
quality before scoring. Record raw integer grades starting at zero,
even when the order reverses. The distance interval is for the true
high-minus-low quality difference on the cut scale and must be
strictly positive. Both performances need the same ordered step
spacings. Allow up to twice the registered residual for their
differential shift. These pairs differ from the equal-quality
controls used to bridge scoring routes. Do not share any records.

```python
release["audit"] = dict(
    method="matched", representative=True, target=.05, width=.1, alpha=.05,
    cases=cases, standards=standards,
)
checked = allocate_double_ratings(grades, work="Work", n=0, seed=43,
                                  review=dict(review, release=release))
print(checked["slope"])
print(checked["audit"][["Stratum", "SlopeLower", "Qualified", "JointP"]])
```

Use `cases=pd.DataFrame()` to examine controls before recruitment.
Return all earlier records in the same order. A positive lower bound
alone cannot release a decision. Validate all four strata independently
of the live sample under the original fixed decision rule. Prespecify
the sampling order within each stratum. You may add panels to strata
still lacking evidence and recheck **every** stratum after each look.
Do not remove earlier cases or tune the rule after seeing their grades.
Once approved, keep the same audit with the live benchmarks and history.

**Reading the results.** The slope table contains one row per task
or one pooled row. `Lower` uses a quarter-unit grid from 0 to 100.
`Upper` is a separate diagnostic for futility. A missing upper bound
means even 100 could not be excluded. `TransferCheck` compares the
forecast with the local evidence. A contradiction warns against
transporting the forecast. An unresolved comparison is not proof of
equivalence. The decision uses the local lower bound even when it is
smaller than the forecast. A common bound for the bank does not
provide simultaneous intervals for every task.

After reserving reference uncertainty, 20% of audit alpha covers
overstating the weakest slope and 80% covers the joint four-stratum
check. For example, .05 with known references uses .01 and .04.
The separate upper diagnostic has a one-sided .01 error allocation
across probes and can only suggest stopping for poor performance.
It never authorizes a release. Conditional on task and route totals,
an exponential tilt toward the true side tests candidate slope limits.
The lower test uses the far endpoint of each true distance and the
upper shift allowance. Validation uses the near endpoint and the
lower shift allowance. An interval including zero contributes no
slope evidence. The same panels can support both checks because a
smaller valid slope only reduces the stratum evidence for a fixed
live rule. Do not adapt the tasks, live stopping thresholds or target
population to the fitted slope. Only `decisions.Decision` is final.
Omit the mapping and keep a numeric floor to reproduce the earlier
procedure with an independently justified bound.

### Calibrate tasks with different slopes

Use this option for a fixed bank with nonnegative slopes and no known
bound on the differences between tasks. It requires fresh standards
for each task, ordered steps and the same stability and independence
conditions as [local calibration](#estimate-a-local-slope-bound).
This procedure changes calibration and validation. Keep the live bank,
scoring routes, panel sampling frame and stopping rule fixed.

```python
# Example for eight tasks. The budget counts pairs across all tasks.
release["sequential"]["matched"]["floor"] = dict(
    adaptive=dict(pairs=192),  # optionally add goal=5.5 inside adaptive
    external=dict(source="Separate study", estimate=12., se=1., loss=1.),
)
release["audit"] = dict(method="matched", cases=pd.DataFrame(),
                        representative=True, target=.05, width=.1, alpha=.05)
plan = allocate_double_ratings(grades, work="Work", n=0, seed=43,
                               review=dict(review, release=release))
policy_id = plan["schedules"].PolicyID.iloc[0]
print(plan["slope"][["Probe", "NextPairs", "NextDistance", "Calibration"]])
```

1. Register an integer pair budget at least as large as the bank.
   Omit `spread` and `panels`. The external study is optional.
   Start with up to four independent pairs per task. Each subsequent
   wave contains up to four times the bank size in pairs, distributed
   among tasks. The last wave uses the remaining budget.
2. Obtain exactly `NextPairs` for each task before updating. Select
   the performances, quality order, distances and routes before
   observing either grade. `NextDistance` suggests a high-minus-low
   distance on the registered scale, ideally centred on the cut.
   Use only feasible, independently supported distances within the
   region of stable slopes. Enter the actual interval in the
   [standards table](#estimate-a-local-slope-bound). Append the entire
   wave to `release["audit"]["standards"]` and repeat the same call.
   Keep earlier rows unchanged. Never discard ties or reversals.
3. While `Calibration` is `collect`, keep `cases` empty. The optional
   `goal` in (0, 100] ends collection when the **mean** of the lower
   bounds reaches it. With this option, stop for futility after at
   least eight pairs per task on average when every lower bound is
   zero and the mean prediction falls below the goal. Otherwise
   collection ends at the budget. The goal is a spending rule. It
   gives no statistical assurance and stopping early can reduce approval.
4. For `futile` or all-zero bounds, reconsider the design. For `goal`
   or `budget` with some positive bounds, freeze calibration and run
   independent four-stratum validation as above. Retain all tasks,
   including those with zero lower bounds. Require all four `Qualified`
   values before collecting live responses. Never use a successful
   subset of the bank or choose among plans on these panels.

**What is shared.** `Prediction` and `PredictionSD` describe a working
distribution over task slopes. Each task contributes its own conditional
likelihood. Its prior combines a broad component (35%) with smoothed
slope distributions from the other tasks (65%). This empirical
prediction guides the next wave's test increment, separation and
allocation. It gives priority to likely below-average tasks, discounts
previously sampled tasks and reduces effort on likely flat tasks after
12 pairs. Distances from .16 to .64 aim for a predicted logit separation
near 3.2. These planning choices depend on scale and can be inefficient
with other steps or strong local shifts. The prediction SD is descriptive.

**What authorizes release.** `Lower` uses only that task's observed
evidence with its increment fixed from past waves. The slope allowance
is divided equally across tasks for simultaneous lower coverage at
adaptive stops. Validation uses each lower bound separately, tilting
each task's conditional distribution before combining tasks and
conditioning on route totals. Large differences can be conservatively
truncated to keep the calculation stable. `SlopeLower` and
`MeanSlopeLower` summarize the vector. Neither substitutes for the vector.
Validation panels supply no slope evidence here. The model still requires
ordered, stable spacings, locally independent performances, valid
reference intervals and the same task slopes in calibration, validation
and use. A zero bound assumes a nonnegative slope. Exclude reversed or
incomparable tasks before registering. A stratum guarantee is not an
individual guarantee at the cut. Omit `adaptive` to reproduce the earlier
numeric or local specifications.

**Validation warnings.** Once the risk evidence passes, the first
qualifying prefixes of the two near strata are checked for systematic
disagreement with the frozen predictions. `LocationZ` is the combined
observed-minus-predicted score divided by its conditional standard
deviation. `ShortfallZ` reverses the contribution above the cut to
detect weaker separation. Absolute location above 2.5 or shortfall
above 2.5 blocks approval. `RepeatLogEvidence` at least log(100)
also blocks approval for unexpected repetition of interior scores.
`ModelCheck="contradicted"` calls for a design review. Appending cases
cannot undo this veto. The scores use working predictions and interval
midpoints. Treat them as warnings, not calibrated tests of model fit.
A clean screen can miss occasional dependence or a change of scoring
conditions. Check independence and transfer outside this procedure.

### Check dependence and drift in a live roster

Use this optional protocol only when you can isolate independent
performances, score the candidate and cut benchmarks under the same
conditions, and hide fresh controls in the live scoring batch.
Start from a matched release with `n=0`. Omit `field` and use the original
bank and settings to reproduce previous plans.

```python
bank = pd.DataFrame([
    dict(Stage=i+1, Probe=f"T{i+1}", Unit=f"U{i+1}", Route="AB"[i%2],
         Reference=12. if i<7 else 4., Steps=[-1., -.6, -.2, .2, .6, 1.])
    for i in range(8)
])
matched = dict(source="Independent standards", independent=True,
               levels=7, anchors=2, interim=4, residual=0.,
               field=dict(epoch="Spring site A"), floor=dict(adaptive=dict(pairs=192)))
release = dict(source="Fresh confirmation", independent=True, alpha=.005,
               sequential=dict(bank=bank, matched=matched),
               audit=dict(method="matched", representative=True, target=.05,
                          width=.1, alpha=.05, cases=pd.DataFrame()))
plan = allocate_double_ratings(grades, work="Work", n=0, seed=43,
                               review=dict(review, release=release))
print(plan["units"], plan["routing"], plan["slope"])
```

1. Register a unique scoring period (`epoch`) and freeze the ordered bank.
   Group tasks exposed to the same source of dependence under one `Unit`.
   Only the first probe per unit survives. Inspect `units` before scoring.
   Use the same route per probe across roles and phases. Supply ordered
   `Steps` on the increasing quality scale and a positive external slope
   `Reference` per task. Omit `by_design`, route crossings and bridge pairs.
   The first look must contain an even number of retained tasks.
2. Follow `routing`. Copy `Probe`, `Unit`, `Route`, `Key` and `Epoch` onto
   every record. On an `up` display, high numbers mean better performances.
   On a `down` display, zero means best. Alternate the actual input displays
   and submit raw integer grades. Keep graders blind to role and earlier
   scores. Reversing numbers after scoring defeats this protection. A
   decision requires a strict first-block total above the scale midpoint
   for pass or below it for fail, after decoding. A constant raw first block
   cannot yield a decision. Reusing grades after decoding remains unsafe.
3. Use the [adaptive calibration](#calibrate-tasks-with-different-slopes)
   unless you can independently bound the range of local slopes divided
   by their respective frozen references. For example, if the maximum
   ratio minus the minimum is at most .05, including reference uncertainty,
   replace `matched["field"]` with `dict(epoch="Spring site A", ratio_spread=.05, pairs=24)`
   and `matched["floor"]` with `{}` **before registration**. Collect
   `NextPairs` in probe order, cycling through the retained bank. Use the
   [standard pair fields](#estimate-a-local-slope-bound) plus routing.
   `HighID` and `LowID` identify distinct original performances.
   The pooled test inverts a conditional likelihood ratio on a 0 to 4
   grid with step .01. `RatioLower` times each reference gives `Lower`.
   `Prediction` and `TransferCheck` flag possible changes. An unresolved
   result gives no evidence of equivalence. Use `floor["reference_alpha"]`
   for a joint uncertainty allowance on reference intervals.
4. Supply [independent matched cases](#confirm-against-local-benchmark-performances)
   for all four strata. Every panel needs every retained task and its own
   anchors. Include a fresh `Origin` for each original performance and a
   separate `EvidenceID` on cases, live benchmarks and live responses.
   IDs cannot establish real independence. Collect representative panels
   in a fixed order. Stop each risk test at its first crossing or veto.
   `ScreenNeeded` shows the shortfall from six unambiguous panels per near
   stratum for additional diagnostics. Extra cases only inform the screen.
   `LagZ` and `CommonZ` summarize products of conditional residuals on
   adjacent and all task pairs. `LocationZ` and `ShortfallZ` flag bias and
   compression. These diagnostics and constant aligned grades across a
   near panel can veto approval. Their thresholds are heuristic.
5. Once all `Qualified` values are true, supply fresh `benchmarks` and
   follow `confirmation` to the first stop for each person. The routing
   table now shows the mean benchmark difference per probe and a pooled
   `CutShiftZ` relative to the registered steps. Conditioning on each
   probe total removes common additive shifts. Resolve missing responses.
   Keep preliminary judgments private. Freeze the complete roster.
6. Interleave the first set of blinded pairs with live grades. Only after
   the roster closes, submit them in `release["sentinels"]` with the same
   fields as standards plus `audit.CloseID` on each row. If requested by
   `NextLivePairs`, append one fresh pair per retained probe in order
   under the same conditions. Stop at the first conclusion or three rounds.
   A changed roster invalidates the control linkage. A decline or an
   unresolved check blocks the entire roster. Start fresh after a change.
   Read `decisions.Decision` only when `audit.Ready` is true throughout.

The final check tests for a broad collapse to at most 35% of each
predicted slope, using a likelihood ratio threshold of 20 and a separate
decline veto. It cannot certify stable slopes. The four-stratum risk
claim requires representative independent panels, transport of their
joint distribution, valid reference distances, nonnegative slopes, stable
step spacings, bounded differential bias and independent units conditional
on ability and scoring conditions. Exact constant raw first-block
contamination is also covered if the remaining component follows that
model. Hidden person effects, aligned copying, unrepresentative controls
or drift confined to candidates can defeat these checks. Withhold release
if these assumptions lack support. A 5% target concerns errors among
decided cases within each stratum. It gives no individual guarantee at
the exact cut and does not bound the realized error fraction in each
small roster.

### Estimate conditional errors from a local study

Use `allocate_double_ratings(..., review={"evidence": protocol})` with
a frozen near-cut roster of `n` people. This is a diagnostic for the
[panel assumptions](#check-decisions-with-fallible-records). It never
inserts estimated limits into a deployment rule.

```python
import pandas as pd
import mfrmpy as mf

people = pd.DataFrame({
    "Person": ["A", "B", "C", "D"],
    "ReferenceID": ["r1", "r2", "r3", "r4"],
    "Reference": ["pass", "fail", "pass", "unknown"],
})
readings = pd.DataFrame({
    "Person": ["A", "A", "B", "B", "C", "D"],
    "Source": ["x", "y", "x", "y", "x", "y"],
    "Origin": [f"o{i}" for i in range(6)],
    "Vote": ["pass", "fail", "fail", "fail", "pass", "pass"],
})
protocol = dict(sources=["x", "y"], readings=readings,
                iid=True, reference_errors=1, rule=(2, 2))
study = mf.allocate_double_ratings(
    people, work="Person", n=len(people), seed=43,
    review={"evidence": protocol},
)
print(study["estimates"])
print(study["history"])
```

Register the target population, independent reference procedure, source
order, versions, readers and missingness policy before looking at results.
Use unique IDs for people, reference records and distinct performance
origins. Do not count a second reading of one work as another performance.
Give each source one binary vote. Leave unavailable rows out. Use
`unknown` for unresolved references, keeping their record IDs.

- `reference_errors` bounds the **number** of incorrect known labels in
  this roster, allowing arbitrary dependence with the votes. If unknown,
  use the number of known labels. A nominal error probability does not
  establish a bound on the realized count.
- `iid=True` requires a fixed sample of independent, identically
  distributed people representative of the registered band. The bounds
  allow sampling variation and have joint coverage of at least 95%
  under these conditions and the stated label budget. Do not use
  repeated looks, selected rosters or clustered people for that claim.
  `iid=False` describes the closed roster alone, without generalization.
- In `history`, `PriorErrors` is the ordered prefix of correct (0) and
  wrong (1) votes relative to the reference. Inspect support and bounds
  on both sides. The empty string denotes the first source. Stop
  counting known prefixes at the first gap. Unseen histories are counted
  separately. Missing branches can keep the population upper bound at 1.
- `PeakObserved` is the largest observed conditional error. `MinimumTV`
  is the smallest total variation distance from the empirical complete
  sequence distribution to **any** law satisfying the .30 conditional
  ceiling. This is not a distance between schools or years. The empirical
  estimates use known labels as given. Bounds include unknown labels,
  the declared error budget and missing observations. `CeilingStatus`
  tests the .30 ceiling itself. `JointStatus` assesses whether some
  such law is within .005. An inconclusive result cannot be used as
  support. The same-person dependence across votes is retained.
- Optional `rule=(lead, limit)` checks one fixed sequential decision
  directly. A missing needed vote puts the decision on hold. `direct`
  gives the upper error among issued decisions on each true side.
  `correct_lower` describes the registered roster. `effective_lower`
  is zero unless the closed-roster check passes on both sides. Only
  `roster_only` returns nonzero `VerifiedCall` values (−1 fail, 1 pass).
  These apply only to this same group under its reference constraints.
  Population outputs remain diagnostic even with favorable estimates.

For a locked rule on a closed roster, set pending references to
`unknown` and keep a **fixed** error budget covering all known and
subsequently checked labels. A budget larger than the currently known
count is allowed here. Keep the roster, proposals and all reading inputs
unchanged. `audit_status` is `unattainable` if even full agreement on the
remaining checks cannot suffice, `complete` if every resolution is safe,
and `check` otherwise. In the last case `checks_min` is the fewest more
labels needed if they agree, and `next_reference` identifies a person to
check privately. Use a blinded independent reference and rerun after
each check. Never reveal the proposal to the verifier. If the requested
reference cannot be obtained, retain the unknown and withhold an
unverified result. This does not support optional stopping for iid
inference or estimate an unknown label error budget.

### Stop early for a registered finite portfolio

Use this separate option only when the official criterion is a specified
number of positive performances in a fixed portfolio. It does not measure
an unobserved ability or certify future performances.

```python
portfolio = dict(
    sources=["visit", "interview", "project", "meeting", "presentation"],
    portfolio=dict(required=3, errors=1, adjudicate=True),
)
out = mf.allocate_double_ratings(
    people[["Person"]], work="Person", n=len(people), seed=43,
    review={"evidence": portfolio},
)
print(out["assignments"])
```

`errors` is the most first readings per person that can differ from
the binding final grades. Use the portfolio size if no tighter limit
is justified. With zero, first readings define the criterion. Give
cumulative `readings` in the format above. For an `adjudicate` request,
give a binding review of that same person and source in `final`, in the
same format with a distinct review ID in `Origin`. Keep first readings.
If corrections exceed the budget, investigate all affected records.
For a `read` request, obtain the next prespecified performance. Never
show earlier judgments to a new reader. Keep the plan ID, protocols,
originals and an immutable log separately. Rewritten inputs or aliases
cannot be detected automatically.

The minimum and maximum attainable pass counts are computed over all
allowed corrections and missing performances. Decide only if they lie on
the same side of `required`. If even perfect remaining performances in
either direction cannot settle a case, the procedure can request a
binding review of an existing work. Without adjudication an unresolved
case may stay on hold when collection is finished. The guarantee applies
only to this registered criterion and a valid correction budget.

### Check decisions with fallible records

Use `allocate_double_ratings(..., review={"panel": protocol})` to study an
ordered set of binary judgments near a fixed cut. The audit uses disagreement,
without reference labels or historical errors. A separate, imperfect
reference may be used to evaluate forecasts. This research mode cannot
establish the assumptions from agreement. If everyone repeats the same
mistake, disagreement may be zero.

```python
import pandas as pd
import mfrmpy as mf

people = pd.DataFrame({
    "Person": [f"p{i}" for i in range(36)],
    "Phase": ["audit"] * 24 + ["study"] * 12,
})
protocol = dict(
    sources=["interview", "visit", "simulation", "project", "placement", "followup"],
    ceiling=.30, deviation=.005, cost=.01, supported=False,
)
out = mf.allocate_double_ratings(
    people, work="Person", n=24, seed=43, review={"panel": protocol},
)
print(out["status"], out["reason"])
```

The example intentionally returns `unsupported`. The numbers are illustrative.
Use `supported=True` only with independent justification for **all** of the
following restrictions.

- Register the target band, ordered sources, procedures and roster in advance.
  Use a fixed, representative random sample of `n` independent audit people.
  Avoid sampling by a fallible reference direction. Study participants are
  separate. Audit and future populations must satisfy the same bounds.
  Use distinct blinded sources with two possible judgments. A repeat rating
  of one performance is not a new source.
- On each true side, suppose the distribution of the full record sequence
  is within `deviation` in total variation of a working distribution. The
  working conditional probability of error at **each** source, given the
  true side and any preceding votes of positive probability, must not
  exceed `ceiling`. Justify this independently, including transfer to
  the live setting. A marginal error rate or upper confidence limit on
  a fallible proxy does not establish this ceiling. Neither this ceiling
  nor the joint deviation can be inferred from agreement alone.
- Optional `task_floor` in (0, .5] requires a separate old or revised
  binary performance proposal to agree with the panel. The floor must
  lower-bound its probability of being correct on each true side in the
  working model conditional on the voting history. The deviation then
  covers the **joint** records and proposal for each version. Leave it
  out only when the panel alone covers the intended construct.

Follow `assignments`. Return records cumulatively in `protocol["readings"]`
with the unchanged `PlanID`, `Person` and `Source`, a unique `Origin` and a
`Vote` of `pass` or `fail`. Keep participant, reference, proposal and
performance IDs distinct. Repeat the call with the same seed. Keep the
registered plan and immutable records separately. IDs cannot detect
relabeled copies, rewritten data or repeated audits. Missing votes stay
pending. Never substitute another person, source or guessed score.

The audit counts minority votes per person. With `ceiling`, disagreement
acts only as a veto. The minority count cannot exceed the number of
errors, which is bounded in the working model by a binomial count with
error probability `ceiling`. Cap that count at half the panel size rounded
down, reduce the cumulative probabilities below that cap by `deviation`
(with a floor of zero), and convolve across audit participants. An upper
tail below .05 signals `conflict`. Absence of conflict does not establish
the assumptions, especially with few participants. Stop for futility if
even perfect agreement among remaining participants cannot help.

For exploratory work, replace `ceiling` with `spread`. This limits the
range of working conditional error probabilities across sources, true
sides and vote histories. Every probability must be at most .5.
A lower bound on these probabilities also bounds the probability of
narrowing any nonzero lead from below. At zero the next absolute lead
is one. Use the walk with minimum opposing probability to bound
disagreement, increasing its cumulative distribution by `deviation`.
Invert the lower tail of the sum at .05 and add the spread to obtain
a 95% upper limit. **This mode never approves a rule.** A rule can rarely
pass this screen by chance and still be unsafe whenever it is used.

For each candidate lead and record limit the program calculates first
passage probabilities at the error bound. It subtracts the deviation from
correct releases and adds it to wrong releases. A rule must bound the
wrong fraction among releases below .05 on each true side. The guarded mode
uses the fixed ceiling for every candidate, even after perfect agreement. Among eligible rules, maximize the lower
correct yield minus `cost` times the record limit. Cost is the value of
one read in units of a correct decision. If the best net yield is not
positive, no rule is used. This is a conservative design objective.
It does not optimize unknown real-world expenses.

Inspect `status`, `reason` and `audit`. `approved` and `research_only`
return `plan` and `alternatives`. Only the former is a conditional
certificate, contingent on the independent bounds above. For
study people, stop at the selected lead or when the lead is unreachable.
`research` gives the number used and signed direction (−1 fail, 0 hold,
1 pass). With task confirmation, collect `needs_proposals` and supply
`proposals` with `Person`, `OldID`, `Old`, `RevisedID`, `Revised`.
Supply the two prespecified pass/fail proposals for each reached person.
Use distinct, blinded performances under the paired design, before any
reference or panel feedback. Only `OldCall` and `RevisedCall` include
that restriction. Never use these research results for direct notification.

Optionally supply `references` with `Person`, `ReferenceID`, `Reference`
(pass or fail) for all study participants. Set `reference_error` to a
bound on the fraction of incorrect labels in **this roster**, or 1 if
unknown. `scores`, `comparison` and `calibration` describe agreement with
those labels. Bounds flip up to that fraction of labels in the worst
direction, allowing arbitrary dependence. They exclude sampling uncertainty.
The working probability uses an even prior and multiplies the stopping
lead by the log odds of a correct vote at the upper error limit, then
applies the logistic function and clips to [.01, .99]. It forecasts the
passing side from records alone, including held people. It need not be a
calibrated posterior. Binary Brier is mean squared probability error,
skill uses a constant .5 forecast, log loss uses natural logs and ECE
uses ten equal-width bins. A complete study panel also gives `benchmark`
for the clipped vote fraction and simple majority, even if unapproved.
A good reference score alone cannot certify safety.

### Compare original and revised tasks

Use `allocate_double_ratings` for a prospective within-person study.
Define the old and revised instructions for each of two interchangeable
scenarios per round. Each participant performs one scenario under the old
instructions and the other under the revision. Specify the same construct,
scale, conditions, time limit and the observable evidence that distinguishes
success. Use a break and independent material to avoid practice or recall.
With the first version randomized, the order reverses on successive rounds.
Scenario order is randomized separately. Two different readers are drawn
for each person, one per version. Each work receives one rating. Keep the
reader pool and randomization scheme fixed. Chance imbalance is possible.

```python
import pandas as pd
import mfrmpy as mf

people = pd.DataFrame({
    "Person": ["p1", "p2", "p3", "p4"],
    "ReferenceID": ["ref1", "ref2", "ref3", "ref4"],
    "Margin": [-.10, -.05, 0., .10],
    "Phase": ["study"] * 4,
})
protocol = dict(
    levels=4, forms=[("hotel", "train"), ("room", "meal")],
    raters=["A", "B", "C"], fail_max=2, pass_min=4, width=.1,
    independent=True, representative=True,
)
plan = mf.allocate_double_ratings(
    people, work="Person", n=0, seed=43, review={"revision": protocol},
)
print(plan["assignments"])
```

1. Give one row per participant. Use unique, nonblank string IDs for
   participants, reference records, optional checks and all original
   performances. `Margin` is an independently established signed distance,
   in [−width, width], with zero on the passing side. Keep the reference
   separate from every study grade and corroborating check. The example
   contains only a comparison group. It cannot qualify either version.
2. Freeze the actual task texts, rubric, reference process, study roster,
   audit roster, limits and seed before scoring. Sample independent people
   representative within each side. Use at least two per side in `study`.
   Include fresh `audit` participants in the same table at registration.
   The two Boolean declarations cover these assumptions, independent
   performances conditional on ability and no carryover. Do not use this
   workflow if prior exposures affect later grades. Reusing scenarios
   across people supports conclusions about the specified bank only.
3. Administer `assignments` in order. Only the coordinator sees the full
   table. Give readers anonymized work and the applicable rubric. Hide
   version labels, references, checks and earlier results. Return each
   assigned row unchanged with a unique `Origin` and integer `Grade` from
   zero. An explicitly missing grade holds an unresolved direction.
   Set `protocol["scores"]` to the cumulative table and repeat the call
   with the unchanged roster and seed until no assignments remain.
   Maintain an immutable local log. The plan identifier checks the supplied
   settings and routing, but cannot detect rewritten scores or relabelled
   people, text changes or selective enrollment across runs.
4. Totals at or below `fail_max` propose failure and totals at or above
   `pass_min` propose passage. Other totals hold. All study performances
   are collected. Audit assignments arrive one at a time and stop as soon
   as the remaining possible grades cannot change the proposal. The audit
   can abandon a version that cannot qualify even with perfect remaining
   results. A stopped audit has incomplete counts. There is no early
   approval. Do not add people after looking at results.
5. `discrimination` reports AUC (ties count half) and the linear slope of
   the fraction of available points against reference margin. `units`
   repeats this comparison by round. The gradient is in score fractions
   per margin unit, distinct from a partial-credit logit coefficient.
   Both versions use the same complete participants. Check missingness.
   `paired` uses −1, 0 and 1 for fail, hold and pass. Calls are research
   outcomes before audit. `comparison` and `transitions` retain everyone,
   including missing and held outcomes. `effects` compares correct outcomes
   per enrolled person, weighting the two sides equally. Inspect order
   subgroups and the pooled row. `with_audit` sets every outcome of a
   nonapproved version to hold. A missing risk means no releases.
   `workload` counts the performances actually requested and completed
   including explicitly missing returns. These are study results only.

The two-sided 95% bounds on AUC change use the bounded difference of two
paired rankings, with the smaller side count as the number of disjoint
pairs. Bounds on changes in correct rates use the independent participant
differences in [−1, 1] with side-balanced weights. Both are conservative
Hoeffding bounds, conditional on the audit outcome for `with_audit`.
They apply separately to prespecified contrasts, without simultaneous
coverage across rounds or subgroups. They do not estimate across-site
variation in approval. Both estimates and bounds can be uninformative
with few people. Selective missingness changes the AUC population.

#### Independent near-cut audit

For each version and true side, the target is at most 5% wrong among
those released. Both sides must pass a fixed-sample exact binomial test.
Each version gets .025 for the joint decision. With zero errors, at
least 72 correct releases per side are needed for direct approval.
`MinimumCorrect` is the best case with no counted errors. `Unused`
counts participants without a completed audit outcome in that cell.
The family error allowance concerns approving an unsafe version under
the assumptions. It does not guarantee an error rate in every future
cohort, at each exact ability or outside the registered near-cut range.

To require agreement with separate evidence, include `CheckID` and
`Check` (pass, fail or hold) for everyone. A check can only veto.
Without historical support the direct test counts actual errors.
For optional borrowing, set `protocol["support"]` to a dictionary with
`wrong_proposals`, `shift` and `transferable=True`. The table must contain
distinct independent historical participants with **wrong initial
proposals** under the same two rules. Supply `Person`, `ReferenceID`,
`CheckID`, `Version` (old or revised), `Side` (below or at_or_above)
and `Confirmed` (1 if the check also made that error, otherwise 0).
Use one record per distinct person across all four cells and keep
these IDs separate from the local roster. The history must represent
the full conditional population of wrong proposals. General check
accuracy, repeated ratings or a previous version alone cannot establish
this condition for a new task.

A one-sided exact upper bound per cell uses .01/4, increased by the
prespecified absolute `shift` in [0,1] and capped at one. The shift
must bound any increase in the check error probability conditional on
a wrong proposal, including changes in readers, case mix or dependence.
An unsupported cell uses one. Under a bound b the wrong release rate
per participant cannot exceed b times the wrong proposal rate. The
one-sided binomial test uses wrong proposals among wrong proposals
plus correctly confirmed decisions, at null fraction 1/(1+19b).
Each version gets .02. Observed wrong releases above 5% of releases
also veto approval. Use direct validation if transfer cannot be defended.
Never reuse an audit to select a different protocol or to validate a
revision designed from its outcomes.

### Early stopping for a screened pilot

For a [pilot-selected form](#screen-task-variants-near-the-cut), separately
set `design["min_separation"]` **before** selecting the layout. This
optional veto takes a fraction in [0, 1] and requires more than two
planned rounds. Choose a minimum meaningful difference for your scale
and standard spacing. The value .25 illustrates one design choice.
The planner reports `Revise` as the predicted fraction stopped and
includes their grades in the expected cost. The maximum budget stays
unchanged. After selection, use fresh standards and the assigned raw
keys. At two complete rounds the mean keyed difference across all
selected tasks divided by the grade range must reach the registered
minimum. If it falls short, `slope.Calibration` reads `revise`, no
more pairs are requested and all decisions stay on hold. Do not replace
tasks or restart on the same evidence. A passing screen requires the
entire original calibration and independent validation. Early stopping
can save grades and can also abandon a useful form. Omitting this
setting reproduces the earlier fixed plan.

### Screen task variants near the cut

Use this experimental option in `allocate_double_ratings` when the
relative slopes of the tasks are unknown. One pilot can screen candidate
prompts, propose one form and budget a fresh field study. All decisions
stay on hold during planning.

1. Specify the content blueprint before scoring. A `Unit` is a set of
   mutually exclusive variants. For example, to assess clarification of
   a booking, compare a prompt asking for missing dates with one that
   requires resolving a conflicting date. Keep response time, support
   and the intended skill fixed. Agree in advance what an adequate
   clarification sounds like. Include each required unit in every form.
2. Register a fixed count of independent pairs for every variant. A pair
   contains one independently placed performance above the cut and one
   below it. Use the same blinded scoring channel within a pair. Place
   pairs symmetrically close to the cut and balance routes, order and
   difficulty across variants. For a sparse pilot, different people
   can cover different prompts. Keep each original and participant in
   one role only. Do not use the grades being studied to assign truth.
3. Use `Stage`, `Probe`, `Unit`, `Route` and `Steps` as in the
   [field bank](#check-dependence-and-drift-in-a-live-roster). Fix the
   rubric spacings independently. An optional positive `Reference`
   sets a working scale for planning. If absent the scale is
   `1 / max(width, .01)`, a heuristic. The pilot table has exactly
   `Probe`, `Route`, `HighID`, `LowID`, `High`, `Low`, `DistanceLower`
   and `DistanceUpper`. Supply integer grades from zero **already keyed**
   so higher is better. High and low denote the external truth labels,
   even when observed grades reverse. Use unique original IDs and valid
   positive bounds for the high-minus-low distance on the cut scale.
   Report all registered variants, including unsuccessful ones.

Starting with the original roster, review settings and two input tables,
the following example assumes seven categories and at least seven units.
The counts and limits illustrate the design and require local evaluation.

```python
layouts = pd.DataFrame([
    ("brief", 6, 2, 2, 16, 0.),
    ("longer", 7, 2, 2, 12, 0.),
], columns=["Layout", "Probes", "Interim", "Anchors", "Rounds", "Gap"])
design = dict(pilot=pilot, required_units=["Clarify", "Prioritize", "Compare"],
              layouts=layouts, width=.1, max_grades=600, grade_limit=724,
              max_trials=4.5, max_roster_trials=5.1, tolerance=.015)
matched = dict(source="cut exemplars", independent=True, levels=7,
               anchors=2, residual=0., floor={},
               field=dict(epoch="current", design=design))
release = dict(source="field", alpha=.005, independent=True,
               sequential=dict(bank=bank, matched=matched))

def check():
    return allocate_double_ratings(grades, work="Work", n=0, seed=43,
                                   review=dict(review, release=release))

plan = check()
print(plan["screening"][["Probe", "MeanGap", "PilotLower", "Advice", "Selected"]])
print(plan["layouts"])
if plan["proposed"] is not None:
    release["sequential"] = plan["proposed"]
    release["audit"] = dict(method="matched", target=.05, width=.1,
                            alpha=.05, representative=True, cases=pd.DataFrame())
    pending = check()
    print(pending["slope"][["Probe", "NextPairs", "NextDistance"]])
    print(pending["routing"])
```

**Reading the pilot.** At least half the pairs at a shared endpoint
calls for reviewing the task demand, targeting or rubric extremes.
Check the key and observable descriptors if the mean gap is nonpositive.
Such variants are excluded. If a required unit has no usable variant,
revise and run a new pilot before field verification. A change creates a
new task. Keep its previous grades out of the new analysis.

With identical steps, pair counts and one common exact distance, ranking
uses the mean high-minus-low grade. Otherwise it uses the squared lower
quartile of the working slope times the score variance at the cut.
The conditional likelihood fixes each pair total and uses midpoint gaps
for planning. A grid prior on slope divided by reference has weights
proportional to a normal density with mean 1 and SD .65 on 0 to 3 by .05.
`Prediction`, `PlanningQuartile` and `PlanningInformation` are exploratory.
They can overstate the best variant. `PilotLower` is a one-sided lower
limit on the positive part of the slope, adjusted across the full pilot
bank at .05. Zero means no positive bound. A positive limit supports a
signal, without establishing that a task is best. Identical ranks use
registered order. For integer `Probes`, the strongest eligible variant
per unit is considered and `required_units` takes priority. A named
sequence must also cover these units.

**Choosing a layout.** The [layout forecasts](#plan-shared-standards-and-check-transfer)
draw new slopes from the pilot distributions for each simulated site.
`ratio` scales them for transfer sensitivity. The audit and live responses
use the same draw within a site. `LocalGrades` includes `PilotGrades`.
`max_grades` and the trial constraints apply to predicted means that may
be wrong. Among feasible forms within `tolerance` of the highest predicted
`NearCorrect` (default zero, .015 allows 1.5 percentage points), choose
the fewest verification grades, then the fewest near-cut trials.
An empty proposal means stop.

For a firm ceiling, specify the optional integer `grade_limit`. The
planner reserves the pilot, all fresh calibration pairs, two full panels
per far stratum and three masked control rounds. It fits equal near-side
quotas up to `cap` in the remaining grades, at least six per side.
`GradeCeiling` counts all those panels at full cost. Diagnostic top-ups
replace unused slots. The field audit enforces the combined grade budget
for full panels and supplements. Observe `PanelCap` per near side,
`RemainingPanelGrades` and the two far-side quotas **before** recruiting.
Stop when a check ends or a quota is exhausted. Never omit collected
records to fit a budget. Roster performances, their cut exemplars,
obtaining truth labels and producing prompts are separate costs.

**Verifying the selected form.** Preserve the returned sequence, its
reserved pilot IDs, allowance and width. Use fresh originals, including
for rejected variants' replacements. Follow [field scoring and closure](#check-dependence-and-drift-in-a-live-roster)
with the assigned **raw** keys from `routing`. Do not add historical
credit or a bound on slope spread. A changed ID alone cannot establish
independence. The pilot contributes zero calibration grades. Until the
last registered round, `Lower` stays zero.

For each probe the fixed test conditions on each pair total and
convolves the high-grade probabilities. It includes ties in the upper
tail. Tilting by the largest upper distance in that task is conservative
for each nonnegative tested slope. Invert on 0 to 100 by .25, rounding
down. At audit alpha .05, every task must first pass a positive-direction
test (`SignP` below .01). If any slope is nonpositive, passing all costs
at most .01. When all are positive, using .01 divided by the number of
selected tasks protects all lower limits jointly. At least one limit
must be positive. The four independent stratum checks use the remaining
.04 and all must pass. Diagnostic and live controls can veto approval.
A smaller audit alpha scales both allocations. Target and audit alpha
must each be at most .05. Never retry a failed form on the same evidence
or search for a successful approval across studies.

The false-approval bound is for one fixed protocol under the
[matching and transport assumptions](#check-dependence-and-drift-in-a-live-roster).
It differs from the target error fraction among decisions. Neither
ensures an individual's accuracy at the cut. Poor discrimination, cut
concentration, unrepresentative pilots and few useful rubric categories
can leave almost everyone on hold. Withhold use if shared effects,
uncertain step spacings, incorrect truth bounds or candidate-only changes
are plausible and uncontrolled.

### Plan shared standards and check transfer

Use `allocate_double_ratings` twice in different roles. First, choose a
prospective layout using only candidate tasks and expected conditions.
Next, register one plan and verify it on independent grades. Keep the
selected rule fixed even if the transfer check fails.

Start from a [field bank](#check-dependence-and-drift-in-a-live-roster).
Use a common scale, fixed ordered steps and a positive reference slope
for each candidate. Variants of the same performance share a `Unit`.
Specify acceptable forms in a table. A list of probes preserves content
and order. An integer ranks the bank by cut information (reference
slope squared times score variance at the cut) and retains the best
variant per unit, up to that many units. Review content coverage before
using automatic selection. Use independently supported reference slopes
and rubric steps. These are forecasts, never fitted on the check sample.

```python
# Use your own recorded IDs and tolerances. These values are illustrative.
sources = pd.DataFrame([
    dict(School=s, Year=y, Epoch=f"{s}-{y}", PolicyID=old_ids[s, y],
         RatioLoss=.55, MarginRatio=None)
    for s in ("A", "B") for y in (2024, 2025)
])
layouts = pd.DataFrame([
    ("short", 6, 2, 2, 4, 0.),
    ("full", 8, 4, 2, 4, .32),
], columns=["Layout", "Probes", "Interim", "Anchors", "Rounds", "Gap"])
design = dict(layouts=layouts, sources=sources, link_spread=.05,
              max_grades=420, max_trials=5.4, max_roster_trials=5.1,
              max_link_grades=288)
matched = dict(source="standards", independent=True, levels=7, anchors=2,
               residual=0., floor={}, field=dict(epoch="A-2026",
               ratio_spread=.05, design=design))
release = dict(source="field", independent=True, alpha=.005,
               sequential=dict(bank=bank, matched=matched))
plan = allocate_double_ratings(grades, work="Work", n=0, seed=43,
                               review=dict(review, release=release))
print(plan["layouts"])
print(plan["placement"])
```

Omit both `sources` and `link_spread` from the design to plan with local
records only. In that mode no historical grades are needed and the
calibration and risk allowances are .01 and .04. Use the proposed
sequence without adding `history`. Fixed standard distances also enable
the one-anchor diagnostic supplements in this local workflow.

The first look (`Interim`) must be even and precede the final task.
`Anchors` gives the number of independent cut performances per task.
`Rounds` gives the number of common high/low pairs per task in each
administration. `Gap` is their positive true distance. Zero requests a
planning distance of 2 divided by the reference slope, limited to
[.10, .64]. Place the two performances symmetrically about the cut.
Use distinct pairs in different rounds. The proposed distances are
locked for local calibration and masked controls. Each actual distance
interval must contain the planned value.

Each layout uses 1,024 synthetic sites with a fixed seed. Planning
assumes independent partial credit responses, exact reference distances,
zero residual, a centered scoring channel, one separate archived
calibration pair per source and task at distance .32, historical slopes
equal to the references, and a current ratio of 1 (adjust `ratio` to
stress the forecast). The linked forecast uses one approval, a .05 audit,
.005 for transfer, .009 for calibration and .036 for risk, a .05
selective error target, and the supplied confirmation alpha. The four
strata have equal weight. At width w (default .1, set `width`), distances
are −15w, {−w, −w/2}, {0, w/2, w} and 15w with equal weights within
each stratum. To examine a concentration exactly at the cut, specify
`cut_share` between 0 and 1. In this sensitivity model the upper near
stratum has just two distances, zero with that probability and w with
the remaining probability. The planner integrates those masses separately.
This forecast does not replace local validation. Set the confirmation
alpha before observing scores. Recruit up to two full panels per far stratum and `cap`
(default 16, minimum 6) per near stratum, then supplement the diagnostic
screen with one anchor per task if required.

`NearCorrect` counts a withheld site or person as no correct decision.
The planner maximizes it over the listed layouts with positive yield,
predicted near-stratum risks at most .05 and feasible budgets. Ties
favor fewer local grades, near-cut performances and cross-scores.
`LocalGrades` counts calibration, risk panels, diagnostic supplements and
masked controls. `Trials` is per near-cut entrant. `RosterTrials` is per
entrant over all four strata. `LinkGrades` counts historical cross-scores.
Budgets on means are forecasts, not hard caps. `min_transfer` optionally
requires a minimum predicted probability of verifying all sources.
`GradeSE` and `ApprovalSE` measure simulation uncertainty only. No
decision can be issued during planning. A missing `proposed` means no
listed option met these constraints. Evaluate the chosen design on new
records. Forecasts do not certify a rule.

```python
if plan["proposed"] is not None:
    release["sequential"] = plan["proposed"]
    field = release["sequential"]["matched"]["field"]
    field["history"] = dict(
        school="A", year=2026, independent=True, alpha=.005,
        sources=sources, standards=separate_old_pairs, link_spread=.05,
    )
    release["audit"] = dict(method="matched", representative=True,
                            alpha=.05, target=.05, width=.1, cases=pd.DataFrame())
    check = allocate_double_ratings(grades, work="Work", n=0, seed=43,
                                    review=dict(review, release=release))
    print(check["link_plan"])
    print(check["slope"][["Probe", "NextPairs", "NextDistance"]])
```

The linked option works with fixed complete calibration rounds and a
supported current `ratio_spread`. It excludes historical validation
panels. Use the [historical source register](#reuse-records-across-schools-and-years)
and previously unused common performances, graded independently in
each registered administration. Enter the local grades once as
`release["audit"]["standards"]`. Enter earlier grades as
`release["audit"]["links"]` with the same columns plus `TargetID` from
`link_plan`. Keep each source's own epoch and policy ID, the exact same
high and low original IDs, distances, probe, unit, key, route and order
as the current pairs. Do not put the linked originals in the separate
archive, risk panels, controls or candidate evidence. Freeze sample
size before seeing grades. Grade every pair without revealing its role.

For each school year, the null is that some historical slope exceeds
the current slope by at least `RatioLoss` times its reference. The
maximum range across tasks of these historical minus current ratios
must be bounded in advance by `link_spread`. Set `link_spread=None` to
require a separate test on every task. The exact lower tail conditions
on both pair totals and the combined high score. It retains the known
step weights. A source with a limit below the specified spread cannot
qualify in pooled mode. `history.LinkP` gives the fixed-sample result.
Use only the joint conclusion. All sources must pass. `audit.LinkStatus`
is `pending` before the comparison, `verified` when the historical
calibration contribution is enabled and `local_only` otherwise. A
failed comparison does not rule out a safe local plan. Leave the
registered settings in place. Continue the four fresh risk checks,
supplementary screens and blinded controls exactly as in the field plan.

This comparison cannot validate unknown rubric changes, the distribution
of historical candidates, residual dependence or future shifts specific
to candidates. Common performances can have different scoring locations
in different administrations. The interval and residual allowances must
cover deviations from the model. Account for uncertainty in any assumed
spread or reference interval in the independent reference allowance.
Do not inspect historical calibration outcomes to choose the link sample,
form, margin or sources. Omit `design` and `link_spread` to retain the
earlier workflow.

### Reuse records across schools and years

Use this option for a single preregistered target and an independent,
unselected archive. Start with the [field plan](#check-dependence-and-drift-in-a-live-roster).
Keep all earlier records under their original policy and epoch IDs.
Prepare a source register before seeing outcomes. Supply standards, cases
or both. Different sources can contribute different types of data.

```python
# Earlier field tables, with globally unique IDs and the same task definitions.
# Replace the illustrative bounds with evidence for this target.
sources = pd.DataFrame([
    dict(School="A", Year=2024, Epoch="A24", PolicyID=policy_a24,
         RatioLoss=.08, MarginRatio=1.4),
    dict(School="B", Year=2025, Epoch="B25", PolicyID=policy_b25,
         RatioLoss=.12, MarginRatio=1.6),
])
matched["field"]["history"] = dict(
    school="A", year=2026, independent=True, alpha=.005, uses=1,
    sources=sources, standards=old_pairs, cases=old_panels,
)
plan = allocate_double_ratings(grades, work="Work", n=0, seed=43,
                               review=dict(review, release=release))
print(plan["history"])
print(plan["slope"][["Probe", "NextPairs", "LocalLower", "Lower"]])
```

Each source must have a unique school-year, epoch and policy ID. Only
earlier years are eligible. Use a new epoch for the target and obtain
its `PolicyID` after registration. Keep the archive unchanged on each
call. Changing a source, a bound or a record changes the target ID.
The software checks labels and record reuse within this plan. Independently
verify the scale, rubric spacings, original performances, sampling frame,
independent units, masking and common scoring routes. Different IDs
cannot prove independence. Never select earlier schools, years or records
by their results, or count the same archived evidence twice.

- **Calibration.** `standards` uses the field standard columns.
  `RatioLoss` is a nonnegative upper bound on how much the historical
  slope divided by the frozen task reference can exceed the current
  ratio, for every included task. A bound on the average change is
  insufficient. Supports the adaptive task-specific and bounded-ratio
  field designs. `LocalLower` uses the same local observations and error
  allocation with zero archive contribution. `LogAbove` and `LogBelow`
  describe departures from the reference in each source. They never
  determine which sources enter the tests.
- **Validation.** `cases` uses complete field validation panels with
  independent truth intervals. For each stratum let the target-to-source
  density ratio of true distance and the vector of task totals in the
  independent component range from m to M with m positive. `MarginRatio`
  must bound M/m. A common mean, comparable sample sizes or similar
  overall pass rates cannot justify that bound. The target must have
  common support with each contributing source. Use the same measurement
  model and the current slope lower bounds to recompute conditional
  probabilities. Divide the correct mass by the registered bound before
  combining evidence. When only one type of transfer is supported, omit
  the other records and leave their bound column empty in the register.
- **Uncertainty.** Reserve `history["alpha"]` for joint failure of
  transfer bounds per approval, including uncertainty in their estimation.
  Use `floor["reference_alpha"]` separately for the reference intervals.
  Set `uses` to the total number of planned approvals sharing the archive.
  Each gets the audit alpha divided by `uses` before these deductions.
  Keep a separate ledger across calls. Repeated calls for the same frozen
  sequence use its cumulative records. A new site, decision rule or year
  requires a separate allocation. Reuse requires valid marginal tests
  for each prespecified target. Adaptive selection after seeing results
  or repeatedly trying until approval invalidates the claim.

For each lower test and each stratum the procedure recomputes the
historical likelihood or evidence product with each school and each
year left out in turn. It takes the minimum including the full product,
averages it with one, and caps the credit so fresh local evidence must
exceed a factor of two. One source group can be arbitrarily misleading
if all remaining sources satisfy the conditions after one such deletion.
This protection does not cover simultaneous unrelated violations. A single
school or a single year cannot by itself provide positive credit.

Inspect the four stratum columns of `history` for uncombined source log
contributions. In `audit`, `HistoryLog` gives the protected credit and
`LocalLog` the local component. The mass columns and `CasesUsed` cover
only the fresh local risk panels. Start with new standards, then supply
full local panels for every stratum. After all `RiskPassed` entries are
true, top up `ScreenNeeded` if necessary. Use full local cases or supply
`release["audit"]["screens"]` in the same format with exactly one fresh
anchor and one candidate per task. Include every retained task and only
unambiguous near-cut truth intervals. These supplementary panels can veto
approval but never increase the risk evidence. Complete the ordinary
blinded live control check before returning any decisions. If no transfer
bounds are defensible, omit `history` and `screens` and validate locally.

### Authorize live decisions

With no audit, `ConfirmationDecision` gives a **pilot** outcome and
`Decision` stays on hold. For direct validation, use the independent
nominated panels and [four-stratum criteria](#certify-one-policy-across-four-decision-strata).
Copy `ConfirmationDecision` to the audit case's `Decision` field, retain
holds and include the `PolicyID` from `schedules` in each row. Direct
validation is preferable if a conditional response model cannot be defended.

For `method="integrated"`, use the same eight assignment columns as for
[binary integrated validation](#certify-one-policy-across-four-decision-strata).
The rubric bank supplies the response limits. Omit the binary envelope.
Integrated validation uses the minimum distance allowed by each independent
truth interval. It bounds the entire adaptive path on each side and
discounts the lower bound on correct passage by completion raised to the
planned trial limit. Use representative independent panels. Freeze the
roster design, bank, selection, grade and resource policy before validation.

```python
review["release"]["audit"] = dict(
    method="integrated", cases=assigned_cases, representative=True,
    width=.1, target=.05, alpha=.05,
)
```

An optional `audit["checks"]` can block integrated approval. Use separate
independent controls at known signed `Distance` values below, at and above
the cut. Give each a unique `Panel`, the same `Protocol` and `PolicyID`,
two assigned tasks `FirstProbe`, `SecondProbe` in increasing stage order,
and `FirstResponse`, `SecondResponse` in their original scoring direction.
Use the same category range within each benchmark pair. Cover relevant
tasks and distances prospectively. Incomplete controls block adoption.
Five evidence products check scores on each side, both directions of cut
drift and excess agreement at the benchmark. Any value reaching 100 vetoes
approval. Inspect `settings["release"]["audit"]["checks"]`. Passing these
checks alone cannot establish performance at unobserved distances or
across other histories.

Only a qualified audit can enable live rubric decisions. Keep the audit
fixed for the whole new roster. Use `decisions["Decision"]` for the final
status. A qualified policy can still leave most people near the cut on hold.

## Certify one policy across four decision strata

Use the existing `allocate_double_ratings(..., review=...)` call. First
decide whether you need [four simultaneous upper limits](#require-a-local-audit-of-selective-error)
or **one adoption decision** that requires success in every stratum.
The estimand in each stratum is the population probability of a wrong
decision divided by the probability of a decision, for one locked
policy. Near means [−width, 0) and [0, width]. A stratum with no
possible decisions cannot establish safety.

Keep independent local panels separate from live work. Nominate one
person in each panel before seeing their grades or outcome. Use the
same distribution of rosters, assignment rules, budget, calibration,
missingness and grading as in deployment. Independent reference
intervals must contain the actual signed distances. A noisy estimate
of ability alone does not establish a reference. Do not pool dependent
cases from a panel, drop unwanted results, change the width, pick a
method after looking at results or certify a different protocol.

### Choose a validation design before sampling

| Setting in `review["release"]["audit"]` | Permitted use |
|---|---|
| `criterion="simultaneous"` (default) | Original four one-sided simultaneous upper limits at a fixed look |
| `criterion="joint"` | One global adoption decision at a predeclared fixed sample size |
| `criterion="anytime"` | Check after each independent panel and stop early |

For example, with the [existing validation case columns](#require-a-local-audit-of-selective-error)
and a prespecified fixed sample, use

```python
review["release"]["audit"] = dict(
    cases=cases, representative=True, width=.1, target=.05, alpha=.05,
    criterion="joint",
)
```

If even one stratum is unsafe, approval requires incorrectly rejecting
that particular null. Testing each at .05 therefore bounds false
approval by .05 without a fourfold adjustment. This does not give
four simultaneous 95% intervals. `MarginalUpper` in the fixed joint
test applies to each stratum separately. With zero errors, 59 direct
decisions per stratum can suffice at a fixed look, compared with 86
for simultaneous limits. A fixed plan must not be extended after a
failed test. Retain holds in the proposal log.

For ongoing monitoring, use `criterion="anytime"` from the start.
Supply the cumulative independent cases on every call. The software
does not store earlier attempts. Preserve the original log, including
unfavorable cases. Stop a stratum once its evidence exceeds the
threshold only when independent sampling within that stratum can
be maintained. Otherwise continue the entire representative stream.
Do not selectively omit later cases or restart after a failure.
A fixed maximum sample size limits burden. If any layer remains
unresolved at the cap, do not approve the policy.

Read `result["audit"]`. For new criteria `JointP` is the largest
stratum test value with any required external allowance added.
`TestP` is a test statistic on a probability scale. Neither column
estimates the error fraction. In sequential validation `LogEvidence`
must exceed `RequiredLog`. `MinimumCases` applies before sampling.
`BestCaseAdditional` is a lower bound on
additional independent cases with maximally favorable contributions.
It is not a predicted sample size. All rows must be `Qualified`.
Even after approval, a live proposal stays on hold until the actual
independent confirmation succeeds.

### Validate scheduled cases without administering every pilot task

Use `method="integrated"` only if the **entire conditional response
bound** below is established separately. This method uses the anytime
criterion. It can avoid administering confirmation trials to the
validation sample. Live confirmation is still required. Prospective
independent reference work, bank calibration and local controls all
have costs.

```python
# These symbols denote externally justified bounds, not fitted values.
seq = dict(
    bank=bank, split="roster", max_trials=24, cost_weight=.005,
    envelope=dict(
        source="Independent bank study", independent=True,
        min_slope=slope_floor, completion=return_floor, alpha=external_alpha,
    ),
)
review["release"] = dict(
    source="Local protocol v1", independent=True, alpha=.005, sequential=seq,
)
# On SEPARATE validation panels only, run this protocol without the audit.
# Archive the selected schedules and frozen provisional directions.
# Then attach the locked validation evidence before any live use.
review["release"]["audit"] = dict(
    method="integrated", cases=assigned_cases, checks=control_pairs,
    representative=True, width=.1, target=.05, alpha=.05,
)
```

Use a common bank without person restrictions, hard bounds at the cut
(`sequential.calibration_alpha` zero) and `split="roster"`. Each
validation panel must have the same roster size. For each nominated
person who was allocated confirmation, retain **one** row, regardless
of what the outcome would have been. Unallocated people contribute zero
to both release masses. Copy `PolicyID`, `Trials` (planned maximum)
and `Rule` from the selected row of `schedules`. Add unique `Panel`,
`Protocol` matching the release source, `Provisional`, `TruthLower`
and `TruthUpper`. Exclude responses and decisions. `PolicyID` checks
the confirmation bank and key settings. Independently verify the
original assignment, grading design, selection and protocol version.
The identifier cannot verify the origin of a row.

Let d be true absolute distance from the standard in the units used for
the response bound, and s the specified nonnegative `min_slope`. Use
the least distance allowed by the reference interval. On the support
scale for pass, the cut limits are L and U from the bank. For fail,
use 1 − U and 1 − L. For **each** next response given proficiency,
assignment, previous grades, response history and return, the chance
of supporting a correct proposal must be at least
logistic(logit(L) + s d). For a wrong proposal it must be at most
logistic(logit(U) − s d). The probability of return at each step
given the preceding history must be at least `completion` in (0, 1].
A marginal return rate alone cannot establish these conditions.

Use a distinct evidence source. The envelope's `alpha` is the probability
allowance for failure of its simultaneous bounds over all relevant
tasks, histories and distances, strictly below the audit alpha. Use
zero only for hard bounds. The package does not infer this guarantee
from local grades, a fitted slope or the optional control pairs.
A nominal slope chosen for convenience can cause severe false approval.
Use direct validation whenever the required evidence is unavailable.

### Use calibration points when the slope between them is unknown

If every task has the same known cut probability, you can replace
`min_slope` with a table of independent calibration counts. This
requires a common monotone response curve that transfers to every
scheduled history at the same signed distance. A heterogeneous
group's average does not establish this conditional bound. Use
independent observations at predetermined reference points, separate
from the local audit, control pairs and live data. In the example
the numbers are synthetic.

```python
seq["envelope"] = dict(
    source="Independent anchor study", independent=True,
    completion=1., alpha=.01,
    anchors=pd.DataFrame({
        "Distance": [-.10, -.05, .05, .10],
        "Supports": [1104, 958, 958, 1104],
        "Trials": [1600, 1600, 1600, 1600],
    }),
)
```

`Distance` is the known nonzero signed distance from the standard.
`Supports` counts responses of 0 below and 1 above the standard.
`Trials` counts independent calibrated responses. Do not use repeated
ratings of one performance, estimates of distance or unadjusted shared
clusters. Use a positive envelope alpha less than the audit alpha.
The function computes exact one-sided binomial lower limits, allocating
the envelope allowance across all points. At distance d, use the best
lower limit from the same side at absolute distance at most |d|, also
respecting the known cut. The opposite response has the complementary
upper bound. A point at .10 gives no extra credit at .05.

For a preflight, pass an empty `cases` table with all eight integrated
columns. Inspect `MinimumCases` in each stratum before collecting
validation references. This lower bound assumes the best available
rule, reference distance and proposal for every person. A missing
bound means no positive evidence is attainable. If any stratum needs
more than the planned cap, stop before recruitment. During validation,
compare `BestCaseAdditional` with the remaining capacity. Attainability
does not imply a high probability of certification. A changed calibration
table or policy requires a fresh validation sample.

### What the sequential test computes

Let r be the target, B the uniform bound for a wrong proposal and
W and C conservative contributions for wrong and correct releases.
For direct testing B = 1 and the contributions count possible errors
and certain correct decisions. With [probe bounds](#validate-proposals-when-probe-calibration-is-independently-established),
W is B times the possible wrong-proposal indicator. With integration,
B is release alpha divided by roster size. The algorithm reconstructs
the selected stopping boundaries and propagates the adverse conditional
probabilities through all possible paths. W bounds wrong release from
above and C bounds correct release from below. C includes the return
floor raised to the trial limit. Possible stratum membership counts
against a procedure, while favorable evidence requires certain membership.
`WrongMassUpper` and `CorrectMassLower` are sums of contributions.

If the policy is unsafe, the mean of W − r C / (1 − r) is nonnegative.
Each factor 1 + 0.8 (r C / (1 − r) − W) / B is nonnegative with
conditional expectation at most one under this null. Independent
representative sampling keeps that property as the log grows.
The running product can cross the reciprocal test allowance with
probability at most that allowance, by stopping the product at the
first crossing. The fixed fraction 0.8 keeps evidence finite after an
error. For integrated testing the test allowance is audit alpha less
the external allowance. This protects the single adoption decision,
not every exact ability, individual or future realized roster.

### Check for local contradictions

The optional `checks` table can veto an integrated approval. Plan
separate, fixed-size control panels below, exactly at, and above the
cut. Choose points near enough to reveal a change in the region that
matters. Record `Panel`, `Protocol`, `PolicyID`, `FirstProbe`,
`SecondProbe`, `TruthLower`, `TruthUpper`, `FirstResponse` and
`SecondResponse`. Use two independent bank tasks from different
families and numerical 0/1 responses. Keep every planned pair.
Specify [0, 0] only for a known benchmark. A reference interval
straddling zero cannot serve as a benchmark control.

Five one-sided binomial tails at .01 check for too little support on
each side, too few or too many successes at the benchmark and too much
agreement there. The comparison uses the least favorable common
probability in each group. See `settings["release"]["audit"]["checks"]`
for the individual tails. Missing results, an absent group, an
unattainable check or a contradiction block dispatch. `LocalCheck`
of `not_rejected` only means the control pairs did not reveal a
contradiction. `not_run` means no control table was supplied.
Neither establishes transport, absence of drift or independence.

### Broaden the grade screen separately

An optional `screen="direction"` in `sequential` takes the smaller
adjusted grade tail as a proposal after rating closure if the grade
rule stayed on hold. Ties and unsupported grade calibrations stay on
hold. This can add confirmation tasks even when the grade alone
provides little evidence. The preliminary grade alpha no longer
bounds the error of those proposals. Only the frozen direction can
be confirmed. Validate this policy separately and review the costs,
the number of correct and wrong releases near the cut and who has
access under the budget. Omit this option to retain the grade screen.
