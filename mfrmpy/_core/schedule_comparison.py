"""Compare one-sided detection in simulated rating schedules at a fixed budget."""
from collections.abc import Mapping
from numbers import Integral, Real

import numpy as np
import pandas as pd

from .presentation_order import _flags, schedule_ids


def _integer(name, value, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    return int(value)


def _ordinary_inventory(plan, budget, unit, work, task, reference, rater):
    roles = [work, unit] if task is None else [work, unit, task]
    if rater is None and isinstance(plan, pd.DataFrame) and "Rater" in plan:
        rater = "Rater"
    required = [*roles, *[key for key in (reference, rater) if key is not None]]
    if (not isinstance(plan, pd.DataFrame) or not plan.columns.is_unique
            or len(set(required)) != len(required) or not set(required).issubset(plan)):
        raise ValueError(f"Each candidate must supply distinct schedule columns {required}")
    rater_id = None
    if rater is not None:
        raters = schedule_ids(plan[rater]).unique()
        if len(raters) != 1:
            raise ValueError("Provide a session for one rater per allocation")
        rater_id = raters[0]
    flags = pd.Series(False, index=plan.index) if reference is None else _flags(plan[reference])
    if flags.sum() != budget:
        raise ValueError("Every candidate must use the specified additional reference budget")
    inventory = pd.DataFrame({key: schedule_ids(plan[key]) for key in roles})
    ordinary = inventory.loc[~flags]
    if ordinary.empty or ordinary[work].duplicated().any():
        raise ValueError("Each candidate must present each ordinary work exactly once")
    if ordinary[work].isin(inventory.loc[flags, work]).any():
        raise ValueError("Ordinary and reference works must have distinct IDs")
    if inventory.drop_duplicates()[work].duplicated().any():
        raise ValueError("A work must keep its unit and task within each schedule")
    return frozenset(ordinary.itertuples(index=False, name=None)), rater_id


def compare_rating_schedules(candidates, *, target, reference_budget, simulate,
                             scale_origin, seed, templates=40, sessions_per_template=25,
                             quantile=.95, unit="Unit", work="Work", task="Task",
                             reference="Reference", rater=None):
    """Rank candidate schedules by simulated detection of a specified positive contrast.

    Each named factory takes an integer allocation seed and returns one plan in
    presentation order. All plans must use the same ordinary work inventory and
    the exact reference budget. simulate(plan, target, rng, sessions, include_change)
    returns a mapping with one 'null' estimate per session and, when requested,
    one 'change' estimate per session. Use NaN for unreturned estimates. A simulator
    defines the target's direction, null and alternative on the stated scale.

    Calibrate each candidate on its returned null estimates, then evaluate the
    fixed cutoff on selection and confirmation allocations. Each split has new
    allocation and outcome seeds, paired across candidates. Rates divide by all
    sessions; ties share the minimum rank. Without a cutoff or any returned null
    or change estimates in a split the rank is withheld.
    """
    if (not isinstance(candidates, Mapping) or len(candidates) < 2
            or not all(isinstance(k, str) and k and callable(v) for k, v in candidates.items())):
        raise ValueError("Provide at least two named candidate schedule factories")
    if not all(isinstance(value, str) and value.strip() for value in (target, scale_origin)):
        raise ValueError("Specify a target and its scale origin")
    if not isinstance(quantile, Real) or not 0 < quantile < 1:
        raise ValueError("quantile must lie strictly between zero and one")
    seed = _integer("seed", seed, 0)
    budget = _integer("reference_budget", reference_budget, 0)
    templates = _integer("templates", templates, 1)
    sessions = _integer("sessions_per_template", sessions_per_template, 1)
    expected_inventory = None
    used_allocations = set()
    thresholds = {}
    rows = []
    for split_id, split in enumerate(("calibration", "selection", "confirmation")):
        outcomes = ("null",) if split == "calibration" else ("null", "change")
        estimates = {name: {key: [] for key in outcomes} for name in candidates}
        for template in range(templates):
            layout_seed, draws_seed = np.random.SeedSequence([seed, split_id, template]).spawn(2)
            allocation = int(layout_seed.generate_state(1)[0])
            # Factories accept an integer. Resolve rare collisions after seed reduction.
            while allocation in used_allocations:
                layout_seed = layout_seed.spawn(1)[0]
                allocation = int(layout_seed.generate_state(1, dtype=np.uint64)[0])
            used_allocations.add(allocation)
            for name, factory in candidates.items():
                plan = factory(allocation)
                inventory = _ordinary_inventory(plan, budget, unit, work, task, reference, rater)
                if expected_inventory is None:
                    expected_inventory = inventory
                if inventory != expected_inventory:
                    raise ValueError("Use the same ordinary works, units, tasks and rater in all allocations")
                sample = simulate(plan, target, np.random.default_rng(draws_seed), sessions,
                                  split != "calibration")
                if not isinstance(sample, Mapping) or not set(outcomes).issubset(sample):
                    raise ValueError(f"The simulator must return estimates for {outcomes}")
                for key in outcomes:
                    values = np.array(sample[key], dtype=float, copy=True)
                    if values.shape != (sessions,) or np.isinf(values).any():
                        raise ValueError("Return one finite estimate or NaN per session and condition")
                    estimates[name][key].append(values)
        for name, blocks in estimates.items():
            null = np.concatenate(blocks["null"])
            if split == "calibration":
                returned = null[np.isfinite(null)]
                cutoff = np.quantile(returned, quantile) if len(returned) else np.nan
                thresholds[name] = (cutoff, len(returned))
                continue
            cutoff, calibration_returned = thresholds[name]
            change = np.concatenate(blocks["change"])
            detected = int((change > cutoff).sum()) if np.isfinite(cutoff) else pd.NA
            false_positive = int((null > cutoff).sum()) if np.isfinite(cutoff) else pd.NA
            rows.append(dict(candidate=name, split=split, target=target, reference_budget=budget,
                             ordinary_works=len(expected_inventory[0]), scale_origin=scale_origin, seed=seed,
                             templates=templates, sessions_per_template=sessions, quantile=quantile,
                             threshold=cutoff, calibration_evaluated=templates * sessions,
                             calibration_returned=calibration_returned, evaluated=len(null),
                             null_returned=int(np.isfinite(null).sum()),
                             change_returned=int(np.isfinite(change).sum()),
                             false_positive=false_positive, detected=detected))
    result = pd.DataFrame(rows)
    for col in ("detected", "false_positive"):
        result[col] = result[col].astype("Int64")
    result["detection_rate"] = result.detected / result.evaluated
    result["false_positive_rate"] = result.false_positive / result.evaluated
    supported = result.null_returned.gt(0) & result.change_returned.gt(0)
    rates = result.detection_rate.where(supported).astype(float)
    result["rank"] = rates.groupby(result.split).rank(ascending=False, method="min").astype("Int64")
    return result
