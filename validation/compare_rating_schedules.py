"""Reproduce four published-parameter simulations and confirm rankings on new assignments."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from mfrmpy import compare_rating_schedules
from jin_eckes_schedule import (LAYOUTS, PANELS, draw_scores, fit_per_clock, paired_draws,
                                session_data)
from presentation_order_study import pairs, schedule

HERE = Path(__file__).parent
ORIGIN = "Early window, task A and first exposure at zero severity (logits)"
WINDOW_TARGETS = ("late-early", "middle-early")


def candidate(seed, *, layout, panel, budget):
    frame = schedule(layout, panel, seed)
    # Retain complete pairs first, alternating the two halves of the chain panel.
    order = np.array([100, 103, 101, 104, 102, 105])
    retain = ~frame.reference | frame.person.isin(order[:budget // 2])
    if budget % 2:
        retain |= frame.person.eq(order[budget // 2]) & frame.replay.eq(0)
    return frame.loc[retain].reset_index(drop=True)


def simulate(frame, target, rng, sessions, include_change, *, config, clock, dependence):
    study, published, empirical = (config[key] for key in
                                   ("study", "published_simulation", "essay_estimates"))
    common = paired_draws(rng, sessions, published, empirical)
    _, _, windows, location, uniforms = session_data(frame, common, published, empirical, study)
    phase = windows[clock]
    if dependence == "shared":
        uniforms = uniforms[..., :1]
    stable = (0., 0., 0.)
    null_location = location
    shifts = stable
    if target == "task-C-A":
        # C has A's difficulty under the null and its configured difficulty under change.
        delta = study["task_difficulties"][2] - study["task_difficulties"][0]
        null_location = location + delta * frame.task.eq(2).to_numpy()
        column = 1
    elif target == "late-early":
        shifts = study["late_change"]
        column = 5
    elif target == "middle-early":
        shifts = study["mid_change"]
        column = 4
    else:
        raise ValueError(f"Unsupported reference-study target {target}")
    outcomes = {"null": draw_scores(null_location, uniforms, stable, phase, published)}
    if include_change:
        outcomes["change"] = draw_scores(location, uniforms, shifts, phase, published)
    fits = fit_per_clock(pairs(frame), phase, outcomes, study["prior_sd"], columns=(column,))
    return {key: values[:, 0] for key, values in fits.items()}


def run_case(case, *, templates, sessions):
    target, budget, clock, dependence, variance_multiplier = case
    config = json.loads((HERE / "jin_eckes_schedule.json").read_text(encoding="utf-8"))
    study, empirical = config["study"], config["essay_estimates"]
    # Hold expected seconds (and absolute time boundaries) fixed as dispersion changes.
    variance = empirical["log_time_residual_variance"]
    empirical["rater_speed"] += (variance_multiplier - 1) * variance / 2
    empirical["log_time_residual_variance"] *= variance_multiplier
    factories = {f"{layout}/{panel}": partial(candidate, layout=layout, panel=panel, budget=budget)
                 for layout, panel in product(LAYOUTS, PANELS)}
    result = compare_rating_schedules(
        factories, target=target, reference_budget=budget,
        simulate=partial(simulate, config=config, clock=clock, dependence=dependence),
        scale_origin=ORIGIN, seed=study["seed"], templates=templates, sessions_per_template=sessions,
        quantile=study["one_sided_null_quantile"], unit="person", work="clip", task="task",
        reference="reference")
    effect = {"task-C-A": study["task_difficulties"][2] - study["task_difficulties"][0],
              "late-early": study["late_change"][2] - study["late_change"][0],
              "middle-early": study["mid_change"][1] - study["mid_change"][0]}
    return result.assign(clock=clock, criterion_draws=dependence, time_variance_multiplier=variance_multiplier,
                         null_difference=0., change_difference=effect[target])


def check_reference(results):
    original = pd.read_csv(HERE / "jin_eckes_results" / "comparison.csv")
    original["candidate"] = original.layout + "/" + original.panel
    selection = results.query("split == 'selection' and reference_budget == 12 and time_variance_multiplier == 1")
    keys = ["candidate", "clock", "criterion_draws", "target"]
    for target, scenario in zip(WINDOW_TARGETS, ("sustained", "middle_only")):
        rows = selection[selection.target.eq(target)].set_index(keys).sort_index()
        for name, positive, returned in [(scenario, "detected", "change_returned"),
                                         ("stable", "false_positive", "null_returned")]:
            ref = original[original.target.eq(target) & original.scenario.eq(name)].set_index(keys).sort_index()
            pd.testing.assert_index_equal(rows.index, ref.index)
            for new, old in [(positive, "positive"), (returned, "returned"), ("evaluated", "evaluated"),
                             ("calibration_returned", "calibration_returned")]:
                np.testing.assert_array_equal(rows[new].to_numpy(), ref[old].to_numpy())
            np.testing.assert_allclose(rows.threshold, ref.threshold, rtol=0, atol=1e-8)


def plot_comparison(path, target=None):
    import matplotlib.pyplot as plt

    results = pd.read_csv(path / "comparison.csv")
    if target is None:
        rows = results.query("split == 'confirmation' and reference_budget == 12 and "
                             "clock == 'active_time' and criterion_draws == 'independent' "
                             "and time_variance_multiplier == 1")
        group, levels, legend = "target", WINDOW_TARGETS, ("Late shift", "Middle shift")
        xlabel, filename = "Detection rate on held-out allocations (%)", "confirmation.png"
    else:
        rows = results[results.target.eq(target)]
        group, levels, legend = "split", ("selection", "confirmation"), ("Selection", "Confirmation")
        xlabel, filename = "Detection rate (%)", "comparison.png"
    order = [f"{layout}/{panel}" for layout, panel in product(LAYOUTS, PANELS)]
    labels = ["Dispersed / ends", "Dispersed / chain", "32 spanning / ends", "32 spanning / chain"]
    fig, ax = plt.subplots(figsize=(6.3, 2.7), layout="constrained")
    for level, label, marker in zip(levels, legend, ["o", "^"]):
        data = rows[rows[group].eq(level)].set_index("candidate").loc[order]
        points = ax.scatter(100 * data.detection_rate, range(4), marker=marker, label=label)
        np.testing.assert_allclose(points.get_offsets()[:, 0], 100 * data.detected / data.evaluated)
    ax.set(yticks=range(4), yticklabels=labels, xlabel=xlabel)
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1), ncol=2)
    fig.savefig(path / filename, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--target", choices=(*WINDOW_TARGETS, "task-C-A"))
    parser.add_argument("--reference-budget", type=int, choices=range(13), metavar="0..12")
    parser.add_argument("--clock", choices=("count", "active_time"))
    parser.add_argument("--criterion-draws", choices=("independent", "shared"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cases = list(product(WINDOW_TARGETS, (12,), ("active_time", "count"), ("independent", "shared"), (1,)))
    cases.extend((target, 12, "active_time", "independent", 2) for target in WINDOW_TARGETS)
    cases.append(("task-C-A", 6, "count", "independent", 1))
    if args.target:
        budget = 12 if args.reference_budget is None else args.reference_budget
        clock, dependence = args.clock or "active_time", args.criterion_draws or "independent"
        cases = [(args.target, budget, clock, dependence, 1)]
        default_output = HERE / f"comparison_{args.target}_{budget}_{clock}_{dependence}"
    else:
        if any(value is not None for value in (args.reference_budget, args.clock, args.criterion_draws)):
            parser.error("Specify --target for a custom comparison")
        default_output = HERE / "schedule_comparison_results"
    output = args.output or default_output
    config = json.loads((HERE / "jin_eckes_schedule.json").read_text(encoding="utf-8"))["study"]
    run = partial(run_case, templates=config["templates_per_split"], sessions=config["sessions_per_template"])
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        results = pd.concat(executor.map(run, cases), ignore_index=True)
    if not args.target:
        check_reference(results)
    output.mkdir(exist_ok=True, parents=True)
    results.to_csv(output / "comparison.csv", index=False, float_format="%.12g")
    plot_comparison(output, args.target)
    print(f"Wrote {len(results)} rows to {output}")


if __name__ == "__main__":
    main()
