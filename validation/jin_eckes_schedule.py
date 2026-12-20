"""Reference simulation for rating three criteria during one presentation of a work."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

import mfrmpy
import scipy
from mfrmpy import check_rating_schedule
from presentation_order_study import SEED as SCHEDULE_SEED
from presentation_order_study import estimate, pairs, schedule


HERE = Path(__file__).parent
LAYOUTS = ("shuffle", "bridge16_3")
PANELS = ("ends", "chain")
TARGETS = ("middle-early", "late-early")


def probabilities(location, criterion, thresholds):
    # Eq. 5 with centrality fixed to 1. The adjacent log odds accumulate over steps.
    step_sum = np.r_[0., np.cumsum(thresholds)]
    logits = (location[..., None] - criterion)[..., None] * np.arange(len(step_sum)) - step_sum
    return softmax(logits, axis=-1)


def benchmarks(published, empirical):
    speed = empirical["rater_speed"]
    variance = empirical["log_time_residual_variance"]
    expected = np.exp(-speed + variance / 2)
    rng = np.random.default_rng(20261203)
    simulated = rng.lognormal(-speed, np.sqrt(variance), 100_000).mean()
    if abs(simulated / expected - 1) > .01:
        raise AssertionError("Conditional time mean disagrees with the lognormal expectation")
    steps = published["step_thresholds"]
    probabilities_at_origin = probabilities(np.array([0., -.6]), np.array([0.]), steps)[:, 0]
    means = probabilities_at_origin @ np.arange(1, len(steps) + 2)
    return dict(conditional_time_mean_seconds=float(expected), sampled_time_mean_seconds=float(simulated),
                score_at_origin=float(means[0]), score_at_severity_plus_0_6=float(means[1]))


def paired_draws(rng, n, published, empirical):
    # Same IDs, repeats, timing noise and category uniforms under every candidate.
    latent = rng.multivariate_normal([0., 0.], published["ability_intensity_covariance"], size=(n, 106))
    errors = rng.normal(0., np.sqrt(empirical["log_time_residual_variance"]), size=(n, 2, 318))
    uniforms = rng.random((n, 2, 318, len(published["criterion_difficulties"])))
    return latent, errors, uniforms


def active_time_boundaries(cuts, published, empirical):
    # Absolute active-time cutoffs fixed before the session using the population mean.
    expected_duration = np.exp(-empirical["rater_speed"] + .5 * (
        published["ability_intensity_covariance"][1][1] + empirical["log_time_residual_variance"]))
    return np.asarray(cuts) * expected_duration


def session_data(frame, common, published, empirical, study):
    latent, errors, uniforms = common
    unit, work, task, exposure, repeat = (frame[k].to_numpy() for k in
                                          ("person", "clip", "task", "slot", "replay"))
    seconds = np.exp(latent[:, unit, 1] - empirical["rater_speed"] + errors[:, repeat, work])
    start = np.cumsum(seconds, axis=1) - seconds
    cuts = np.asarray(study["completed_count_boundaries"])
    if cuts.shape != (2,) or not 0 < cuts[0] < cuts[1] < len(frame):
        raise ValueError("Two increasing completed-presentation cutoffs are required")
    phases = {
        "count": np.broadcast_to(np.searchsorted(cuts, np.arange(len(frame)), side="right"), seconds.shape),
        "active_time": np.searchsorted(active_time_boundaries(cuts, published, empirical), start, side="right"),
    }
    location = (latent[:, unit, 0] - np.asarray(study["task_difficulties"])[task]
                - study["exposure_step"] * exposure)
    return seconds, start, phases, location, uniforms[:, repeat, work, :]


def draw_scores(location, uniform, shifts, phase, published):
    prob = probabilities(location - np.asarray(shifts)[phase],
                         np.asarray(published["criterion_difficulties"]), published["step_thresholds"])
    return (uniform[..., None] > prob.cumsum(axis=-1)[..., :-1]).sum(axis=-1) + 1


def fit_per_clock(base_pairs, phase, outcomes, prior_sd, columns=(4, 5)):
    # Only pair ratings from the same unit AND criterion. A whole session is a replication.
    left, right, features = base_pairs
    sessions, presentations, criteria = next(iter(outcomes.values())).shape
    indices_left = (left[:, None] * criteria + np.arange(criteria)).ravel()
    indices_right = (right[:, None] * criteria + np.arange(criteria)).ravel()
    values = {name: np.empty((sessions, len(columns))) for name in outcomes}
    unique_phases, labels = np.unique(phase, axis=0, return_inverse=True)
    for i, windows in enumerate(unique_phases):
        take = np.flatnonzero(labels == i)
        indicators = (windows[:, None] == [1, 2]).astype(float)
        x = np.column_stack([features[:, :4], indicators[right] - indicators[left]])
        design = (indices_left, indices_right, np.repeat(x, criteria, axis=0))
        block = np.concatenate([scores[take].reshape(len(take), presentations * criteria)
                                for scores in outcomes.values()])
        estimates = estimate(design, block, prior_sd)[:, columns]
        for name, part in zip(outcomes, np.split(estimates, len(outcomes))):
            values[name][take] = part
    return values


def analyze_conditions(base, windows, location, uniform, conditions, published, study):
    for dependence in study["criterion_draws"]:
        if dependence == "independent":
            draws = uniform
        elif dependence == "shared":
            draws = uniform[..., :1]
        else:
            raise ValueError(f"Unknown criterion_draws: {dependence}")
        stable = draw_scores(location, draws, conditions["stable"], windows["count"], published)
        for clock, phase in windows.items():
            outcomes = {"stable": stable}
            for name, shifts in conditions.items():
                if name != "stable":
                    outcomes[name] = draw_scores(location, draws, shifts, phase, published)
            estimates = fit_per_clock(base, phase, outcomes, study["prior_sd"])
            for name, values in estimates.items():
                yield dependence, clock, name, values, outcomes[name]


def example_log(frame, windows, seconds, start, scores):
    phase_names = np.array(["early", "middle", "late"])
    log = pd.DataFrame(dict(Unit=frame.person, Work=frame["clip"], Task=frame.task,
                            Presentation=np.arange(1, len(frame) + 1), Exposure=frame.slot + 1,
                            Reference=frame.reference, Repeat=frame.replay,
                            Window=phase_names[windows["count"][0]],
                            ActiveWindow=phase_names[windows["active_time"][0]],
                            StartSeconds=start[0], DurationSeconds=seconds[0]))
    for index, column in enumerate(scores[0].T, start=1):
        log[f"Criterion{index}"] = column
    return log


def summarize(raw, quantile):
    rows = []
    template_rates_by_case = {}
    dimensions = ("layout", "panel", "clock", "criterion_draws", "target")
    for keys, block in raw.groupby(list(dimensions), sort=False):
        calibration = block.loc[block.split.eq("calibration"), "estimate"].dropna()
        if calibration.empty:
            raise ValueError(f"No usable calibration estimates for {keys}")
        cutoff = calibration.quantile(quantile)
        evaluation = block[block.split.eq("evaluation")]
        for scenario, group in evaluation.groupby("scenario", sort=False):
            error = group.estimate - group.truth
            positive = group.estimate.gt(cutoff)
            template_rates = positive.groupby(group.template).mean()
            template_rates_by_case[(*keys, scenario)] = template_rates
            rows.append(dict(zip(dimensions, keys),
                             scenario=scenario, truth=group.truth.iloc[0], threshold=cutoff,
                             calibration_returned=len(calibration), evaluated=len(group),
                             returned=int(error.count()), positive=int(positive.sum()),
                             rate=positive.mean(), rate_mcse=template_rates.sem(), bias=error.mean(),
                             rmse=np.sqrt(np.square(error).mean())))
    for row in rows:
        layout, panel, clock, dependence, target = (row[k] for k in dimensions)
        case = (clock, dependence, target, row["scenario"])
        difference = (template_rates_by_case[(layout, panel, *case)]
                      - template_rates_by_case[("shuffle", "ends", *case)])
        row["rate_minus_shuffle_ends"] = difference.mean()
        row["paired_mcse_vs_shuffle_ends"] = difference.sem()
    return pd.DataFrame(rows)


def run(config):
    published, empirical, study = (config[k] for k in ("published_simulation", "essay_estimates", "study"))
    bench = benchmarks(published, empirical)
    records = []
    sample = None
    n = study["sessions_per_template"]
    templates = study["templates_per_split"]
    if n < 1 or templates < 2:
        raise ValueError("Use at least one session per template and two templates per split")
    for split_id, split in enumerate(("calibration", "evaluation")):
        conditions = {"stable": [0., 0., 0.]}
        if split == "evaluation":
            conditions.update(sustained=study["late_change"], middle_only=study["mid_change"])
        for template in range(templates):
            sequence = np.random.SeedSequence([study["seed"], split_id, template])
            layout_seed, draws_seed = sequence.spawn(2)
            layout_id = int(layout_seed.generate_state(1)[0])
            common = paired_draws(np.random.default_rng(draws_seed), n, published, empirical)
            for layout, panel in product(LAYOUTS, PANELS):
                frame = schedule(layout, panel, layout_id)
                seconds, start, windows, location, uniform = session_data(frame, common, published, empirical, study)
                base = pairs(frame)
                for dependence, clock, name, estimates, scores in analyze_conditions(
                        base, windows, location, uniform, conditions, published, study):
                    shifts = conditions[name]
                    for j, target in enumerate(TARGETS):
                        records.append(pd.DataFrame(dict(layout=layout, panel=panel, clock=clock,
                            criterion_draws=dependence, split=split, template=template, scenario=name,
                            target=target, truth=shifts[j + 1] - shifts[0], estimate=estimates[:, j])))
                    if (sample is None and split == "evaluation" and layout == "bridge16_3"
                            and panel == "chain" and clock == "active_time" and name == "sustained"):
                        sample = example_log(frame, windows, seconds, start, scores)
                        bench["example_pairwise_late_early"] = float(estimates[0, 1])
    for column in ("Window", "ActiveWindow"):
        audit = check_rating_schedule(sample, window=column)["planned"]
        targets = [c for c in audit["contrasts"] if c["unit"] == "unit" and c["factor"] == "window"]
        if len(targets) != 3 or not all(c["estimable"] for c in targets):
            raise ValueError(f"Example has an unsupported window contrast for {column}")
    return summarize(pd.concat(records, ignore_index=True), study["one_sided_null_quantile"]), sample, bench


def fit_example(sample, rating_max):
    columns = [c for c in sample if c.startswith("Criterion")]
    scores = sample.melt(id_vars=["Unit", "Task", "Exposure", "ActiveWindow"], value_vars=columns,
                         var_name="Criterion", value_name="Score")
    model = mfrmpy.fit(scores, outputs="standard", person="Unit", facets=["Task", "Exposure", "Criterion", "ActiveWindow"],
                           score="Score", rating_min=1, rating_max=rating_max, model="RSM", method="MML",
                           noncenter_facet="ActiveWindow", quad_points=61, reltol=1e-12,
                           interval_requests=[dict(facet="ActiveWindow", difference=["late", "early"])])
    table = next(d for title, d, _ in model.tables() if title == "Specified intervals: ActiveWindow")
    return table.iloc[-1][["Target", "Estimate", "Use", "Interval"]].to_dict()


def plot_comparison(output, dependence):
    import matplotlib.pyplot as plt

    results = pd.read_csv(output / "comparison.csv")
    selected = results[results.clock.eq("active_time") & results.criterion_draws.eq(dependence)]
    order = list(product(LAYOUTS, PANELS))
    labels = ["Dispersed / ends", "Dispersed / chain", "32 spanning / ends", "32 spanning / chain"]
    fig, ax = plt.subplots(figsize=(6.3, 2.7), layout="constrained")
    lower = 100.
    for scenario, target, marker, color, name in [
        ("sustained", "late-early", "o", "#285582", "Late shift"),
        ("middle_only", "middle-early", "^", "#ad522d", "Middle shift"),
    ]:
        rates = selected[selected.scenario.eq(scenario) & selected.target.eq(target)].set_index(["layout", "panel"])
        x = rates["rate"].reindex(order).to_numpy() * 100
        if np.isnan(x).any():
            raise ValueError("Incomplete plot data")
        lower = min(lower, x.min())
        ax.scatter(x, range(len(order)), marker=marker, color=color, label=name)
    ax.set(yticks=range(len(order)), yticklabels=labels, xlabel="Detection rate (%)", xlim=(max(0, 5 * np.floor(lower / 5) - 5), 102))
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1), ncol=2)
    fig.savefig(output / "comparison.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "jin_eckes_schedule.json")
    parser.add_argument("--output", type=Path, default=HERE / "jin_eckes_results")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    summary, sample, bench = run(config)
    args.output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output / "comparison.csv", index=False, float_format="%.9g")
    sample.to_csv(args.output / "example.csv", index=False, float_format="%.12g")
    record = dict(config=config, schedule_generator_seed=SCHEDULE_SEED, checks=bench,
                  example_mml=fit_example(sample, len(config["published_simulation"]["step_thresholds"]) + 1),
                  versions=dict(mfrmpy=mfrmpy.__version__, numpy=np.__version__,
                                pandas=pd.__version__, scipy=scipy.__version__),
                  example=dict(layout="bridge16_3", panel="chain", clock="active_time",
                               scenario="sustained", criterion_draws=config["study"]["criterion_draws"][0]))
    (args.output / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    plot_comparison(args.output, config["study"]["criterion_draws"][0])
    print(summary.query("(scenario == 'sustained' and target == 'late-early') or "
                        "(scenario == 'middle_only' and target == 'middle-early')")[
                            ["layout", "panel", "clock", "criterion_draws", "scenario", "positive", "evaluated", "rmse"]
                        ].to_string(index=False))


if __name__ == "__main__":
    main()
