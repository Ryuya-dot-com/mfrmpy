"""Compare retrospective presentation schedules for 100 speakers x three five-category tasks."""
import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, softmax

LAYOUTS = ("fixed", "rotated", "batch10", "mix20", "shuffle", "waves")
BRIDGES = {"bridge3_12": (3, 12), "bridge8_8": (8, 8),
           "bridge12_6": (12, 6), "bridge16_3": (16, 3)}
PANELS = ("none", "ends", "chain")
SCENARIOS = ("stable", "drift", "smooth", "adjacent", "recognition", "clip_sd", "mid_spike")
TARGETS = {"task_C_A": 1, "slot_3_1": 3, "middle_early": 4, "late_early": 5}
SEED = 20261204
CATS = np.arange(5)
STEPS = np.cumsum([0, -1.0, -0.35, 0.35, 1.0])


def schedule(layout, panel, template):
    rng = np.random.default_rng([SEED, template, 1])
    patterns = np.array(list(permutations(range(3))))
    orders = np.concatenate([patterns[rng.permutation(6)] for _ in range(17)])[:100]
    people = rng.permutation(100)
    if layout == "fixed":
        orders[:] = np.arange(3)
    stream = np.repeat(people, 3)
    if layout == "batch10":
        stream = np.concatenate([np.concatenate([rng.permutation(group) for _ in range(3)])
                                 for group in people.reshape(10, 10)])
    if layout == "shuffle":
        stream = rng.permutation(stream)
    if layout == "waves":
        stream = np.concatenate([rng.permutation(people) for _ in range(3)])
    if layout == "mix20":
        dispersed = np.arange(300) % 5 == 2
        stream[dispersed] = rng.permutation(np.repeat(people[:20], 3))
        stream[~dispersed] = np.repeat(people[20:], 3)
    if layout in BRIDGES:
        direct, side = BRIDGES[layout]
        # EEL and ELL connect the extremes. EEM/EMM and MML/MLL connect the middle.
        patterns = ([(0,0,2), (0,2,2)] * direct
                    + [(0,0,1), (0,1,1), (1,1,2), (1,2,2)] * side
                    + [(0,0,0), (2,2,2)] * (20-direct-side)
                    + [(1,1,1)] * (60-2*side))
        by_phase = [[], [], []]
        assert len(patterns) == len(people)
        for person, pattern in zip(people, patterns):
            for phase in pattern:
                by_phase[phase].append(person)
        assert [len(group) for group in by_phase] == [60, 180, 60]
        stream = np.concatenate([rng.permutation(group) for group in by_phase])

    # Reference clips are six distinct external voices, heard twice with no feedback.
    adds = {}
    if panel != "none":
        for j in range(6):
            early, middle, late = 8 + j * 8, 125 + j * 8, 248 + j * 8
            when = (early, late) if panel == "ends" else (
                (early, middle) if j < 3 else (middle, late))
            for repetition, index in enumerate(when):
                adds[index] = (100+j, j % 3, 0, repetition)
    rows = []
    counts = np.zeros(100, dtype=int)
    for i, person in enumerate(stream):
        phase = 0 if i < 60 else (2 if i >= 240 else 1)
        if i in adds:
            rows.append((*adds[i], phase, i))
        slot = counts[person]
        rows.append((person, orders[person, slot], slot, 0, phase, i))
        counts[person] += 1
    frame = pd.DataFrame(rows, columns=["person", "task", "slot", "replay", "phase", "ordinary_index"])
    frame["reference"] = frame.person.ge(100)
    frame["clip"] = frame.person*3 + frame.task
    frame["adjacent"] = frame.person.eq(frame.person.shift())
    assert np.all(counts == 3) and len(frame) == (300 if panel == "none" else 312)
    assert frame.loc[~frame.reference, "clip"].nunique() == 300
    return frame


def draws(template, n):
    rng = np.random.default_rng([SEED, template, 2])
    return (rng.normal(size=(n, 106)), rng.normal(size=(n, 318)),
            rng.random((n, 2, 318)))


def generate(frame, scenario, common):
    ability, interaction, uniforms = common
    person, task, slot, phase, clip, replay = (
        frame[name].to_numpy() for name in ("person", "task", "slot", "phase", "clip", "replay"))
    window = {"stable": (0., 0., 0.), "mid_spike": (0., .8, 0.)}.get(scenario, (0., .3, .6))
    severity = np.array([0., .25, .6])[task] + .15*slot + np.array(window)[phase]
    if scenario == "smooth":
        # The mean original indices in the three windows are 29.5, 149.5, 269.5.
        severity += (frame.ordinary_index.to_numpy()-29.5)*.6/240 - np.array(window)[phase]
    if scenario == "adjacent":
        severity -= .45 * frame.adjacent.to_numpy()
    if scenario == "recognition":
        severity -= .5 * replay
    eta = ability[:, person] - severity
    if scenario == "clip_sd":
        eta += .45 * interaction[:, clip]
    probs = softmax(eta[..., None] * CATS - STEPS, axis=2)
    scores = (uniforms[:, replay, clip, None] > probs.cumsum(axis=2)[..., :-1]).sum(axis=2)
    truths = dict(zip(TARGETS, (.6, .3, *window[1:])))
    return scores, truths


def pairs(frame):
    # Constant speaker ability cancels when conditioning on the two unordered scores.
    # The two presentations of each reference are the very same recording.
    levels = frame[["task", "slot", "phase"]].to_numpy()
    features = (levels[:, :, None] == np.array([1, 2])).reshape(len(frame), 6).astype(float)
    links = []
    for _, group in frame.groupby("person"):
        idx = group.index.to_list()
        links.extend((idx[i], idx[j]) for i in range(len(idx)) for j in range(i+1, len(idx)))
    left, right = np.array(links).T
    return left, right, features[right] - features[left]


def supported(gram):
    values, vec = np.linalg.eigh(gram)
    null = values < 1e-8
    # A coordinate contrast is estimable iff its projection onto the null space is zero.
    return (vec**2 @ null[..., None])[..., 0] < 1e-8


def estimate(design, scores, prior_sd=2.):
    left, right, x = design
    d = (scores[:, left] - scores[:, right]).astype(float)
    outer = (x[:, :, None] * x[:, None, :]).reshape(len(x), 36)
    gram = ((d != 0).astype(float) @ outer).reshape(-1, 6, 6)
    estimable = supported(gram)
    beta = np.zeros((len(d), 6))
    precision = 1 / prior_sd**2
    for _ in range(45):
        tail = expit(-d * (beta @ x.T))
        gradient = (d * tail) @ x - precision * beta
        weights = d**2 * tail * (1-tail)
        hessian = (weights @ outer).reshape(-1, 6, 6) + precision * np.eye(6)
        step = np.linalg.solve(hessian, gradient[..., None])[..., 0]
        beta += step / np.maximum(1., np.abs(step).max(axis=1, keepdims=True))
        if np.max(np.abs(step)) < 1e-8:
            break
    else:
        raise RuntimeError("Pairwise fit did not converge")
    return np.where(estimable, beta, np.nan)


def summarize(raw, templates, per_template):
    rows = []
    # Use independent templates and sessions for threshold calibration and evaluation.
    cal = np.repeat(np.arange(templates) % 2 == 0, per_template)
    for (layout, panel, prior, scenario, target), (truth, values) in raw.items():
        null_key = (layout, panel, prior, "stable", target)
        controls = raw[null_key][1][cal]
        controls = controls[np.isfinite(controls)]
        # One-sided positive change, calibrated only for the two time contrasts.
        threshold = (np.quantile(controls, .95) if len(controls) and target.endswith("early")
                     else np.nan)
        test = values[~cal]
        ok = np.isfinite(test)
        error = test[ok] - truth
        hits = int((test > threshold).sum()) if np.isfinite(threshold) else None
        rows.append(dict(layout=layout, panel=panel, prior_sd=prior, scenario=scenario, target=target,
                         truth=truth, evaluation=len(test), returned=int(ok.sum()),
                         bias=error.mean() if len(error) else np.nan,
                         rmse=np.sqrt(np.mean(error**2)) if len(error) else np.nan,
                         calibration_returned=len(controls), threshold=threshold, positive=hits,
                         positive_fraction=hits/len(test) if hits is not None else np.nan))
    return pd.DataFrame(rows)


def paired_rmse(raw, templates, per_template):
    """Paired RMSE difference vs random shuffling with the same panel and simulated clips."""
    rows = []
    for (layout, panel, prior, scenario, target), (truth, values) in raw.items():
        key = ("shuffle", panel, prior, scenario, target)
        if prior != 2 or key not in raw or layout == "shuffle":
            continue
        a, b = [z.reshape(templates, per_template)[1::2] - truth for z in (values, raw[key][1])]
        mask = np.isfinite(a) & np.isfinite(b)
        if not mask.any(axis=1).all() or len(a) < 2:
            continue
        def difference(i):
            return np.sqrt(np.mean(a[i][mask[i]]**2)) - np.sqrt(np.mean(b[i][mask[i]]**2))
        dropped = np.array([difference(np.arange(len(a)) != i) for i in range(len(a))])
        rows.append(dict(layout=layout, panel=panel, scenario=scenario, target=target,
                         paired=int(mask.sum()), rmse_minus_shuffle=difference(slice(None)),
                         template_jackknife_se=dropped.std(ddof=0)*np.sqrt(len(a)-1)))
    return pd.DataFrame(rows)


def experiment(templates, per_template, focused):
    accum, logistics = {}, []
    layouts = ("shuffle", "waves", *BRIDGES) if focused else LAYOUTS
    offset = 1000 if focused else 0
    for template in range(offset, offset + templates):
        common = draws(template, per_template)
        for layout in layouts:
            for panel in PANELS:
                frame = schedule(layout, panel, template)
                design = pairs(frame)
                direct = frame.groupby("clip").phase.agg(["min", "max"])
                person = frame.loc[~frame.reference].groupby("person").phase.agg(["min", "max"])
                spans = frame.loc[~frame.reference].reset_index().groupby("person")["index"].agg(["min","max"])
                ordinary = frame.loc[~frame.reference]
                burden = ordinary.groupby("person").phase.mean() * .3
                spike = ordinary.phase.eq(1).groupby(ordinary.person).mean() * .8
                logistics.append(dict(template=template, layout=layout, panel=panel, ratings=len(frame),
                                      direct_early_late=int(((direct["min"] == 0) & (direct["max"] == 2)).sum()),
                                      cross_early_late=int(((person["min"] == 0) & (person["max"] == 2)).sum()),
                                      adjacent_count=int(frame.adjacent.sum()),
                                      mean_speaker_span=(spans["max"]-spans["min"]).mean(),
                                      drift_exposure_sd=burden.std(ddof=0), spike_exposure_sd=spike.std(ddof=0)))
                for scenario in SCENARIOS:
                    scores, truths = generate(frame, scenario, common)
                    test_prior = layout in ("rotated","mix20","shuffle","bridge12_6","bridge16_3")
                    priors = (2., 4.) if test_prior and panel == "ends" and scenario in ("stable","drift") else (2.,)
                    for prior in priors:
                        beta = estimate(design, scores, prior)
                        for target, column in TARGETS.items():
                            key = (layout, panel, prior, scenario, target)
                            if key not in accum:
                                accum[key] = (truths[target], [])
                            accum[key][1].append(beta[:, column])
        print(f"template {template - offset + 1}/{templates}", flush=True)
    raw = {key: (truth, np.concatenate(parts)) for key, (truth, parts) in accum.items()}
    return summarize(raw, templates, per_template), pd.DataFrame(logistics), paired_rmse(raw, templates, per_template)


def api_frame(frame, scores):
    data = pd.DataFrame({
        "Speaker": "P" + frame.person.astype(str), "Recording": "V" + frame["clip"].astype(str),
        "Task": frame.task.map(dict(enumerate("ABC"))), "Exposure": (frame.slot+1).astype(str),
        "Window": frame.phase.map({0:"early", 1:"middle", 2:"late"}),
        "Rater": "R3", "Presentation": np.arange(1, len(frame)+1), "Score": scores+1,
        "Reference": frame.reference, "Replay": frame.replay, "PreviousSameVoice": frame.adjacent,
    })
    return data


def confirm_finalists(folder, templates, per_template):
    # Candidates chosen after exploration. Freeze the focused null thresholds before new data.
    previous = pd.read_csv(folder/"focused"/"summary.csv")
    cutoffs = previous.loc[previous.scenario.eq("stable") & previous.prior_sd.eq(2)].set_index(
        ["layout","panel","target"]).threshold
    choices = (("shuffle","ends"), ("bridge16_3","ends"), ("bridge16_3","chain"), ("bridge12_6","ends"))
    rows = []
    for template in range(3000, 3000+templates):
        common = draws(template, per_template)
        for layout, panel in choices:
            frame = schedule(layout, panel, template)
            design = pairs(frame)
            for scenario in ("stable", "drift", "mid_spike"):
                scores, truths = generate(frame, scenario, common)
                beta = estimate(design, scores)
                for target in ("middle_early","late_early"):
                    threshold = cutoffs.loc[(layout,panel,target)]
                    values = beta[:, TARGETS[target]]
                    rows.append(dict(template=template, layout=layout, panel=panel, scenario=scenario,
                                     target=target, threshold=threshold, sessions=len(values),
                                     returned=int(np.isfinite(values).sum()), positive=int((values>threshold).sum()),
                                     squared_error=np.nansum((values-truths[target])**2)))
    by_template = pd.DataFrame(rows)
    records = []
    for key, group in by_template.groupby(["layout","panel","scenario","target"]):
        n = group.sessions.sum()
        ok = group.returned.sum()
        hits = group.positive.sum()
        records.append(dict(zip(["layout","panel","scenario","target"],key),
                            threshold=group.threshold.iloc[0], sessions=n, returned=ok, positive=hits,
                            fraction=hits/n, template_se=(group.positive/group.sessions).sem(),
                            rmse=np.sqrt(group.squared_error.sum()/ok)))
    pd.DataFrame(records).to_csv(folder/"confirmation.csv", index=False, float_format="%.8f")
    frame = schedule("bridge16_3", "chain", 3000)
    api_frame(frame, np.zeros(len(frame), dtype=int)).drop(columns="Score").to_csv(
        folder/"balanced_schedule.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--templates", type=int, default=20)
    parser.add_argument("--per-template", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--focused", action="store_true", help="Compare cross-window allocations on fresh templates")
    parser.add_argument("--confirm-finalists", action="store_true", help="Use frozen thresholds in output/focused")
    args = parser.parse_args()
    if args.templates < 2 or args.templates % 2 or args.per_template < 1:
        parser.error("Use an even number of templates >=2 and a positive replication count")
    if args.confirm_finalists:
        confirm_finalists(args.output, args.templates, args.per_template)
        return
    stats, logistics, paired = experiment(args.templates, args.per_template, args.focused)
    args.output.mkdir(parents=True, exist_ok=True)
    stats.to_csv(args.output/"summary.csv", index=False, float_format="%.8f")
    logistics.to_csv(args.output/"layouts.csv", index=False)
    paired.to_csv(args.output/"paired.csv", index=False, float_format="%.8f")
    template = 1001 if args.focused else 1
    frame = schedule("bridge16_3" if args.focused else "shuffle", "ends", template)
    scores, _ = generate(frame, "drift", draws(template, args.per_template))
    api_frame(frame, scores[0]).to_csv(args.output/"example.csv", index=False)


if __name__ == "__main__":
    main()
