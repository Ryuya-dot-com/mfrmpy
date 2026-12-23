"""Review prior predictions before fitting the same two-school comparison under three priors."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
import platform

import numpy as np
import pandas as pd

import mfrmpy as mf
from schools import measurement

HERE = Path(__file__).parent
PRIORS = {"baseline": 1., "narrow": .5, "wide": 2.}
TARGET = dict(difference=("R3", "R1"), group_difference=("B", "A"))
SEED = 20261223
PRIOR_DRAWS = 1000
DRAWS = {"baseline": 1000, "narrow": 1000, "wide": 3000}
SAMPLER = dict(chains=4, cores=1, tune=1000, target_accept=.92, nuts_sampler="pymc")


def design(rows):
    model = measurement().rater_model(rows, person="Person", score="Score", rater="Rater",
                                     group="School", units={"ability": ("School", "Person")})
    contrast = model.contrast(**TARGET)
    if contrast.report()["location_support"] != "observed":
        raise ValueError("The observed design does not locate this contrast. Review shared ratings first.")
    return model, contrast


def graph_for(model, contrast, sd):
    import pymc as pm

    with pm.Model() as graph:
        prior_sd = pm.Data("severity_sd", np.float64(sd))
        severity = pm.Normal("severity", 0, prior_sd, shape=len(model.raters))
        model.pymc_model(model=graph, severity=severity)
        pm.Deterministic("gap", contrast.evaluate(severity))
    return graph


def simulate(model, contrast, name, folder, stage, seeds):
    import pymc as pm

    with graph_for(model, contrast, PRIORS[name]):
        if stage == "prior":
            tree = pm.sample_prior_predictive(draws=PRIOR_DRAWS, random_seed=seeds[0])
            groups = ("prior", "prior_predictive", "constant_data", "observed_data")
        else:
            tree = pm.sample(random_seed=seeds[1], draws=DRAWS[name], progressbar=False, **SAMPLER)
            pm.sample_posterior_predictive(tree, var_names=["rating"], random_seed=seeds[2],
                                           extend_inferencedata=True, progressbar=False)
            groups = ("posterior", "sample_stats", "posterior_predictive")
            for key in ("constant_data", "observed_data"):
                if not tree[key].to_dataset().equals(load_group(folder, key)):
                    raise ValueError("The observed ratings or prior settings changed since the prior check.")
        for key in groups:
            # Separate labelled groups use SciPy's NetCDF writer without another storage dependency.
            ds = tree[key].to_dataset().drop_attrs()
            ds.to_netcdf(folder / f"{key}.nc", engine="scipy")


def load_group(folder, key):
    import xarray as xr
    return xr.load_dataset(folder / f"{key}.nc", engine="scipy")


def inventory(root, stage):
    # Retain the mapping of labelled groups to prior scales when reloading.
    groups = ["prior", "prior_predictive", "constant_data", "observed_data"]
    if stage == "fit":
        groups.extend(("posterior", "sample_stats", "posterior_predictive"))
    return {f"{name}/{key}.nc": sha256((root / name / f"{key}.nc").read_bytes()).hexdigest()
            for name in PRIORS for key in groups}


def save_inventory(root, stage):
    values = json.dumps(inventory(root, stage), indent=2, sort_keys=True)
    (root / f"{stage}.json").write_text(values+"\n", encoding="utf-8")


def check_inventory(root, stage):
    files = json.loads((root / f"{stage}.json").read_text(encoding="utf-8"))
    actual = inventory(root, stage)
    if files.keys() != actual.keys():
        raise ValueError("Incomplete draw inventory.")
    for path, expected in files.items():
        if actual[path] != expected:
            raise ValueError(f"Changed draws or scenario mismatch in {path}.")


def paired_rows(rows, model, contrast):
    # Predictive arrays index retained events. Pair by work and item, never by row adjacency.
    events = rows.iloc[model.row_position].reset_index(drop=True)
    events["event"] = np.arange(len(events))
    direct = events.loc[np.isin(model.row_position, contrast.direct_rows())]
    pairs = direct.pivot(index=["School", "Person", "Item"], columns="Rater", values="event")
    if (set(pairs.columns) != {"R1", "R3"} or pairs.isna().any().any()
            or set(pairs.index.get_level_values("School")) != {"A", "B"}):
        raise ValueError("Each school needs directly matched R1 and R3 scores for this check.")
    return pairs.astype(int)


def discrepancies(scores, levels, pairs):
    out = {f"Proportion scoring {s}": (scores == s).mean(axis=-1) for s in levels}
    for school in ("A", "B"):
        match = pairs.loc[school]
        gap = scores[..., match.R1] - scores[..., match.R3]
        out[f"{school} mean R1 minus R3 score"] = gap.mean(axis=-1)
        out[f"{school} share differing by at least 2"] = (np.abs(gap) >= 2).mean(axis=-1)
    out["B minus A matched score gap"] = out["B mean R1 minus R3 score"] - out["A mean R1 minus R3 score"]
    return out


def predictive_table(ds, model, pairs):
    levels = np.asarray(model.scores)
    observed = discrepancies(levels[model.y], levels, pairs)
    codes = ds["rating"].values
    if (codes.ndim != 3 or not codes.size or codes.shape[-1] != len(model.y) or codes.dtype.kind not in "iu"
            or codes.min() < 0 or codes.max() >= len(levels)):
        raise ValueError("Invalid predictive categories or rating count.")
    simulated = discrepancies(levels[codes], levels, pairs)
    records = []
    for stat, draws in simulated.items():
        low, mid, high = np.quantile(draws, [.025, .5, .975])
        records.append(dict(statistic=stat, observed=observed[stat], low95=low, median=mid, high95=high,
                            outside=not low <= observed[stat] <= high))
    return pd.DataFrame(records)


def settings():
    from importlib.metadata import version
    versions = {k: version(k) for k in ("pymc", "arviz-stats", "numpy", "pytensor", "xarray", "scipy")}
    return dict(mfrmpy=mf.__version__, python=platform.python_version(), versions=versions,
                ratings_sha256=sha256((HERE / "school_ratings.csv").read_bytes()).hexdigest(),
                target="(R3 - R1) in B minus (R3 - R1) in A", severity_sd=PRIORS,
                unit_sd=1., coefficient_sd=2., prior_draws=PRIOR_DRAWS, sampler=SAMPLER, draws=DRAWS,
                seeds={key: [SEED+10*i+j for j in range(3)] for i,key in enumerate(PRIORS)})


def run(stage, root):
    if stage not in {"prior", "fit", "replay"}:
        raise ValueError("Choose prior, fit or replay.")
    rows = pd.read_csv(HERE / "school_ratings.csv")
    model, contrast = design(rows)
    pairs = paired_rows(rows, model, contrast)
    print("Matched works and items per school", pairs.groupby(level="School").size().to_dict(), flush=True)
    print("Positive values mean a larger R3 minus R1 severity gap in school B.", flush=True)
    config = settings()
    manifest = root / "settings.json"
    if stage == "prior":
        root.mkdir(parents=True)
        manifest.write_text(json.dumps(config, indent=2)+"\n", encoding="utf-8")
    elif json.loads(manifest.read_text(encoding="utf-8")) != config:
        raise ValueError("Settings or package versions changed. Start a new prior check.")
    if stage == "fit":
        check_inventory(root, "prior")
        if not (root / "prior.csv").is_file():
            raise ValueError("Complete the prior check before fitting.")
        if any((root/name/f"{key}.nc").exists() for name in PRIORS
               for key in ("posterior", "sample_stats", "posterior_predictive")):
            raise FileExistsError("Use replay for completed draws or start a new prior directory.")
    if stage == "replay":
        check_inventory(root, "fit")
    checks, traces = [], {}
    for name in PRIORS:
        folder = root / name
        if stage == "prior":
            folder.mkdir()
        if stage != "replay":
            print(stage, name, flush=True)
            simulate(model, contrast, name, folder, stage, config["seeds"][name])
        if stage == "prior":
            ds = load_group(folder, "prior_predictive")
        else:
            import xarray as xr
            groups = ("posterior", "sample_stats", "constant_data", "observed_data", "posterior_predictive")
            trace = xr.DataTree.from_dict({key: load_group(folder, key) for key in groups})
            if trace.constant_data["severity_sd"].item() != PRIORS[name]:
                raise ValueError("Prior scale does not match the scenario.")
            if not np.array_equal(trace.observed_data["rating"].values, model.y):
                raise ValueError("Observed ratings changed.")
            contrast.report(trace)
            if (trace.posterior.sizes["chain"], trace.posterior.sizes["draw"]) != (SAMPLER["chains"], DRAWS[name]):
                raise ValueError("Unexpected chain or draw count.")
            gap = contrast.evaluate(trace.posterior["rater_severity"].values.transpose(2, 0, 1))
            np.testing.assert_allclose(trace.posterior["gap"].values, gap, atol=1e-12, rtol=0)
            traces[name] = trace
            ds = trace.posterior_predictive
        checks.append(predictive_table(ds, model, pairs).assign(scenario=name))
    checks = pd.concat(checks, ignore_index=True)
    if stage != "replay":
        checks.to_csv(root / ("prior.csv" if stage == "prior" else "posterior.csv"), index=False)
        save_inventory(root, stage)
    focus = checks.statistic.str.contains("mean R1|matched score gap") | checks.outside
    label = "Prior" if stage == "prior" else "Posterior"
    print(f"{label} predictions on the score scale. The table includes any flagged categories.")
    print(checks.loc[focus].round(3).to_string(index=False))
    if stage == "prior":
        print("Review all category proportions and matched differences in prior.csv before fitting.")
    if traces:
        return checks, report(rows, model, traces, root, stage)
    return checks, None


def diagnostics(trace):
    import arviz_stats as az

    post = trace.posterior.to_dataset()
    stats = trace.sample_stats.to_dataset()
    rhat = az.rhat(post, method="rank")
    bulk = az.ess(post, method="bulk")
    tail = az.ess(post, method="tail", prob=.05)
    energy = stats["energy"].transpose("chain", "draw").values
    bfmi = np.mean(np.diff(energy, axis=1)**2, axis=1) / np.var(energy, axis=1, ddof=1)
    d = dict(divergences=int(stats.diverging.sum()), depth_hits=int(stats.reached_max_treedepth.sum()),
             min_bfmi=bfmi.min(), max_rhat=max(float(v.max(skipna=False)) for v in rhat.data_vars.values()),
             min_bulk=min(float(v.min(skipna=False)) for v in bulk.data_vars.values()),
             min_tail=min(float(v.min(skipna=False)) for v in tail.data_vars.values()),
             gap_rhat=float(rhat.gap), gap_bulk=float(bulk.gap), gap_tail=float(tail.gap),
             gap_mcse=float(az.mcse(post[["gap"]], method="mean").gap))
    problems = []
    if (not all(np.isfinite(v).all() for ds in (post, rhat, bulk, tail) for v in ds.data_vars.values())
            or not np.isfinite(list(d.values())).all()):
        problems.append("nonfinite diagnostics")
    if d["divergences"]:
        problems.append("divergences")
    if d["max_rhat"] > 1.01:
        problems.append("R-hat above 1.01")
    if min(d["min_bulk"], d["min_tail"]) < 400:
        problems.append("ESS below 400")
    if d["min_bfmi"] < .3:
        problems.append("low BFMI")
    return d | {f"bfmi_chain_{i+1}": x for i, x in enumerate(bfmi)} | {"hold": ", ".join(problems)}


def report(rows, model, traces, root, stage):
    diag = pd.DataFrame([dict(scenario=name, **diagnostics(trace)) for name, trace in traces.items()])
    valid = {k: traces[k] for k in diag.loc[diag.hold.eq(""), "scenario"]}
    summary = mf.compare_assumptions(rows, dict.fromkeys(PRIORS, model), target="severity_difference",
                                     **TARGET, baseline="baseline", traces=valid)["summary"]
    table = summary.merge(diag, on="scenario", validate="one_to_one")
    table["severity_sd"] = table.scenario.map(PRIORS)
    base = table.loc[table.scenario.eq("baseline"), "gap_mcse"].item()
    table["change_mcse"] = np.where(table.scenario.eq("baseline"), 0., np.hypot(base, table.gap_mcse))
    table.loc[table.mean_change.isna(), "change_mcse"] = np.nan
    if stage != "replay":
        table.to_csv(root / "sensitivity.csv", index=False)
    print("Severity contrast in logits with equal-tailed 95% credible intervals. Changes use baseline SD 1.")
    print(table[["scenario", "severity_sd", "mean", "low95", "high95", "gap_mcse", "mean_change",
                 "change_mcse", "divergences", "depth_hits", "min_bfmi", "max_rhat", "min_bulk",
                 "min_tail", "hold"]].round(4).to_string(index=False))
    if len(valid) < len(PRIORS):
        raise SystemExit("Estimates withheld. Review diagnostics before interpreting the comparison.")
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prior", "fit", "replay"],
                        help="Create a prior check, fit after reviewing it, or read saved draws without sampling.")
    parser.add_argument("directory", type=Path, help="New results directory for prior, same directory for fit or replay.")
    args = parser.parse_args()
    run(args.stage, args.directory)

