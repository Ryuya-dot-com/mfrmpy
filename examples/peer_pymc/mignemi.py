"""Single-assessment ordinal peer ratings, using the published Table 4 as a scenario."""
import argparse
from itertools import permutations
from pathlib import Path

import arviz_stats as azs
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from scipy.special import softmax

from peer_design import ITEMS, STEPS, measurement, peer_model


# Mignemi et al. (2025), Table 4, interpreted on the log-variance scale of §2.5.
SD = np.array([0.54, 0.53, 0.15])
CORR = np.array([[1, -.06, .29], [-.06, 1, -.52], [.29, -.52, 1]])
MU_LOGVAR = .10
# Classroom choices. Fixing the steps anchors the scale when phi varies by rater.
SCRIPT_SD = .5
SEED = 20261203


def classroom():
    groups = "ABCDEFGH"
    people = [f"{g}{n}" for g in groups for n in range(1, 6)]
    panels = [[groups[(j+k) % 8] + str(k+1) for k in range(5)] for j in range(8)]
    rng = np.random.default_rng(SEED)
    traits = rng.multivariate_normal([0, 0, MU_LOGVAR], SD[:, None]*CORR*SD, len(people))
    scripts = dict(zip(groups, rng.normal(0, SCRIPT_SD, len(groups))))
    records, reference = [], []
    for panel_id, panel in enumerate(panels):
        for speaker, rater in permutations(panel, 2):
            theta = traits[people.index(speaker), 0]
            _, bias, logvar = traits[people.index(rater)]
            for c, item in enumerate(ITEMS):
                level = scripts[speaker[0]] if item == "Content" else theta
                adjacent = (level + bias - STEPS[c]) / np.exp(logvar / 2)
                p = softmax(np.r_[0, np.cumsum(adjacent)])
                score = rng.choice(np.arange(1, 6), p=p)
                records.append((panel_id+1, speaker, rater, speaker[0], speaker, item, score))
                reference.append(p)
    rows = pd.DataFrame(records, columns=["Panel", "Speaker", "Rater", "Script", "Performance",
                                          "Item", "Score"])
    return rows, pd.DataFrame(traits, index=people, columns=["theta", "beta", "logvar"]), scripts, np.array(reference)


def check_likelihood(model, rows, people, scripts, reference, *, vary_content=False):
    design = measurement()  # Independent, two-dimensional probability calculation.
    traits = people.loc[list(model.unit_levels["performance"])].to_numpy()
    script = np.array([scripts[name] for name in model.unit_levels["script"]])
    errors = []
    cases = [(1., None), (0., None)]
    if vary_content:
        # Known offsets on the exported performance axis, verified against labels below.
        cases.append((1., np.linspace(-.8, .8, len(model.unit_levels["content_deviation"]))))
    for scale, offsets in cases:
        fixed = traits.copy()
        fixed[:, 2] *= scale
        effects = {"script": script, "performance": fixed[:, 0]}
        if vary_content:
            effects["content_deviation"] = (np.zeros(len(model.unit_levels["content_deviation"]))
                                            if offsets is None else offsets)
        logits = model.pymc_logits(effects=effects, severity=-fixed[:, 1], log_scale=fixed[:, 2]/2)
        by_performance = {} if offsets is None else dict(zip(model.unit_levels["content_deviation"], offsets))
        dist = pm.Categorical.dist(logit_p=logits)
        p = pt.special.softmax(logits, axis=-1).eval()
        logp = pm.logp(dist, model.y).eval()
        native = []
        for row in rows.itertuples():
            theta = people.at[row.Speaker, "theta"]
            beta, logvar = people.loc[row.Rater, ["beta", "logvar"]]
            phi = np.exp(scale * logvar / 2)
            content = scripts[row.Script] + by_performance.get(row.Performance, 0.)
            probs = design.probabilities(
                theta={"script": (content+beta)/phi, "performance": (theta+beta)/phi},
                coefficients=dict(zip(design.parameters, STEPS.ravel()/phi)))
            native.append(probs.loc[(row.Item,), :].to_numpy().ravel())
        native = np.asarray(native)
        np.testing.assert_allclose(p, native, atol=1e-12, rtol=0)
        if scale and offsets is None:
            np.testing.assert_allclose(p, reference, atol=1e-12, rtol=0)
        logerr = np.max(abs(logp - np.log(native[np.arange(len(rows)), model.y])))
        assert logerr < 1e-12
        errors.append(dict(logvar_multiplier=scale, probability_error=np.max(abs(p-native)),
                           observed_logp_error=logerr))
        if vary_content:
            errors[-1]["vary_content"] = offsets is not None
    return pd.DataFrame(errors)


def fit(model, eta, draws, tune, content_sd_prior=0.):
    actors = model.unit_levels["performance"]
    with pm.Model() as graph:
        chol, corr, stds = pm.LKJCholeskyCov("chol", n=3, eta=eta, sd_dist=pm.HalfNormal.dist(1.))
        mu = pm.Normal("mu_logvar", 0., 1.)
        z = pm.Normal("person_z", shape=(len(actors), 3))
        traits = z @ chol.T + pt.stack([0., 0., mu])
        script_sd = pm.HalfNormal("script_sd", 1.)
        script_z = pm.Normal("script_z", shape=len(model.unit_levels["script"]))
        effects = {"script": script_z * script_sd, "performance": traits[:, 0]}
        if content_sd_prior:
            content_sd = pm.HalfNormal("content_sd", content_sd_prior)
            content_z = pm.Normal("content_z", shape=len(model.unit_levels["content_deviation"]))
            effects["content_deviation"] = content_sd * content_z
        model.pymc_model(model=graph, effects=effects, severity=-traits[:, 1], log_scale=traits[:, 2]/2)
        for i, name in enumerate(["sd_theta", "sd_beta", "sd_logvar"]):
            pm.Deterministic(name, stds[i])
        for (i,j), name in zip([(0,1),(0,2),(1,2)], ["rho12","rho13","rho23"]):
            pm.Deterministic(name, corr[i,j])
        for actor in ["B2", "A2"]:
            pm.Deterministic(f"severity_{actor}_minus_A1",
                             model.contrast((actor, "A1")).evaluate(-traits[:, 1]))
        return pm.sample(draws=draws, tune=tune, chains=4, cores=1, random_seed=SEED+1,
                         target_accept=.94, nuts_sampler="pymc", progressbar=False)


def population_truth():
    return dict(mu_logvar=MU_LOGVAR, sd_theta=SD[0], sd_beta=SD[1], sd_logvar=SD[2],
                rho12=CORR[0,1], rho13=CORR[0,2], rho23=CORR[1,2])


def summarize(trace, eta, truth, latent_names):
    checked = list(truth) + latent_names
    post = trace.posterior.to_dataset()[checked]
    rhat = azs.rhat(post)
    bulk = azs.ess(post)
    tail = azs.ess(post, method="tail", prob=.05)
    results = []
    for name, value in truth.items():
        samples = post[name].values
        low, high = np.quantile(samples, [.025, .975])
        results.append(dict(lkj_eta=eta, parameter=name, generating=value, mean=samples.mean(),
                            low95=low, high95=high, rhat=float(rhat[name]),
                            ess_bulk=float(bulk[name]), ess_tail=float(tail[name])))
    diag = dict(lkj_eta=eta, divergences=int(trace.sample_stats["diverging"].sum()),
                max_rhat=max(float(x.max()) for x in rhat.data_vars.values()),
                min_ess_bulk=min(float(x.min()) for x in bulk.data_vars.values()),
                min_ess_tail=min(float(x.min()) for x in tail.data_vars.values()))
    return pd.DataFrame(results), diag


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eta", type=float, nargs="+", default=[1., 4.])
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--tune", type=int, default=1000)
    parser.add_argument("--content-sd-prior", type=float, default=0.,
                        help="Half-normal scale for within-script performance SD; zero fixes it at zero.")
    args = parser.parse_args()
    if not np.isfinite(args.content_sd_prior) or args.content_sd_prior < 0:
        parser.error("--content-sd-prior must be finite and nonnegative")
    args.output.mkdir(parents=True, exist_ok=True)
    rows, people, scripts, reference = classroom()
    model = peer_model(rows, vary_content=bool(args.content_sd_prior))
    rows.to_csv(args.output/"ratings.csv", index=False)
    likelihood_file = "likelihood_content.csv" if args.content_sd_prior else "likelihood.csv"
    check_likelihood(model, rows, people, scripts, reference,
                     vary_content=bool(args.content_sd_prior)).to_csv(args.output/likelihood_file, index=False)
    truth = dict(population_truth(), script_sd=SCRIPT_SD)
    latent_names = ["person_z", "script_z", "chol"]
    suffix = ""
    if args.content_sd_prior:
        truth["content_sd"] = 0.  # The ratings were generated with one content level per script.
        latent_names.append("content_z")
        suffix = f"_content{args.content_sd_prior}"
    for actor in ["B2", "A2"]:
        truth[f"severity_{actor}_minus_A1"] = people.at["A1","beta"] - people.at[actor,"beta"]
    for eta in args.eta:
        trace = fit(model, eta, args.draws, args.tune, args.content_sd_prior)
        contrasts = [model.contrast((actor, "A1")).report(trace) for actor in ["A2", "B2"]]
        pd.DataFrame(contrasts).to_csv(args.output/f"contrasts_eta{eta:g}{suffix}.csv", index=False)
        results, diag = summarize(trace, eta, truth, latent_names)
        results.to_csv(args.output/f"parameters_eta{eta:g}{suffix}.csv", index=False)
        pd.DataFrame([dict(diag, draws=args.draws, tune=args.tune, chains=4,
                           pymc=pm.__version__, seed=SEED)]).to_csv(args.output/f"diagnostics_eta{eta:g}{suffix}.csv", index=False)
        print(results.to_string(index=False), diag, flush=True)


if __name__ == "__main__":
    main()
