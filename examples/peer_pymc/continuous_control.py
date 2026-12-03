"""One synthetic continuous M4 reference fit using the priors in the published text."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt

from mignemi import CORR, MU_LOGVAR, SD, SEED, population_truth, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    count, per_student, delta = 108, 10, -7.19
    rng = np.random.default_rng(SEED+2)
    people = np.arange(count)
    performance, bias, logvar = rng.multivariate_normal(
        [0., 0., MU_LOGVAR], SD[:, None] * CORR * SD, count).T
    speaker = np.repeat(people, per_student)
    rater = np.concatenate([rng.choice(people[people != i], per_student, replace=False) for i in people])
    score = rng.normal(performance[speaker] + bias[rater] - delta, np.exp(logvar[rater]/2))
    with pm.Model():
        difficulty = pm.Normal("difficulty", 5.5, 5.)
        mu = pm.Normal("mu_logvar", 0., 5.)
        chol, corr, stds = pm.LKJCholeskyCov("chol", n=3, eta=1., sd_dist=pm.HalfCauchy.dist(5.))
        z = pm.Normal("person_z", shape=(count, 3))
        traits = z @ chol.T + pt.stack([0., 0., mu])
        pm.Normal("grade", mu=traits[speaker,0] + traits[rater,1] - difficulty,
                  sigma=pt.exp(traits[rater,2]/2), observed=score)
        for i, name in enumerate(["sd_theta", "sd_beta", "sd_logvar"]):
            pm.Deterministic(name, stds[i])
        for (i,j), name in zip([(0,1),(0,2),(1,2)], ["rho12","rho13","rho23"]):
            pm.Deterministic(name, corr[i,j])
        trace = pm.sample(draws=1000, tune=1000, chains=4, cores=1, target_accept=.94,
                          nuts_sampler="pymc", progressbar=False, random_seed=SEED+3)
    truth = dict(population_truth(), difficulty=delta)
    results, diag = summarize(trace, 1., truth, ["person_z", "chol"])
    args.output.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output/"parameters_continuous.csv", index=False)
    pd.DataFrame([dict(diag, draws=1000, tune=1000, chains=4, pymc=pm.__version__,
                       seed=SEED+2)]).to_csv(args.output/"diagnostics_continuous.csv", index=False)
    print(results.to_string(index=False), diag)


if __name__ == "__main__":
    main()
