"""One fixed dimension. Use every recorded mark in the complete synthetic scenario."""
from pathlib import Path

import arviz_stats as az
import numpy as np
import pandas as pd
import pymc as pm
from mfrmpy import RatingDesign
from _report import show

items = ["I1", "I2", "I3", "I4"]
q = pd.DataFrame({"ability": np.ones(4)}, index=pd.Index(items, name="Item"))
a = pd.DataFrame(index=pd.MultiIndex.from_product([items, range(1, 6)], names=["Item", "Score"]))
score = a.index.get_level_values("Score")
for step in range(2, 6):
    a[f"step_{step}"] = -(score >= step).astype(int)
for item in items[1:]:
    a[item] = -(score - 1) * (a.index.get_level_values("Item") == item)
design = RatingDesign(q_matrix=q, a_matrix=a)
ratings = pd.read_csv(Path(__file__).with_name("school_ratings.csv")).drop(columns="retained")
model = design.rater_model(ratings, person="Person", score="Score", rater="Rater", group="School",
                           units={"ability": ("School", "Person")})
pair = ("R3", "R1")
for anchors in ([], ["R1"]):
    scale = model.group_scale(reference="A", invariant_raters=anchors)
    audit = scale.report("B", difference=pair)
    show("Assumed invariant readers", str(anchors), audit)
if audit.iloc[0].support != "linked" or audit.iloc[-1].support != "observed":
    raise SystemExit("Review the location link and observed comparison before sampling.")
show("R1 invariance is assumed. A local check cannot certify global ordering. "
     "Read support separately for each target. The variance ratio uses a median because its posterior mean is undefined.")
with scale.pymc_model():
    trace = pm.sample(chains=4, cores=1, draws=1500, tune=1200, target_accept=.92,
                      random_seed=20261203, nuts_sampler="pymc", progressbar=False)
stats = trace.sample_stats
post = trace.posterior.to_dataset()
# Include the reported contrasts and log variance ratio in the chain checks.
mu, sd = post.population_mean, post.population_sd
post["mean_gap"] = mu.sel(population_group="B", drop=True) - mu.sel(population_group="A", drop=True)
post["log_ratio"] = 2 * (np.log(sd.sel(population_group="B", drop=True))
                         - np.log(sd.sel(population_group="A", drop=True)))
contrast = model.contrast(pair, group_difference=("B", "A"))
post["severity_gap"] = (("chain", "draw"), contrast.evaluate(
    post.rater_severity.transpose("severity_cell", "chain", "draw").values))
energy = stats.energy.values
bfmi = np.mean(np.diff(energy, axis=1)**2, axis=1) / np.var(energy, axis=1, ddof=1)


def extreme(table, op):
    return float(op([op(v.values) for v in table.data_vars.values()]))


rhat = extreme(az.rhat(post, method="rank"), np.max)
bulk = extreme(az.ess(post, method="bulk"), np.min)
tail = extreme(az.ess(post, method="tail", prob=.05), np.min)
bad = int(stats.diverging.sum() + stats.reached_max_treedepth.sum())
show(f"Divergences plus depth hits {bad}, max Rhat {rhat:.5f}, min BFMI {bfmi.min():.4f}, "
     f"min ESS (bulk, tail) {bulk:.1f}, {tail:.1f}")
if (bad or not np.isfinite([rhat, bulk, tail, bfmi.min()]).all() or rhat > 1.01
        or min(bulk, tail) < 400 or bfmi.min() < .3):
    raise SystemExit("Withhold summaries. Review chains and priors.")
show("Exploratory posterior means and 95% credible intervals, except median for B/A variance ratio. "
     "The model estimates (R3 minus R1) in B minus A, in severity logits. Positive means relatively stricter R3 in B.",
     scale.report("B", difference=pair, trace=trace))
