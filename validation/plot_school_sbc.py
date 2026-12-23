"""Render a self-contained reading of the two-school calibration study from saved records."""
import argparse
from base64 import b64encode
from io import BytesIO
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from validation.summarize_school_sbc import EVIDENCE, disagreements, summary


def rank_figure(ranks, n):
    fig = Figure(figsize=(9, 5), layout="constrained")
    axes = fig.subplots(2, 2, sharey=True)
    for ax, label, key in zip(axes.flat, ("Fitted", "Fitted", "Prior only", "Prior only"),
                              ("gap_rank", "logp_rank", "prior_rank", "prior_logp_rank"), strict=True):
        counts = ranks.loc[key, [f"rank{i}" for i in range(5)]].to_numpy(int)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dfe6e9", linewidth=.7)
        ax.tick_params(length=0, pad=4)
        ax.set_xticks(range(5))
        ax.set_ylim(0, n*1.19)
        ax.set_yticks(np.linspace(0, n, 5))
        bars = ax.bar(range(5), counts, width=.65, color="#24635e" if label=="Fitted" else "#845338")
        ax.axhline(n/5, ls="--", lw=1, color="#213744")
        for bar, count in zip(bars, counts, strict=True):
            ax.text(bar.get_x()+bar.get_width()/2, count+n*.03, str(count), ha="center", va="bottom",
                    bbox=dict(facecolor="white", pad=.25, edgecolor="none"))
    for i, title in enumerate(("School difference in severity gaps", "Joint log likelihood of all ratings")):
        axes[0,i].set_title(title, loc="left", pad=10, fontweight="bold", fontsize=11)
        axes[1,i].set_xlabel("Rank of the generating value")
    for i, label in enumerate(("Fitted posterior", "Prior only")):
        axes[i,0].set_ylabel(label+"\nDatasets")
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=160, facecolor="white")
    return b64encode(buf.getvalue()).decode("ascii")


def render(folder, destination):
    data = pd.read_csv(folder/"trials.csv")
    rates, ranks, metrics = summary(data)
    gaps = disagreements(data, pd.read_csv(folder/"new_work.csv.gz"))
    brier_change = gaps.shared_brier - gaps.separate_brier
    error = gaps.shared - gaps.observed
    rates, ranks, metrics = rates.set_index("metric"), ranks.set_index("quantity"), metrics.set_index("metric")
    r = rates.loc["covered_returned"]
    a = rates.loc["covered_complete"]
    with mpl.rc_context({"font.family":"DejaVu Sans", "font.size":10, "text.color":"#203643",
                         "axes.labelcolor":"#203643", "xtick.color":"#203643", "ytick.color":"#203643"}):
        chart = rank_figure(ranks, int(a.n))
    def metric(k):
        return metrics.loc[k,"average"]
    def score_rows():
        for key, title in (("logloss","Log loss (nats per pair)"), ("brier","Brier score over 25 outcomes"),
                           ("rps","Ranked probability score per rating")):
            yield ("<tr><th scope='row'>"+title+"</th>" +
                   "".join(f"<td>{metric(m+'_'+key):.4f}</td>" for m in ("shared","separate","frequency")) +
                   "</tr>")
    counts = ranks.loc["prior_logp_rank","rank4"]
    delta = metrics.loc["shared_minus_separate_logloss"]
    high_rhat = int((data.max_rhat > 1.01).sum())
    html = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rater severity and joint predictions in two schools</title>
<style>
body{{margin:2em auto;padding:0 1.3em;max-width:50rem;font:1.08rem/1.55 Georgia,serif;color:#192f3c}}
h1{{font-size:1.85em;line-height:1.18}}h2{{margin:1.6em 0 .4em;font-size:1.25em}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
table,thead{{border-block:1px solid #223945}}th,td{{text-align:right;padding:.48rem}}
th:first-child{{text-align:left}}tbody th{{font-weight:normal}}figure{{margin:1.8rem 0}}
img{{width:100%;min-width:38em}}.scroll{{overflow:auto}}figcaption,caption{{text-align:left;margin-bottom:.65em}}
.note{{font-size:.94em}}figure,table{{break-inside:avoid}}h2{{break-after:avoid}}
@page{{size:A4;margin:16mm 19mm}}
@media print{{
body{{margin:0;font-size:10.5pt;line-height:1.35}}
p{{margin:.7em 0}}h1{{margin:0 0 .55em;font-size:1.55em}}h2{{margin:1em 0 .45em}}
figure{{margin:1em 0}}img{{display:block;min-width:0;width:94%;margin:auto}}
.scroll{{overflow:visible}}#prediction{{break-before:page;margin-top:0}}
}}
</style><main>
<h1>Rater severity and joint predictions in two schools</h1>
<p><strong>The 95% credible interval contained the true difference in {int(r.k)} of {int(r.n)} reported cases.</strong>
For new work, the joint prediction had {"lower" if delta.average < 0 else "no lower"} average log loss than the independent prediction.
Each of {len(data)} simulated datasets contained 480 ratings of 120 works.</p>
<h2>How often did the interval include the true value?</h2>
<p>Within each school, we subtracted R1’s severity from R3’s. We then subtracted the
gap in school A from the gap in school B. A positive value means the signed gap was larger in B.
The true difference varied across simulations.</p>
<p>Before diagnostic screening, {int(a.k)} of {int(a.n)} completed fits covered the truth.
The screen withheld {int(rates.loc["held","k"])} intervals. The maximum R-hat exceeded 1.01 in {high_rhat}
fits, indicating possible disagreement between sampling chains. There were {int(rates.loc["failed","k"])} failed fits.
Among reported intervals, coverage was {r.rate:.1%} (95% Wilson interval {r.lower:.1%} to {r.upper:.1%}).
The mean interval width before screening was {metric("width"):.2f} logits.
The root mean squared error was {np.sqrt(metric("mse")):.2f} logits using the ratings
and {np.sqrt(metric("prior_mse")):.2f} logits using only the prior mean.</p>
<p>Keeping the target fixed but accidentally reversing the subtraction in the estimates
would give coverage of {int(rates.loc["reversed_covered","k"])} of {int(a.n)}.
Reversing both the target and the estimates leaves coverage unchanged.</p>
<figure><figcaption><strong>Figure 1</strong><br><em>Ranks of the generating values with and without the observed ratings</em></figcaption>
<div class="scroll"><img alt="Across {int(a.n)} fits, the posterior ranks spread over all five positions for both quantities. Ignoring ratings leaves the severity ranks spread out but puts the true log likelihood above all four draws in {int(counts)} datasets." src="data:image/png;base64,{chart}"></div>
<p class="note"><em>Note.</em> Rank counts how many of four draws fall below the generating value.
The dashed line marks {a.n/5:g} datasets per rank under uniformity. The top row uses one final
draw from each chain. The bottom row deliberately ignores the scores.</p></figure>
<p>A contrast can have nearly uniform ranks even if an algorithm samples only from the prior.
The likelihood also uses the observed scores. In the prior-only control, the true parameters
assigned a higher likelihood to the observed ratings than all four reference draws in {int(counts)}
of {int(a.n)} datasets. This check helps detect an algorithm that ignores the data.</p>
<p>With only five possible ranks, smaller estimation errors can go undetected.
Even a close match to the dashed line cannot establish that the model fits real ratings.</p>
<h2 id="prediction">How well did the model predict pairs of ratings on new work?</h2>
<p>Each school contributed 20 additional simulated works that were absent during fitting.
R1 and R3 scored each work on the same item on a scale from 1 to 5. The joint calculation
uses the same simulated work quality and model parameters for both ratings.
The independent calculation multiplies the two individual probabilities after averaging.</p>
<div class="scroll"><table><caption><strong>Table 1</strong><br><em>Mean prediction loss on {int(r.n)*40:,} held-out pairs from reported fits</em></caption>
<thead><tr><th scope="col">Measure</th><th scope="col">Joint</th><th scope="col">Independent</th><th scope="col">Frequencies</th></tr></thead>
<tbody>{''.join(score_rows())}</tbody></table></div>
<p class="note"><em>Note.</em> Lower values indicate better predictions. Frequencies use the original ratings by
school, item and rater with 0.5 added to each category. The first two models have identical
marginal probabilities and therefore identical ranked probability scores.</p>
<p>The paired change in log loss (joint minus independent) was {delta.average:+.4f} nats
per pair (Monte Carlo SE {delta.mcse:.4f}). The simulation dataset is the unit of replication.</p>
<h2>How often did the two raters differ by at least two points?</h2>
<p>In an exploratory analysis, {round(gaps.observed.sum()*40):,} of {len(gaps)*40:,} pairs
({gaps.observed.mean():.1%}) differed by at least two points. The joint prediction averaged
{gaps.shared.mean():.1%}, the independent prediction {gaps.separate.mean():.1%} and the frequency
estimate {gaps.frequency.mean():.1%}. The average difference between the joint prediction
and the observed proportion was {100*error.mean():+.2f} percentage points (Monte Carlo SE {100*error.sem():.2f}).</p>
<p>The binary Brier score measures the squared error for this event. Its paired change
(joint minus independent) was {brier_change.mean():+.4f} (Monte Carlo SE {brier_change.sem():.4f}).
This analysis was added after inspecting the main results. A score gap alone cannot
identify which rating, if either, needs correction.</p>
<h2>What these results can establish</h2>
<p>Use the joint distribution to anticipate how often two raters may disagree
on the same work. If the question concerns just one rater’s score, the two model
calculations give the same answer. This study does not test which individual
works to select for another review.</p>
<p>The generating model and fitted priors agree by design. The results apply to this allocation,
known raters and items, and the specified distributions. They cannot establish calibration
for a fixed school difference, new raters or real schools with different scoring processes.</p>
</main></html>"""
    destination.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    args = parser.parse_args()
    render(args.evidence, args.output)

