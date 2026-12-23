"""Build the English reading copy from the saved school review experiment."""
import argparse
from base64 import b64encode
from io import BytesIO
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from validation.summarize_school_review import CASES, EVIDENCE, summarize

LABELS = ("Equal gaps", "Reference", "Tight prior", "Wider B population")


def comparison(metrics):
    fig = Figure(figsize=(9,2.55), layout="constrained")
    y = np.arange(4)[::-1]
    axes = fig.subplots(1,2,sharey=True)
    for ax, ref, title in zip(axes, ("historical","independent"),
                              ("Compared with past frequencies","Compared with marginal predictions"), strict=True):
        rows = metrics.xs("gain_vs_"+ref,level="metric").loc[list(CASES)]
        ax.axvline(0, color="#526168", lw=1)
        ax.errorbar(rows.estimate, y, xerr=1.96*rows.mcse, fmt="o", color="#1c595a",
                    capsize=4, markersize=5, lw=1.25)
        ax.set_yticks(y, LABELS)
        ax.set_ylim(-.55,3.5)
        ax.set_xticks(np.arange(-1,2.1,.5))
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.tick_params(length=0, pad=6)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#e1e6e7")
        ax.set_xlabel("Additional discrepancies found")
    extent = max(ax.get_xlim()[1] for ax in axes)
    left = min(ax.get_xlim()[0] for ax in axes)
    for ax in axes:
        ax.set_xlim(left, extent)
    buf = BytesIO()
    fig.savefig(buf,format="png",dpi=160)
    return b64encode(buf.getvalue()).decode("ascii")


def render(folder, destination):
    data = pd.read_csv(folder/"fits.csv")
    rates, metrics = (x.set_index(["case","metric"]) for x in summarize(data))
    def value(case, key):
        return metrics.at[(case,key),"estimate"]
    def change(case, key, digits=2):
        row = metrics.loc[(case,key)]
        return f"{row.estimate:+.{digits}f} ({row.mcse:.{digits}f})"
    def table_row(name, *cells):
        return f'<tr><th scope="row">{name}</th>' + "".join(f"<td>{v}</td>" for v in cells) + "</tr>"
    def row(values):
        return "<tr>"+"".join(f'<th scope="col">{k}</th>' for k in values)+"</tr>"
    ref = "reference"
    def v(key):
        return value(ref,key)
    hits, severity, use = [], [], []
    for case, label in zip(CASES, LABELS, strict=True):
        r = rates.loc[(case,"reported")]
        hits.append(table_row(label, *[f"{value(case,m+'_hits'):.2f}" for m in
                                      ("conditional","historical","independent","before","random")]))
        severity.append(table_row(label, "0.0" if case=="equal" else "+1.2",
                                  f"{value(case,'bias'):+.2f}", f"{value(case,'width'):.2f}",
                                  f"{int(r.k)}/{int(r.n)}", f"{r.lower:.1%}–{r.upper:.1%}"))
    for target,label in (("rater","New rater"),("item","New item")):
        use.append(table_row(label,f"{v(target+'_integrate_logloss'):.4f}",f"{v(target+'_zero_logloss'):.4f}",
                             change(ref,target+"_change_logloss",4),change(ref,target+"_change_rps",4)))
    methods = ("First score","History","Marginal","Before R1","Random")
    count = int(rates.loc[(ref,"returned"),"k"])
    held = int((data.status=="held").sum())
    failed = int((data.status=="failed").sum())
    gap = v("gain_vs_historical")
    chart = comparison(metrics)
    html = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Choosing eight works for a second rating</title>
<style>
body{{max-width:50rem;margin:2rem auto;padding:0 1.2rem;font:1.07rem/1.5 Georgia,serif;color:#182e3a}}
h1,h2{{line-height:1.2}}h1{{font-size:1.85em}}h2{{font-size:1.25em;margin:1.75em 0 .5em}}
table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}
th,td{{padding:.45rem;text-align:right}}th:first-child{{text-align:left}}tbody th{{font-weight:normal}}
table,thead{{border-block:1px solid #203746}}caption,figcaption{{text-align:left;margin-bottom:.4rem}}
.scroll{{overflow:auto}}.note{{font-size:.94em}}figure{{margin:1.5em 0}}img{{width:100%;min-width:40rem}}
@page{{size:A4;margin:16mm 18mm}}
@media print{{body{{margin:0;padding:0;font-size:10.5pt;line-height:1.34}}h1{{font-size:1.6em;margin:0}}
p,figure{{margin:.75em 0}}h2{{margin:1.1em 0 .5em}}.scroll{{overflow:visible}}
th,td{{padding:.35em}}img{{display:block;min-width:0}}#intervals{{break-before:page;margin-top:0}}}}
</style><main>
<h1>Choosing eight works for a second rating</h1>
<p><strong>With eight second ratings, the model found {v("conditional_hits"):.2f} of
{v("total"):.2f} large discrepancies on average.</strong> The historical rule found
{v("historical_hits"):.2f} and random selection found {v("random_hits"):.2f}.
These are means over {count} simulated reference datasets.</p>
<p>In each school, R1 first scored 20 new works on a scale of 1 to 5.
We selected four per school for R3. A large discrepancy was a difference of at least two
points on the same item. To count misses, we simulated R3 scores for all works
and kept them hidden until selection was complete.</p>
<h2>How many disagreements did each selection rule find?</h2>
<div class="scroll"><table><caption><strong>Table 1</strong><br><em>Mean number of discrepancies among eight selected works</em></caption>
<thead>{row(("Condition",*methods))}</thead><tbody>{''.join(hits)}</tbody></table></div>
<p class="note"><em>Note.</em> First score uses the joint model conditional on R1’s score.
History uses the frequency of large discrepancies for that score in the same school.
Marginal uses R3’s predicted distribution and treats the two ratings as independent.
Before R1 uses the joint risk by school and item alone. All ties are averaged over
random selection. Table 2 gives the conditions.</p>
<figure><figcaption><strong>Figure 1</strong><br><em>Gain from conditioning the joint prediction on the first score</em></figcaption>
<div class="scroll"><img alt="In the reference condition the paired change in discrepancies found was {gap:+.2f} against past frequencies and {v('gain_vs_independent'):+.2f} against marginal predictions." src="data:image/png;base64,{chart}"></div>
<p class="note"><em>Note.</em> Positive values favour the conditional prediction.
Lines extend 1.96 Monte Carlo standard errors on each side of the paired mean.
Each simulated dataset contributes one difference.</p></figure>
<p>In the reference condition, the change in discrepancies found with the conditional
rule was {change(ref,"gain_vs_historical")} compared with history and
{change(ref,"gain_vs_independent")} compared with the marginal rule
(Monte Carlo standard errors in parentheses).
The conditional rule missed {v('conditional_missed'):.2f} discrepancies per 40 works.</p>
<p>The conditional rule had a binary Brier score of {v('conditional_brier'):.4f},
compared with {v('independent_brier'):.4f} for the marginal rule.
Lower Brier scores indicate better probability predictions. A better probability
estimate need not improve which works fall in the top four.</p>
<p>A discrepancy does not tell us which score is correct. These results do not determine an
optimal review budget or warrant changing a score.</p>
<h2 id="intervals">How reliable was the estimated difference in rater severity?</h2>
<p>In each school, subtract R1’s severity from R3’s. Then subtract the gap in school
A from the gap in B. Positive values indicate a larger signed gap in school B.
Each fit used 480 training ratings on 120 works. The true difference was fixed
within a condition.</p>
<div class="scroll"><table><caption><strong>Table 2</strong><br><em>Estimation error and coverage of 95% credible intervals</em></caption>
<thead>{row(("Condition","True value","Mean error","Mean width","Covered","95% Wilson interval"))}</thead>
<tbody>{''.join(severity)}</tbody></table></div>
<p class="note"><em>Note.</em> Estimates, errors and widths are in logits.
Mean error is estimate minus truth. Coverage counts reported intervals that included
the fixed truth. Wilson intervals describe uncertainty in that proportion.
Across {len(data)} attempted fits, {held} were withheld by diagnostics and {failed} failed.</p>
<p><strong>Equal gaps.</strong> Both schools had a 0.4 logit gap.
<strong>Reference.</strong> The gap in B increased to 1.6 logits.
<strong>Tight prior.</strong> We used the same ratings as the reference and reduced the
prior standard deviation of severity from 1 to 0.25.
<strong>Wider B population.</strong> Work quality in B had a standard deviation of 2,
while the fitted model assumed 1 in both schools.</p>
<p>Changing only the prior shifted the estimated difference by
{change("tight","change_mean")} logits relative to the reference.
With greater variation in school B the shift was {change("wider","change_mean")} logits.
Parentheses give the Monte Carlo standard error of each paired change.
Sampling diagnostics cannot verify a population assumption.</p>
<h2>How well could we predict a first score from a new rater or item?</h2>
<p>In each reference dataset we drew a new rater per school and a separate new item
shared by the schools. We predicted one rating per new work, with 40 works for each
question. We compared averaging over the unknown effect with setting it to zero.</p>
<div class="scroll"><table><caption><strong>Table 3</strong><br><em>Log loss per rating and paired changes in prediction loss</em></caption>
<thead>{row(("Target","Average over effect","Set to zero","Change in log loss","Change in RPS"))}</thead>
<tbody>{''.join(use)}</tbody></table></div>
<p class="note"><em>Note.</em> Log loss uses natural logarithms. RPS is the ranked probability
score averaged over the four category cutpoints. Negative changes favour averaging over
the effect. Parentheses show Monte Carlo standard errors.</p>
<p>The new effects were drawn from the distributions assumed for prediction.
A new rater was shared by all 20 works in one school and a new item by all 40 works.
The standard errors allow for this dependence by comparing datasets.
A school with unfamiliar raters or tasks may have different distributions.
The study used one assignment and 60 datasets per condition.</p>
</main></html>"""
    destination.write_text(html,encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    args = parser.parse_args()
    render(args.evidence, args.output)
