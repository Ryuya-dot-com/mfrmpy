"""Summarize the seven adaptive interval experiments and check paired binary fits."""
import argparse
from pathlib import Path
import runpy

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
study = runpy.run_path(str(HERE / "adaptive_coverage.py"))
wilson = study["BASE"]["wilson"]
TRUTH = study["TRUTH"]


def covers(df):
    return df.lower.le(TRUTH) & df.upper.ge(TRUTH)


def summarize(df):
    study["validate"](df, complete=True)
    results = []
    for name, (raters, sd, mode) in study["DESIGNS"].items():
        all_rows = df.loc[df.design == name]
        valid = all_rows.loc[all_rows.reason.isna()]
        m = len(valid)
        c = int(covers(valid).sum())
        al, ah = wilson(m, len(all_rows))
        cl, ch = wilson(c, m)
        results.append(dict(
            design=name, raters=raters, generating_sd=sd, mode=mode, n=len(all_rows),
            returned=m, availability=m/len(all_rows), availability_low=al, availability_high=ah,
            covered=c, coverage=c/m if m else np.nan, coverage_low=cl, coverage_high=ch,
            missed_below=int(valid.upper.lt(TRUTH).sum()), missed_above=int(valid.lower.gt(TRUTH).sum()),
            median_width=(valid.upper-valid.lower).median(), bias=valid.estimate.mean()-TRUTH,
            bias_mcse=valid.estimate.sem(), empirical_sd=valid.estimate.std(), mean_se=valid.se.mean(),
            mean_population_sd=valid.population_sd.mean(), refined=int(all_rows.attempts.gt(1).sum()),
            review_failed=int((~all_rows.review_passed).sum()), max_order=int(all_rows.points.max()),
            meets_criteria=bool(al >= .80 and cl >= .92 and ch <= .98)))
    return pd.DataFrame(results)


def paired_checks(df, baseline):
    def compare(name, a, b):
        a, b = (d.set_index("rep").sort_index() for d in (a, b))
        assert a.index.is_unique and a.index.equals(b.index)
        both = a.lower.notna() & b.lower.notna()
        a, b = a[both], b[both]
        a_ok, b_ok = covers(a), covers(b)
        difference = b_ok.astype(int) - a_ok.astype(int)
        return dict(
            comparison=name, both_returned=len(a), both_covered=int((a_ok & b_ok).sum()),
            only_first_covered=int((a_ok & ~b_ok).sum()), only_second_covered=int((~a_ok & b_ok).sum()),
            neither_covered=int((~a_ok & ~b_ok).sum()),
            coverage_change=difference.mean(), paired_mcse=difference.sem(),
            median_width_change=((b.upper-b.lower)-(a.upper-a.lower)).median(),
            max_abs_estimate_change=(a.estimate-b.estimate).abs().max(),
            max_abs_se_change=(a.se-b.se).abs().max(),
            max_abs_endpoint_change=(a[["lower", "upper"]]-b[["lower", "upper"]]).abs().max().max())

    rows = [compare(name + "_common_to_adaptive", baseline[baseline.design == name], df[df.design == name])
            for name in study["BINARY"]]
    rows.append(compare("four_category_fixed_to_estimated", df[df.design == "fixed"], df[df.design == "estimated"]))
    return pd.DataFrame(rows)


def plot(table, path):
    from matplotlib.figure import Figure

    labels = {
        "direct": "Binary   ·   Direct overlap",
        "indirect": "Binary   ·   Indirect only",
        "fixed": "RSM   ·   SD 1.5 fixed",
        "estimated": "RSM   ·   SD 1.5 estimated",
        "more_raters": "RSM   ·   SD 1.5 estimated, 90 raters",
        "wide": "RSM   ·   SD 2.5 estimated",
        "pcm": "PCM   ·   SD 1.5 estimated",
    }
    fig = Figure(figsize=(11, 5.4), facecolor="white")
    left, right = fig.subplots(1, 2, gridspec_kw=dict(width_ratios=[1.6, 1]))
    fig.subplots_adjust(left=.30, right=.96, top=.78, bottom=.21, wspace=.24)
    ink, teal, amber = "#17364D", "#007468", "#AC4D0A"
    fig.text(.025, .918, "Coverage of 95% intervals for a rater difference", color=ink,
             fontsize=17, weight="bold")
    fig.text(.025, .863, "Adaptive Gauss–Hermite quadrature    /    500 replicates per design    /    True difference +1.2 logits",
             color=ink, fontsize=10)
    y = np.arange(len(table))
    for ax in (left, right):
        ax.set_ylim(len(y)-.45, -.55)
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", length=0, labelsize=9, colors=ink, pad=7)
        ax.axhline(1.5, lw=.9, color="#CBD5DC")
    left.set_yticks(y, [labels[n] for n in table.design])
    left.set_title("Coverage and 95% Wilson limits", loc="left", fontsize=11, color=ink)
    left.axvspan(92, 98, color="#E0F3EE")
    left.axvline(95, ls="--", color="#57726D", lw=1)
    left.set_xlim(min(89, np.floor(100*table.coverage_low.min()-.8)), 100)
    left.set_xticks([90, 92, 95, 98, 100], ["90%", "92%", "95%", "98%", "100%"])
    right.set_title("Median interval width (logits)", loc="left", fontsize=11, color=ink)
    right.set_yticks([])
    right.set_xlim(0, table.median_width.max()*1.25)
    right.set_xticks([])
    for i, r in enumerate(table.itertuples()):
        if r.returned == 0:
            left.text(95, i, "No intervals", color=ink, ha="center", va="center")
            continue
        color = teal if r.meets_criteria else amber
        left.hlines(i, r.coverage_low*100, r.coverage_high*100, color=color, lw=2)
        left.scatter(r.coverage*100, i, s=49, color=color, edgecolors="white",
                     marker="o" if r.meets_criteria else "D", zorder=3)
        left.text(1.02, i, f"{r.coverage:.1%}", transform=left.get_yaxis_transform(),
                  color=color, va="center", fontsize=9, weight="bold")
        right.barh(i, r.median_width, color="#547795", height=.35)
        right.text(r.median_width+.06, i, f"{r.median_width:.3f}", va="center", fontsize=9, color=ink)
    fig.text(.025, .094, "Circles meet both criteria. The coverage limits lie within 92–98% and the availability lower limit reaches 80%. Diamonds fall outside.",
             color=ink, fontsize=9)
    fig.text(.025, .045, "SDs are generating values. Binary designs use 1,500 persons and fixed SD 1. Other designs use 900 persons. Default panel size is 60 raters.",
             color=ink, fontsize=9)
    fig.savefig(path, dpi=175)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    data = pd.read_csv(args.path)
    summary = summarize(data)
    paired = paired_checks(data, pd.read_csv(HERE/"evidence/large_sparse_coverage.csv.gz"))
    print(summary.to_string(index=False))
    print(paired.to_string(index=False))
    print(data.groupby(["design", "points"]).size())
    print(data.dropna(subset=["reason"]).groupby(["design", "reason"]).size())
    if args.out:
        args.out.mkdir(exist_ok=True, parents=True)
        summary.to_csv(args.out/"summary.csv", index=False)
        paired.to_csv(args.out/"paired.csv", index=False)
        plot(summary, args.out/"coverage.png")
