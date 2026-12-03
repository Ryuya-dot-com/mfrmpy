"""Reproduce the essay rating example from the package checkout or installed source."""
import argparse
from itertools import product
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from mfrmpy import RatingDesign


ITEMS = ["Claim", "Evidence", "Clarity", "Grammar"]
RATERS = ["R1", "R2"]
TRUTH = dict(Claim=-0.4, Evidence=0.3, Clarity=-0.2, Grammar=0.5,
             R2=0.2, R2_language=0.8, Step=0.6)


def matrices():
    q = pd.DataFrame([[1, 0], [1, 0], [0, 1], [0, 1]],
                     index=pd.Index(ITEMS, name="Item"), columns=["Content", "Language"])
    index = pd.MultiIndex.from_product([ITEMS, RATERS, [0, 1, 2]], names=["Item", "Rater", "Score"])
    a = pd.DataFrame(0, index=index, columns=list(TRUTH))
    for item, rater, score in index:
        row = (item, rater, score)
        a.at[row, item] = -score
        if rater == "R2":
            a.at[row, "R2"] = -score
            a.at[row, "R2_language"] = -score * q.at[item, "Language"]
        a.at[row, "Step"] = int(score == 1)
    return q, a


def essay_ratings(design, n=160, seed=20261203):
    rng = np.random.default_rng(seed)
    abilities = rng.multivariate_normal([0, 0], [[1, .35], [.35, 1]], size=n)
    rows = []
    for i, (content, language) in enumerate(abilities):
        p = design.probabilities(theta=dict(Content=content, Language=language), coefficients=TRUTH)
        for (item, rater), probabilities in p.iterrows():
            score = rng.choice(p.columns, p=probabilities.to_numpy())
            # Two items per essay are double-scored. Rotate which two so every item is used.
            double_scored = ITEMS.index(item) % 2 == i % 2
            specialist = (rater == "R1") == (item in ITEMS[:2])
            rows.append((f"E{i+1:03d}", item, rater, score, double_scored, specialist))
    return pd.DataFrame(rows, columns=["Essay", "Item", "Rater", "Score", "Crossed", "Split"])


def high_language_probability(design, rater):
    # Finite example of Content -> Language, with Language and rater -> Grammar score.
    evidence, joint = 0.0, 0.0
    for content, language in product([-1, 1], repeat=2):
        prior = .5 * (.7 if content == language else .3)
        p = design.probabilities(theta=dict(Content=content, Language=language), coefficients=TRUTH)
        mass = prior * p.loc[("Grammar", rater), 0]
        evidence += mass
        if language == 1:
            joint += mass
    return joint / evidence


def write_tam_inputs(directory, label, design, ratings):
    bundle = design.tam_inputs(ratings, person="Essay", score="Score")
    # JSON preserves array-axis order for jsonlite. Missing scores are JSON null.
    observed = pd.DataFrame(bundle["resp"])
    payload = dict(A=bundle["A"].tolist(), B=bundle["B"].tolist(),
                   resp=observed.astype(object).where(observed.notna(), None).values.tolist(),
                   pid=bundle["pid"], profiles=bundle["profiles"].to_dict("records"),
                   scores=bundle["scores"], dimensions=bundle["dimensions"], parameters=bundle["parameters"],
                   generating_coefficients=[TRUTH[name] for name in bundle["parameters"]],
                   occurrence=bundle["occurrence"].tolist())
    (directory / f"tam_{label}.json").write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")


def draw_figure(path, ratings, probabilities):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), layout="constrained")
    for ax, plan in zip(axes[:2], ("Crossed", "Split")):
        counts = (ratings.loc[ratings[plan]].groupby(["Rater", "Item"]).size()
                  .unstack(fill_value=0).reindex(index=RATERS, columns=ITEMS, fill_value=0))
        ax.imshow(counts, vmin=0, vmax=160, cmap="Blues", aspect="auto")
        for y, rater in enumerate(RATERS):
            for x, item in enumerate(ITEMS):
                count = counts.at[rater, item]
                ax.text(x, y, str(count), ha="center", va="center", color="white" if count > 85 else "black")
        ax.set(xticks=range(4), xticklabels=ITEMS, yticks=range(2), yticklabels=RATERS,
               title=f"{plan} assignment", xlabel="Rubric item")
        ax.tick_params(axis="x", labelrotation=35)
    for rater, marker in zip(RATERS, ["o", "s"]):
        axes[2].plot([0, 1, 2], probabilities.loc[("Grammar", rater)], marker=marker, label=rater)
    axes[2].set(xticks=[0, 1, 2], ylim=(0, 1), xlabel="Grammar score", ylabel="Probability",
                title="Same essay ability")
    axes[2].legend()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="directory for tables and TAM inputs")
    parser.add_argument("--tam", action="store_true", help="also estimate the two models with R and TAM")
    parser.add_argument("--figure", action="store_true", help="also write the teaching figure (uses matplotlib)")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    q, a = matrices()
    two = RatingDesign(q_matrix=q, a_matrix=a)
    one = RatingDesign(q_matrix=pd.DataFrame({"Overall": 1}, index=q.index), a_matrix=a)
    ratings = essay_ratings(two)
    q.to_csv(args.output / "q.csv")
    a.to_csv(args.output / "a.csv")
    ratings.to_csv(args.output / "ratings.csv", index=False)
    probabilities = two.probabilities(theta=dict(Content=0, Language=0), coefficients=TRUTH)
    probabilities.to_csv(args.output / "probabilities.csv")
    print("Grammar score probabilities for the same essay (both traits at zero)")
    print(probabilities.loc["Grammar"].round(3).to_string())
    records = []
    for plan in ("Crossed", "Split"):
        observed = ratings.loc[ratings[plan]]
        pairs = observed.groupby(["Essay", "Item"]).Rater.nunique()
        for model, design in (("1D", one), ("2D", two)):
            audit = design.check_contrast(observed, person="Essay", score="Score", weights={"R2_language": 1})
            records.append(dict(plan=plan, model=model, shared_essay_items=int((pairs == 2).sum()), **audit))
            if audit["estimable"]:
                write_tam_inputs(args.output, model, design, observed)
    audit_table = pd.DataFrame(records)
    audit_table.to_csv(args.output / "audit.csv", index=False)
    print("\nCan the ratings identify R2's additional severity on Language?")
    print(audit_table.to_string(index=False))
    print("\nP(high Language | Grammar score 0) under the illustrative two-state model")
    for rater in RATERS:
        print(f"{rater}: {high_language_probability(two, rater):.3f}")
    if args.figure:
        draw_figure(args.output / "essay.png", ratings, probabilities)
    if args.tam:
        subprocess.run(["Rscript", "--vanilla", str(Path(__file__).with_name("estimate.R")), str(args.output)],
                       check=True)


if __name__ == "__main__":
    main()
