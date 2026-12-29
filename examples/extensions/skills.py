"""Enumerate two binary skills with known coefficients. No fitted parameters."""
from itertools import product

import numpy as np
import pandas as pd
from mfrmpy import RatingDesign
from _report import show

ITEMS = ["Claim", "Evidence", "Clarity", "Grammar"]
RATERS = ["R1", "R2"]
KNOWN = dict(Claim=-0.4, Evidence=0.3, Clarity=-0.2, Grammar=0.5,
             R2=0.2, R2_language=0.8, Step=0.6)


def matrices():
    q = pd.DataFrame([[1, 0], [1, 0], [0, 1], [0, 1]],
                     index=pd.Index(ITEMS, name="Item"), columns=["Content", "Language"])
    index = pd.MultiIndex.from_product([ITEMS, RATERS, [0, 1, 2]], names=["Item", "Rater", "Score"])
    a = pd.DataFrame(0, index=index, columns=list(KNOWN))
    for item, rater, score in index:
        row = (item, rater, score)
        a.at[row, item] = -score
        if rater == "R2":
            a.at[row, "R2"] = -score
            a.at[row, "R2_language"] = -score * q.at[item, "Language"]
        a.at[row, "Step"] = int(score == 1)
    return q, a


def high_probabilities(design, rater, score):
    # Sum over the four skill states.
    evidence, joint = 0.0, np.zeros(2)
    for content, language in product([-1, 1], repeat=2):
        prior = .5 * (.7 if content == language else .3)
        p = design.probabilities(theta=dict(Content=content, Language=language), coefficients=KNOWN)
        mass = prior * p.loc[("Grammar", rater), score]
        evidence += mass
        joint += mass * (np.array([content, language]) == 1)
    return joint / evidence


q, a = matrices()
design = RatingDesign(q_matrix=q, a_matrix=a)
rows = []
for score, rater in product(range(3), RATERS):
    content, language = high_probabilities(design, rater, score)
    rows.append(dict(Rater=rater, Grammar=score, HighContent=content, HighLanguage=language))
show("Known coefficients. P(skills match) = .7. Each skill has prior P(high) = .5.",
     pd.DataFrame(rows), "Only Language loads on Grammar. Content updates through the assumed association.")
