"""Measurement specification shared by the peer assignment audit and PyMC fit."""
import numpy as np
import pandas as pd

from mfrmpy import RatingDesign


STEPS = np.array([[-1.5, -.5, .5, 1.5], [-1.2, -.4, .6, 1.4], [-1.6, -.6, .4, 1.2]])
ITEMS = ["Content", "Expression", "Gesture"]


def measurement(vary_content=False):
    q = pd.DataFrame([[1, 0], [0, 1], [0, 1]], index=pd.Index(ITEMS, name="Item"),
                     columns=["script", "performance"])
    if vary_content:
        q["content_deviation"] = [1, 0, 0]
    index = pd.MultiIndex.from_product([ITEMS, range(1, 6)], names=["Item", "Score"])
    a = pd.DataFrame(0., index=index, columns=[f"{item}_{k}" for item in ITEMS for k in range(1, 5)])
    for item, score in index:
        for k in range(1, score):
            a.loc[(item, score), f"{item}_{k}"] = -1
    return RatingDesign(q_matrix=q, a_matrix=a)


def peer_specification(*, vary_content=False):
    design = measurement(vary_content)
    units = {"script": "Script", "performance": "Speaker"}
    if vary_content:
        units["content_deviation"] = "Performance"
    return design, dict(person="Speaker", rater="Rater", units=units,
                        fixed=dict(zip(design.parameters, STEPS.ravel())),
                        shared_ids=[("Speaker", "Rater")])


def peer_model(rows, *, vary_content=False):
    design, settings = peer_specification(vary_content=vary_content)
    return design.rater_model(rows, score="Score", **settings)
