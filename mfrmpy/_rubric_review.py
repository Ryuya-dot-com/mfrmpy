"""Work-balanced rubric diagnostics for revision before a fresh pilot."""
from typing import NotRequired, TypedDict

import numpy as np
import pandas as pd

from ._paired import _number
from ._double import _strings


class _RubricSettings(TypedDict):
    levels: int
    boundary: int
    min_separation: NotRequired[float]


class _RubricReview(TypedDict):
    rubric: _RubricSettings


def _separation(value):
    x = _number(value, "min_separation")
    if not 0 <= x <= 1:
        raise ValueError("Use a minimum fraction of the grade range in [0,1]")
    return x


def _diagnose(frame, work, n, seed, review):
    from ._double import _columns, _integer
    opt = review["rubric"]
    if (set(review) != {"rubric"} or not isinstance(opt, dict)
            or set(opt) - {"min_separation"} != {"levels", "boundary"}
            or _integer(n, "n", 0) != 0):
        raise ValueError("Use rubric review alone with levels, boundary and n=0")
    _integer(seed, "seed", 0)
    levels = _integer(opt["levels"], "levels", 2)
    cut = _integer(opt["boundary"], "boundary")
    _columns(frame, work, "Probe", "Rater", "Grade")
    paired = "Side" in frame or "Pair" in frame
    ids = [work, "Probe", "Rater"] + (["Pair", "Side"] if paired else [])
    _strings(frame, *ids)
    if (cut >= levels or frame.empty or set(frame) != {*ids, "Grade"}
            or frame.duplicated(["Probe", work, "Rater"]).any()
            or any(_number(y, "Grade") not in range(levels) for y in frame.Grade)):
        raise ValueError("Give a valid boundary, keyed grades from zero and one rating per work, probe and reader")
    target = _separation(opt.get("min_separation", 0.))
    if not paired and "min_separation" in opt:
        raise ValueError("A separation target requires paired works")
    summaries, edges, categories, changes, examples = [], [], [], [], []
    for name, d in frame.groupby("Probe", observed=True, sort=True):
        codes, works = pd.factorize(d[work], sort=True)
        freq = np.zeros((len(works), levels))
        np.add.at(freq, (codes, d.Grade.to_numpy(int)), 1)
        count = freq.sum(1)
        shared = count > 1
        p = freq / count[:, None]
        tail = p[:, ::-1].cumsum(1)[:, ::-1]
        # Probability that two distinct readers straddle each grade boundary.
        discord = np.full(levels, np.nan)
        if shared.any():
            t, m = tail[shared], count[shared, None]
            discord = (2*t*(1-t)*m/(m-1)).mean(0)
        above = freq[:, cut:].sum(1).astype(int)
        for j in np.flatnonzero((above > 0) & (above < count)):
            examples.append((name, works[j], int(count[j]-above[j]), above[j]))
        diff = np.full(levels, np.nan)
        gap = win = sensitivity = np.nan
        pairs = overlap = 0
        if paired:
            labels = d[[work, "Pair", "Side"]].drop_duplicates()
            if (set(d.Side) != {"high", "low"} or labels[work].duplicated().any()
                    or labels.duplicated(["Pair", "Side"]).any() or len(labels) != 2*d.Pair.nunique()):
                raise ValueError("Use exactly one distinct high and low work per pair within each probe")
            ids_by_side = labels.pivot(index="Pair", columns="Side", values=work)
            hi, lo = [works.get_indexer(ids_by_side[s]) for s in ("high", "low")]
            pairs = len(hi)
            overlap = len(set(d.Rater[d.Side == "high"]) & set(d.Rater[d.Side == "low"]))
            diff = (tail[hi]-tail[lo]).mean(0)
            gaps = (p[hi]-p[lo]) @ np.arange(levels) / (levels-1)
            gap = gaps.mean()
            win = (p[hi]*(p[lo].cumsum(1)-.5*p[lo])).sum(1).mean()
            if pairs > 1:
                sensitivity = (gaps.sum()-gaps.max())/(pairs-1)
        summaries.append(dict(Probe=name, Works=len(works), Grades=len(d), SharedWorks=shared.sum(),
                              Readers=d.Rater.nunique(), Pairs=pairs, ReadersOnBothSides=overlap if paired else None,
                              RangeGap=gap, MinLeaveOneGap=sensitivity, WinWithHalfTies=win,
                              Boundary=cut, CrossingGap=diff[cut], Disagreement=discord[cut]))
        for j in range(levels):
            categories.append(dict(Probe=name, Grade=j, Ratings=int(freq[:, j].sum()),
                                   Works=int((freq[:, j]>0).sum()), Share=p[:, j].mean()))
            if j:
                edges.append(dict(Probe=name, Boundary=j, AtOrAbove=tail[:, j].mean(),
                                  CrossingGap=diff[j], Disagreement=discord[j]))

        def suggest(reason, action):
            changes.append(dict(Probe=name, Reason=reason, Action=action))

        if not paired:
            suggest("no_contrast", "Obtain independently labelled works just below and above the standard.")
        elif not overlap:
            suggest("reader_split", "Blind and cross-assign readers across both sides before comparing prompts.")
        if not shared.any():
            suggest("single_rating", "Double-score a balanced subset of original works near the boundary.")
        elif discord[cut] > 0:
            suggest("split_grades", f"Compare blind ratings across {cut-1}/{cut}. Anchor each side with a worked example and rescore unseen works.")
        if p[:, 0].mean() >= .5:
            suggest("floor", "Remove an incidental prerequisite and give everyone a chance to show the target action.")
        if p[:, -1].mean() >= .5:
            suggest("ceiling", "Add a constraint that requires demonstrating the target action without extra cues.")
        for j in np.flatnonzero(freq.sum(0) == 0):
            suggest("unused_grade", f"Check the key and elicit examples of grade {j} before considering a merge.")
        if paired:
            if gap <= 0:
                suggest("direction", "Audit score direction, side labels and task access before rewriting descriptors.")
            elif gap < target or diff[cut] <= 0:
                suggest("weak_contrast", f"Require one observable decision in the prompt and distinguish its absence at {cut-1} from its presence at {cut}.")
            if pairs == 1 or sensitivity <= 0 or sensitivity < target:
                suggest("fragile", "Repeat the contrast on new matched originals before choosing a variant.")
        suggest("verify", "Freeze the revision, compare with the original on fresh blinded pairs and validate separately.")
    return dict(rubrics=pd.DataFrame(summaries), boundaries=pd.DataFrame(edges),
                categories=pd.DataFrame(categories), changes=pd.DataFrame(changes),
                examples=pd.DataFrame(examples, columns=["Probe", "Work", "Below", "AtOrAbove"]))


def review_rubric(data: pd.DataFrame, *, work: str, levels: int, boundary: int,
                  min_separation: float | None = None) -> dict[str, pd.DataFrame]:
    """Review grade use and disagreements on a rubric before a fresh pilot.

    Use work ID, Probe, Rater and Grade. Include Pair and Side for paired materials.
    """
    options = dict(levels=levels, boundary=boundary)
    if min_separation is not None:
        options["min_separation"] = min_separation
    return _diagnose(data, work, 0, 0, {"rubric": options})
