"""Bound the influence of earlier school years on one registered field decision."""
import math

import numpy as np
import pandas as pd

from ._paired import _number
from ._review_checks import _digest, _strings


def _deletions(schools, years):
    """The full analysis and each single-school or single-year deletion must pass."""
    masks = [np.ones(len(schools), bool)]
    for labels in (schools, years):
        a = np.asarray(labels)
        masks.extend(a != x for x in np.unique(a))
    return np.stack(masks)


def _credit(logs, masks, alpha):
    # Each retained product is mixed with one before taking the minimum.
    # The cap requires at least a factor of two in fresh local evidence.
    worst = (logs @ masks.T).min(axis=-1)
    return np.minimum(np.logaddexp(0., worst)-math.log(2.), -math.log(2*alpha))


def _register(history, policy, reserved):
    from ._double import _integer
    from ._field import _align
    from ._matched import _records, _panels
    from ._review import _label
    from ._slope import _gain, _pair_data
    required = {"school","year","sources","alpha","independent"}
    if (not isinstance(history, dict) or not required <= history.keys()
            or set(history)-required-{"uses","link_spread"} not in ({"standards"},{"cases"},{"standards","cases"})
            or history["independent"] is not True or not _label(history["school"])):
        raise ValueError("Register the target, independent historical sources and transfer allowance")
    year = _integer(history["year"],"year")
    uses = _integer(history.get("uses",1),"uses")
    alpha = _number(history["alpha"],"history alpha")
    sources = history["sources"]
    _strings(sources,"School","Epoch","PolicyID")
    cols = ["School","Year","Epoch","PolicyID","RatioLoss","MarginRatio"]
    if (not 0 <= alpha < .5 or sources.empty or set(sources)!=set(cols)
            or sources.duplicated(["School","Year"]).any() or sources.Epoch.duplicated().any()
            or sources.PolicyID.duplicated().any() or policy["field"]["epoch"] in set(sources.Epoch)):
        raise ValueError("Use unique earlier school years, epochs and policy IDs and a valid history alpha")
    frames = {}
    for name in ("standards","cases"):
        if name in history:
            data = history[name]
            _strings(data,"Epoch","PolicyID")
            if data.empty or not set(data.Epoch)<=set(sources.Epoch):
                raise ValueError("Link each historical record to a registered epoch")
            frames[name] = {k:v for k,v in data.groupby("Epoch",observed=True,sort=False)}
    references = dict(zip(policy["probes"],policy["field"]["reference"]))
    info = []
    records, panels, tokens = [], [], []
    for i,(school,period,epoch,code,loss,ratio) in enumerate(sources[cols].itertuples(index=False,name=None)):
        period = _integer(period,"Year")
        if period >= year:
            raise ValueError("Use only years strictly before the target year")
        old = dict(policy,id=code,field=dict(policy["field"],epoch=epoch))
        pairs = frames.get("standards",{}).get(epoch)
        cases = frames.get("cases",{}).get(epoch)
        if pairs is None and cases is None:
            raise ValueError("Provide records for each registered source")
        row = dict(School=school,Year=period,Epoch=epoch,PolicyID=code,
                   RatioLoss=None,MarginRatio=None,Pairs=0,Panels=0)
        if pairs is not None:
            loss = _number(loss,"RatioLoss")
            if not 0 <= loss <= 100:
                raise ValueError("Bound the maximum historical excess ratio over all tasks")
            batch, token = _pair_data(_align(pairs,old,reserved,pairs=True),old,reserved)
            records.extend((i,r) for r in batch)
            tokens.append((i,"standards",token))
            # Descriptive contrasts only. Their signs never select a source.
            ref = np.array([references[r[0]] for r in batch])
            score,near,far,error = np.array([r[2:] for r in batch]).T
            with np.errstate(divide="ignore"):
                logp = np.log(np.stack([r[1] for r in batch]))
            step = np.minimum(1.5,.45*ref*far)
            row.update(RatioLoss=loss,Pairs=len(batch),Tasks=len({r[0] for r in batch}),
                       LogBelow=float(_gain(logp,score,ref*near-error,-step).sum()),
                       LogAbove=float(_gain(logp,score,ref*far+error,step).sum()))
        if cases is not None:
            ratio = _number(ratio,"MarginRatio")
            if ratio < 1:
                raise ValueError("MarginRatio must bound the density ratio range by at least one")
            clean = _records(cases,old,reserved,True)
            batch = _panels(clean,old)
            panels.extend((i,r) for r in batch.values())
            tokens.append((i,"cases",_digest(enumerate(clean.itertuples(index=False,name=None))),
                           _digest(enumerate(cases.Origin))))
            row.update(MarginRatio=ratio,Panels=len(batch))
        info.append(row)
    linked = {}
    if "link_spread" in history:
        spread = history["link_spread"]
        if spread is not None:
            spread = _number(spread,"link_spread")
        site = policy["field"]
        if (panels or "ratio_spread" not in site or site["pairs"] % len(references)
                or not alpha or (spread is not None and not 0 <= spread <= 100)):
            raise ValueError("Link only calibration pairs with full fixed rounds, positive alpha and a valid spread")
        linked["link_spread"] = spread
        tokens.append(("link_spread",spread))
    token = _digest([(policy["id"], history["school"], year, uses, alpha, info, tokens)])
    policy.update(id=token, history=dict(school=history["school"], year=year, uses=uses, alpha=alpha, sources=info, **linked))
    return dict(masks=_deletions(sources.School,sources.Year), pairs=records, panels=panels,
                rows=[r.copy() for r in info], **linked)


def _slope_credit(policy, archive, alpha, probe=None):
    """Historical ratios are allowed to exceed today's ratio by the registered loss."""
    from ._slope import _gain
    if not archive:
        return None
    batch = [(i,r) for i,r in archive["pairs"] if probe is None or r[0]==probe]
    if not batch:
        return None
    site = policy["field"]
    ref = dict(zip(policy["probes"],site["reference"]))
    b = np.array([ref[r[0]] for _,r in batch])
    loss = np.array([archive["rows"][i]["RatioLoss"] for i,_ in batch])
    masks = archive["masks"][:,[i for i,_ in batch]]
    score,far,error = np.array([[r[2],r[4],r[5]] for _,r in batch]).T
    with np.errstate(divide="ignore"):
        logp = np.log(np.stack([r[1] for _,r in batch]))
    step = np.minimum(1.5,.45*b*far)

    def credit(value):
        base = (value+site["ratio_spread"])*b if probe is None else value
        logs = _gain(logp,score,(base+loss*b)*far+error,step)
        return _credit(logs,masks,alpha)
    return credit


def _transport(wrong, correct, ratio, limit, target):
    # Under an unsafe target, E_source[odds*C/K - W] <= 0.
    return np.log1p(.8*(target/(1.-target)*correct/ratio-wrong)/limit)


def _panel_credit(archive, policy, slope, width, limit, target, alpha):
    from ._local_risk import _bounds
    from ._matched_path import _vector_bounds
    rows = archive["rows"]
    credits = {}
    for index,(key,side,*_) in enumerate(_bounds(0.,0.,width)):
        logs = np.zeros(len(rows))
        batch = []
        for i,(a,b,grades) in archive["panels"]:
            _,_,possible,certain = _bounds(a,b,width)[index]
            if certain:
                batch.append((i,a if side=="pass" else -b,grades))
            elif possible:
                logs[i] += math.log(.2)
        if batch:
            ids, dist, data = zip(*batch)
            ratio = np.array([rows[i]["MarginRatio"] for i in ids])
            _,_,w,c = _vector_bounds(policy,np.stack(data),None,1 if side=="pass" else -1,
                                     np.array(dist)[:,None]*slope["vector"],limit,target)
            np.add.at(logs,np.asarray(ids),_transport(w,c,ratio,limit,target))
        for row,value in zip(rows,logs):
            row[key] = float(value)
        credits[key] = float(_credit(logs,archive["masks"],alpha))
    return credits


def _screens(frame, policy, reserved, width, log, report):
    from ._local_risk import _bounds
    from ._matched import _records, _panels
    if not report.RiskPassed.all():
        raise ValueError("Finish the four risk tests before collecting supplementary screens")
    reduced = dict(policy,anchors=1)
    data = _records(frame,reduced,reserved,True)
    for name,(a,b,grades) in _panels(data,reduced).items():
        strata = [k for k,_,_,certain in _bounds(a,b,width) if certain and k.startswith("near_")]
        if not strata or sum(r is not None for r in log[strata[0]])>=6:
            raise ValueError("Supply only outstanding near-cut screens with unambiguous truth")
        log[strata[0]].append((name,a,b,grades))
    return _digest(enumerate(frame.itertuples(index=False,name=None)))
