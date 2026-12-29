"""A fixed, independent cross-scoring experiment before borrowing historical pairs."""

import numpy as np
import pandas as pd

from scipy.special import softmax

from ._field import _align, _metadata
from ._matched import _conditional
from ._matched_path import _convolve
from ._review_checks import _digest


def _assignment(policy):
    rows = []
    t = len(policy["probes"])
    base = _metadata(policy)
    if "distances" in policy["field"]:
        base["Distance"] = policy["field"]["distances"]
    for src in policy["history"]["sources"]:
        for wave in range(policy["field"]["pairs"]//t):
            rows.append(base.assign(Round=wave+1, TargetID=policy["id"],
                                    Epoch=src["Epoch"],PolicyID=src["PolicyID"]))
    return pd.concat(rows,ignore_index=True)


def _tail(law, scores):
    """Exact lower tail at the fixed sample size. Include the observed cell."""
    batch = scores.shape[:-1]
    p = np.ones((int(np.prod(batch)),1))
    for q in np.moveaxis(law,-2,0):
        p = _convolve(p,q.reshape(len(p),-1))
    return p.cumsum(1)[np.arange(len(p)),scores.sum(-1).ravel()].reshape(batch).clip(0.,1.)


def _test(old, current, laws, reference, near, loss, spread, residual):
    # Condition on both pair sums and the combined high score. At the null
    # boundary, larger historical excess makes the old high score stochastically larger.
    if spread is not None and spread>loss:
        return np.ones(current.shape[:-2])
    length = current.shape[-2]
    tasks = len(laws)
    j = np.arange(length)%tasks
    prior = laws[j,old.sum(-1)]
    local = laws[j,current.sum(-1)]
    observed = old[...,0]
    x = np.arange(laws.shape[-1])
    idx = (observed+current[...,0])[...,None]-x
    opposite = np.take_along_axis(local,idx.clip(0,len(x)-1),axis=-1)
    slope = (loss-(spread or 0.))*reference[j]*near-4*residual
    with np.errstate(divide="ignore"):
        logp = np.where((idx>=0)&(idx<len(x)),np.log(prior)+np.log(opposite),-np.inf)
    law = softmax(logp+slope[...,None]*x,axis=-1)
    if spread is None:
        return np.maximum.reduce([_tail(law[...,k::tasks,:],observed[...,k::tasks]) for k in range(tasks)])
    return _tail(law,observed)


def _verify(policy, archive, standards, links):
    rows = archive["rows"]
    for r in rows:
        r.update(LinkStatus="pending",LinkPairs=0,LinkP=1.)
    if links is None:
        return "pending",None
    if (not isinstance(standards,pd.DataFrame) or len(standards)!=policy["field"]["pairs"]
            or not isinstance(links,pd.DataFrame) or not links.columns.is_unique
            or set(links)!=set(standards)|{"TargetID"} or len(links)!=len(rows)*len(standards)
            or not links.TargetID.eq(policy["id"]).fillna(False).all()):
        raise ValueError("Match every registered pair to one original grade pair per source and target plan")
    # The target pair IDs are deliberately shared here, never with the archive
    # used for calibration. The regular calibration validator reserves them.
    from ._review_checks import _strings
    _strings(standards,"Probe","PolicyID","HighID","LowID")
    _strings(links,"Probe","Epoch","PolicyID","HighID","LowID","TargetID")
    base = _align(standards,policy,set(),pairs=True)
    # Validate the target before indexing conditional tables.
    from ._slope import _pair_data
    _pair_data(base,policy,set())
    current = base[["High","Low"]].to_numpy(int)
    names = ["HighID","LowID","Probe","DistanceLower","DistanceUpper"]
    laws = np.stack([_conditional(a,1) for a in policy["steps"]])
    ref = np.array(policy["field"]["reference"])
    for r in rows:
        part = links.loc[links.Epoch==r["Epoch"]].drop(columns="TargetID")
        old = dict(policy,field=dict(policy["field"],epoch=r["Epoch"]))
        data = _align(part,old,set(),pairs=True)
        if (not data.PolicyID.eq(r["PolicyID"]).fillna(False).all()
                or not data[names].reset_index(drop=True).equals(base[names].reset_index(drop=True))):
            raise ValueError("Keep linked originals, distances, order and source policy identical")
        value = float(_test(data[["High","Low"]].to_numpy(int),current,laws,ref,
                            base.DistanceLower.to_numpy(float),r["RatioLoss"],
                            archive["link_spread"],policy["residual"]))
        passed = value < policy["history"]["alpha"]-1.e-12
        r.update(LinkStatus="verified" if passed else "unresolved",LinkPairs=len(data),
                 LinkP=value)
    # Keep the linked scores out of the historical product. Conditional on
    # them and the local scores, the separate archive still has mean credit <= 1.
    status = "verified" if all(r["LinkStatus"]=="verified" for r in rows) else "local_only"
    return status,_digest(enumerate(links.itertuples(index=False,name=None)))
