"""Two readers per work. Keep the display concealed until both first marks are locked."""
from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd

from ._core._selection import numeric_id_issue
from ._core.bias_analysis import adjust_p_values
from ._core.presentation_order import schedule_ids
from ._double import _integer
from ._scoring_experiment import _ARMS


def _keys(frame, person, rater):
    if (not isinstance(frame, pd.DataFrame) or frame.empty or not frame.columns.is_unique or
            not {person,rater}.issubset(frame) or person == rater or
            {person,rater}.intersection({"Rubric","Display","LockedAt","DisplayAt","FinishedAt","DisplayedGrade"})):
        raise ValueError("Supply distinct person and reader columns in a nonempty table")
    keys = pd.MultiIndex.from_arrays([schedule_ids(frame[col]) for col in (person, rater)])
    if not keys.is_unique:
        raise ValueError("Use one record per person and reader")
    return keys


def _pairs(keys):
    # Keep the order of works in the master plan. A reader label can
    # reverse both differences, but cannot change block membership.
    rows = {}
    for i, (who, _) in enumerate(keys):
        rows.setdefault(who, []).append(i)
    if any(len(v) != 2 for v in rows.values()):
        raise ValueError("Preassign exactly two different readers to each person")
    readers = keys.get_level_values(1)
    blocks = {}
    for a,b in rows.values():
        if readers[a] > readers[b]:
            a,b = b,a
        blocks.setdefault((readers[a], readers[b]), []).append((a,b))
    return {pair:np.asarray(v) for pair,v in blocks.items()}


def _plan(roster, person, rater, seed):
    blocks = _pairs(_keys(roster, person, rater))
    rng = np.random.default_rng(_integer(seed, "seed", 0))
    arm = np.empty(len(roster), dtype=int)
    for ix in blocks.values():
        if len(ix) < 8:
            raise ValueError("Each reader pair needs at least eight works for four covariances")
        codes = np.resize(rng.permutation(4), len(ix))
        rng.shuffle(codes)
        arm[ix] = codes[:,None]
    plan = roster[[person, rater]].copy()
    plan[["Rubric","Display"]] = np.asarray(_ARMS)[arm]
    return plan


def _values(frame, col):
    if col not in frame or frame[col].dtype.kind in "bcmM":
        raise ValueError(f"Supply a real numeric column for {col}")
    s = frame[col]
    if s.dtype.kind == "O" and any(isinstance(x, (bool, np.bool_, complex)) for x in s):
        raise ValueError(f"Supply real numeric values for {col}")
    a = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(a).all():
        raise ValueError(f"Reconcile missing or invalid values in {col}")
    return a


def _grades(frame, col, lo, hi):
    a = _values(frame, col)
    if not ((a == np.floor(a)) & (a >= lo) & (a <= hi)).all():
        raise ValueError(f"Use integer rubric categories for {col}")
    return a


def _bounds(raw, grade, cut):
    # The mark reaches the boundary exactly when raw >= threshold.
    return (raw[grade < cut].max(initial=-np.inf),
            raw[grade >= cut].min(initial=np.inf))


def _conversion(cal, keys, data, readers, criteria, signals, lo, hi):
    if "Rubric" not in cal or not cal.Rubric.isin(["original","revised"]).all():
        raise ValueError("Record original or revised Rubric on calibration works")
    if "Display" not in cal or not cal.Display.eq("hidden").fillna(False).all():
        raise ValueError("Use calibration works with the first grade hidden")
    ref = keys.get_level_values(1).to_numpy()
    rows = []
    flags = np.zeros((len(data), 2), dtype=bool)
    uncertain = np.zeros_like(flags)
    groups = pd.DataFrame(dict(reader=readers, version=data.Rubric.to_numpy()))
    for j,(label,signal) in enumerate(zip(criteria,signals,strict=True)):
        cr, cg = _values(cal, signal), _grades(cal, label, lo, hi)
        raw, grade = _values(data, signal), _grades(data, label, lo, hi)
        for (reader,version), ix in groups.groupby(["reader","version"]).indices.items():
            use = (ref == reader) & cal.Rubric.eq(version).to_numpy(dtype=bool)
            if not use.any():
                raise ValueError("Calibrate each reader under each rubric on separate works")
            for cut in range(lo+1, hi+1):
                low, high = _bounds(cr[use], cg[use], cut)
                if low >= high:
                    raise ValueError(f"Inconsistent calibration for {reader}, {version}, {label}, {cut}")
                v = raw[ix]
                bad = np.where(grade[ix] >= cut, v <= low, v >= high)
                flags[ix,j] |= bad
                uncertain[ix,j] |= (v > low) & (v < high)
                row = dict(Reader=reader, Rubric=version, Criterion=label, Boundary=cut,
                           Calibration=int(use.sum()), LowerOpen=low, UpperClosed=high)
                # Several individually possible grades can contradict one another.
                for display in ("hidden","shown","combined"):
                    subset = ix if display == "combined" else ix[data.Display.to_numpy()[ix]==display]
                    left,right = _bounds(raw[subset], grade[subset], cut)
                    row[display.title()+"Compatible"] = max(low,left) < min(high,right)
                rows.append(row)
    return pd.DataFrame(rows), flags, uncertain & ~flags


# Codes are original/hidden, original/shown, revised/hidden, revised/shown.
_SIMPLE = (("display_original",1,0), ("display_revised",3,2),
           ("revision_hidden",2,0), ("revision_shown",3,1))
_TARGETS = ("half_covariance","x_mean","y_mean","y_incompatible")


def _moments(z):
    # Each row is one independent work, including both readers.
    n = len(z)
    centered = z-z.mean(axis=0)
    products = centered[:,0]*centered[:,1]/2
    point = np.r_[products.sum()/(n-1), z[:,2:].mean(axis=0)]
    influence = np.column_stack([products, z[:,2:]])
    variance = influence.var(axis=0, ddof=1)/n
    # Delete one work at a time. Two works leave no covariance estimate.
    variance[0] = variance[0]*(n/(n-2))**2 if n>2 else np.nan
    return point,variance


def _shuffle(z, n, draws, rng):
    # Preserve the two observed arm sizes within this reader pair.
    m = len(z)-n
    centered = z-z.mean(axis=0)
    sums = np.column_stack([centered, centered[:,0]*centered[:,1]])
    total = sums.sum(axis=0)
    out = np.empty((draws,4))
    batch = max(1, 500_000//len(z))
    for start in range(0, draws, batch):
        stop = min(start+batch, draws)
        indices = rng.permuted(np.broadcast_to(np.arange(len(z)), (stop-start,len(z))), axis=1)
        a = sums[indices[:,:n]].sum(axis=1)
        b = total-a
        def cov(v, size):
            return (v[:,-1]-v[:,0]*v[:,1]/size)/(2*(size-1))
        out[start:stop,0] = cov(a,n)-cov(b,m)
        out[start:stop,1:] = a[:,2:-1]/n-b[:,2:-1]/m
    return out


def _analyze(blocks, draws, seed):
    rng = np.random.default_rng(seed)
    sizes = np.array([sum(map(len, cells)) for cells in blocks])
    weights = sizes/sizes.sum()
    point = np.zeros((4,4))
    variance = np.zeros_like(point)
    shuffled = np.zeros((len(_SIMPLE), draws, 4))
    for weight, cells in zip(weights, blocks, strict=True):
        for j,z in enumerate(cells):
            p,v = _moments(z)
            point[j] += weight*p
            variance[j] += weight**2*v
        for j,(_,a,b) in enumerate(_SIMPLE):
            if draws:
                shuffled[j] += weight*_shuffle(np.vstack([cells[a],cells[b]]),len(cells[a]),draws,rng)
    rows = []
    for i,(label,a,b) in enumerate((*_SIMPLE, ("display_interaction",3,2))):
        gap = point[a]-point[b]
        var = variance[a]+variance[b]
        p = np.full(4,np.nan)
        if i == len(_SIMPLE):
            gap -= point[1]-point[0]
            var += variance[0]+variance[1]
        elif draws:
            # Allow for cancellation in ties without imposing a measurement unit.
            scale = np.maximum(abs(shuffled[i]).max(axis=0), abs(gap))
            extreme = abs(shuffled[i]) >= abs(gap)-1.e-12*scale
            p = (1+extreme.sum(axis=0))/(1+draws)
        for j,name in enumerate(_TARGETS):
            rows.append((label,name,gap[j],np.sqrt(var[j]),p[j]))
    frame = pd.DataFrame(rows, columns=["Contrast","Quantity","Estimate","SE","P"])
    frame["HolmP"] = np.nan
    simple = frame.Contrast != "display_interaction"
    frame.loc[simple,"HolmP"] = adjust_p_values(frame.P[simple])
    return point,frame


def _align(frame, keys, person, rater):
    found = _keys(frame,person,rater)
    order = found.get_indexer(keys)
    if len(found)!=len(keys) or min(order)<0:
        raise ValueError("Reconcile missing or unexpected reader assignments with the master plan")
    return frame.iloc[order].reset_index(drop=True)


def _codes(frame):
    if not {"Rubric","Display"}.issubset(frame):
        raise ValueError("Record both Rubric and Display")
    arms = pd.MultiIndex.from_tuples(_ARMS)
    code = arms.get_indexer(pd.MultiIndex.from_frame(frame[["Rubric","Display"]]))
    if min(code)<0:
        raise ValueError("Use original/revised and hidden/shown")
    return code


def _master(plan, person, rater):
    keys = _keys(plan,person,rater)
    pairs = _pairs(keys)
    arm = _codes(plan)
    for ix in pairs.values():
        a,b = ix.T
        if not np.array_equal(arm[a],arm[b]):
            raise ValueError("Give both readers the same condition on each work")
        n = np.bincount(arm[a],minlength=4)
        if min(n)<2 or np.ptp(n)>1:
            raise ValueError("Use balanced arms with at least two works per arm and reader pair")
    return keys,pairs,arm


def _first(locked, keys, person, rater, arm, x, signal, lo, hi):
    table = _align(locked,keys,person,rater)
    if {"Display","DisplayedGrade"}.intersection(table):
        raise ValueError("Keep Display out of the first-mark file")
    if "Rubric" not in table or not table.Rubric.eq(np.asarray(_ARMS)[arm,0]).fillna(False).all():
        raise ValueError("Verify the rubric at the first lock")
    return _grades(table,x,lo,hi), _values(table,signal), _values(table,"LockedAt")


def _range(low, high):
    lo = _integer(low, "rating_min", -(2**52-1))
    hi = _integer(high, "rating_max", lo+1)
    if hi-lo>20 or hi>=2**52:
        raise ValueError("Use small integer grade codes on at most 21 categories")
    return lo,hi


def prepare_second_criterion(locked: pd.DataFrame, *, planned_assignments: pd.DataFrame,
                             person: str, rater: str, first_grade: str, first_signal: str,
                             rating_min: int, rating_max: int) -> pd.DataFrame:
    """Prepare the second-stage sheet only after all first marks are locked.

    Give each reader only their own rows. DisplayedGrade contains that
    reader's first grade when shown and is blank when hidden. Record the
    actual display separately. This does not enforce access control.
    """
    names = [person,rater,first_grade,first_signal,"LockedAt","Rubric","Display","DisplayedGrade"]
    if len(set(names))!=len(names):
        raise ValueError("Use distinct column names for each role")
    keys, _, arm = _master(planned_assignments,person,rater)
    grade, _, _ = _first(locked,keys,person,rater,arm,first_grade,first_signal,
                         *_range(rating_min,rating_max))
    result = planned_assignments[[person,rater,"Rubric","Display"]].reset_index(drop=True)
    result["DisplayedGrade"] = np.where(arm%2,grade,np.nan)
    return result


def _changes(table):
    # Each threshold lies strictly above the lower endpoint and may
    # equal the upper. Both endpoints of the difference are open.
    keys = ["Reader","Criterion","Boundary"]
    by = table.set_index(keys+["Rubric"])
    old,new = (by.xs(label,level="Rubric") for label in ("original","revised"))
    low = new.LowerOpen-old.UpperClosed
    high = new.UpperClosed-old.LowerOpen
    direction = np.select([low>=0,high<=0],["higher","lower"],default="unresolved")
    return pd.DataFrame(dict(LowerOpen=low,UpperOpen=high,Revised=direction)).reset_index()


def compare_reader_experiment(data: pd.DataFrame, *, person: str, rater: str,
                              criteria: Sequence[str], signals: Sequence[str],
                              rating_min: int, rating_max: int, calibration: pd.DataFrame,
                              planned_assignments: pd.DataFrame, locked: pd.DataFrame,
                              design: Literal["randomized", "unknown"] = "unknown",
                              permutations: int = 4999, seed: int = 0) -> dict:
    """Separate changes in recorded measurements and conversion to grades.

    Use two preassigned readers per independent work. Supply independent
    hidden calibration works under both rubrics. Record the two criterion
    grades and the corresponding measurements made before conversion.
    Keep an independent X record with LockedAt. Record DisplayAt and
    FinishedAt and the actual DisplayedGrade on the returned rows. Times are numeric on one clock.

    Select randomized only after checking the actual procedure. Monte
    Carlo tests concern sharp nulls for the four simple contrasts, with
    Holm adjustment. The interaction has a work jackknife SE only.
    """
    if design not in ("unknown","randomized"):
        raise ValueError("Specify randomized or unknown design")
    if not all(isinstance(v,(list,tuple)) and len(v)==2 for v in (criteria,signals)):
        raise ValueError("Supply two grade and two measurement columns in scoring order")
    names = [person,rater,*criteria,*signals,"LockedAt","DisplayAt","FinishedAt","DisplayedGrade","Rubric","Display"]
    if not all(isinstance(s,str) and s.strip() for s in names) or len(set(names)) != len(names):
        raise ValueError("Use distinct column names for each role")
    lo,hi = _range(rating_min,rating_max)
    draws = _integer(permutations, "permutations")
    seed = _integer(seed, "seed", 0)
    keys,pairs,arm = _master(planned_assignments,person,rater)
    readers = keys.get_level_values(1).to_numpy()
    cal = _keys(calibration,person,rater)
    if not cal.get_level_values(0).intersection(keys.get_level_values(0)).empty:
        raise ValueError("Use separate calibration people outside the planned experiment")
    issue = (numeric_id_issue(calibration[person], keys.get_level_values(0))
             or numeric_id_issue(planned_assignments[person], cal.get_level_values(0)))
    if issue:
        raise ValueError(issue)
    data = _align(data,keys,person,rater)
    if not np.array_equal(arm,_codes(data)):
        raise ValueError("Observed rubric or display does not match the master plan")
    first,signal,lock = _first(locked,keys,person,rater,arm,criteria[0],signals[0],lo,hi)
    if not np.array_equal(first,_grades(data,criteria[0],lo,hi)) or not np.array_equal(
            signal,_values(data,signals[0])):
        raise ValueError("The first mark or its measurement changed after locking")
    revealed = arm%2==1
    if ("DisplayedGrade" not in data or not data.loc[~revealed, "DisplayedGrade"].dropna().eq("").all()
            or not np.array_equal(_grades(data.loc[revealed],"DisplayedGrade",lo,hi),first[revealed])):
        raise ValueError("Record only the reader's own first grade when shown and a blank when hidden")
    show, finish = _values(data,"DisplayAt"), _values(data,"FinishedAt")
    if not (show<finish).all():
        raise ValueError("Finish the second mark after the display decision")
    conversions, bad, unsure = _conversion(calibration,cal,data,readers,criteria,signals,lo,hi)
    raw = np.column_stack([_values(data,c) for c in signals])
    grades = np.column_stack([_grades(data,c,lo,hi) for c in criteria])
    rows, blocks = [], []
    for (r,s), ix in pairs.items():
        a,b = ix.T
        if np.any(lock[ix].max(axis=1) >= show[ix].min(axis=1)):
            raise ValueError("Lock both first marks before revealing the display condition")
        z = np.column_stack([raw[a]-raw[b], grades[ix].mean(axis=1),bad[ix,1].mean(axis=1)])
        cells = []
        for j,(rubric,display) in enumerate(_ARMS):
            chosen = arm[a]==j
            ids = ix[chosen]
            v = z[chosen]
            cells.append(v)
            means = v[:,2:].mean(axis=0)
            rows.append(dict(Reader1=r,Reader2=s,Rubric=rubric,Display=display,Works=len(v),
                HalfCovariance=np.cov(v[:,:2].T)[0,1]/2, HalfVarianceX=v[:,0].var(ddof=1)/2,
                HalfVarianceY=v[:,1].var(ddof=1)/2, XMean=means[0], YMean=means[1],
                XIncompatible=bad[ids,0].mean(), YIncompatible=means[2],
                XAmbiguous=unsure[ids,0].mean(), YAmbiguous=unsure[ids,1].mean(),
                TieRate=(grades[ids,0]==grades[ids,1]).mean()))
        blocks.append(cells)
    if design == "unknown":
        draws = 0
    point,contrasts = _analyze(blocks,draws,seed)
    if not np.isfinite(point).all() or np.isinf(contrasts.SE).any():
        raise ValueError("Use a smaller common unit for the measurements")
    if not draws:
        contrasts["SE"] = np.nan
    return dict(arms=pd.DataFrame(rows), contrasts=contrasts, thresholds=conversions,
                threshold_changes=_changes(conversions), criteria=tuple(criteria),
                signals=tuple(signals), permutations=draws, seed=seed,
                reason="" if draws else "design_unknown", use="screening_only" if draws else "descriptive",
                interpretation="Compare changes in pre-conversion covariance and conflicts with "
                    "calibration separately. Shared changes can cancel. A conflict need not "
                    "identify a change in the scoring rule.")
