"""Blind ratings of the same work. Keep position evidence separate from severity."""
from functools import lru_cache
from math import sqrt

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import expit, softmax, stdtrit

from .._rubric import prepare, retained_selection
from . import engine
from ._selection import numeric_id_issue


def _estimate(values):
    """Conditional signed differences with half a unit win on each side."""
    d = np.abs(values)
    def equation(beta):
        return values.sum() - d @ np.tanh(d*beta/2) - np.tanh(beta/2)
    return brentq(equation, -60., 60.)


def _reader_check(abc, pair, reader):
    n = len(abc)
    common = dict(people=n, reader=reader, difference=pair, level=.95, hold_direction=True,
                  lower=None, upper=None, supports_formal_inference=False, use="withheld")
    def stop(reason, advice):
        return dict(common, reason=reason, summary=f"Hold the severity range. {advice}")
    if n < 12:
        return stop("few_people", "Arrange blind readings by one reference reader on at least 12 shared works from different people.")
    if (abc[:, 0] == abc[:, 1]).all():
        return stop("all_tied", "Check for copying and seek more independent work.")
    estimates, effects = [], []
    balance, guard, minority = 1., 0., n
    for marks in abc[:, :2].T:
        x = abc[:, 2] - marks
        wins, losses = int(sum(x > 0)), int(sum(x < 0))
        if wins+losses < 6 or min(wins, losses) == 0:
            return stop("weak_support", "Seek more independent work. Each comparison with the reference needs six disagreements and both directions.")
        minority = min(minority, wins, losses)
        balance = min(balance, 4*wins*losses/(wins+losses)**2)
        z = _estimate(x)
        d = np.abs(x)
        t = np.tanh(d*z/2)
        slope = ((d*d) @ (1-t*t) + 1-np.tanh(z/2)**2)/2
        effects.append((x-d*t)/slope)
        estimates.append(z)
        guard += (d.max()/slope)**2
    diff = estimates[0]-estimates[1]
    # Delete both contributions of one person together in the linearization.
    var = n*np.var(effects[0]-effects[1], ddof=1)
    if var <= 1.e-16:
        return stop("no_spread", "Check the pilot for identical grade patterns.")
    # Empirical small-sample precaution for a rare direction. Not an exact pivot.
    df = max(2, min(n-1, int(n*balance**2)))
    se = sqrt(var+guard)
    radius = float(stdtrit(df, .975))*se
    l, u = diff-radius, diff+radius
    hold = l <= 0 <= u or minority < 2
    text = "Hold the direction." if hold else "Confirm the direction independently."
    return dict(common, estimate=diff, lower=l, upper=u, width=u-l, df=df, se=se,
                hold_direction=hold, use="screening_only", reason=None, min_direction=minority,
                summary=f"{pair[0]} minus {pair[1]} severity. Exploratory 95% range [{l:.3f}, {u:.3f}] logits. {text}")


@lru_cache(maxsize=8192)
def _edge(d, observed, tail):
    """Exact tails of the sum of positive grade differences at fixed magnitudes."""
    weights = np.ones(1)
    for step in d:
        weights = np.pad(weights, (step, 0)) + np.pad(weights, (0, step))
        weights /= 2
    support = np.flatnonzero(weights)
    logw = np.log(weights[support])
    def limit(mask):
        return brentq(lambda b: softmax(logw+b*support)[mask].sum()-tail, -100., 100.)
    lo = -np.inf if not observed else limit(support >= observed)
    hi = np.inf if observed == support[-1] else limit(support <= observed)
    return lo, hi


def _relative(y, i, j, gaps):
    """A regularized composite fit for display only. Each reader compares each pair once."""
    pair, reader = np.nonzero(np.isfinite(gaps) & (gaps != 0))
    a, b = i[pair], j[pair]
    x = gaps[pair,reader]
    weight = 1/(np.isfinite(y).sum(0)[reader]-1)
    def objective(z):
        t = x*(z[b]-z[a])
        term = weight*x*expit(t)
        grad = np.bincount(b,term,len(z))-np.bincount(a,term,len(z))
        return weight @ np.logaddexp(0,t) + z@z/18, grad+z/9
    fit = minimize(objective,np.zeros(len(y)),jac=True,method="L-BFGS-B",
                   options={"ftol":1.e-12,"gtol":1.e-8})
    if fit.success:
        return fit.x-fit.x.mean()
    return None


def _span_floor(y, banks, split):
    """A lower confidence limit for the largest span, using independent directional checks."""
    if not split or split >= y.shape[1]:
        return 0.
    first = y[:,:split]
    count = np.isfinite(first).sum(1)
    rank = np.nansum(first,axis=1)/np.maximum(1,count)
    steps = []
    for bank in sorted(set(banks)):
        members = np.flatnonzero((banks==bank)&(count>0))
        order = members[np.argsort(rank[members],kind="stable")]
        for a,b in zip(order[:len(order)//2],order[::-1]):
            if rank[b] > rank[a]:
                row = y[b,split:]-y[a,split:]
                steps.extend(int(v) for v in row if np.isfinite(v) and v)
    if not steps:
        return 0.
    lo,_ = _edge(tuple(sorted(map(abs,steps))),sum(max(x,0) for x in steps),.025)
    return max(0.,lo)


def _positions(y):
    """Simultaneous bounds on x_i minus x_j. Missing readings are NaN."""
    n = len(y)
    upper = np.full((n,n), np.inf)
    np.fill_diagonal(upper, 0.)
    lap = np.zeros((n,n))
    ii,jj = np.triu_indices(n, 1)
    gaps = y[ii]-y[jj]
    # Count planned links before conditioning on any marks or ties.
    # Paths can use either orientation. Spend .025 across both tails of all
    # links together, reserving .025 for the independent split lower bound.
    tail = .0125 / max(1, np.isfinite(gaps).any(axis=1).sum())
    for i,j,row in zip(ii,jj,gaps):
        x = row[np.isfinite(row) & (row != 0)].astype(int)
        if not len(x):
            continue
        l,u = _edge(tuple(sorted(map(int, abs(x)))), int(x[x>0].sum()), float(tail))
        upper[i,j], upper[j,i] = u, -l
        lap[i,j] = lap[j,i] = -len(x)
    # Every path gives another valid upper bound on the joint event.
    for k in range(n):
        np.minimum(upper, upper[:,k,None]+upper[None,k,:], out=upper)
        if np.any(upper.diagonal() < -1.e-9):
            return None, None
    np.fill_diagonal(lap, -lap.sum(1))
    if np.linalg.matrix_rank(lap) < n-1:
        return None, upper
    return _relative(y,ii,jj,gaps), upper


def _location_report(frame, banks, limit, split):
    if len(frame.columns)>1 and frame.T.duplicated().any():
        return dict(reason="identical_reference_profiles", positions=[], widths=[], level=.95,
                    summary="Hold group limits. Check identical reference profiles for repeated ratings.")
    point, upper = _positions(frame.to_numpy(dtype=float))
    positions, widths = [], []
    if upper is None:
        return dict(reason="conflicting_limits", positions=[], widths=[], level=.95,
                    summary="Check conflicting reference ratings. Hold all position claims.")
    def number(value):
        return float(value) if np.isfinite(value) else None
    for i,key in enumerate(frame.index):
        positions.append(dict(person=key, bank=banks[i], readings=int(frame.iloc[i].count()),
            estimate=None if point is None else float(point[i]),
            lower=number(-upper[:,i].mean()), upper=number(upper[i].mean())))
    for name in sorted(set(banks)):
        group = np.flatnonzero(banks==name)
        bounds = upper[np.ix_(group,group)]
        lo, hi = max(0.,float(-bounds.min())), number(bounds.max())
        status = "not_checked"
        if len(group) < 2:
            status = "single_work"
        elif limit is not None:
            status = ("above_limit" if lo > limit else "within_limit"
                      if hi is not None and hi <= limit else "inconclusive")
        widths.append(dict(bank=name, people=len(group), lower=lo, upper=hi, status=status,
                     estimate=None if point is None else float(np.ptp(point[group]))))
    floor = _span_floor(frame.to_numpy(dtype=float), banks, split)
    floor = max(floor, max(t["lower"] for t in widths))
    ceiling = number(max(t["upper"] if t["upper"] is not None else np.inf for t in widths))
    span = dict(lower=floor, upper=ceiling, level=.95, status="not_checked")
    if ceiling is not None and ceiling < floor:
        span.update(status="conflict", lower=None, upper=None)
        text = "Check conflicting benchmark limits."
    elif limit is not None and floor > limit:
        span.update(status="above_limit")
        text = f"At least one group exceeds the proposed span of {limit:g} logits."
    elif any(t["status"]=="single_work" or t["upper"] is None for t in widths):
        text = "Group span unresolved. Get independent ratings of the same works before using a span limit."
    elif limit is None:
        text = "Check the simultaneous group limits before using the benchmarks."
    elif all(t["status"]=="within_limit" for t in widths):
        span.update(status="within_limit")
        text = "The observed benchmark groups meet the span limit."
    else:
        text = "The proposed group span is inconclusive."
    if limit is not None and span["status"] == "not_checked":
        span["status"] = "inconclusive"
    return dict(span=span, reason=None if point is not None else "disconnected_positions", positions=positions,
                widths=widths, max_width=limit, level=.95, summary=text)


def _plan(panel, options):
    """The plan travels with the ratings through a relabeling. Never break ties by ID."""
    primary = options.get("primary_reader")
    if primary is None and len(panel.columns) == 1:
        primary = panel.columns[0]
    if primary is not None and (not isinstance(primary, str) or primary not in panel.columns):
        raise ValueError("primary_reader must identify a reference reader in the plan")
    groups, order = options.get("reader_groups"), options.get("person_order")
    if groups is None and order is None:
        return primary, panel, 0
    if (not isinstance(groups, (list, tuple)) or len(groups) != 2
            or any(not isinstance(g, (list, tuple)) or not g for g in groups)):
        raise ValueError("Give nonempty selection and confirmation reader_groups")
    readers = [*groups[0], *groups[1]]
    for labels, expected, name in ((readers, panel.columns, "reader_groups"),
                                   (order, panel.index, "person_order")):
        if (not isinstance(labels, (list, tuple)) or len(labels) != len(expected)
                or any(not isinstance(x, str) for x in labels) or set(labels) != set(expected)):
            raise ValueError(f"Specify every observed ID exactly once in the prespecified {name}")
    return primary, panel.loc[list(order), readers], len(groups[0])


def assess(options, rows, marks, pair, columns, scale, endpoints, block, evidence, finite):
    from .rater_contrast import _observed_assignments
    person, facets, reader, grade = columns
    ref = options["independent_reference"]
    if set(options)-{"independent_reference", "max_width", "primary_reader", "reader_groups", "person_order"}:
        raise ValueError("Use only the reference grades, span limit and prespecified reader or work roles")
    limit = finite(options["max_width"], "max_width") if "max_width" in options else None
    if limit is not None and limit < 0:
        raise ValueError("Use a nonnegative max_width in logits")
    if evidence["Review"] in ("repeated_cells","identical_profiles"):
        block = block or evidence["Review"]
    if block:
        return dict(reason=block, use="withheld", hold_direction=True, lower=None, upper=None,
                    supports_formal_inference=False,
                    summary="Hold the comparison. Check assignment, returns, repeated records and independent scoring.")
    required = {person, *facets, grade}
    if ("Boundary" in required or not isinstance(ref, pd.DataFrame) or not ref.columns.is_unique
            or set(ref) not in (required, required|{"Boundary"}) or ref.empty or ref.isna().any().any()):
        raise ValueError("Use complete reference ratings with the same columns and an optional Boundary group")
    if retained_selection(ref, None) not in (None,"planned"):
        raise ValueError("Plan reference ratings before scoring")
    low, high = endpoints
    levels = scale["rating_levels"] if scale else None
    missing = scale["missing_codes"] if scale else None
    ref,_,_,_ = prepare(ref,grade,None if levels else low,None if levels else high,levels or None,missing or None)
    frame, scores, keep = _observed_assignments(ref,person,facets,grade,low,high)
    if not keep.all() or high-low > 50:
        raise ValueError("Use complete independent ratings on the same scale of at most 51 categories")
    for key in frame:
        if issue := numeric_id_issue(frame[key], rows[key].astype(str)):
            raise ValueError(issue)
        frame[key] = engine.normalized_rating_ids(frame[key])
    if set(frame[reader]).intersection(rows[reader]):
        raise ValueError("Use separate reference readers outside the original roster")
    keys = [key for key in rows if key != reader]
    frame = frame.reset_index(drop=True)
    if frame.duplicated(["Person",reader]).any() or frame[keys].drop_duplicates().Person.duplicated().any():
        raise ValueError("Use one planned performance and criterion per person, once per reference reader")
    bank = engine.normalized_rating_ids(ref["Boundary"]).to_numpy() if "Boundary" in ref else np.repeat("All",len(frame))
    groups = pd.Series(bank,index=frame.Person)
    if groups.groupby(level=0).nunique().max() > 1:
        raise ValueError("Use one prespecified Boundary group per person")
    panel = frame.assign(Score=scores).pivot(index="Person",columns=reader,values="Score")
    chosen, panel, split = _plan(panel, options)
    ids = frame[keys].drop_duplicates().sort_values("Person")
    target = rows.assign(Score=marks)
    target = target[target[reader].isin(pair)].merge(ids,on=keys,how="inner")
    if len(target)!=2*len(ids) or target.duplicated(["Person",reader]).any():
        raise ValueError("Both readers must score the same person, work and criterion as the reference")
    peers = target.pivot(index="Person",columns=reader,values="Score").loc[panel.index,list(pair)]
    banks = groups.groupby(level=0).first().loc[panel.index].to_numpy()
    location = _location_report(panel, banks, limit, split)
    location["span_method"] = "joint_and_split" if split else "joint_only"
    if split:
        location.update(selection_readers=tuple(panel.columns[:split]),
                        confirmation_readers=tuple(panel.columns[split:]), person_order=tuple(panel.index))
    elif panel.shape[1] > 1:
        location["summary"] += " Joint limits only. No independent split was specified."
    if chosen is None:
        return dict(reader=None, people=None, difference=pair, reference_readings=len(frame),
                    locations=location, reason="primary_reader_required", use="withheld",
                    lower=None, upper=None, supports_formal_inference=False, hold_direction=True,
                    summary="Hold severity. Specify the primary reader designated before scoring. "
                            + location["summary"])
    matched = peers.join(panel[chosen]).dropna()
    check = _reader_check(matched.to_numpy(dtype=float), pair, chosen)
    n = len(matched)
    lead = f"Reference reader {chosen}, {n} shared performances. "
    return dict(check, locations=location, reference_readings=len(frame),
                observed_gap=float((matched[pair[0]]-matched[pair[1]]).mean()),
                summary=lead+check["summary"]+" "+location["summary"])
