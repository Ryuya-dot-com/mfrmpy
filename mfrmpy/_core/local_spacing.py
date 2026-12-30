"""Independent local calibration of adjacent threshold spacings."""
from math import cosh, log, sqrt, tanh

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import gammaln, softmax, stdtrit

from .._rubric import prepare, retained_selection
from .engine import normalized_rating_ids
from ._selection import numeric_id_issue


def _invert(counts, observed, alpha):
    """Conditional exponential family with counts in consecutive integer support."""
    weights = -sum(gammaln(x+1) for x in counts)
    j = np.arange(len(weights))-observed
    def root(side):
        def residual(effect):
            p = softmax(weights+effect*j)
            if side == 0:
                return p @ j
            return p[side*j >= 0].sum()-alpha/2
        return brentq(residual, -100., 100.)
    # Reverse the sign. At fixed total, a wider spacing moves mass to smaller j.
    return (None if j[-1] == 0 else -root(-1),
            None if j[0] == 0 else -root(1),
            None if not j[0]*j[-1] else -root(0))


def _adjacent(first, second, alpha):
    n, x = first
    m, y = second
    start = max(0, x+y-n)
    j = np.arange(start, min(m, x+y)+1)
    i = x+y-j
    return _invert((i, n-i, j, m-j), y-start, alpha)


def _single(a, b, c, alpha):
    # Conditional trinomial given the number and sum of the three local grades.
    start = max(0, c-a)
    j = np.arange(start, c+b//2+1)
    return _invert((a-c+j, b+2*c-2*j, j), c-start, alpha)


def _paired_banks(banks, width):
    """U-statistics from distinct people, jackknifed by independent person."""
    df = min(map(len, banks))-1
    if df < 5:
        return dict(reason="few_people", summary="Use at least six independent people per bank.")
    totals = np.zeros(2)
    cov = np.zeros((2, 2))
    for grades in banks:
        n = len(grades)
        # Ordered pairs of different people. Remove both roles on each deletion.
        left = (grades[:, :1] == [0, 1]).astype(float)
        right = (grades[:, 1:] == [1, 0]).astype(float)
        x, y = left.sum(0), right.sum(0)
        num = x*y-(left*right).sum(0)
        removed = left*y+right*x-2*left*right
        full = num/(n-1)
        totals += full
        deleted = n*(num-removed)/((n-1)*(n-2))
        cov += ((n-1)/n)*((deleted-full).T @ (deleted-full))
    a, b = totals
    matrix = np.outer(totals, totals)-stdtrit(df, .975)**2*cov
    c, v, u = matrix.flat[[0, 1, 3]]
    det = v*v-u*c
    if min(c, v, u) <= 0 or det <= (1.e-7*max(1., a*b))**2:
        return dict(reason="weak_support", summary="Hold the pilot range. Seek more independent benchmark work near each boundary.")
    low, high = log(c/(v+sqrt(det))), log((v+sqrt(det))/u)
    # Bound attenuation from the span of performance within each bank.
    m = len(banks)
    fraction = 1-m*tanh(width/4)*tanh(m*width/4)
    def pad(x):
        return min(width, max(x, 0)*(1/fraction-1)) if fraction > 0 else width
    low -= pad(-low)
    high += pad(high)
    return dict(lower=low, upper=high, width=high-low, level=.95, df=df,
                hold_direction=low <= 0 <= high, use="screening_only",
                supports_formal_inference=False, reason=None,
                summary=f"Pilot only. Exploratory 95% severity range [{low:.3f}, {high:.3f}] logits."
                        + (" Small banks. Check stability in new people." if df < 11 else ""))


def calibrate(options, pair, columns, scale, endpoints, excluded, finite):
    """Condition on the original roster. Never use the external band to narrow a result."""
    allowed = {"pilot", "pilot_reader", "distance", "width", "external", "tolerance", "drift"}
    if not options or set(options)-allowed or "pilot" not in options:
        raise ValueError("Supply a pilot and optional distance, width, external with tolerance, or drift")
    def number(x, name):
        value = finite(x, name)
        if not 0 <= value <= 50:
            raise ValueError(f"Use {name} between 0 and 50 logits")
        return value
    def interval(name):
        v = options[name]
        if not isinstance(v,(tuple,list)) or len(v)!=2:
            raise ValueError(f"Supply {name} as a pair of limits in logits")
        a,b = (number(x,name) for x in v)
        if b<a:
            raise ValueError(f"Reverse the {name} limits")
        return a,b
    width = number(options["width"], "width") if "width" in options else None
    drift = number(options.get("drift",0.), "drift")
    anchored = "distance" in options
    if anchored:
        distance = interval("distance")
    if ("external" in options) != ("tolerance" in options):
        raise ValueError("Specify both external uncertainty limits and a prespecified tolerance in logits")
    external = interval("external") if "external" in options else None
    tolerance = number(options["tolerance"], "tolerance") if external else None
    person, reader, score = columns
    low,high = endpoints
    m = int(high-low)
    if not 2 <= m <= 50:
        raise ValueError("Local calibration needs 3 to 51 ordered categories")
    data = options["pilot"]
    required = {*columns, "Boundary"} if anchored else set(columns)
    if (not isinstance(data,pd.DataFrame) or not data.columns.is_unique or set(data)!=required
            or data.empty or data.isna().any().any() or "Boundary" in columns):
        raise ValueError("Use complete pilot IDs, reader and grade only. Include Boundary exactly when distance is supplied.")
    if retained_selection(data, None) not in (None,"planned"):
        raise ValueError("Use a separate planned pilot without grade selection")
    unit, raters = (normalized_rating_ids(data[col]) for col in (person, reader))
    if issue := numeric_id_issue(data[person], excluded):
        raise ValueError(issue)
    if set(unit).intersection(excluded):
        raise ValueError("Use different people with distinct IDs for the pilot and main sample")
    if not set(raters).issubset(pair) or pd.DataFrame(dict(id=unit,r=raters)).duplicated().any():
        raise ValueError("Use one planned pilot grade per person and reader from the requested pair")
    levels = scale["rating_levels"] if scale else None
    codes = scale["missing_codes"] if scale else None
    data,_,_,_ = prepare(data,score,None if levels else low,None if levels else high,
                         levels or None,codes or None)
    y = np.array([finite(x,"pilot score") for x in data[score]])-low
    if np.any((y<0)|(y>m)|(y!=np.floor(y))):
        raise ValueError("Use complete pilot grades on the same scale as the main ratings")
    if anchored:
        index = np.array([finite(x,"Boundary") for x in data.Boundary])
        if set(index)!=set(range(1,m+1)):
            raise ValueError("Use prespecified Boundary numbers 1 through the number of grade transitions")
    else:
        index = np.ones(len(data))
    table = pd.DataFrame(dict(person=unit.to_numpy(),reader=raters.to_numpy(),y=y,bank=index))
    wide = table.pivot(index=["person","bank"],columns="reader",values="y").sort_index(axis=1)
    if wide.isna().any().any() or wide.index.get_level_values(0).has_duplicates:
        raise ValueError("Use the same pilot reader set throughout and one boundary per person")
    source = options.get("pilot_reader")
    if source is None:
        if len(wide.columns) != 1:
            return dict(people=len(wide), reader=None, reason="pilot_reader_required", steps=[],
                        step_spacing=None, transfer="not_checked", reader_check=None,
                        summary="Hold local calibration. Specify the pilot_reader designated before scoring.")
        source = wide.columns[0]
    if not isinstance(source, str) or source not in wide.columns:
        raise ValueError("Use the planned pilot_reader from the pilot table")
    marks = wide[source].to_numpy(dtype=int)
    check = None
    if anchored:
        banks = [wide.xs(j+1,level=1)-j for j in range(m)]
        info = [((a[source].isin([0,1])).sum(),(a[source]==1).sum()) for a in banks]
        if width is not None and len(wide.columns)==2:
            check = _paired_banks([a[list(pair)].to_numpy() for a in banks], width)
    else:
        freq = np.bincount(marks,minlength=m+1)
    steps=[]
    alpha=.01/(m-1)
    for j in range(m-1):
        if anchored:
            l,h,point = _adjacent(info[j],info[j+1],alpha)
            a,b = distance
            used = [int(info[k][0]) for k in (j,j+1)]
        else:
            counts = freq[j:j+3]
            l,h,point = _single(*counts,alpha)
            a,b = 0., None if width is None else 2*log(cosh(width/2))
            used = list(map(int, counts))
        steps.append(dict(middle=j+1,counts=used,lower=None if l is None else l+a,
                          upper=None if h is None or b is None else h+b,
                          estimate=None if point is None else point+((a+b)/2 if anchored else 0.)))
    conflict = any(s["upper"] is not None and s["upper"]<0 for s in steps)
    bounded = all(s["upper"] is not None for s in steps)
    lo = max(0.,min((s["lower"] or 0.) for s in steps)-drift)
    hi = max(s["upper"] for s in steps)+drift if bounded else None
    limits = (lo,hi) if not conflict and hi is not None and lo<=hi<=50 else None
    transfer = "not_checked"
    if external:
        a,b = external
        transfer = "inconclusive"
        if any((s["lower"] is not None and s["lower"]-drift>b+tolerance)
               or (s["upper"] is not None and s["upper"]+drift<a-tolerance) for s in steps):
            transfer = "outside_tolerance"
        elif limits and lo>=b-tolerance and hi<=a+tolerance:
            transfer = "within_tolerance"
    if conflict:
        transfer="check_order"
    text = f"Local calibration with {len(wide)} people, reader {source}. "
    if not anchored and width is None:
        text += "A single mixed sample supplies only lower limits. "
    if check:
        check["difference"] = pair
    if limits:
        text += f"Spacing limits for the main sample [{lo:.3f}, {hi:.3f}] logits. "
    else:
        text += "No usable upper spacing bound. Check threshold order and plan independent work around each boundary. "
    if external:
        text += {"check_order":"Check the category order.",
                 "outside_tolerance":"External spacing falls outside tolerance.",
                 "within_tolerance":"Spacing is within tolerance only under the stated bounds.",
                 "inconclusive":"Transfer is inconclusive."}[transfer]+" External limits never narrow this range. "
    if external and transfer == "inconclusive" and b-a > 2*tolerance:
        text += "The external band is too wide to establish agreement at this tolerance. "
    if check:
        text += f"{pair[0]} minus {pair[1]}. "+check["summary"]+" "
    return dict(people=len(wide),reader=source,bank_width=width,
                distance=distance if anchored else None,
                estimate_basis="distance_midpoint" if anchored else "marginal_only",
                method="banks" if anchored else "single_sample",
                level=.99,steps=steps,step_spacing=limits,drift=drift,external=external,
                tolerance=tolerance,transfer=transfer,reader_check=check,summary=text.strip())
