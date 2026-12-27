"""Two independent groups, two conditionally iid three-category ratings per unit."""
import math

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import betainc, logit
from scipy.stats import beta

from ._core.presentation_order import schedule_ids
from ._double import _columns, _confidence, _ids, _pair
from ._paired import _number, _score


def _expect(mu, sd, t, dispersion=False):
    # h = E[Y/2 | x]. Reflect negative x to avoid overflow and cancellation.
    def integrand(z):
        x = mu+sd*z
        e = math.exp(-abs(x))
        h = (e*e + .5*middle*e)/(1+e*e+middle*e)
        if dispersion:
            h *= 1-h
        elif x > 0:
            h = 1-h
        return h*math.exp(-.5*z*z)
    middle = math.exp(t)
    points = [(v-mu)/sd for v in (-abs(t)-20, -abs(t), 0., abs(t), abs(t)+20)
              if sd and abs(v-mu) < 12*sd]
    value, error = quad(integrand, -12, 12, points=points, epsabs=1e-11, epsrel=1e-11)
    if error > 1e-8 or not math.isfinite(value):
        raise ArithmeticError
    return value/math.sqrt(2*math.pi)


def _location(mean, sd, t):
    if mean <= 0 or mean >= 1:
        return math.copysign(math.inf, mean-.5)
    if mean == .5:
        return 0.
    bound = 12*sd + abs(t)+50
    return brentq(lambda m: _expect(m, sd, t)-mean, -bound, bound)


def _scale(mean, dispersion, t):
    # At fixed E[h], E[h(1-h)] decreases strictly with scale by single crossing.
    def residual(s):
        mu = 0. if mean == .5 else _location(mean, s, t)
        return _expect(mu, s, t, True)-dispersion
    upper = 1.
    while residual(upper) > 0:
        upper *= 2
        if upper > 1e6:
            raise ArithmeticError
    return brentq(residual, 0., upper)


def _group(y, alpha):
    n = int(y.sum())
    r = int(y[1, 1])
    s = int(y[0, 2]+y[2, 0])
    z = np.arange(3)/2
    m = float(np.sum(y*(z[:, None]+z))/2/n)
    g = m - float(np.sum(y*np.outer(z, z)))/n
    out = dict(n=n, middle_pairs=r, opposite_pairs=s, mean_score=m, dispersion=g)
    if not r or not s:
        return dict(**out, status="step_unresolved")
    if min(g, m*(1-m)-g) <= 1e-12:
        return dict(**out, status="variance_boundary")
    t = .5*math.log(2*r/s)
    try:
        sd = _scale(m, g, t)
        mu = _location(m, sd, t)
        if max(abs(_expect(mu, sd, t)-m), abs(_expect(mu, sd, t, True)-g)) > 1e-8:
            raise ArithmeticError
        out.update(step=t, location=mu, sd=sd)
        # Conditional binomial limits for the step, Hoeffding bounds for
        # two work-level statistics with ranges [0,1] and [0,1/2].
        tl = .5*(math.log(2)+logit(beta.ppf(alpha/2, r, s+1)))
        th = .5*(math.log(2)-logit(beta.ppf(alpha/2, s, r+1)))
        radius = math.sqrt(math.log(2/alpha)/(2*n))
        gl = g - .5*math.sqrt(-math.log(alpha)/(2*n))
        if gl <= 0 or not np.isfinite([tl, th]).all():
            return dict(**out, status="unbounded_scale")
        # Dispersion is largest at zero location and increases with t.
        upper_sd = _scale(.5, gl, th)
        lo = _outer_location(m-radius, upper_sd, tl, th)
        hi = -_outer_location(1-m-radius, upper_sd, tl, th)
        return dict(**out, status="estimated", lower=lo, upper=hi, sd_upper=upper_sd)
    except (ArithmeticError, ValueError, RuntimeError):
        return dict(**out, status="numerical_failure")


def _outer_location(mean, upper_sd, tl, th):
    """Lower bound uniform in t and scale, allowing a bimodal response derivative."""
    if mean <= 0:
        return -math.inf
    if mean == .5:
        return 0.
    # Pair x and -x. For mu>0 the mean decreases with t. At t<=log(4)
    # h' is even and nonincreasing on the positive half-line, so increasing
    # normal scale shrinks the mean toward 1/2. Above that limit, use
    # |d h/d t| <= d h/d x to bound the shift in inverse location.
    cutoff = math.log(4)
    if mean > .5:
        return _location(mean, 0., min(tl, cutoff))
    return _location(mean, upper_sd, min(th, cutoff)) - max(0., th-cutoff)


def _pair_table(frame, columns):
    table = np.zeros((3, 3), int)
    for a, b in frame[list(columns)].itertuples(index=False, name=None):
        x, y = _score(a), _score(b)
        if x is None or y is None:
            return None
        if x not in range(3) or y not in range(3):
            raise ValueError("Use 0, 1 or 2 for both parallel ratings")
        table[x, y] += 1
    return table


def _decision(lo, hi, margin):
    return ("first_higher" if lo > margin else "second_higher" if hi < -margin
            else "within_margin" if lo >= -margin and hi <= margin else "withheld")


def symmetry(table):
    """Necessary exchangeability check for two equivalent score columns."""
    cells = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        a, b = int(table[i, j]), int(table[j, i])
        p = 2*betainc(max(a, b), min(a, b)+1, .5) if a+b else 1.
        cells.append(dict(pair=(i, j), forward=a, reverse=b,
                          imbalance=(a-b)/(a+b) if a+b else None,
                          adjusted_p=min(1., float(6*p))))
    return dict(cells=cells, family_alpha=.001,
                rejected=any(x["adjusted_p"] <= .001 for x in cells))


def parallel_group_contrast(data: pd.DataFrame, *, work: str, group: str,
                            groups: tuple[str, str], ratings: tuple[str, str],
                            margin: float, assume_parallel: bool, level: float = .95,
                            method: str = "profile", common: pd.DataFrame | None = None,
                            severity_bound: float = 0., assume_centered_raters: bool = False,
                            ability_bounds: tuple[float, float] | None = None) -> dict:
    """Compare first minus second population mean in logits under a restricted model.

    The default requires independent normal populations, a common logit unit, and
    two conditionally independent equivalent scores per person with probabilities
    proportional to (1, exp(x+t), exp(2*x)). Steps may differ between groups.
    Without common works, assume a shared severity origin. Otherwise supply
    a separate sample with the same work ID column and one score per panel
    in columns named after the two groups. Each panel's scale must transfer
    to its own population. A positive severity_bound allows a residual shift
    of either sign and returns an interval without a point estimate.
    Profile limits are asymptotic. Use method="legacy" for the original
    simultaneous moment bounds. For arbitrary ability distributions use
    method="bounded" with justified finite ability_bounds. For a normal
    model with two distinct raters set method="rater_profile",
    assume_parallel=False and assume_centered_raters=True to assume a
    shared severity midpoint and estimate opposite offsets in each group.
    Symmetry checks can refute equivalence but cannot verify independence.
    """
    if method not in ("profile", "legacy", "bounded", "rater_profile"):
        raise ValueError("Use profile, legacy, bounded or rater_profile")
    centered = method == "rater_profile"
    if not isinstance(assume_centered_raters, bool) or (assume_centered_raters and not centered):
        raise ValueError("Only use assume_centered_raters with rater_profile")
    if centered and assume_parallel:
        raise ValueError("For distinct raters set assume_parallel=False and confirm the shared midpoint")
    if ability_bounds is not None:
        if method != "bounded":
            raise ValueError("For finite ability_bounds use method='bounded'")
        left, right = (_number(x, "ability_bound") for x in _pair(ability_bounds))
        if not -100 <= left < right <= 100:
            raise ValueError("Use ordered finite ability bounds inside [-100, 100] logits")
    elif method == "bounded":
        raise ValueError("Supply a scientifically justified ability_bounds interval")
    if common is not None and method != "profile":
        raise ValueError("Common works require the profile method")
    severity_bound = _number(severity_bound, "severity_bound")
    if severity_bound < 0:
        raise ValueError("Use a nonnegative bound on the residual severity difference")
    names, columns = _pair(groups), _pair(ratings)
    _columns(data, work, group, *columns)
    ids = _ids(data, work)
    labels = schedule_ids(data[group])
    if (not all(isinstance(t, str) and t == t.strip() and t for t in names)
            or len(set(names)) != 2 or set(labels) != set(names)):
        raise ValueError("Provide exactly two groups in subtraction order")
    level = _confidence(level)
    margin = _number(margin, "margin")
    if margin < 0 or not isinstance(assume_parallel, bool):
        raise ValueError("Specify a nonnegative margin and a boolean assumption flag")
    result = dict(method=method, groups=names, level=level, margin=margin, estimate=None, lower=None, upper=None,
                  decision="withheld", model_identified=False, details={})
    if severity_bound:
        result["severity_bound"] = severity_bound
    result.update(distribution="bounded" if method == "bounded" else "normal",
                  rating_model="centered_raters" if centered else "parallel")
    if not (assume_centered_raters if centered else assume_parallel):
        return dict(result, status="assumptions_unconfirmed")
    link = None
    if common is not None:
        _columns(common, work, *names)
        common_ids = _ids(common, work)
        if ids.isin(common_ids).any() or data[work].isin(common[work]).any():
            raise ValueError("Use independent common works with IDs disjoint from population IDs")
        link = _pair_table(common, names)
        if link is None:
            return dict(result, status="incomplete_common_pairs")
    tables = [_pair_table(data.loc[labels == label], columns) for label in names]
    if any(t is None for t in tables):
        return dict(result, status="incomplete_pairs")
    checks = {k: symmetry(y) for k, y in zip(names, tables)}
    result["symmetry"] = checks
    if method in ("profile", "rater_profile") and link is None and any(
            np.any(y.sum(0)+y.sum(1) == 0) for y in tables):
        return dict(result, status="missing_category")
    if not centered and any(c["rejected"] for c in checks.values()):
        return dict(result, status="asymmetric_ratings")
    if method == "bounded":
        from ._population_bounds import population_bounds

        result.update(ability_bounds=(left, right))
        try:
            a, b = population_bounds(tables, (left, right), level)
        except ArithmeticError as exc:
            return dict(result, status=str(exc))
        lo = a["lower"]-b["upper"]-severity_bound
        hi = a["upper"]-b["lower"]+severity_bound
        details = dict(zip(names, (a, b)))
        if any(row["status"] != "bounded" for row in details.values()):
            return dict(result, status="step_unresolved", details=details)
        return dict(result, status="bounded_distribution", lower=lo, upper=hi,
                    details=details, decision=_decision(lo, hi, margin))
    result["model_identified"] = severity_bound == 0
    if method in ("profile", "rater_profile"):
        from ._population import fit_groups

        fit = fit_groups(tables, level, common=link, centered=centered)
        if common is not None:
            totals = common[list(names)].astype(int).sum(axis=1)
            fit["common"]["informative_ids"] = common.loc[totals.between(1, 3), work].tolist()
        if fit["status"] != "estimated":
            if fit["status"] in ("no_common_information", "joint_rank_deficient"):
                result["model_identified"] = False
            return dict(result, **fit)
        fit["details"] = dict(zip(names, fit["details"], strict=True))
        result.update(fit)
        lo, hi, estimate = fit["lower"], fit["upper"], fit["estimate"]
    else:
        result["details"] = {k: _group(t, (1-level)/6) for k, t in zip(names, tables, strict=True)}
        first, second = result["details"].values()
        for row in (first, second):
            if row["status"] != "estimated":
                return dict(result, status=row["status"])
        lo, hi = first["lower"]-second["upper"], first["upper"]-second["lower"]
        estimate = first["location"]-second["location"]
    if not lo <= estimate <= hi:
        return dict(result, status="numerical_failure")
    status = "estimated"
    if severity_bound:
        result["at_zero_shift"] = dict(estimate=estimate, lower=lo, upper=hi)
        lo, hi = lo-severity_bound, hi+severity_bound
        estimate, status = None, "bounded_origin"
    decision = _decision(lo, hi, margin)
    return dict(result, status=status, decision=decision, estimate=estimate, lower=lo, upper=hi)
