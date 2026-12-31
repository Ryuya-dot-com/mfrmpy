"""Randomized rubric by prior-mark display experiment, one independent work per person."""
from collections.abc import Sequence
from math import cos, exp, pi, sin, sqrt
from typing import Literal

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri
from scipy.stats import fisher_exact

from ._core.bias_analysis import adjust_p_values
from ._core.presentation_order import schedule_ids
from ._core.rater_contrast import _observed_assignments
from ._double import _integer

_ARMS = (("original", "hidden"), ("original", "shown"),
         ("revised", "hidden"), ("revised", "shown"))
_COMPARISONS = (("revision_hidden", 2, 0), ("display_original", 1, 0), ("display_revised", 3, 2))


def _ids(frame, person):
    if (not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique or person not in frame
            or person in ("Rubric", "Display") or len(frame) < 4):
        raise ValueError("Supply at least four people and a distinct person column")
    ids = schedule_ids(frame[person])
    if ids.duplicated().any():
        raise ValueError("Supply only one independent work per person")
    return ids


def plan_scoring_experiment(roster: pd.DataFrame, *, person: str, seed: int,
                            rater: str | None = None) -> pd.DataFrame:
    """Randomize people across two rubric versions and two prior-mark displays.

    By default use one row per person. With rater, supply two rows per
    person, one per preassigned reader. Balance within reader pair and
    give both readers the same condition. Do not show the master plan.
    Keep Display concealed until the first mark is locked. Save the original
    allocation separately from the actual procedure and returned grades.
    """
    if rater is not None:
        from ._reader_experiment import _plan
        return _plan(roster, person, rater, seed)
    _ids(roster, person)
    rng = np.random.default_rng(_integer(seed, "seed", 0))
    arms = np.resize(rng.permutation(4), len(roster))
    rng.shuffle(arms)
    plan = roster[[person]].copy()
    plan[["Rubric","Display"]] = np.asarray(_ARMS)[arms]
    return plan


def _tetrachoric(table):
    """Fit both margins freely. Return correlation and multinomial delta variance."""
    n = table.sum()
    if not table.min():
        return np.nan, np.nan
    p = table/n
    u, v = p[0].sum(), p[:,0].sum()
    a, b = ndtri([u,v])

    # Integrate the derivative of the bivariate normal CDF, rho = sin(angle).
    def integrand(angle):
        return exp(-.5*((a-b*sin(angle))**2/cos(angle)**2 + b*b))/(2*pi)

    def residual(angle):
        return u*v + quad(integrand, 0., angle, epsabs=1.e-12)[0] - p[0,0]

    angle = brentq(residual, -pi/2, pi/2)
    rho, s = sin(angle), cos(angle)
    density = integrand(angle)/s
    if not density > 0:
        return np.nan, np.nan
    # Include threshold estimation in the influence function.
    du, dv = ndtr((a-rho*b)/s), ndtr((b-rho*a)/s)
    influence = np.array([[1-dv-du,-dv],[-du,0.]])/density
    variance = np.sum(p*(influence-np.sum(p*influence))**2)/n
    return rho, variance


def _analyze(x, y, arm, criteria, cuts, lo, hi, reason):
    groups = [arm == j for j in range(4)]
    sizes = np.array([int(g.sum()) for g in groups])
    if min(sizes) == 0:
        raise ValueError("All four Rubric and Display combinations must be present")
    rows, cells, rho, var = [], [], [], []
    for (version,display),g in zip(_ARMS,groups,strict=True):
        code = 2*(x[g]>=cuts[0]).astype(int) + (y[g]>=cuts[1]).astype(int)
        counts = np.bincount(code, minlength=4)
        r, v = _tetrachoric(counts.reshape(2,2))
        rho.append(r)
        var.append(v)
        cells.append(dict(Rubric=version, Display=display, People=int(g.sum()),
                          LowLow=counts[0], LowHigh=counts[1], HighLow=counts[2],
                          HighHigh=counts[3], Correlation=r, MinCell=min(counts)))
    for name, a, b in _COMPARISONS:
        for label, grades in zip(criteria, (x,y), strict=True):
            for cut in range(lo+1,hi+1):
                ca, cb = (int((grades[g]>=cut).sum()) for g in (groups[a],groups[b]))
                delta = ca/sizes[a] - cb/sizes[b]
                p = np.nan if reason else fisher_exact([[ca,sizes[a]-ca],[cb,sizes[b]-cb]]).pvalue
                rows.append(dict(Contrast=name, Quantity="probability_at_or_above", Criterion=label,
                                 FirstRate=ca/sizes[a], ReferenceRate=cb/sizes[b],
                                 Boundary=cut, Estimate=delta, SE=np.nan, P=p, Reason=reason))
    for name, a, b in (*_COMPARISONS, ("display_interaction",3,2)):
        idx = [a,b,1,0] if name == "display_interaction" else [a,b]
        r = rho[a]-rho[b]
        if len(idx) == 4:
            r -= rho[1]-rho[0]
        se = sqrt(sum(var[j] for j in idx))
        issue = reason or ("" if np.isfinite(se) and se > 0 else "empty_or_unstable_cell")
        rows.append(dict(Contrast=name, Quantity="correlation", Criterion=None, Boundary=None,
                         Estimate=r, SE=np.nan if issue else se, P=np.nan if issue else 2*ndtr(-abs(r/se)),
                         Reason=issue))
    checks = pd.DataFrame(rows)
    checks["HolmP"] = adjust_p_values(checks.P)
    return dict(arms=pd.DataFrame(cells), contrasts=checks, criteria=tuple(criteria), cutoffs=tuple(cuts),
                reason=reason, use="descriptive" if reason else "screening_only",
                interpretation="Changing grade margins and changing association are separate questions. "
                               "The threshold correlation assumes a bivariate normal latent distribution. "
                               "Neither contrast alone establishes a psychological cause.")


def compare_scoring_experiment(data: pd.DataFrame, *, person: str, criteria: Sequence[str],
                               cutoffs: Sequence[int], rating_min: int, rating_max: int,
                               planned_assignments: pd.DataFrame | None = None,
                               design: Literal["randomized", "unknown"] = "unknown") -> dict:
    """Check rubric revision and display of a prior mark in a four-arm experiment.

    Record actual Rubric (original, revised) and Display (hidden, shown).
    Each independent person has two complete grades in marking order. Specify
    a boundary for each criterion before scoring. Use randomized only after
    checking assignment, concealment and independence. Probability differences
    use all boundaries. Tetrachoric correlations use the two selected boundaries.
    Holm adjustment includes all planned tests. Read MinCell before interpreting
    approximate association contrasts. A zero cell holds the affected contrasts.
    """
    ids = _ids(data, person)
    if design not in ("randomized","unknown"):
        raise ValueError("Specify randomized or unknown design")
    if (not isinstance(criteria,(tuple,list)) or len(criteria)!=2 or criteria[0]==criteria[1]
            or not isinstance(cutoffs,(tuple,list)) or len(cutoffs)!=2):
        raise ValueError("Choose two distinct criterion columns and their two cutoffs")
    if rating_min is None or rating_max is None:
        raise ValueError("Specify both integer rubric endpoints")
    grades = []
    for col in criteria:
        _, values, keep = _observed_assignments(data, person, ["Rubric","Display"], col, rating_min, rating_max)
        if not keep.all():
            raise ValueError("Reconcile missing grades, rubric versions and displays before comparison")
        grades.append(values)
    lo, hi = int(rating_min), int(rating_max)
    if hi-lo > 20 or max(abs(lo),abs(hi)) >= 2**52:
        raise ValueError("Use integer grade codes on at most 21 categories")
    if any(_integer(cut,"cutoff",lo+1)>hi for cut in cutoffs):
        raise ValueError("Choose cutoffs inside the rubric above its minimum")

    def arms(frame):
        if not {"Rubric","Display"}.issubset(frame.columns):
            raise ValueError("Record Rubric and Display in both tables")
        codes = {key:i for i,key in enumerate(_ARMS)}
        a = np.array([codes.get(key,-1) for key in zip(frame.Rubric,frame.Display)])
        if min(a)<0:
            raise ValueError("Use original/revised for Rubric and hidden/shown for Display")
        return a

    actual = arms(data)
    reason = "design_unknown" if design == "unknown" else ""
    if planned_assignments is None:
        reason = "plan_missing"
    else:
        planned_ids = _ids(planned_assignments, person)
        expected = dict(zip(planned_ids, arms(planned_assignments), strict=True))
        if expected != dict(zip(ids, actual, strict=True)):
            reason = "assignment_mismatch"
    return _analyze(*grades, actual, criteria, cutoffs, lo, hi, reason)
