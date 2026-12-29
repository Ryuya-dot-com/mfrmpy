"""Local bridge calibration and checks before releasing provisional decisions."""
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
import math
from typing import Literal, NotRequired, TypedDict

import numpy as np
import pandas as pd
from scipy.stats import beta

from ._double import _strings
from ._paired import _limits, _number
from ._rubric import encode
from ._sequential import _Sequential, _register


class _Transfer(TypedDict):
    pairs: pd.DataFrame
    alpha: float
    independent: Literal[True]
    by: NotRequired[Literal["cell", "rater", "common"]]
    residual: NotRequired[float]


class _Audit(TypedDict):
    cases: pd.DataFrame
    width: float
    target: float
    alpha: float
    representative: Literal[True]
    method: NotRequired[Literal["direct", "probe_bound", "integrated", "matched"]]
    criterion: NotRequired[Literal["simultaneous", "joint", "anytime"]]
    checks: NotRequired[pd.DataFrame]
    standards: NotRequired[pd.DataFrame]
    screens: NotRequired[pd.DataFrame]
    links: NotRequired[pd.DataFrame]


class _Probes(TypedDict):
    trials: int
    cut: float | tuple[float, float]


class _Release(TypedDict):
    source: str
    alpha: float
    independent: Literal[True]
    probes: NotRequired[_Probes]
    sequential: NotRequired[_Sequential]
    closed: NotRequired[bool]
    evidence: NotRequired[pd.DataFrame]
    audit: NotRequired[_Audit]
    benchmarks: NotRequired[pd.DataFrame]
    sentinels: NotRequired[pd.DataFrame]
    bridges: NotRequired[pd.DataFrame]


def _check(spec, schema, flag):
    if (not isinstance(spec, dict) or set(spec) - schema.__annotations__.keys()
            or not schema.__required_keys__ <= spec.keys() or spec[flag] is not True):
        raise ValueError(f"Supply the documented {schema.__name__[1:].lower()} settings and confirm {flag}")
    alpha = _number(spec["alpha"], "alpha")
    if not 0 < alpha < .5:
        raise ValueError("Use 0 < alpha < 0.5 for each check")
    return alpha


def _digest(rows):
    return hashlib.sha256(json.dumps(sorted(rows), allow_nan=False).encode()).hexdigest()


@lru_cache(maxsize=512)
def _shift(gaps, target, level):
    return _limits(gaps, target, level, 1.)


def _transfer(spec, config, steps, owners, scores, reserved):
    """Condition on unordered bridge scores. Current minus reference severity."""
    from ._double import _columns, _ids
    alpha = _check(spec, _Transfer, "independent")
    by = spec.get("by", "cell")
    residual = _number(spec.get("residual", 0.), "residual")
    if by not in ("cell", "rater", "common") or not 0 <= residual <= 100:
        raise ValueError("Check transfer grouping and residual bound")
    if config["alpha"] - (config["calibration_alpha"] + alpha) <= 1.e-12:
        raise ValueError("Reserve room for transfer and external calibration within alpha")
    frame = spec["pairs"]
    _strings(frame, "Work", "Task", "Rater")
    _columns(frame, "Reference", "Current")
    if set(_ids(frame, "Work")) & reserved:
        raise ValueError("Use independent bridge works outside calibration, initial and new works")
    frame, _ = encode(frame, ("Reference", "Current"), config["rating_levels"])
    if frame[["Reference", "Current"]].isna().any(axis=None):
        raise ValueError("Reconcile every planned bridge pair")
    rows = sorted((w, t, r, int(a), int(b)) for w, t, r, a, b in
                  frame[["Work", "Task", "Rater", "Reference", "Current"]].itertuples(index=False, name=None))

    def group(t, r):
        return (t, r) if by == "cell" else (r,) if by == "rater" else ()

    groups = defaultdict(list)
    for _, t, r, a, b in rows:
        if (t, r) not in steps:
            raise ValueError("Unknown bridge task or reader")
        groups[group(t, r)].append(a-b)
    needed = {(t, r) for w, (_, t) in owners.items() for r in (*scores[w], *config["eligible"][w])}
    needed.update((t, r) for options in config.get("new_tasks", {}).values() for _, t, r, _, _ in options)
    count = len({group(*cell) for cell in needed})
    level = float(np.nextafter(1-alpha/count, 1.))
    if level >= 1.:
        raise ValueError("Transfer allowance too small for the number of groups")
    blocked, report = set(), []
    for t, r in sorted(needed):
        diffs = groups[group(t, r)]
        gaps = tuple(sorted(abs(x) for x in diffs if x))
        estimate, lo, hi = _shift(gaps, sum(max(x, 0) for x in diffs), level)
        status = "bounded"
        if not gaps or not (math.isfinite(lo) and math.isfinite(hi)):
            status = "no_pairs" if not diffs else "all_tied" if not gaps else "unbounded"
            blocked.add((t, r))
        else:
            # A bridge and a live transition can each deviate by residual
            # from the same group location, in opposite directions.
            lo, hi = lo-2*residual-1.e-10, hi+2*residual+1.e-10
            steps[t, r] = tuple((a+lo, b+hi) for a, b in steps[t, r])
        report.append(dict(Task=t, Rater=r, By=by, Pairs=len(diffs), Discordant=len(gaps),
                           Estimate=estimate, Lower=lo, Upper=hi, Status=status, Level=level))
    config["original_candidates"] = _digest(
        [("work", w, rs) for w, rs in config["eligible"].items()]
        + [("new", p, options) for p, options in config.get("new_tasks", {}).items()])
    for w, (_, t) in owners.items():
        config["eligible"][w] = [r for r in config["eligible"][w] if (t, r) not in blocked]
    for p, options in config.get("new_tasks", {}).items():
        config["new_tasks"][p] = [a for a in options if (a[1], a[2]) not in blocked]
    config["transfer"] = dict(by=by, alpha=alpha, residual=residual, pairs=_digest(rows),
                              groups=count, unavailable=sorted(blocked))
    config["calibration_alpha"] += alpha
    reserved.update(frame.Work)
    return pd.DataFrame(report)


def _confirmation(proposed, lo, hi):
    if pd.isna(lo) and pd.isna(hi):
        return "hold", "missing_confirmation"
    lo, hi = _interval(lo, hi)
    if lo < 0 <= hi:
        return "hold", "uncertain_confirmation"
    if proposed != ("pass" if lo >= 0 else "fail"):
        return "hold", "conflicting_confirmation"
    return proposed, "confirmed"


def _interval(lo, hi):
    lo, hi = _number(lo, "Lower"), _number(hi, "Upper")
    if lo > hi:
        raise ValueError("Give ordered signed margins relative to the standard")
    return lo, hi


@lru_cache(maxsize=1024)
def _probe_interval(x, n, tail, low, high):
    # Bound the signed probability margin, including uncertainty in the cut.
    lower = float(beta.ppf(tail, x, n-x+1)) if x else 0.
    upper = float(beta.isf(tail, x+1, n-x)) if x < n else 1.
    return lower-high, upper-low


def _margins(frame, plan):
    if "probes" not in plan:
        if "Successes" in frame:
            raise ValueError("Declare probes to use Successes")
        return frame
    if "Successes" not in frame or {"Lower", "Upper"} & set(frame):
        raise ValueError("Return Successes only for the declared probes")
    n, tail, low, high = plan["probes"]
    bands = []
    for x in frame["Successes"]:
        if pd.isna(x):
            bands.append((None, None))
            continue
        x = _number(x, "Successes")
        if not 0 <= x <= n or not x.is_integer():
            raise ValueError("Successes must be an integer from zero to trials")
        bands.append(_probe_interval(int(x), n, tail, low, high))
    return frame.assign(Lower=[x for x, _ in bands], Upper=[y for _, y in bands])


def _audit(spec, plan, reserved, archive=None):
    """Simultaneous upper bounds for errors among released cases in four strata."""
    from ._double import _columns, _ids
    alpha = _check(spec, _Audit, "representative")
    if "links" in spec and (not archive or "link_spread" not in archive):
        raise ValueError("Register common standards before supplying linked grades")
    if "screens" in spec and archive is None and "distances" not in plan.get("sequential",{}).get("field",{}):
        raise ValueError("Additional screens require registered field history or fixed standard distances")
    method = spec.get("method", "direct")
    if "standards" in spec and method != "matched":
        raise ValueError("Local slope standards require matched validation")
    sequential = plan.get("sequential")
    if method == "matched" or (sequential and "matched" in sequential):
        from ._matched import _audit_matched
        return _audit_matched(spec, plan, reserved, alpha, archive)
    bounded = "probes" in plan or (sequential and sequential["calibration_alpha"] == 0.)
    if method not in ("direct", "probe_bound", "integrated") or (method == "probe_bound" and not bounded):
        raise ValueError("Choose direct validation or probe_bound with prevalidated independent probes")
    width = _number(spec["width"], "width")
    target = _number(spec["target"], "target")
    if width <= 0 or not 0 < target < .5:
        raise ValueError("Use a positive near width and an error target between 0 and 0.5")
    if method == "integrated":
        from ._local_risk import _integrated
        return _integrated(spec, plan, reserved, width, target, alpha)
    if "checks" in spec:
        raise ValueError("Use paired local checks only with integrated validation")
    criterion = spec.get("criterion", "simultaneous")
    if criterion not in ("simultaneous", "joint", "anytime"):
        raise ValueError("Choose simultaneous limits, a joint test or an anytime test")
    data = spec["cases"]
    cols = ["Panel", "Protocol", "Provisional", "Lower", "Upper", "TruthLower", "TruthUpper"]
    _strings(data, *cols[:3])
    if sequential:
        _strings(data, "Decision")
        if "rubric" in sequential:
            _strings(data, "PolicyID")
            if not data.PolicyID.eq(sequential["id"]).all():
                raise ValueError("Use independent validation of the same rubric PolicyID")
            data = data.drop(columns="PolicyID")
        if set(data) != {"Panel","Protocol","Provisional","Decision","TruthLower","TruthUpper"}:
            raise ValueError("Return archived sequential decisions for every nominated provisional case")
        data = data.assign(Lower=None, Upper=None)
        cols.append("Decision")
    else:
        data = _margins(data, plan)
    _columns(data, *cols)
    if set(_ids(data, "Panel")) & reserved or not data.Protocol.eq(plan["source"]).all():
        raise ValueError("Require separate validation panels with the same release protocol")
    cases = []
    for key, _, proposal, lo, hi, a, b, *outcome in data[cols].itertuples(index=False, name=None):
        if proposal not in ("pass", "fail"):
            raise ValueError("Supply the direction for each provisional audit case")
        if sequential:
            verdict = outcome[0]
            pair = (None, None)
            if verdict not in ("hold", proposal):
                raise ValueError("An audited decision must agree with the proposal or stay on hold")
        else:
            verdict, reason = _confirmation(proposal, lo, hi)
            pair = (None, None) if reason == "missing_confirmation" else (float(lo), float(hi))
        a, b = _interval(a, b)
        cases.append((key, proposal, *pair, a, b, verdict))
    reserved.update(data.Panel)
    from ._local_risk import _bounds, _joint
    # Never drop a possible error or count a merely possible success.
    counts = {name: [0, 0, 0] for name, *_ in _bounds(0., 0., width)}
    for _, proposal, _, _, a, b, verdict in cases:
        for name, side, possible, certain in _bounds(a, b, width):
            counts[name][0] += int(possible and proposal != side)
            counts[name][1] += int(possible and verdict not in (side, "hold"))
            counts[name][2] += int(certain and verdict == side)
    rows = []
    for name, (proposed_wrong, wrong, correct) in counts.items():
        # The odds of a wrong release cannot exceed the odds of a
        # wrong proposal vs a confirmed success times its clearance bound.
        assisted = method == "probe_bound"
        errors = proposed_wrong if assisted else wrong
        row = dict(Stratum=name, PossibleErrors=wrong, CertainCorrect=correct)
        if assisted:
            bound = plan["max_clearance"] if sequential else plan["probes"][1]
            row.update(PossibleWrongProposals=proposed_wrong, ClearanceBound=bound)
        if criterion == "simultaneous":
            upper = float(beta.isf(alpha/4, errors+1, correct)) if correct else 1.
            if assisted:
                upper = bound*upper / ((1-upper) + bound*upper)
            row.update(Upper=upper, Target=target, Qualified=upper <= target)
        else:
            row["Target"] = target
        rows.append(row)
    if criterion != "simultaneous":
        _joint(rows, alpha, target, criterion)
    report = pd.DataFrame(rows)
    details = dict(width=width, target=target, alpha=alpha, panels=len(cases),
                   cases=_digest(cases), qualified=bool(report.Qualified.all()))
    if criterion != "simultaneous":
        details["criterion"] = criterion
    if method == "probe_bound":
        details["method"] = method
    return details, report


def _release_plan(spec, config, reserved, people):
    size = len(people)
    from ._double import _integer
    from ._review import _band, _label
    alpha = _check(spec, _Release, "independent")
    if not _label(spec["source"]) or spec["source"] == config["source"]:
        raise ValueError("Name a distinct independent confirmation source and protocol")
    plan = dict(source=spec["source"], alpha=alpha)
    if "closed" in spec and ("sequential" not in spec or not isinstance(spec["closed"], bool)):
        raise ValueError("Use closed=True only at the sequential rating deadline")
    if "sequential" in spec:
        if "probes" in spec:
            raise ValueError("Choose either sequential or fixed probes")
        _register(spec["sequential"], plan, config, people, reserved)
    archive = None
    if "field" in plan.get("sequential",{}):
        field = spec["sequential"]["matched"]["field"]
        if "design" in field and set(spec)-{"source","alpha","independent","sequential"}:
            raise ValueError("Run prospective design before any validation or production data")
        if "history" in field:
            from ._history import _register as register_history
            archive = register_history(field["history"], plan["sequential"], reserved)
    if "benchmarks" in spec:
        from ._matched import _benchmarks
        _benchmarks(spec["benchmarks"], plan, reserved)
    if "bridges" in spec:
        from ._matched_path import _bridges
        controls, plan["bridge_id"] = _bridges(spec["bridges"], plan.get("sequential", {}), reserved)
        plan["bridges"] = controls[None].tolist()
    if "probes" in spec:
        probes = spec["probes"]
        if not isinstance(probes, dict) or set(probes) != {"cut", "trials"}:
            raise ValueError("Specify probes with trials and cut")
        low, high = _band(probes["cut"])
        if not 0 < low <= high < 1 or alpha/(2*size) == 0.:
            raise ValueError("Keep the benchmark cut inside (0, 1) and use a representable tail")
        plan["probes"] = (_integer(probes["trials"], "trials"), alpha/(2*size), low, high)
        n = plan["probes"][0]
        blocked = []
        if _probe_interval(n, *plan["probes"])[0] < 0:
            blocked.append("pass")
        if _probe_interval(0, *plan["probes"])[1] >= 0:
            blocked.append("fail")
        if blocked:
            plan["unreachable"] = blocked
    config["release"] = plan
    field = "field" in plan.get("sequential",{})
    if "sentinels" in spec and (not field or "audit" not in spec or spec["sentinels"] is None):
        raise ValueError("Live sentinels require a field audit")
    if "audit" in spec:
        plan["audit"], table = _audit(spec["audit"], plan, reserved, archive)
        return table
    return None


def _release(result, spec, decisions, paths, received, reserved):
    """Close a single roster at the predeclared deadline. Never flip a direction."""
    from ._double import _columns, _ids
    batch = _digest([(result["plan_id"],), *[(k, float(v)) for k, v in received.items()]])
    plan = result["settings"]["release"]
    audit = plan.get("audit")
    qualified = audit is None or audit["qualified"]
    blocked = plan.get("unreachable", ())
    for path in paths:
        path["Provisional"] = path["Decision"]
        path["Decision"] = "hold"
    proposals = []
    for row in decisions:
        row["ProvisionalInitial"] = row["InitialDecision"]
        row["Provisional"] = row["Decision"]
        row["InitialDecision"] = row["Decision"] = "hold"
        row.update(BatchID=batch, ConfirmationAlpha=plan["alpha"],
                   SelectiveRisk="not_assessed" if audit is None else "qualified" if qualified else "unverified")
        if not qualified:
            row.update(Action="validate_locally", Reason="uncertified_selective_risk")
        elif len(blocked) == 2 or row["Provisional"] in blocked:
            row.update(Action="review_confirmation_design", Reason="confirmation_unreachable")
        elif row["Provisional"] != "hold":
            row.update(Action="confirm_independently", Reason="awaiting_confirmation")
            proposals.append((row["Person"], batch))
    if "sequential" in plan:
        return
    result["confirmation"] = pd.DataFrame(proposals, columns=["Person", "BatchID"])
    if "evidence" not in spec:
        return
    evidence = spec["evidence"]
    _strings(evidence, "Person", "BatchID", "EvidenceID")
    evidence = _margins(evidence, plan)
    _columns(evidence, "Lower", "Upper")
    if (set(_ids(evidence, "EvidenceID")) & reserved or len(evidence) != len(proposals)
            or set(zip(evidence.Person, evidence.BatchID)) != set(proposals)):
        raise ValueError("Return the complete confirmation roster with matching BatchID and independent EvidenceID")
    people = {row["Person"]: row for row in decisions}
    if "Successes" in evidence:
        for p, x in zip(evidence.Person, evidence.Successes):
            people[p]["Successes"] = x
    for p, key, lo, hi in evidence[["Person", "EvidenceID", "Lower", "Upper"]].itertuples(index=False, name=None):
        row = people[p]
        verdict, reason = _confirmation(row["Provisional"], lo, hi)
        row.update(Decision=verdict, Reason=reason, EvidenceID=key, Lower=lo, Upper=hi,
                   Action="none" if verdict != "hold" else "collect_new_evidence")
