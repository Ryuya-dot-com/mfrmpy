"""Evidence for a single adoption decision across all four release strata."""
from functools import lru_cache
import math

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import beta, binom

from ._paired import _number
from ._sequential import _catalog, _operating, _order


def _anchors(table, delta, items):
    """One simultaneous lower bound per signed distance in a homogeneous bank."""
    from ._double import _columns, _integer
    cols = ["Distance", "Supports", "Trials"]
    _columns(table, *cols)
    cuts = {x for _, _, lo, hi, _ in items for x in (lo, hi)}
    if (len(cuts) != 1 or table.empty or set(table) != set(cols)
            or delta / len(table) <= 0 or table.Distance.duplicated().any()):
        raise ValueError("Use one known common cut, unique anchor distances and positive envelope alpha")
    cut = cuts.pop()
    records = []
    for x, y, n in table[cols].itertuples(index=False, name=None):
        x = _number(x, "Distance")
        n = _integer(n, "Trials")
        y = _integer(y, "Supports", 0)
        if x == 0 or y > n:
            raise ValueError("Use a nonzero signed distance and valid support count")
        lower = float(beta.ppf(delta / len(table), y, n-y+1)) if y else 0.
        if not 0 <= lower < 1:
            raise ValueError("Cannot bound this anchor reliably")
        base = cut if x > 0 else 1.-cut
        gain = float(logit(lower)-logit(base)) if lower > base else 0.
        records.append((x, y, n, lower, gain))
    return sorted(records)


def _gain(envelope, distance):
    if "anchors" not in envelope:
        return abs(distance)*envelope["min_slope"]
    # Interpolate only by monotonicity, separately on the two sides.
    return max((gain for x, _, _, _, gain in envelope["anchors"]
                if (0 < x <= distance or distance <= x < 0)), default=0.)


def _bounds(a, b, width):
    return (
        ("below", "fail", a < -width, b < -width),
        ("near_below", "fail", a < 0 and b >= -width, a >= -width and b < 0),
        ("near_at_or_above", "pass", b >= 0 and a <= width, a >= 0 and b <= width),
        ("above", "pass", b > width, a > width),
    )


def _factor(wrong, correct, ceiling, target):
    # W <= ceiling. Under the unsafe null E[W - target odds * C] >= 0.
    return math.log1p(.8 * (target / (1.-target) * correct - wrong) / ceiling)


def _progress(log_e, alpha, bound, target, max_correct=1.):
    threshold = -math.log(alpha)
    gap = threshold - log_e
    best = _factor(0., max_correct, bound, target)

    def count(value):
        if value < 0:
            return 0
        steps = value / best if best > 0 else math.inf
        return math.floor(steps) + 1 if math.isfinite(steps) else None

    return dict(LogEvidence=log_e, RequiredLog=threshold, MinimumCases=count(threshold),
                BestCaseAdditional=count(gap))


def _joint(rows, alpha, target, criterion):
    """One test of a union null. Marginal limits need not cover simultaneously."""
    for row in rows:
        c = row["CertainCorrect"]
        w = row.get("PossibleWrongProposals", row["PossibleErrors"])
        b = row.get("ClearanceBound", 1.)
        cutoff = target / (target + (1.-target)*b)
        if criterion == "joint":
            u = float(beta.isf(alpha, w+1, c)) if c else 1.
            row["MarginalUpper"] = b*u / (1.-u + b*u)
            p = float(binom.cdf(w, c+w, cutoff))
        else:
            evidence = math.fsum([w*_factor(b, 0., b, target), c*_factor(0., 1., b, target)])
            row.update(_progress(evidence, alpha, b, target))
            p = math.exp(-max(0., evidence))
        row.update(TestP=p, Qualified=p < alpha)
    joint = max(row["TestP"] for row in rows)
    for row in rows:
        row["JointP"] = joint


def _rules(plan, direction):
    """Recover a selected rule by its length and type in the locked common bank."""
    policy = plan["sequential"]
    if "rubric" in policy:
        from ._ordinal_confirmation import _rule
        rule = _rule(policy, direction, plan["max_clearance"])
        return {} if rule is None else {(len(rule.layers), policy["selection"]): rule}
    seq = _order(policy, None, 1 if direction == "pass" else -1)
    band = {q: (lo, hi) for q, _, lo, hi, _ in policy["pool"]["*"]}
    arms = {}
    for path, _, _, _, method in _catalog(tuple(x[1:] for x in seq), plan["max_clearance"], 1.5):
        pairs = [band[q] for q, *_ in seq[:len(path)]]
        if direction == "fail":
            pairs = [(1-hi, 1-lo) for lo, hi in pairs]
        arms[len(path), method] = (path, tuple(pairs))
    return arms


@lru_cache(maxsize=4096)
def _cross(rule, shift, wrong):
    path, pairs = rule
    endpoint = int(wrong)
    p = expit(logit(np.asarray(pairs)[:, endpoint]) + shift)
    power, _ = _operating(path, p[None, :], np.ones(len(path)))
    return float(power[0])


def _integrated(spec, plan, reserved, width, target, alpha):
    from ._double import _columns, _ids
    from ._review_checks import _digest, _interval, _strings
    policy = plan.get("sequential", {})
    envelope = policy.get("envelope")
    ordinal = "rubric" in policy
    if ordinal:
        envelope = dict(alpha=policy["calibration_alpha"], completion=policy["completion"])
    if envelope is None or spec.get("criterion", "anytime") != "anytime":
        raise ValueError("Integrated validation needs a locked sequential envelope and anytime testing")
    risk = alpha - envelope["alpha"]
    if risk <= 0:
        raise ValueError("Reserve audit error for the external envelope within audit alpha")
    d = spec["cases"]
    cols = ["Panel", "Protocol", "PolicyID", "Provisional", "Trials", "Rule", "TruthLower", "TruthUpper"]
    _columns(d, *cols)
    _strings(d, *cols[:4], "Rule")
    if (set(d) != set(cols) or set(_ids(d, "Panel")) & reserved
            or not d.Protocol.eq(plan["source"]).all() or not d.PolicyID.eq(policy["id"]).all()):
        raise ValueError("Use independent assignments from the same protocol and PolicyID")
    ceiling = plan["max_clearance"]
    rules = {side: _rules(plan, side) for side in ("pass", "fail")}

    @lru_cache(maxsize=4096)
    def passage(proposal, n, label, signed_distance, wrong):
        rule = rules[proposal][n, label]
        if ordinal:
            from ._ordinal_confirmation import _performance
            radius = abs(signed_distance)
            if math.isinf(radius):
                return 1.
            return _performance(rule, -radius if wrong else radius, 1 if wrong else -1)[0]
        shift = 0. if envelope.get("min_slope")==0. else _gain(envelope, signed_distance)
        return _cross(rule, -shift if wrong else shift, wrong)

    contributions = {key: [] for key, *_ in _bounds(0., 0., width)}
    records = []
    for panel, _, _, proposal, n, label, low, high in d[cols].itertuples(index=False, name=None):
        n = _number(n, "Trials")
        rule = rules.get(proposal, {}).get((n, label))
        if rule is None:
            raise ValueError("Supply a selected trial limit and rule from this sequential bank")
        a, b = _interval(low, high)
        if ordinal and (a < -100 or b > 100):
            raise ValueError("Use rubric reference distances within [-100,100]")
        records.append((panel, proposal, n, label, a, b))
        for key, side, possible, certain in _bounds(a, b, width):
            if not possible:
                continue
            distance = max(0., a if side == "pass" else -b)
            signed = distance if side == "pass" else -distance
            w = c = 0.
            if side != proposal:
                w = min(ceiling, passage(proposal, n, label, signed, True) + 1.e-12)
            elif certain:
                c = max(0., passage(proposal, n, label, signed, False) - 1.e-12) * envelope["completion"]**n
            contributions[key].append((w, c, _factor(w, c, ceiling, target)))
    reserved.update(d.Panel)
    rows = []
    for key, side, *_ in _bounds(0., 0., width):
        values = contributions[key]
        # Most favorable certifiable case, over all available schedules on
        # the correct side. This lower bound on effort never uses live scores.
        radius = width if key.startswith("near_") else math.inf
        signed = radius if side=="pass" else -radius
        best = max((max(0., passage(side, n, label, signed, False)-1.e-12) * envelope["completion"]**n
                    for n, label in rules[side]), default=0.)
        w, c, log_e = (math.fsum(v[i] for v in values) for i in range(3))
        p = math.exp(-max(0., log_e))
        rows.append(dict(Stratum=key, PossibleCases=len(values), WrongMassUpper=w,
                         CorrectMassLower=c, **_progress(log_e, risk, ceiling, target, best),
                         TestP=p, Target=target, Qualified=p < risk))
    report = pd.DataFrame(rows)
    report["JointP"] = min(1., float(report.TestP.max()) + envelope["alpha"])
    checks = dict(status="not_run")
    if "checks" in spec:
        if ordinal:
            from ._ordinal_confirmation import _controls
            checks = _controls(spec["checks"], plan, reserved)
        else:
            checks = _local_checks(spec["checks"], plan, reserved)
    report["LocalCheck"] = checks["status"]
    if checks["status"] not in ("not_run", "not_rejected"):
        report["Qualified"] = False
    return dict(width=width, target=target, alpha=alpha, panels=len(d), cases=_digest(records),
                qualified=bool(report.Qualified.all()), method="integrated", criterion="anytime",
                checks=checks), report


def _check_tails(n_low, n_high, n_cut, low, high, cut, same, limits):
    # Each trial is bounded conditional on the preceding results. The least
    # favorable common probability gives a conservative binomial tail.
    lower, upper, cut_min, cut_max, match = limits
    return (binom.cdf(low, 2*n_low, lower), binom.cdf(high, 2*n_high, upper),
            binom.cdf(cut, 2*n_cut, cut_min), binom.sf(cut-1, 2*n_cut, cut_max),
            binom.sf(same-1, n_cut, match))


def _local_checks(data, plan, reserved):
    """Fixed independent control pairs can veto a model-based certificate."""
    from ._double import _columns, _ids
    from ._review_checks import _digest, _interval, _strings
    policy = plan["sequential"]
    cols = ["Panel", "Protocol", "PolicyID", "FirstProbe", "SecondProbe",
            "TruthLower", "TruthUpper", "FirstResponse", "SecondResponse"]
    _columns(data, *cols)
    _strings(data, *cols[:5])
    if (set(data) != set(cols) or set(_ids(data, "Panel")) & reserved
            or not data.Protocol.eq(plan["source"]).all() or not data.PolicyID.eq(policy["id"]).all()):
        raise ValueError("Use separate control pairs under the locked protocol")
    lookup = {q: (family, lo, hi) for q, family, lo, hi, _ in policy["pool"]["*"]}
    envelope = policy["envelope"]
    records = []
    below, above, benchmark = [], [], []
    low = high = cut = same = 0
    missing = False
    for key, _, _, first, second, a, b, y, z in data[cols].itertuples(index=False, name=None):
        if (first not in lookup or second not in lookup
                or lookup[first][0] == lookup[second][0]):
            raise ValueError("Use two different bank families for each local check")
        a, b = _interval(a, b)
        marks = [None if pd.isna(v) else _number(v, "control response") for v in (y, z)]
        if any(v not in (None, 0., 1.) for v in marks):
            raise ValueError("Use binary control responses or explicit missing values")
        records.append((key, first, second, a, b, *marks))
        if None in marks:
            missing = True
            continue
        pairs = [lookup[first][1:], lookup[second][1:]]
        if b < 0:
            below.extend(float(expit(logit(1-hi)+_gain(envelope, b))) for _, hi in pairs)
            low += 2-sum(marks)
        elif a > 0:
            above.extend(float(expit(logit(lo)+_gain(envelope, a))) for lo, _ in pairs)
            high += sum(marks)
        elif a == b == 0:
            benchmark.extend(pairs)
            cut += sum(marks)
            same += int(y == z)
        else:
            raise ValueError("Controls need a known side or an exact benchmark")
    reserved.update(data.Panel)
    result = dict(pairs=len(data), cases=_digest(records))
    if missing or not (below and above and benchmark):
        return dict(**result, status="missing" if missing else "insufficient")
    counts = (len(below)//2, len(above)//2, len(benchmark)//2)
    limits = (min(below), min(above), min(x[0] for x in benchmark),
              max(x[1] for x in benchmark), max(max(1-lo, hi) for lo, hi in benchmark))
    tails = _check_tails(*counts, low, high, cut, same, limits)
    best = _check_tails(*counts, 0, 0, 0, counts[2], limits)
    best = (*best[:3], binom.sf(2*counts[2]-1, 2*counts[2], limits[3]), best[4])
    names = ["below", "above", "benchmark_low", "benchmark_high", "agreement"]
    status = "contradicted" if min(tails) <= .01 else "insufficient" if max(best) > .01 else "not_rejected"
    return dict(**result, status=status, tails=dict(zip(names, map(float, tails))))
