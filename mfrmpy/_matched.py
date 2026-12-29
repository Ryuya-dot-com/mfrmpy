"""Bidirectional confirmation with fresh cut performances in each local panel."""
from functools import lru_cache
import math

import numpy as np
import pandas as pd
from scipy.special import softmax, logsumexp

from ._paired import _number
from ._review_checks import _digest, _interval, _strings


@lru_cache(maxsize=64)
def _conditional(steps, k):
    """P(candidate score | sum of k+1 grades) at the cut. Common location cancels."""
    p = softmax(np.r_[0., -np.cumsum(np.asarray(steps) - np.mean(steps))])
    ref = p
    for _ in range(1, k):
        ref = np.convolve(ref, p)
    j = np.arange(len(ref)+len(p)-1)[:, None] - np.arange(len(p))
    a = p * ref[j.clip(0, len(ref)-1)] * ((j >= 0) & (j < len(ref)))
    if not np.all(a[(j >= 0) & (j < len(ref))] > 1.e-250):
        raise ValueError("Step spacing is too extreme for stable conditional probabilities")
    return a / a.sum(axis=1, keepdims=True)


def _null(grades, steps, levels, shifts=None):
    """One row per panel, one column per possible candidate total."""
    m, n, size = grades.shape
    p = np.ones((m, 1))
    for i in range(n):
        if steps:
            q = _conditional(steps[i], size-1)[grades[:, i].sum(axis=1)]
        else:
            q = (grades[:, i, :, None] == np.arange(levels)).mean(axis=1)
        if shifts is not None:
            with np.errstate(divide="ignore"):
                q = softmax(np.log(q)+shifts[:, i, None]*np.arange(levels), axis=1)
        nxt = np.zeros((m, p.shape[1]+levels-1))
        for j in range(levels):
            nxt[:, j:j+p.shape[1]] += p * q[:, j, None]
        p = nxt
    return p


def _tails(p, limit, residual=0.):
    if residual:
        # Different least-favourable laws for falsely passing and failing.
        x = residual*np.arange(p.shape[1])
        with np.errstate(divide="ignore"):
            log = np.log(p)
        left = softmax(log-x, axis=1)
        right = softmax(log+x, axis=1)
    else:
        left = right = p
    # Include ties, and keep a numerical margin inside the reserved allowance.
    return (np.cumsum(left, axis=1) <= limit-1.e-12,
            np.cumsum(right[:, ::-1], axis=1)[:, ::-1] <= limit-1.e-12)


def _evidence(p, total, distance, limit, target, residual=0.):
    """Bounds for a true pass. Reverse the support for a true fail."""
    low, high = _tails(p, limit, residual)
    x = np.arange(p.shape[1])
    with np.errstate(divide="ignore"):
        logs = np.log(p) + (distance[:, None]-residual)*x
    normalizer = logsumexp(logs, axis=1)
    law = np.exp(logs-normalizer[:, None])
    wrong = np.minimum(limit, (low*law).sum(axis=1)+1.e-12)
    correct = np.maximum(0., (high*law).sum(axis=1)-1.e-12)
    evidence = np.log1p(.8*(target/(1.-target)*correct-wrong)/limit)
    # Conditional likelihood against the minimum tilt. A veto only.
    clash = -.6*total + normalizer - logsumexp(logs-.6*x, axis=1)
    return evidence, clash, wrong, correct


def _verdict(grades, steps, levels, limit, residual=0.):
    p = _null(grades, steps, levels)
    lo, hi = _tails(p, limit, residual)
    idx = np.arange(len(p)), grades[:, :, 0].sum(axis=1)
    return hi[idx].astype(int) - lo[idx].astype(int)


def _prefix(grades, used, steps, levels, limit, residual=0.):
    """Can any possible completion change the fixed-horizon result?"""
    # For permutations the competitor minus observed grade decreases with the
    # observed grade. Ordered steps give the same order for the sum condition.
    if residual and not steps and used < grades.shape[1]:
        # Tilting changes the mass on ties in the permutation law.
        return np.full(len(grades), 2)
    full = grades.copy()
    full[:, used:, 0] = 0
    low = _verdict(full, steps, levels, limit, residual)
    if used == grades.shape[1]:
        return low
    full[:, used:, 0] = levels-1
    high = _verdict(full, steps, levels, limit, residual)
    return np.where(low == high, low, 2)


def _register_matched(spec, plan, config, people, reserved):
    from ._double import _columns, _ids, _integer
    from ._review import _label
    from ._sequential import _Matched
    bank, opt = spec["bank"], spec["matched"]
    if (set(spec) != {"bank", "matched"} or not isinstance(opt, dict)
            or not _Matched.__required_keys__ <= opt.keys() or opt.keys()-_Matched.__annotations__.keys()
            or opt["independent"] is not True or opt.get("by_design", True) is not True
            or not _label(opt["source"]) or opt["source"] in (plan["source"], config["source"])):
        raise ValueError("Specify a separate matched standard and one fixed bank only")
    levels = _integer(opt["levels"], "levels", 2)
    k = _integer(opt["anchors"], "anchors")
    local = isinstance(opt["floor"], dict)
    if local:
        from ._slope import _local_options
        floor = _local_options(opt["floor"], (opt["source"],plan["source"],config["source"]))
    else:
        floor = _number(opt["floor"], "floor")
    residual = _number(opt["residual"], "residual")
    if not 0 <= residual <= 100:
        raise ValueError("Give a nonnegative matched residual bound up to 100")
    _columns(bank, "Stage", "Probe")
    field = "field" in opt
    routed = bool({"CandidateRoute","AnchorRoute"} & set(bank))
    if local and not field and not routed and "by_design" not in opt:
        raise ValueError("Use crossed routes, conditional controls or matching by design for local slopes")
    if not residual and not field and "by_design" not in opt and not routed:
        raise ValueError("Zero residual requires matching by design. Otherwise specify a positive tolerance and validate pairs")
    _strings(bank, "Probe")
    used = reserved | set(people) | {t for t, _, _ in config["steps"]}
    limit = plan["alpha"]/len(people)
    if (bank.empty or (not field and set(bank)-{"Probe","Stage","Steps","CandidateRoute","AnchorRoute"}) or set(_ids(bank, "Probe")) & used
            or sorted(_integer(i, "Stage") for i in bank.Stage) != list(range(1, len(bank)+1))
            or (not local and not 0 < floor <= 100) or limit <= 1.e-12):
        raise ValueError("Use consecutive fresh matched stages, a positive floor up to 100 and a usable alpha")
    bank = bank.sort_values("Stage")
    if field:
        from ._field import _plan
        if isinstance(opt["field"],dict) and "design" in opt["field"]:
            from ._pilot import _reference
            bank = _reference(bank,opt["field"]["design"])
        reserved.update(bank.Probe)
        site,bank = _plan(bank,opt,floor,reserved | set(people))
        if "screened" in site:
            reserved.update(site["screened"]["ids"])
        opt = dict(opt,by_design=True)
    steps = []
    if "Steps" in bank:
        for v in bank.Steps:
            if not isinstance(v, (list, tuple)) or len(v) != levels-1:
                raise ValueError("Give one ordered step per category transition")
            a = tuple(_number(x, "Steps") for x in v)
            if tuple(sorted(a)) != a or max(map(abs, a)) > 100:
                raise ValueError("Use ordered steps within [-100,100] or omit Steps for permutations")
            _conditional(a, k)
            steps.append(a)
    # A missing tail cell can be amplified by the tilt in validation.
    if steps:
        loss = 0.
        for a in steps:
            law = _conditional(a, k)
            loss -= math.log(float(law[law > 0].min()))
    else:
        loss = len(bank)*math.log(k+1)
    if loss > 680.:
        raise ValueError("The matched score range is too wide for stable conditional validation")
    if not field:
        reserved.update(bank.Probe)
    reserved.update(people)
    policy = dict(matched=opt["source"], size=len(people), anchors=k, levels=levels,
                  floor=floor, residual=residual, by_design="by_design" in opt,
                  probes=bank.Probe.tolist(), steps=steps)
    if local or routed or {"interim","bridge_pairs"} & opt.keys():
        from ._matched_path import _route_plan
        policy.update(_route_plan(bank, opt, loss))
    if field:
        policy["field"] = site
        if "screened" in site:
            from ._pilot import _seal
            if site["screened"]["seal"] != _seal(bank,opt,limit):
                raise ValueError("Use the frozen form and allowance returned by pilot planning")
    if field or (local and "adaptive" in floor):
        if "adaptive" in floor and floor["adaptive"]["pairs"] < len(bank):
            raise ValueError("Allow at least one independent pair per task")
        # Limit differential tilts before convolving. A common tilt is applied later.
        room = 680.-loss-policy["bridge_pairs"]*math.log(2.)*(2 if policy["interim"] else 1)
        policy["tilt_cap"] = max(0., room/(len(bank)*(levels-1)))
    policy["id"] = _digest([("matched-1", plan["source"], plan["alpha"], policy, config["cut"])])
    if not steps and math.exp(-loss) > limit-1.e-12:
        policy["too_few_permutations"] = True
    plan.update(sequential=policy, max_clearance=limit)


def _records(data, policy, reserved, validation):
    from ._double import _ids
    if "matched" not in policy:
        raise ValueError("Benchmark grades require a matched protocol")
    if "field" in policy:
        from ._field import _align
        data = _align(data,policy,reserved)
    names = ["Probe", "PolicyID", "EvidenceID"]
    if policy.get("route_codes"):
        names.append("Route")
    if validation:
        names.extend(["Panel", "Role"])
    _strings(data, *names)
    cols = names + ["Response"] + (["TruthLower","TruthUpper"] if validation else [])
    probes = set(policy["probes"])
    if (set(data) != set(cols) or data.empty or not data.PolicyID.eq(policy["id"]).all()
            or set(_ids(data, "EvidenceID")) & reserved or not set(data.Probe) <= probes):
        raise ValueError("Supply complete separate matched records with the locked PolicyID and fresh evidence IDs")
    if policy.get("route_codes"):
        routes = dict(zip(policy["probes"], zip(policy["candidate_routes"],policy["anchor_routes"])))
        roles = data.Role if validation else ["anchor"]*len(data)
        if any(routes[q][int(who=="anchor")] != actual for q,who,actual in zip(data.Probe,roles,data.Route)):
            raise ValueError("Use the assigned scoring route for each matched response")
    reserved.update(data.EvidenceID)
    frame = data[cols].copy()
    if validation:
        if set(frame.Panel) & reserved or set(frame.Role) != {"candidate","anchor"}:
            raise ValueError("Use independent panels with candidate and anchor rows")
        reserved.update(frame.Panel)
    for value in frame.Response:
        if _number(value, "Response") not in range(policy["levels"]):
            raise ValueError("Use complete integer matched grades starting at zero")
    frame["Response"] = frame.Response.astype(int)
    return frame


def _matrix(frame, policy, validation):
    probes = policy["probes"]
    if validation:
        if policy.get("interim") and not policy["bridge_pairs"] and set(frame.Probe)==set(probes[:policy["interim"]]):
            probes = probes[:policy["interim"]]
        main = frame[frame.Role=="candidate"]
        if len(main) != len(probes) or set(main.Probe) != set(probes):
            raise ValueError("Give exactly one candidate per task and panel")
        frame = frame[frame.Role=="anchor"]
    groups = frame.groupby("Probe").Response
    if set(frame.Probe) != set(probes) or not groups.size().eq(policy["anchors"]).all():
        raise ValueError("Return the planned number of anchors on every task")
    anchors = [sorted(groups.get_group(q).tolist()) for q in probes]
    if not validation:
        return anchors
    return np.column_stack([main.set_index("Probe").loc[probes,"Response"].to_numpy(), anchors])


def _benchmarks(data, plan, reserved):
    policy = plan.get("sequential", {})
    frame = _records(data, policy, reserved, False)
    plan["benchmarks"] = _matrix(frame, policy, False)
    plan["benchmark_id"] = _digest(frame.itertuples(index=False, name=None))
    if "field" in policy:
        plan["origin_id"] = _digest(enumerate(data.Origin))


def _pair_logs(difference, tolerance):
    """Log LR for equality against each edge conditional on unordered grade pairs."""
    v = .5*tolerance*difference
    base = np.logaddexp(v, -v)-math.log(2.)
    return base-v, base+v


def _equivalence(data, policy, reserved, alpha):
    from ._double import _columns, _ids
    if policy["by_design"]:
        if data is not None:
            raise ValueError("Choose matching by design or independent paired verification before validation")
        return dict(status="by_design", count=0)
    cols = ["PolicyID","CandidateID","AnchorID","Candidate","Anchor"]
    _columns(data, *cols)
    _strings(data, *cols[:3])
    ids = set(_ids(data, "CandidateID")) | set(_ids(data, "AnchorID"))
    if (set(data) != set(cols) or data.empty or not data.PolicyID.eq(policy["id"]).all()
            or ids & reserved or len(ids) != 2*len(data)):
        raise ValueError("Supply independent pairs with distinct IDs and the locked PolicyID")
    reserved.update(ids)
    for col in ("Candidate","Anchor"):
        if any(_number(y, col) not in range(policy["levels"]) for y in data[col]):
            raise ValueError("Return complete integer paired grades starting at zero")
    diff = data.Candidate.to_numpy(float) - data.Anchor.to_numpy(float)
    pos, neg = _pair_logs(diff, policy["residual"])
    evidence = np.minimum(pos.cumsum(), neg.cumsum())
    passed = np.flatnonzero(evidence > -math.log(alpha))
    count = int(passed[0])+1 if len(passed) else len(data)
    return dict(status="verified" if len(passed) else "insufficient", count=count,
                log_e=float(evidence[count-1]), alpha=alpha,
                digest=_digest(enumerate(data[cols].itertuples(index=False,name=None))))


def _panels(data, policy):
    panels = {}
    for panel, frame in data.groupby("Panel", sort=False, observed=True):
        intervals = {_interval(a,b) for a,b in zip(frame.TruthLower,frame.TruthUpper)}
        if len(intervals) != 1:
            raise ValueError("Give one independent truth interval per panel")
        a,b = intervals.pop()
        if a < -100 or b > 100:
            raise ValueError("Keep reference distances within [-100,100]")
        if "field" in policy and set(frame.Probe)!=set(policy["probes"]):
            raise ValueError("Use every independent unit in each field validation panel")
        panels[panel] = (a,b,_matrix(frame, policy, True))
    return panels


def _audit_matched(spec, plan, reserved, alpha, archive=None):
    from ._local_risk import _bounds, _progress
    policy = plan.get("sequential", {})
    width = _number(spec["width"], "width")
    target = _number(spec["target"], "target")
    if (spec.get("method") != "matched" or not 0 < target < .5 or width <= 0
            or "matched" not in policy or spec.get("criterion", "anytime") != "anytime"):
        raise ValueError("Use matched independent validation with positive width and a target below .5")
    record = policy.get("field",{}).get("screened")
    if record and (target>.05 or alpha>.05 or width!=record["width"]):
        raise ValueError("Keep the screened width and use target and audit alpha at most .05")
    from ._matched_path import _audit_path, _bridges
    controls = {}
    if policy.get("route_codes"):
        if not policy["bridge_pairs"] and "checks" in spec:
            raise ValueError("Do not add external checks to crossed scoring routes")
        check = dict(status="conditioned_pairs" if policy["bridge_pairs"] else "crossed", count=0)
    else:
        check = _equivalence(spec.get("checks"), policy, reserved, min(alpha, plan["alpha"]))
    data = spec["cases"]
    field = "field" in policy
    if field and isinstance(data,pd.DataFrame) and "Origin" in data:
        check["origins"] = _digest(enumerate(data.Origin))
    local = isinstance(policy["floor"],dict)
    if "standards" in spec and not local:
        raise ValueError("Use a local floor setting with slope standards")
    if local and isinstance(data,pd.DataFrame) and data.empty and not len(data.columns):
        data = pd.DataFrame(columns=["Panel"])
    elif not isinstance(data, pd.DataFrame) or len(data) or policy["by_design"] or policy.get("route_codes"):
        data = _records(data, policy, reserved, True)
    else:
        # A preflight can stop before any four-stratum panels are recruited.
        data = pd.DataFrame(columns=["Panel"])
    if policy.get("bridge_pairs") and (len(data) or "checks" in spec):
        controls, check["digest"] = _bridges(spec.get("checks"),policy,reserved,data.Panel)
        check["count"] = len(spec["checks"])
    groups = {key: [] for key, *_ in _bounds(0., 0., width)}
    limit = plan["max_clearance"]
    panels = _panels(data,policy)
    floor = policy["floor"]
    history = policy.get("history",{})
    history_alpha, uses = history.get("alpha",0.), history.get("uses",1)
    benefit = archive
    if "link_spread" in history:
        from ._links import _verify
        status, token = _verify(policy,archive,spec.get("standards"),spec.get("links"))
        check.update(link_status=status,links=token)
        if status != "verified":
            benefit = None
        if status == "pending" and panels:
            raise ValueError("Complete the common standard comparison before local validation")
    if local:
        from ._slope import _calibrate
        slope = _calibrate(policy,panels,controls,spec.get("standards"),reserved,alpha/uses-history_alpha,benefit)
        if "link_spread" in history and benefit is None:
            for item in slope["details"]:
                item["LocalLower"] = item["Lower"]
            if status=="pending":
                slope["ready"] = False
        floor, alpha = slope["lower"], slope["risk_alpha"]
    vector = slope.get("vector") if local else None
    probes_check = {key:[] for key in groups}
    if vector is not None and slope["details"][0]["Calibration"] == "revise" and (panels or "screens" in spec):
        raise ValueError("Revise the form before recruiting new panels")
    if vector is not None and panels and slope["details"][0]["Calibration"] == "collect":
        raise ValueError("Complete adaptive calibration before recruiting independent validation panels")
    for panel, (a,b,grades) in panels.items():
        if "interim" not in policy:
            p = _null(grades[None], policy["steps"], policy["levels"])
        total = grades[:,0].sum()
        for key, side, possible, certain in _bounds(a,b,width):
            if not possible:
                continue
            if vector is not None and key.startswith("near_"):
                probes_check[key].append((panel,a,b,grades) if certain else None)
            if certain:
                up = side == "pass"
                d = (a if up else -b)*floor
                if vector is not None:
                    from ._matched_path import _vector_bounds
                    pairs = controls[panel][None] if controls else None
                    contribution = _vector_bounds(policy, grades[None], pairs, 1 if up else -1,
                                                  (a if up else -b)*np.array([vector]), limit, target)
                elif "interim" in policy:
                    pairs = controls[panel][None] if controls else None
                    contribution = _audit_path(grades,policy,pairs,1 if up else -1,d,limit,target)
                else:
                    contribution = _evidence(p if up else p[:,::-1],
                                             total if up else p.shape[1]-1-total,
                                             np.array([d]), limit, target, policy["residual"])
                groups[key].append(tuple(float(t[0]) for t in contribution))
            else:
                groups[key].append((math.log(.2), 0., limit, 0.))
    credits = {}
    if archive:
        from ._history import _panel_credit
        if "link_spread" in history:
            credits = dict.fromkeys(groups,0.)
        else:
            credits = _panel_credit(archive,policy,slope,width,limit,target,alpha)
    rows = []
    for key, values in groups.items():
        log_e = credits.get(key,0.)
        clash = wrong = correct = 0.
        veto = False
        used = 0
        for gain, increment, w, c in values:
            used += 1
            log_e += gain
            clash += increment
            wrong += w
            correct += c
            veto = clash >= math.log(100.)
            if veto or log_e > -math.log(alpha):
                break
        rows.append(dict(Stratum=key, PossibleCases=len(values), CasesUsed=used,
                         WrongMassUpper=wrong, CorrectMassLower=correct, Target=target,
                         **_progress(log_e, alpha, limit, target), LogContradiction=clash,
                         LocalCheck="contradicted" if veto else "no_veto",
                         TestP=math.exp(-max(0.,log_e)), Qualified=not veto and log_e > -math.log(alpha)))
    report = pd.DataFrame(rows)
    report["Matching"] = check["status"]
    report["PairsUsed"] = check["count"]
    if check["status"] == "insufficient":
        report["Qualified"] = False
    report["JointP"] = max(report.TestP.max(), math.exp(-max(0., check.get("log_e", math.inf))))
    if local:
        report["SlopeLower"] = floor
        report["SlopeAlpha"] = slope["alpha"]
        report["ReferenceAlpha"] = slope["reference_alpha"]
        report["RiskAlpha"] = alpha
        report["SlopePanels"] = slope["panels"]
        report["StandardPairs"] = slope["pairs"]
        if vector is not None:
            report["MeanSlopeLower"] = np.mean(vector)
        if field:
            from ._field import _monitor, _flat
            report["FlatPanels"] = sum(int(_flat(g[None],policy)[0]) for _,_,g in panels.values())
            if archive:
                if "link_spread" in history:
                    report["LinkStatus"] = status
                report["HistoryAlpha"] = history_alpha
                report["PlannedUses"] = uses
                report["HistoryLog"] = report.Stratum.map(credits)
                report["LocalLog"] = report.LogEvidence-report.HistoryLog
            if archive or "distances" in policy["field"]:
                report["RiskPassed"] = report.Qualified & bool(slope["ready"])
                if "screens" in spec:
                    from ._history import _screens
                    check["screens"] = _screens(spec["screens"], policy, reserved, width,
                                                probes_check, report)
            if record:
                cap = record["panel_cap"]
                room = (4+2*cap)*len(policy["probes"])*(policy["anchors"]+1)
                remaining = room-len(data)-len(spec.get("screens",()))
                if remaining<0:
                    raise ValueError("Keep risk and diagnostic grades within the locked panel budget")
                report["PanelCap"] = cap
                if slope["details"][0]["Calibration"] == "revise":
                    remaining = 0
                report["RemainingPanelGrades"] = remaining
            _monitor(policy,probes_check,slope,report)
        elif vector is not None:
            from ._matched_path import _diagnostics, _screen
            pred = np.array([[r["Prediction"] for r in slope["details"]]])
            checks = []
            for key in ("near_below","near_at_or_above"):
                used = report.loc[report.Stratum==key,"CasesUsed"].iat[0]
                summary = np.zeros(3)
                for record in probes_check[key][:used]:
                    if record is None:
                        continue
                    panel,a,b,grades = record
                    pairs = controls[panel][None] if controls else None
                    summary += np.array(_diagnostics(policy,grades[None],pairs,pred*((a+b)/2)))[:,0]
                checks.append(summary)
            shift, deficit, copy, veto = _screen(*checks)
            report["LocationZ"] = shift
            report["ShortfallZ"] = deficit
            report["RepeatLogEvidence"] = copy
            report["ModelCheck"] = ("pending" if not report.Qualified.all() else
                                    "contradicted" if veto else "no_veto")
            if veto and report.Qualified.all():
                report["Qualified"] = False
        if not slope.get("ready", floor):
            report["Qualified"] = False
        report["JointP"] = np.minimum(1.,uses*(report.JointP+slope["alpha"]+slope["reference_alpha"]+history_alpha))
    metadata = dict(method="matched", criterion="anytime", width=width, target=target, alpha=alpha, checks=check,
                    qualified=bool(report.Qualified.all()), panels=data.Panel.nunique(),
                    cases=_digest(enumerate(data.itertuples(index=False,name=None))))
    if local:
        metadata.update(slope=slope, alpha=spec["alpha"])
    if archive:
        metadata["history"] = archive["rows"]
    return metadata, report


def _run_matched(result, spec, decisions, reserved):
    from ._sequential import _history
    from ._matched_path import _stop
    plan = result["settings"]["release"]
    policy = plan["sequential"]
    probes = policy["probes"]
    levels, steps = policy["levels"], policy["steps"]
    limit = plan["max_clearance"]
    trials = len(probes)
    if "design" in spec["sequential"]["matched"].get("field",{}):
        from ._field_design import _compare
        result.update(_compare(spec["sequential"],policy,limit,reserved))
        for row in decisions:
            row.update(Action="review_confirmation_design",Reason="planning_only")
        return
    audit = plan.get("audit")
    slope = audit.get("slope") if audit else None
    if slope:
        result["slope"] = pd.DataFrame(slope["details"]).assign(ExternalTarget=slope["target"])
    if "history" in policy:
        result["history"] = pd.DataFrame(audit["history"] if audit else policy["history"]["sources"])
    if "link_spread" in policy.get("history",{}):
        from ._links import _assignment
        result["link_plan"] = _assignment(policy)
    approved = bool(audit and audit["qualified"])
    blocked = policy.get("too_few_permutations", False)
    missing_pairs = policy.get("bridge_pairs") and "bridges" not in plan
    active = not blocked and (audit is None or approved) and "benchmarks" in plan and not missing_pairs
    field = "field" in policy
    pending = not audit and (field or (isinstance(policy["floor"],dict) and "adaptive" in policy["floor"]))
    if pending:
        active = False
    batch = decisions[0]["BatchID"]
    route = dict(Trials=trials, sequence=[(q,1) for q in probes])
    chosen = {r["Person"]:route for r in decisions} if active else {}
    evidence = spec.get("evidence")
    pairs = np.asarray(plan["bridges"])[None] if "bridges" in plan else None
    if policy.get("route_codes"):
        routes = dict(zip(probes,policy["candidate_routes"]))
        result["routing"] = pd.DataFrame(dict(Probe=probes,CandidateRoute=policy["candidate_routes"],
                                              AnchorRoute=policy["anchor_routes"]))
        if evidence is not None:
            _strings(evidence, "Probe", "Route")
            if not evidence.Probe.map(routes).eq(evidence.Route).all():
                raise ValueError("Return each live grade with its assigned scoring route")
            evidence = evidence.drop(columns="Route")
    if field:
        from ._field import _align, _schedule
        result["routing"],result["units"] = _schedule(policy,plan.get("benchmarks"))
        if evidence is not None:
            evidence = _align(evidence,policy,reserved)
    history = _history(evidence, batch, chosen, reserved, levels)
    dispatch, schedules = [], []
    for row in decisions:
        person = row["Person"]
        row.update(ConfirmationDecision="hold", TrialsUsed=0, TrialLimit=trials, ConfirmationCost=0)
        schedules.append(dict(Person=person, PolicyID=policy["id"], Trials=trials,
                              First=probes[0], Rule="matched", Allowance=limit, Selected=active))
        if not active:
            if pending:
                row.update(Action="calibrate_locally", Reason="slope_unverified")
            elif (slope and audit["checks"].get("link_status")=="pending"
                  and slope["pairs"]==policy["field"]["pairs"]):
                row.update(Action="compare_common_standards", Reason="common_grades_pending")
            elif slope and not slope.get("ready", slope["lower"]):
                finished = "vector" in slope and slope["details"][0]["Calibration"] != "collect"
                row.update(Action="review_confirmation_design" if finished else "calibrate_locally",
                           Reason="slope_unverified")
            elif slope and "vector" in slope and result["audit"].ModelCheck.eq("contradicted").all():
                row.update(Action="review_confirmation_design", Reason="validation_model_conflict")
            elif audit and "RiskPassed" in result["audit"] and result["audit"].RiskPassed.all() and not approved:
                row.update(Action="collect_screens",Reason="local_screen_pending")
            elif audit and audit["checks"]["status"] == "insufficient":
                row.update(Action="verify_matched_scoring", Reason="matched_shift_unverified")
            elif blocked:
                row.update(Action="review_confirmation_design", Reason="confirmation_unreachable")
            elif missing_pairs and (audit is None or approved):
                row.update(Action="collect_bridge_pairs", Reason="matched_pairs_pending")
            elif audit is None or approved:
                row.update(Action="collect_benchmarks", Reason="matched_benchmarks_pending")
            continue
        grades = np.zeros((1,trials,1+policy["anchors"]), dtype=int)
        grades[0,:,1:] = plan["benchmarks"]
        log = history.get(person, {})
        for j, probe in enumerate(probes, 1):
            if j not in log:
                row.update(Action="confirm_independently", Reason="awaiting_confirmation")
                dispatch.append((person,batch,j,probe,1))
                break
            value = log.pop(j)
            row.update(TrialsUsed=j, ConfirmationCost=j)
            if value is None:
                row.update(Action="hold", Reason="missing_confirmation")
                break
            grades[0,j-1,0] = int(value)
            if "interim" in policy:
                verdict = _stop(policy,grades,pairs,limit,j)[0]
            else:
                verdict = _prefix(grades,j,steps,levels,limit,policy["residual"])[0]
            if verdict == 2:
                continue
            if not verdict:
                reason = "matched_inconclusive"
                if field:
                    from ._field import _flat
                    if j >= (policy["interim"] or trials) and _flat(grades,policy)[0]:
                        reason = "constant_raw_scores"
                row.update(Action="hold", Reason=reason)
            else:
                side = "pass" if verdict == 1 else "fail"
                row["ConfirmationDecision"] = side
                if approved:
                    row.update(Decision=side, Action="none", Reason="matched_confirmation")
                else:
                    row.update(Action="validate_locally", Reason="uncertified_selective_risk")
            break
        if log:
            raise ValueError("Return a consecutive matched prefix ending at the first stop")
    result.update(schedules=pd.DataFrame(schedules),
                  confirmation=pd.DataFrame(dispatch, columns=["Person","BatchID","Trial","Probe","Cost"]),
                  confirmation_reserved=len(chosen)*trials,
                  confirmation_spent=sum(r["TrialsUsed"] for r in decisions),
                  benchmark_grades=policy["anchors"]*trials if "benchmarks" in plan else 0)

    if field:
        from ._field import _close
        _close(result,spec,decisions,reserved,active and not dispatch)
        result["confirmation"] = result["confirmation"].merge(
            result["routing"][["Probe","Unit","Route","Key","Epoch"]],on="Probe",how="left")
    if policy.get("route_codes"):
        result["confirmation"]["Route"] = result["confirmation"].Probe.map(routes)
        result["bridge_pairs"] = 0 if pairs is None else pairs.shape[1]*pairs.shape[2]
