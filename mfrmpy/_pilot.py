"""Screen task variants, then verify a frozen form on fresh pairs."""
import numpy as np
import pandas as pd
from scipy.special import softmax

from ._matched import _conditional
from ._matched_path import _convolve
from ._paired import _number
from ._review_checks import _digest, _strings
from ._slope import _invert


def _bounds(law, high, far, alpha, *, signs=False):
    """Inclusive conditional tail of the sum of high grades, one row per task."""
    m, n, _ = law.shape
    mass = np.ones((m, 1))
    # All pairs use the largest possible gap in the task, so one tilt suffices.
    if -np.log(law[law > 0].min()) * n > 680:
        raise ValueError("Reduce pair count or step range for stable exact calibration")
    for j in range(n):
        mass = _convolve(mass, law[:, j])
    x = np.arange(mass.shape[1])
    with np.errstate(divide="ignore"):
        base = np.log(mass)
    tail = x >= high.sum(axis=1)[:, None]

    def evidence(b):
        p = softmax(base + (b * far)[:, None] * x, axis=1)
        return -np.log((p * tail).sum(axis=1) + 1.e-12)

    lower = _invert(evidence, alpha, (m,))
    return (lower, (mass * tail).sum(axis=1)) if signs else lower


_RATIOS = np.linspace(0., 3., 61)
_PRIOR = -.5 * ((_RATIOS - 1.) / .65)**2


def _predict(law, high, gaps, ref):
    """Conditional grid posterior for planning and diagnostic vetoes only."""
    x = np.arange(law.shape[-1])
    grid = ref[:, None] * _RATIOS
    logp = np.broadcast_to(_PRIOR, grid.shape).copy()
    for j in range(high.shape[1]):
        tilt = grid * gaps[:, j, None]
        # Normalize at the highest supported grade to avoid overflow.
        last = x[-1] - (law[:, j, ::-1] > 0).argmax(1)
        weights = np.exp(tilt[:, :, None] * np.minimum(0, x - last[:, None])[:, None, :])
        logp += tilt * (high[:, j] - last)[:, None] - np.log((weights * law[:, j, None]).sum(2))
    return softmax(logp, axis=1)


def _seal(bank, matched, limit):
    """Detect changes to the selected form between planning and verification."""
    f = matched["field"]
    record = f["screened"]
    rows = [(r.Probe, r.Unit, r.Route, float(r.Reference), tuple(map(float, r.Steps)))
            for r in bank.sort_values("Stage").itertuples()]
    if "min_separation" in record:
        rows.append(("min_separation", float(record["min_separation"])))
    return _digest([(record["digest"], sorted(record["ids"]), float(record["width"]), int(record["panel_cap"]),
                     matched["source"], int(matched["levels"]), int(matched["interim"]),
                     int(matched["anchors"]), limit, f["epoch"], int(f["pairs"]),
                     list(map(float, f["distances"])), rows)])


def _reference(bank, design):
    if "Reference" in bank or not isinstance(design, dict) or "pilot" not in design:
        return bank
    width = _number(design.get("width", .1), "width")
    if not 0 < width <= 1:
        raise ValueError("Give a positive planning width up to one")
    return bank.assign(Reference=1./max(.01, width))


def _screen(bank, data, levels, reserved):
    """Use all registered variants, including those with no informative margins."""
    fields = ["Probe", "Route", "HighID", "LowID"]
    cols = fields + ["High", "Low", "DistanceLower", "DistanceUpper"]
    _strings(data, *fields)
    ids = set(data.HighID) | set(data.LowID)
    if (set(data) != set(cols) or set(data.Probe) != set(bank.Probe)
            or not data.Probe.map(bank.set_index("Probe").Route).eq(data.Route).all()
            or len(ids) != 2*len(data) or ids & reserved):
        raise ValueError("Use fresh same-route pilot pairs for every registered variant")
    pilot = data[cols].copy()
    for col in cols[4:]:
        pilot[col] = [_number(v, col) for v in data[col]]
    if (not pilot.High.isin(range(levels)).all() or not pilot.Low.isin(range(levels)).all()
            or not ((pilot.DistanceLower > 0) & (pilot.DistanceUpper <= 100)
                    & (pilot.DistanceLower <= pilot.DistanceUpper)).all()):
        raise ValueError("Use keyed pilot grades from zero and positive ordered distance bounds")
    pilot = pilot.sort_values(["Probe", "HighID"])
    token = _digest(pilot.itertuples(index=False, name=None))
    rows, weights = [], {}
    for task in bank.itertuples():
        d = pilot[pilot.Probe == task.Probe]
        y, z = d.High.to_numpy(int), d.Low.to_numpy(int)
        total = y + z
        law = _conditional(tuple(task.Steps), 1)[total][None]
        far = d.DistanceUpper.to_numpy()
        ref = float(task.Reference)
        pred = _predict(law, y[None], ((d.DistanceLower.to_numpy()+far)/2)[None], np.array([ref]))[0]
        weights[task.Probe] = pred
        lower = _bounds(law, y[None], np.array([far.max()]), .05/len(bank))[0]
        empty = (total == 0).sum()
        full = (total == 2*(levels-1)).sum()
        positive = y.sum() > z.sum()
        if max(empty, full)*2 >= len(y):
            advice = ("ease_prompt" if empty > full else "increase_demand" if full > empty
                      else "review_extremes")
        elif not positive:
            advice = "check_key_and_descriptors"
        elif not lower:
            advice = "verify_on_fresh_pairs"
        else:
            advice = "replicate_signal"
        q = _RATIOS[np.searchsorted(pred.cumsum(), .25)] * ref
        rows.append(dict(Probe=task.Probe, Unit=task.Unit, Route=task.Route, Pairs=len(y),
                         BothFloor=empty, BothCeiling=full, MeanGap=(y-z).mean(),
                         Prediction=(pred @ _RATIOS)*ref, PlanningQuartile=q,
                         PilotLower=lower, Advice=advice,
                         Eligible=positive and advice in ("verify_on_fresh_pairs", "replicate_signal")))
    table = pd.DataFrame(rows)
    comparable = (table.Pairs.nunique() == 1 and bank.Steps.map(tuple).nunique() == 1
                  and pilot.DistanceLower.nunique() == 1 and pilot.DistanceLower.eq(pilot.DistanceUpper).all())
    table["Ranking"] = "mean_gap" if comparable else "conditional_quartile"
    return table, weights, dict(ids=sorted(ids), digest=token)


def _draw_slopes(g, bank, weights, m):
    return np.column_stack([r.Reference*g.choice(_RATIOS, size=m, p=weights[r.Probe])
                            for r in bank.itertuples()])


def _fixed(laws, high, far, ref, delta):
    """Same fixed-size test in the planner, field audit and replication studies."""
    m, rounds, t, levels = laws.shape
    q = laws.transpose(0, 2, 1, 3).reshape(m*t, rounds, levels)
    y = high.transpose(0, 2, 1).reshape(m*t, rounds)
    gap = np.tile(far, m)
    base = np.tile(ref, m)
    # If any slope is nonpositive, passing every sign test costs at most
    # delta. Otherwise the simultaneous lower limits cost at most delta.
    lower, p0 = _bounds(q, y, gap, delta/t, signs=True)
    signs = p0.reshape(m, t) < delta-1.e-12
    lower = np.where(signs.all(1)[:, None], lower.reshape(m, t), 0.)
    p = _predict(q, y, np.broadcast_to(gap[:, None], y.shape), base)
    return lower, ((p @ _RATIOS)*base).reshape(m, t), p0.reshape(m, t)


def _futile(pairs, levels, threshold):
    """Veto only. Average keyed separation across the first two complete rounds."""
    gap = pairs[:, :2, :, 0] - pairs[:, :2, :, 1]
    return gap.mean(axis=(1, 2))/(levels-1) < threshold


def _verify(policy, records, delta, digest, risk, standards):
    f = policy["field"]
    names = policy["probes"]
    n, m = len(names), len(records)
    gaps = np.asarray(f["distances"])
    if (m > f["pairs"] or any(r[0] != names[i % n] or not r[3] <= gaps[i % n] <= r[4]
                              for i, r in enumerate(records))):
        raise ValueError("Follow the fixed post-selection order, pair budget and distances")
    lower = np.zeros(n)
    pred = np.asarray(f["reference"])
    complete = m == f["pairs"]
    threshold = f["screened"].get("min_separation")
    stopped = False
    if threshold is not None and m >= 2*n:
        pairs = standards[["High", "Low"]].iloc[:2*n].to_numpy(int).reshape(1, 2, n, 2)
        stopped = bool(_futile(pairs, policy["levels"], threshold)[0])
        if stopped and m > 2*n:
            raise ValueError("Stop after two rounds with insufficient separation and revise the form")
    if complete:
        law = np.stack([r[1] for r in records]).reshape(1, -1, n, policy["levels"])
        y = np.array([r[2] for r in records]).reshape(1, -1, n)
        far = np.array([r[4] for r in records]).reshape(-1, n).max(0)
        a, b, p0 = _fixed(law, y, far, pred, delta)
        lower, pred = a[0], b[0]
    collect = not (complete or stopped)
    rows = [dict(Probe=q, Components=m//n + int(i < m % n), Lower=float(lower[i]),
                 Prediction=float(pred[i]), SignP=float(p0[0, i]) if complete else None,
                 NextPairs=int(collect and i >= m % n),
                 NextDistance=float(gaps[i]) if collect and i >= m % n else None,
                 Calibration="revise" if stopped else "budget" if complete else "collect") for i, q in enumerate(names)]
    return dict(lower=float(lower.min()), vector=lower.tolist(), ready=bool(lower.any()),
                alpha=delta, reference_alpha=0., risk_alpha=risk, panels=0, pairs=m,
                digest=digest, target=None, details=rows)
