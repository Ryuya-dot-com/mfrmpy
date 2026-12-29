"""Variation of person predictions due to a separate calibration only."""
import numpy as np
import pandas as pd
from scipy.stats import t

from . import anchor_intervals, basic_analysis, engine, measure_reporting, project
from ._selection import numeric_id_issue
from .._paired import _number


def _targets(settings):
    fixed = settings.get("anchors", [])
    groups = settings.get("group_anchors", [])
    if (settings["method"] != "MML" or not (fixed or groups)
            or len({a["Facet"] for a in fixed+groups}) != 1):
        raise ValueError("anchor_calibration requires MML and anchors on one facet")
    facet = (fixed or groups)[0]["Facet"]
    values = {a["Level"]: a["Anchor"] for a in fixed}
    means = {a["Group"]: a["GroupValue"] for a in groups}
    if values.keys() & means.keys():
        raise ValueError("Give fixed levels and anchored group means distinct labels")
    return facet, values | means


def _inputs(analysis, request):
    fit = analysis["fit_settings"]
    facet, values = _targets(fit)
    if not isinstance(request, dict) or request.get("kind") != "independent":
        raise ValueError("Confirm independent external calibration with kind='independent'")
    source = request.get("source")
    modes = set(request) & {"blocks", "covariance", "draws"}
    if (not isinstance(source, str) or not source.strip() or len(modes) != 1
            or set(request)-{"bias_bound"} != modes | {"source", "kind", "work_ids"}):
        raise ValueError("Give source, work_ids and exactly one of blocks, covariance or draws")
    mode, = modes
    bias = _number(request.get("bias_bound", 0.), "bias_bound")
    if bias < 0 or ("bias_bound" in request and
            (mode != "blocks" or len(values) != 1 or fit["population_mean"] != "estimate")):
        raise ValueError("A nonnegative bias_bound requires independent blocks for one movable origin")
    frame = request[mode]
    if (not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique
            or set(frame.columns) != set(values) or not frame.index.is_unique
            or not all(pd.api.types.is_numeric_dtype(d) and d.kind in "iuf" for d in frame.dtypes)):
        raise ValueError("Label numeric calibration columns by anchored levels or group names")
    labels = list(values)
    x = frame.loc[:, labels].to_numpy(dtype=float)
    if not np.isfinite(x).all() or (mode != "covariance" and len(x) < 2):
        raise ValueError("Use finite calibration values and at least two blocks or draws")
    df = None
    if mode == "blocks":
        if not np.allclose(x.mean(axis=0), list(values.values()), atol=1e-9, rtol=0):
            raise ValueError("Use the mean of the independent calibration blocks as each anchor")
        df = len(x)-1
        frame = pd.DataFrame(np.atleast_2d(np.cov(x.T))/len(x), index=labels, columns=labels)
    people = analysis["input_data"][fit["person_col"]].dropna()
    # Reuse the labelled covariance and overlap checks used for contrasts.
    spec = dict(kind="independent", work_ids=request["work_ids"],
                covariance=frame if mode != "draws" else pd.DataFrame(
                    np.atleast_2d(np.cov(x.T)), index=labels, columns=labels))
    audit = anchor_intervals.calibration_settings(
        spec, [dict(Facet=facet, Level=k) for k in labels], [], facet, set(people.astype(str).str.strip()))
    if audit["overlap"] or numeric_id_issue(people, audit["work_ids"]):
        raise ValueError("Calibration and receiving work IDs overlap or are ambiguous")
    if df and len(audit["work_ids"]) < len(x):
        raise ValueError("Independent calibration blocks require distinct sampling units")
    entry = dict(analysis_id=analysis["analysis_id"], source=source.strip(), kind="independent",
                 units=len(audit["work_ids"]), facet=facet, anchors=values, mode=mode, df=df, bias_bound=bias,
                 covariance=audit["covariance"], draws=x.tolist() if mode == "draws" else None,
                 refits=0, status="withheld", reason="", results=None)
    return entry


def _predictions(analysis):
    if not measure_reporting.person_scores_available(analysis):
        raise ValueError("Check anchored convergence, support and quadrature")
    report = measure_reporting.MeasureReport(analysis["result"], analysis["diagnostics"])
    _, people, _ = measure_reporting.person_score_table(report, measure_reporting.fair_scores(analysis))
    cols = ["EAP", "FairM"] + (["RawFairM"] if "RawFairM" in people else [])
    if people.empty or not np.isfinite(people[cols]).all().all():
        raise ValueError("Person predictions unavailable. Check connectivity and support")
    return people.set_index("Person")[cols]


def _shift(settings, values):
    options = dict(settings)
    for key, label, field in (("anchors", "Level", "Anchor"), ("group_anchors", "Group", "GroupValue")):
        if settings.get(key):
            options[key] = [dict(row, **{field: values[row[label]]}) for row in settings[key]]
    return options


def propagate(analysis, request, data, settings, progress):
    """Keep the receiving data and its assignment fixed across joint perturbations."""
    entry = _inputs(analysis, request)
    fit = analysis["fit_settings"]
    cov = np.asarray(entry["covariance"])
    center = np.array(list(entry["anchors"].values()))
    draws = entry["draws"]
    movable = fit["population_mean"] == "estimate"
    common = movable and np.all(cov == cov[0, 0]) and draws is None
    if entry["df"] and np.any(np.diag(cov) <= 0):
        raise ValueError("No variation across calibration blocks. Check rounding and replication")
    if common:
        entry["method"] = "common origin"
    elif draws is not None:
        entry["method"] = "joint draws"
    else:
        # Equal weights at +/- sqrt(k) columns of the symmetric square root
        # match the full covariance, including singular covariance matrices.
        eig, vec = np.linalg.eigh(cov)
        delta = (vec*np.sqrt(np.maximum(eig, 0.)*len(center))) @ vec.T
        draws = center + np.vstack((delta, -delta))
        entry["method"] = "covariance approximation"
    try:
        if analysis.get("rating_selection") not in (None, "planned"):
            raise ValueError("Review the second-rating selection mechanism")
        baseline = _predictions(analysis)
        if common:
            sd = pd.DataFrame(0., index=baseline.index, columns=baseline.columns)
            shift = sd.copy()
            sd["EAP"] = np.sqrt(cov[0, 0])
        else:
            total = np.zeros(baseline.shape)
            squares = np.zeros_like(total)
            for i, row in enumerate(draws, 1):
                entry["attempt"] = i
                delta = np.asarray(row)-center
                if movable and np.all(delta == delta[0]):
                    change = np.zeros_like(total)
                    change[:, 0] = -analysis["result"]["config"]["facet_signs"][entry["facet"]]*delta[0]
                else:
                    options = _shift(dict(settings, anchors=fit.get("anchors"), group_anchors=fit.get("group_anchors")),
                                     dict(zip(entry["anchors"], row, strict=True)))
                    entry["refits"] += 1
                    alt = basic_analysis.run_basic_analysis(data, **options, outputs="measures",
                        progress=progress, _rating_scale=analysis.get("rating_scale"),
                        _selection=analysis.get("rating_selection"))
                    pred = _predictions(alt).loc[baseline.index]
                    change = (pred-baseline).to_numpy()
                # Online moments of the equally weighted finite distribution.
                error = change-total
                total += error/i
                squares += error*(change-total)
            sd = pd.DataFrame(np.sqrt(squares/i), index=baseline.index, columns=baseline.columns)
            shift = pd.DataFrame(total, index=baseline.index, columns=baseline.columns)
        results = sd.add_suffix("CalibrationSD").join(shift.add_suffix("CalibrationShift"))
        if common and entry["df"] and len(center) == 1:
            radius = t.isf(.025, entry["df"])*sd.EAP + entry["bias_bound"]
            results["EAPCalibrationLow"] = baseline.EAP-radius
            results["EAPCalibrationHigh"] = baseline.EAP+radius
        if not np.isfinite(results).all().all():
            raise ValueError("Nonfinite calibration effect")
        entry.update(results=results.reset_index(), status="available")
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        entry["reason"] = str(exc) or "Calibration refit failed"
    entry["record_hash"] = engine.stable_json_fingerprint(entry, 64)
    return entry


def validate(analysis):
    entry = analysis["anchor_calibration"]
    if (not isinstance(entry, dict) or entry.get("analysis_id") != analysis.get("analysis_id")
            or entry.get("record_hash") != engine.stable_json_fingerprint(
                {k:v for k,v in entry.items() if k != "record_hash"}, 64)
            or (entry.get("facet"), entry.get("anchors")) != _targets(analysis["fit_settings"])):
        raise project.ProjectError("Anchor calibration evidence has changed")
    results = entry.get("results")
    if entry["status"] == "available":
        if (not isinstance(results, pd.DataFrame) or not results.Person.is_unique
                or set(results.Person) != set(analysis["result"]["prep"]["levels"]["Person"])
                or not np.isfinite(results.drop(columns="Person")).all().all()):
            raise project.ProjectError("Invalid person calibration evidence")
    elif results is not None or not entry["reason"]:
        raise project.ProjectError("Missing anchor calibration hold")


def display(entry, table, *, person):
    title, data, note = table
    key = "Person" if person else "Level"
    eligible = data.FairM.notna()
    if not person:
        eligible &= data.Facet.eq("Person")
    data = data.copy()
    data["Calibration"] = "Not available"
    if entry["status"] == "withheld":
        data.loc[eligible, "Calibration"] = "Withheld. " + entry["reason"]
        return title, data, "Calibration variation withheld. " + entry["reason"] + ". " + note
    values = entry["results"].set_index("Person")
    if not person:
        values = values.filter(regex="FairM")
    for col in values:
        data[col] = data[key].map(values[col]).where(eligible)
    data.loc[eligible, "Calibration"] = entry["method"]
    data["CalibrationSource"] = entry["source"]
    data["CalibrationInput"] = entry["mode"]
    if person:
        data.loc[eligible, "HoldReason"] = "Calibration component only. No person or score interval."
    else:
        data.loc[eligible, "StatusReason"] = "Person FairM calibration component only"
    extra = ("Calibration SD and mean shift describe external calibration alone, in each column's units. "
             "Points still use the supplied anchors. No receiving-sample or person uncertainty is included. "
             "Covariance propagation is approximate. FairZ and nonperson rows are excluded. ")
    if "EAPCalibrationLow" in data:
        data["CalibrationBiasBound"] = entry["bias_bound"]
        extra += f"The maximum absolute bias allowance is {entry['bias_bound']:g} logits. "
        extra += ("Low and high give a 95% t interval for the EAP at the true origin, "
                  "assuming independent normal calibration blocks. This is not an ability interval. ")
    note = note.replace("Calibration uncertainty excluded. ", "").replace("Calibration uncertainty is excluded. ", "")
    note = note.replace("Posterior SD and intervals are withheld here.", "Person uncertainty is withheld.")
    return title, data, extra + note
