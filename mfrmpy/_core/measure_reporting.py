"""Unrounded values and row eligibility for tables and plots of a retained fit."""
from functools import cached_property

import numpy as np
import pandas as pd

from . import engine, jmle_boundary, mml_support, numerical_qualification, output_qualification


def location_holds(result, *, design=None):
    """Point eligibility shared by tables, derived scales and location plots."""
    if not result or "prep" not in result:
        return set()
    cfg = result["config"]
    if cfg.get("method") == "MML":
        design = design or mml_support.Locations(result)
        if mml_support.sd_hold(result):
            people = result["prep"]["levels"]["Person"]
            facets = set(design.labels) - engine._fixed_level_lookup(result)
        else:
            people = numerical_qualification.unverified_people(result)
            facets = design.holds() - engine._fixed_level_lookup(result)
        return facets | {("Person", str(person)) for person in people}
    if cfg.get("method") != "JMLE":
        return set()
    if (cfg.get("jmle_facet_boundary_review")
            or output_qualification.identifiability_audit_state(result) in
            {"eta_rank_deficient", "calibration_rank_unverified"}
            or output_qualification.audit_boundary_and_support(result)["unbounded_facet_levels"]):
        return jmle_boundary.moving_locations(result) - engine._fixed_level_lookup(result)
    return set()


def _joint_facet_errors(q, result):
    """Refresh derived output from retained information without refitting."""
    from scipy.stats import norm
    from .contrast_intervals import jmle_level_errors

    mask = q.Facet.ne("Person") & q.SEUse.eq("screening_only")
    if not mask.any():
        return
    errors = jmle_level_errors(result)
    se = pd.Series([errors.get((f, str(k)), np.nan) for f, k in zip(q.Facet, q.Level)], index=q.index)
    q["ConditionalSE"] = q.ModelSE.where(mask)
    ok = mask & se.notna()
    held = mask & ~ok
    q.loc[held, ["SEUse", "CIUse"]] = "withheld"
    q.loc[held, "Basis"] = "Withheld"
    q.loc[held & q.StatusReason.eq("stat.jmle.conditional_se_screening_only"),
          "StatusReason"] = "stat.jmle.joint_se_unavailable"
    q.loc[ok, "Basis"] = "JMLE joint information"
    q.loc[ok, "StatusReason"] = "stat.jmle.joint_se_screening_only"
    q.loc[ok, ["EffectiveSE_Status", "EffectiveCI_Status"]] = "joint_information"
    for col in ("SE", "ModelSE"):
        q.loc[mask, col] = se[mask]
    factor = np.sqrt(pd.to_numeric(q.Infit, errors="coerce").fillna(1).clip(lower=1))
    q.loc[mask, "RealSE"] = (se * factor)[mask]
    half = se * norm.isf((1 - q.CI_Level) / 2)
    for side, sign in (("Lower", -1), ("Upper", 1)):
        bounds = q.Estimate + sign * half
        for prefix in ("CI_", "EffectiveCI_"):
            q.loc[mask, prefix + side] = bounds[mask]


class MeasureReport:
    """Share qualification within one output request. Never cache on the analysis."""

    def __init__(self, result, diagnostics):
        self.result = result
        self.diagnostics = diagnostics or {}

    @cached_property
    def identifier_hold(self):
        raw = self.diagnostics.get("measures")
        if isinstance(raw, pd.DataFrame) and not raw.empty:
            for key in ("Facet", "Level"):
                if key not in raw or raw[key].astype("string").str.strip().fillna("").eq("").any():
                    return f"Measure estimates are withheld because saved {key} identifiers are missing."
        return ""

    @cached_property
    def qualified(self):
        q = engine.qualify_measures_for_reporting(
            self.diagnostics.get("measures"), self.result, obs_df=self.diagnostics.get("obs")
        )
        if q.empty or self.identifier_hold:
            return q
        design = (mml_support.Locations(self.result)
                  if self.result["config"]["method"] == "MML" else None)
        if holds := location_holds(self.result, design=design):
            mask = pd.MultiIndex.from_frame(q[["Facet", "Level"]].astype(str)).isin(holds)
            q.loc[mask, "Estimate"] = np.nan
            q.loc[mask, ["SEUse", "CIUse"]] = "withheld"
            q.loc[mask, "Basis"] = "Withheld"
            if self.result["config"]["method"] == "MML":
                # Keep independent cohort, support or optimizer warnings.
                q["EAPHeld"] = mask & q.Facet.eq("Person")
                reason = q.StatusReason.eq(numerical_qualification.REASON)
                q.loc[q.EAPHeld & reason, "StatusReason"] = "stat.mml.eap_unverified"
                affected = mask & ~q.EAPHeld
                if affected.any():
                    code = mml_support.sd_hold(self.result) or design.reason
                    q.loc[affected, "LocationHold"] = code
                    q.loc[affected & reason, "StatusReason"] = code
                if "SavedEstimate" in q:
                    q.loc[mask, "SavedEstimate"] = np.nan
        if self.result["config"]["method"] == "JMLE":
            _joint_facet_errors(q, self.result)
        return q

    @cached_property
    def unbounded_facets(self):
        q = self.qualified
        return q.get("UnboundedFacetEstimate", pd.Series(False, index=q.index)).eq(True).fillna(False)

    @cached_property
    def level_held(self):
        # A missing person flag in an older record is not an explicit negative decision.
        q = self.qualified
        person = q["Facet"].astype(str).eq("Person")
        held = self.unbounded_facets | ~np.isfinite(pd.to_numeric(q["Estimate"], errors="coerce"))
        for key in ("FiniteJMLEEstimate", "PersonInferenceReady"):
            if key in q:
                held |= person & q[key].eq(False).fillna(False)
        return held

    @cached_property
    def se_eligible(self):
        return self.qualified["SEUse"].eq("screening_only")

    @cached_property
    def ci_eligible(self):
        return self.qualified["CIUse"].eq("screening_only")

    def number(self, column, eligible, *, default=np.nan):
        q = self.qualified
        values = q[column] if column in q else pd.Series(default, index=q.index)
        return pd.to_numeric(values, errors="coerce").where(eligible, np.nan)

    @cached_property
    def estimates(self):
        return self.number("Estimate", ~self.level_held)

    def plot_rows(self, facet=None, *, include_persons=False):
        """Return an independent slice. Fit warnings may still need nonfinite rows."""
        q = self.qualified
        if q.empty:
            return q.copy()
        keep = ~self.level_held
        if facet is not None:
            keep &= q["Facet"].astype(str).eq(str(facet))
        elif not include_persons:
            keep &= q["Facet"].astype(str).ne("Person")
        return q.loc[keep].copy()


REFERENCES = {"mean_steps": "Mean steps", "equal": "Equal weights", "observed": "Own mix"}


def common_qualifications(table):
    """Move shared annotations once. Keep varying reasons and numerical values in place."""
    fields = {"FitStatus", "FitReason", "Basis", "SEUse", "CIUse", "SavedSE_Status",
              "Use", "StatusReason", "ExpectationBasis", "Calculation", "SavedReasonCode",
              "SupportsFormalInference", "FairMStatus", "FairZStatus"}
    if len(table) < 2:
        return table, ""
    keys = [key for key in table if key in fields and table[key].nunique(dropna=False) == 1
            and pd.notna(table[key].iloc[0]) and str(table[key].iloc[0]).strip()]
    notes = [f"{key} = {table[key].iloc[0]}" for key in keys]
    # A conditional person SE and a joint facet SE have different meanings.
    # Collapse only this exact partition. Leave every exception with its row.
    if "StatusReason" not in keys and {"Facet", "StatusReason", "Basis", "SEUse"} <= set(table):
        people = table.Facet.eq("Person")
        expected = np.where(people, "stat.jmle.conditional_se_screening_only",
                            "stat.jmle.joint_se_screening_only")
        if (people.any() and not people.all() and table.SEUse.eq("screening_only").fillna(False).all()
                and table.StatusReason.eq(expected).fillna(False).all()):
            keys.append("StatusReason")
            notes.append("Person SEs are conditional. Other facet SEs use joint information. "
                         "Both are for screening only.")
    if not keys or len(keys) == len(table.columns):
        return table, ""
    return table.drop(columns=keys), "All rows · " + " · ".join(notes)


def fair_reference_note(analysis):
    cfg = analysis.get("result", {}).get("config", {})
    if cfg.get("model") != "PCM":
        return ""
    ref = analysis.get("person_reference", "mean_steps")
    rule = {"mean_steps": "use the mean steps before predicting",
            "equal": "average expected scores equally over step owners",
            "observed": "weight expected scores by each person's retained ratings per step owner"}[ref]
    caution = " The mix can differ between people. Do not use it as a common rubric." if ref == "observed" else ""
    return f"Person FairM ({cfg['step_facet']}): {rule}." + caution


def _mix_scores(analysis, frame, available):
    """Apply only to reportable person rows. Keep non-person and zero references intact."""
    result = analysis["result"]
    cfg = result["config"]
    name = cfg["step_facet"]
    means, steps, average, _ = engine.fair_reference(result)
    theta = (result["params"]["theta"] if cfg["method"] == "JMLE" else
             result["facets"]["person"].Estimate.to_numpy())
    person = pd.Series(theta, index=result["prep"]["levels"]["Person"])
    eta = frame.Level.map(person).to_numpy(float) + sum(cfg["facet_signs"][k]*v for k, v in means.items())
    grades = np.arange(cfg["rating_min"], cfg["rating_max"]+1)
    original = (analysis.get("rating_scale") or {}).get("rating_levels")
    units = {"FairM": grades}
    if original is not None:
        units["RawFairM"] = np.asarray(original)
    # Avoid a person × owner × category cube. Accumulate one owner at a time.
    data = result["prep"]["data"]
    ids = frame.Level.astype(str)
    counts = data.groupby(["Person", name], observed=True).size()
    total = ids.map(counts.groupby(level=0).sum()).to_numpy(float)
    if not np.isfinite(steps).all() or not (total > 0).all():
        raise ValueError("A finite step set and retained counts are required for every person")
    probabilities = engine.category_prob_rsm(eta, average)
    equal = np.zeros_like(probabilities)
    own = np.zeros_like(probabilities)
    for level, step in zip(result["prep"]["levels"][name], steps, strict=True):
        p = engine.category_prob_rsm(eta, step)
        equal += p / len(steps)
        weights = counts.reindex(pd.MultiIndex.from_arrays([ids, [level]*len(ids)]), fill_value=0)
        own += p * (weights.to_numpy()/total)[:, None]
    for key, values in units.items():
        ok = available & frame[key].notna()
        if not np.allclose(frame.loc[ok, key].to_numpy(float), (probabilities @ values)[ok], rtol=0, atol=1e-8):
            raise ValueError("Retained FairM and fitted step reference disagree")
        frame[key + "MeanSteps"] = frame[key].where(ok)
        frame[key + "Equal"] = np.where(ok, equal @ values, np.nan)
        frame[key + "ObservedMix"] = np.where(ok, own @ values, np.nan)
        suffix = {"equal": "Equal", "observed": "ObservedMix"}[analysis["person_reference"]]
        frame[key] = frame[key + suffix]


def fair_scores(analysis) -> pd.DataFrame | None:
    """Qualify retained score predictions without recalculating diagnostics."""
    retained = analysis.get("report_tables", {})
    if not retained or ("computed_outputs" in analysis and "measures" not in analysis["computed_outputs"]):
        return None
    result = analysis["result"]
    audit = output_qualification.audit_boundary_and_support(result)
    unbounded = set(audit["unbounded_facet_levels"]) | set(audit["unbounded_step_owners"])
    boundary_persons = engine._boundary_person_set(result)
    block = output_qualification.general_uncertainty_block_reason(result)
    hold = output_qualification.calibration_inference_hold_reason(result)
    review = numerical_qualification.valid_record(result) or {}
    if block == numerical_qualification.REASON and "anchor_prediction" in review:
        if not review["anchor_prediction"]:
            block = "Anchored prediction withheld. Check convergence and quadrature. " + review["reason"]
        elif hold == output_qualification.MML_DISCONNECTED_HOLD_REASON:
            block = hold
        else:
            block = ""
            hold = "Conditional on supplied anchors. Calibration uncertainty excluded."
    frames = []
    for facet, retained_frame in retained.items():
        frame = retained_frame.reindex(columns=["Level", "ObservedAverage", "FairM", "FairZ", "Anchor"]).copy()
        frame.insert(0, "Facet", facet)
        frame["StatusReason"] = hold or ""
        boundary = frame.Level.astype(str).map(
            lambda level: (facet, level) in unbounded or (facet == "Person" and level in boundary_persons))
        for metric in ("FairM", "FairZ"):
            values = pd.to_numeric(frame[metric], errors="coerce")
            frame[metric] = values.where(np.isfinite(values), np.nan)
            frame[metric + "Status"] = np.where(np.isfinite(values), "point_only", "unavailable_reference")
            if metric == "FairM" and facet != "Person" and boundary_persons:
                # JMLE retains finite optimizer proxies even when the person mean is unbounded.
                frame[metric] = np.nan
                frame[metric + "Status"] = "unavailable_reference"
                frame["StatusReason"] = ("FairM reference includes unbounded JMLE person locations; FairZ uses zero. " + (hold or ""))
            frame.loc[boundary, metric] = np.nan
            frame.loc[boundary, metric + "Status"] = "withheld_boundary"
            if block:
                frame[metric] = np.nan
                frame[metric + "Status"] = "withheld_calibration"
        if "RawObservedAverage" in retained_frame:
            frame["RawObservedAverage"] = retained_frame.RawObservedAverage
            for metric in ("FairM", "FairZ"):
                frame["Raw"+metric] = retained_frame["Raw"+metric].where(frame[metric].notna())
        frame.loc[boundary, "StatusReason"] = "No finite reportable level estimate"
        if block:
            frame["StatusReason"] = block
        frame["SupportsFormalInference"] = False
        if facet == "Person" and analysis.get("person_reference", "mean_steps") != "mean_steps":
            ok = frame.FairMStatus.eq("point_only")
            if audit["unbounded_step_owners"]:
                for column in ("FairM", "RawFairM"):
                    if column in frame:
                        frame.loc[ok, column] = np.nan
                frame.loc[ok, "FairMStatus"] = "unavailable_reference"
                frame.loc[ok, "StatusReason"] = "An unbounded step owner prevents a finite reference mix"
            elif ok.any():
                _mix_scores(analysis, frame, ok)
            frame["PersonReference"] = analysis["person_reference"]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def coefficient_directions(config):
    """Group facets by the score direction of a larger main effect."""
    signs = config.get("facet_signs", {})
    for sign, direction in ((-1, "lower"), (1, "higher")):
        facets = [f for f in config["facet_names"] if signs.get(f, -1) == sign]
        if facets:
            yield f"{direction} scores for {', '.join(facets)}"


PERSON_TITLE = "Person scores and reference ratings"


def person_scores_available(analysis):
    cfg = analysis.get("result", {}).get("config", {})
    fit = analysis.get("fit_settings", {})
    pop = cfg.get("population_model") or {}
    if fit.get("anchors") or fit.get("group_anchors"):
        return bool((numerical_qualification.valid_record(analysis["result"]) or {}).get("anchor_prediction"))
    return (cfg.get("method") == "MML"
            and not cfg.get("facet_interactions")
            and not cfg.get("dummy_facets")
            and not pop.get("enabled")
            and not fit.get("anchors")
            and not fit.get("group_anchors"))


def person_score_table(report, scores):
    """Read qualified measures and FairM by person ID. Never restore hidden values."""
    if report.identifier_hold:
        return PERSON_TITLE, pd.DataFrame(), report.identifier_hold
    result = report.result
    cfg = result["config"]
    q = report.qualified
    people = q.Facet.eq("Person")
    data = pd.DataFrame({
        "Person": q.Level.astype(str),
        "EAP": report.estimates,
        "PosteriorSD": report.number("ModelSE", report.se_eligible & q.Basis.eq("Posterior SD")),
        "StatusReason": q.StatusReason,
    }).loc[people].copy()
    counts = result["prep"]["data"].groupby("Person", observed=True).size()
    data.insert(1, "Ratings", data.Person.map(counts))
    raw = ["RawFairM"] if "RawFairM" in scores else []
    fair = scores.loc[scores.Facet.eq("Person"), ["Level", "FairM", "FairMStatus", *raw]]
    data = data.join(fair.set_index("Level"), on="Person", validate="one_to_one")
    review = numerical_qualification.valid_record(result) or {}
    passed = review.get("passed") is True and bool(result["convergence"].Converged.item())
    point = np.isfinite(data.EAP)
    precision = point & passed & np.isfinite(data.PosteriorSD)
    qualification = output_qualification.run_qualification_state(result)
    state = qualification["state"]
    link_hold = ""
    if qualification["formal_hold_reason"] == output_qualification.MML_DISCONNECTED_HOLD_REASON:
        link_hold = "Unlinked rating groups. Do not compare people across groups."
    elif state == "audit_size_limit_unverified":
        link_hold = "Design support unverified."
    conditional = review.get("anchor_prediction") is True
    reference = ((precision | (point & conditional)) & data.FairMStatus.eq("point_only").fillna(False)
                 & np.isfinite(data.FairM) & (not link_hold))
    data["EAP"] = data.EAP.where(point)
    data["PosteriorSD"] = data.PosteriorSD.where(precision)
    data["FairM"] = data.FairM.where(reference)
    if raw:
        data["RawFairM"] = data.RawFairM.where(reference)
    data["Use"] = np.select(
        [~point, ~precision, ~reference],
        ["Estimate withheld", "EAP only", "EAP and posterior SD only"],
        default="Exploratory reference rating",
    )
    data["HoldReason"] = np.select(
        [~point, ~precision, ~reference],
        ["Person estimate unavailable",
         link_hold or ("Posterior SD unavailable" if passed else "Numerical review required"),
         link_hold or "Reference rating unavailable"], default="",
    )
    if conditional:
        data.loc[reference, "StatusReason"] = "Point prediction only"
        data.loc[reference, "Use"] = "Exploratory rating conditional on supplied anchors"
        data.loc[reference, "HoldReason"] = "Calibration uncertainty excluded. No score interval."
    if "EAPHeld" in q:
        data.loc[q.loc[people, "EAPHeld"], "HoldReason"] = (
            "Posterior mean stability unverified. Check convergence and quadrature.")
    if state == "unresolved_repeated_ratings":
        data.loc[point, "HoldReason"] = output_qualification.REPEATED_MESSAGE
    if link_hold:
        data["ComparisonCaution"] = link_hold
    data["PopulationSD"] = "estimated" if cfg.get("estimate_population_sd") else "fixed"
    if cfg.get("estimate_population_sd"):
        est_sd = cfg.get("estimated_population_sd")
        data["Sigma"] = float(est_sd) if est_sd is not None and not mml_support.sd_hold(report.result) else np.nan
    else:
        data["Sigma"] = cfg["population_prior_sd"]
    data["ReviewPassed"] = passed or conditional
    data["SupportsFormalInference"] = False
    data = data.drop(columns="FairMStatus")
    note = ("These predictions condition on supplied anchors. Calibration uncertainty is excluded. "
            "Posterior SD and intervals are withheld here. " if conditional else "")
    return PERSON_TITLE, data, note + (("FairM uses ordinal positions. RawFairM weights declared grades by probability. "
                                 if raw else "") +
        "EAP and conditional posterior SD are in logits. FairM is the expected rating at the "
        "person estimate and mean reference locations, in points. It is not a grade or a "
        "posterior average of ratings. No score interval is provided. A blank is not zero."
    )


def fair_average_table(scores, config):
    directions = " and ".join(coefficient_directions(config))
    note = (
        f"Higher coefficients predict {directions}, holding other terms fixed. "
        "Higher Fair Averages mean higher predicted scores. "
        "FairM and FairZ are model-expected ratings in the original score units, not logits or evidence of fairness. "
        "FairM holds other facet locations at their unweighted fitted means (including the person mean for nonperson targets); "
        "FairZ holds other locations at zero. These are predictions at reference locations, not averages of predictions. "
        "PCM uses the target step-owner's thresholds, or mean thresholds for other targets. "
        "An unbounded person mean makes nonperson FairM unavailable; FairZ remains a distinct zero-reference quantity. "
        "Boundary and calibration holds are retained. No fair-score SE or interval is implemented; logit SEs cannot be reused. "
        "Do not subtract predictions to replace a withheld comparison or use them as final grades."
    )
    if "PersonReference" in scores:
        note = note.replace("These are predictions at reference locations, not averages of predictions. ", "")
        note = note.replace("or mean thresholds for other targets.",
                            "or mean thresholds for other nonperson targets and FairZ. "
                            "Person FairMMeanSteps uses mean thresholds, FairMEqual averages "
                            "predictions equally, and FairMObservedMix weights them by retained rating counts.")
    if config.get("method") == "MML" and any(
            s.get("absolute_origin_identified") for s in config["facet_specs"].values()):
        note = "Exploratory predictions conditional on supplied anchors. Calibration uncertainty excluded. " + note
    if "RawFairM" in scores:
        note = note.replace("original score units", "ordinal stage units")
        note += " RawObservedAverage, RawFairM and RawFairZ use the declared original grades."
    if scores.StatusReason.eq("stat.mml.population_assumption_linked").any():
        note = "Unlinked groups. Do not compare their predictions. " + note
    return "Fair Average Scores", scores, note


def rescaling(settings):
    """Return the requested affine transform, omitting the identity scale."""
    scale = float(settings.get("umean", 0.)), float(settings.get("uscale", 1.))
    return None if scale == (0., 1.) else scale


def rescaled_table(report, scores, umean, uscale):
    """Apply the requested scale before rounding, with the original disclosure rules."""
    if report.identifier_hold or report.qualified.empty:
        return None
    q = report.qualified
    se = report.number("ModelSE", report.se_eligible)
    out = pd.DataFrame({
        "Facet": q["Facet"].astype(str),
        "Level": q["Level"].astype(str),
        "LogitEstimate": report.estimates.round(3),
        "ScaledMeasure": (report.estimates * uscale + umean).round(3),
        "ScaledSE": (se * uscale).round(3),
        "ScaledRealSE": (report.number("RealSE", se.notna()) * uscale).round(3),
        "ScaledLower": (report.number("CI_Lower", report.ci_eligible) * uscale + umean).round(3),
        "ScaledUpper": (report.number("CI_Upper", report.ci_eligible) * uscale + umean).round(3),
    })
    if scores is not None and not scores.empty:
        aux = scores[["Facet", "Level", "FairM", "ObservedAverage", "Anchor"]].copy()
        aux["Facet"] = aux["Facet"].astype(str)
        aux["Level"] = aux["Level"].astype(str)
        for col in ("FairM", "ObservedAverage"):
            aux[col] = pd.to_numeric(aux[col], errors="coerce").round(3)
        aux["Anchor"] = aux["Anchor"].fillna("").astype(str)
        out = out.merge(aux, on=["Facet", "Level"], how="left")

    for col in ("Basis", "SEUse", "CIUse", "SupportsFormalInference", "StatusReason"):
        out[col] = q[col].astype(bool if col == "SupportsFormalInference" else str).to_numpy()
    note = (
        f"Linear score rescaling (Umean = {umean:g}, Uscale = {uscale:g}): applies M' = Umean + Uscale * M and "
        "SE' = Uscale * SE to canonical logit estimates (separation and reliability ratios are affine-invariant). "
        "Baseline Measures and Fit, Wright maps, specified intervals and joint interactions remain in canonical logits. "
        "Qualification Basis, Use = screening_only, SupportsFormalInference = FALSE and withheld cells match Measures and Fit."
    )
    out_clean = out.copy()
    for col in out_clean.columns[out_clean.isna().any()]:
        if out_clean[col].dtype == bool:
            continue
        out_clean[col] = out_clean[col].astype(object).where(out_clean[col].notna(), "")
    return ("Rescaled Measures (Umean / Uscale)", out_clean, note)


def fair_cuts(analysis, metric, persons):
    """Invert the person Fair Average function at half-integer rating units."""
    table = fair_scores(analysis)
    if table is None:
        raise ValueError("Fair Average bands require analysis.diagnose(outputs='measures').")
    rows = table.loc[table.Facet.eq("Person")].set_index("Level")
    values = rows[metric].reindex(persons.Person).to_numpy(dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError(f"{metric} is unavailable. Review the Fair Average table before plotting bands.")
    result = analysis["result"]
    cfg = result["config"]
    low, high = cfg["rating_min"], cfg["rating_max"]
    means, owners, steps, _ = engine.fair_reference(result)
    shift = sum(cfg["facet_signs"][key] * value for key, value in means.items()) if metric == "FairM" else 0.
    if metric == "FairM" and analysis.get("person_reference", "mean_steps") != "mean_steps":
        if analysis["person_reference"] == "observed":
            raise ValueError("Person-specific weights have no common bands. Use the Wright histogram instead.")
        from scipy.optimize import brentq

        def expected(x):
            return np.mean([engine.category_prob_rsm(np.atleast_1d(x), row) @ np.arange(low, high+1)
                            for row in owners], axis=0)

        if not np.allclose(expected(persons.Estimate.to_numpy()+shift), values, atol=1e-8, rtol=0):
            raise ValueError("Equal-weight predictions disagree with the saved reference")
        limit = np.max(np.abs(owners)) + 50
        return np.array([brentq(lambda x: expected(x)[0]-k-.5, -limit, limit)-shift for k in range(low, high)])
    predicted = engine.category_prob_rsm(persons.Estimate.to_numpy() + shift, steps) @ np.arange(low, high+1)
    if not np.allclose(predicted, values, atol=1e-8, rtol=0):
        raise ValueError(f"The saved {metric} scores disagree with the fitted reference. Review the measures.")
    cuts = np.array([engine.estimate_eta_from_target(k+.5, steps, low, high) - shift
                     for k in range(low, high)])
    if not np.isfinite(cuts).all() or np.any(np.diff(cuts) <= 0):
        raise ValueError("Fair Average boundaries could not be established on this scale.")
    return cuts
