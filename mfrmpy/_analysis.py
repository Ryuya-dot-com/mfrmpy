"""Dictionary-compatible analysis results and qualified output methods."""
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

import pandas as pd

from ._category_design import category_design as _category_design
from ._core import anchor_sensitivity, basic_analysis, desktop_analysis, jmle_boundary, output_qualification, project, rater_dff
from ._core.jmle_bias import length_summary, record_lengths, support, support_text
from ._core import interval_reporting, measure_reporting, mml_support, plot_selection, table_selection
from ._core.figure_presentation import DEFAULT_PRESENTATION as _DEFAULT_PRESENTATION


def _bayes_text(entry):
    tables = entry["tables"]
    design = tables["design"].iloc[0]
    lines = [f"{design.Model} · Bayes · {design.Persons} persons · {design.Ratings} ratings"]
    if design.Caution:
        lines.append(f"Design cautions · {design.Caution}")
    if entry["reason"]:
        stage = "Sampling" if "sampling" in tables else "Design"
        lines.append(f"{stage} · withheld · {entry['reason']}")
        if "sampling" in tables:
            row = tables["sampling"].iloc[0]
            lines.append(f"Divergences {row.Divergences} · depth hits {row.DepthHits}. "
                         "Inspect sampling, design and priors. Retain this attempt before refitting.")
        else:
            lines.append("No sampling. Review the design and assignment before fitting.")
        return "\n".join(lines)
    lines.append("Exploratory model-dependent posterior. Inspect sampling and prior sensitivity.")
    lines.append("Positive severity means stricter scoring. Interpret the direction together with the credible limits.")
    if "intervals" in tables:
        for row in tables["intervals"].head(3).itertuples():
            lines.append(f"{row.Facet} · {row.Contrast} = {row.Estimate:.3f} {row.Unit} · "
                         f"{100*row.Level:g}% credible interval [{row.Lower:.3f}, {row.Upper:.3f}]")
        if len(tables["intervals"]) > 3:
            lines.append('See tables("intervals") for the remaining contrasts.')
    if "variance" in tables:
        lines.append('Population SDs in tables("variance") · Estimate is SD, MeanVariance is variance.')
        for row in tables["variance"].head(4).itertuples():
            lines.append(f"{row.Facet} SD = {row.Estimate:.3f} {row.Unit} · "
                         f"{100*row.Level:g}% credible interval [{row.Lower:.3f}, {row.Upper:.3f}]")
        lines.append("Positive SD limits alone do not establish heterogeneity.")
    if "performances" in tables:
        lines.append('Shared latent grades are in tables("performances").')
    if "predictions" in tables:
        lines.append('Use tables("predictions") for replicate ratings. Target distinguishes current '
                     'and replacement levels. ExpectedPosition starts at zero. No independent accuracy check.')
    return "\n".join(lines)


class Analysis(dict):
    """A fitted or restored analysis. Use fit() or load_project() to create one.

    String output is intentionally brief. Read validated tables with their
    interpretation notes, and use save() for a portable analysis archive.
    """

    @jmle_boundary.reuse_calibration_rank
    def __str__(self):
        project.validate_analysis(self)
        if reason := project.input_refit_reason(self):
            return f"Refit required. {reason}"
        if "bayes_analysis" in self:
            return _bayes_text(self["bayes_analysis"])
        if "drift_analysis" in self:
            table = self["drift_analysis"]["table"]
            return (f"Rater drift · {table.Rater.nunique()} raters · {table.Occasion.nunique()} occasions · "
                    f"{table.Ratings.sum()} ratings · conditional posterior smoothing\n"
                    f"States without local ratings · {table.Ratings.eq(0).sum()}. "
                    'See tables("drift") for Status and ChangeSupport.\n'
                    "Later ratings can inform earlier states. For a forecast use drift.predict_next "
                    "with earlier ratings only and a calibration already available then.")
        if self["kind"] == "gd-analysis-v2":
            gd = self["gd_analysis"]["result"]
            if not gd.get("available"):
                reason = gd.get("reason_code") or "unknown"
                return f"G/D study · unavailable · {reason}\n{gd.get('reason') or ''}".rstrip()
            design = gd["design"]
            lines = [f"G/D study · {design['n_observations']} observations"]
            settings = self["gd_analysis"]["settings"]
            if "score_cols" in settings:
                weights = ", ".join(f"{key} {weight}" for key, weight in settings["composite_weights"].items())
                lines.append(f"Composite · {weights}. Read the Composite row for the combined score.")
                diagnostics = gd.get("multivariate", {}).get("component_diagnostics")
                if diagnostics is not None and diagnostics.PositiveSemidefinite.eq(False).any():
                    lines.append("Some component matrices are not positive semidefinite. "
                                 "Inspect gd_component_diagnostics before planning.")
            if settings.get("method") == "minque0":
                lines.append(f"MINQUE(0) · omitted input rows = {design['n_omitted_rows']}.")
                for child, parent in (settings.get("nesting") or {}).items():
                    lines.append(f"{child} counts are per {parent}.")
                if design.get("observed_coefficient_reason"):
                    lines.append("Unequal replication. Pooled counts cannot define an observed balanced mean.")
            values = [("Observed", design.get("observed_n", {}), gd.get("observed_coefficients") or {})]
            plan = settings.get("selected_plan")
            if plan and gd.get("selected_plan"):
                values.append(("Projected", plan, gd["selected_plan"]))
            for label, counts, coefficients in values:
                estimates = [f"{key} = {float(coefficients[key]):.4f}" for key in ("G", "Phi")
                             if pd.notna(coefficients.get(key))]
                if not estimates:
                    lines.append(f"{label} coefficients unavailable")
                    continue
                size = ", ".join(f"{key} {n}" for key, n in counts.items())
                lines.append(f"{label} ({size}) · " + ", ".join(estimates))
            lines.append("G concerns relative ranking. Phi concerns absolute decisions.")
            if plan and gd.get("selected_plan"):
                lines.append("Projected values predict a future design under comparable sampling. No change was measured.")
            components = gd["variance_components"]
            if "RawVariance" in components and components.RawVariance.lt(0).any():
                lines.append("Negative variance estimates detected. Check the component table before planning.")
            if "score_cols" in settings or settings.get("method") == "minque0":
                lines.append("G and Phi intervals are unavailable for this design.")
            lines.append("Point estimates only here. Check the tables for assumptions and uncertainty.")
            return "\n".join(lines)
        result = self["result"]
        cfg = result["config"]
        state = output_qualification.run_qualification_state(result)
        unit = self.get("fit_settings", {}).get("person_col")
        units = f"{unit} IDs" if unit and unit != "Person" else "persons"
        lines = [f"{cfg['model']} · {cfg['method']} · {cfg['n_person']} {units} · "
                 f"{len(result['prep']['data'])} ratings",
                 ", ".join(f"{f} ({len(cfg['facet_levels'][f])})" for f in cfg["facet_names"])]
        lines[0] += f" · mfrmpy {self['source'].get('mfrmpy_version', 'unknown')}"
        if cfg["method"] == "MML":
            lines.append("MML location setting · " + interval_reporting.mml_context(self))
        if cfg["method"] in {"JMLE", "MML"} and (counts := record_lengths(result["prep"]["data"])):
            caution = ("Short records can bias JMLE contrasts. Check the population assumption before choosing MML."
                       if cfg["method"] == "JMLE" else
                       "Check the normal population assumption and how ratings were assigned.")
            lines.append(f"{length_summary(counts)} {caution}")
            if counts["minimum"] == 1:
                prep = result["prep"]
                records = support(prep["data"], prep["data"].Score, prep["rating_min"], prep["rating_max"])
                lines.append(support_text(records))
                if cfg["method"] == "JMLE" and cfg["model"] == "RSM" and records["InteriorSingleRatingPeople"]:
                    lines.append("Single ratings can change the shared steps and the first-order adjustment.")
        if cfg.get("model") == "PCM":
            lines.append(f"Separate steps by {cfg['step_facet']} · "
                         'see tables("steps") for centered offsets in logits.\n'
                         "Check CIUse. A screening_only band is exploratory. A withheld band is unavailable.")
        if "joint_analysis" in self:
            title, table, _ = self.tables("joint")[0]
            lines.append(f"{title} · separate fit. A positive interaction raises expected coded scores, holding the main effects fixed.")
            if "CIEligible" not in table:
                lines.append(f"Joint result withheld · {table.iloc[0].Reason}")
            else:
                diff = table.loc[table.Kind.eq("difference")]
                for row in diff.itertuples():
                    lines.append(f"{row.Target} · interaction contrast only. Total effects include main effects.")
                held = table.loc[~table.CIEligible]
                if not held.empty:
                    lines.append(f"Joint intervals withheld for {len(held)} of {len(table)} rows. "
                                 'Inspect Reason in tables("joint") before reporting.')
                lines.append("Numerical eligibility alone cannot establish interval coverage.")
        if scale := self.get("rating_scale"):
            lines.append(f"Ordinal positions for raw grades {scale['rating_levels'] or 'as entered'} · "
                         f"{sum(scale['missing_counts'])} coded missing")
        if rule := self.get("rating_selection"):
            lines.append(f"Second-rating selection · {rule}")
            if rule != "planned":
                lines.append("Withhold comparison decisions. Review assignment and losses on the full roster.")
        if cfg["method"] == "MML" and (reason := mml_support.Locations(result).reason):
            lines.append(mml_support.MESSAGES[reason])
        gap = ""
        detail = state["screening_block_message"].split(". ")[0] if state["screening_block_reason"] else ""
        if self.get("interval_analyses") or "jmle_contrasts" in self:
            from ._reports import _plain
            if interval_reporting.category_hold(state["screening_block_reason"]):
                gap = interval_reporting.category_gap(result)
                detail = _plain(gap) if gap else detail
            lines.extend(map(_plain, interval_reporting.contrast_summary(self, common_gap=gap)))
        if state["screening_block_reason"]:
            lines.append("General uncertainty withheld · " + detail)
        elif state["state"] in {"disconnected_mml_cohorts", "audit_size_limit_unverified"}:
            lines.append(state["formal_hold_message"].split(". ")[0])
        if state["formal_hold_reason"] == output_qualification.MML_DISCONNECTED_HOLD_REASON:
            lines.append("Do not compare unlinked groups using coefficients or Fair Average scores.")
        if entry := self.get("anchor_calibration"):
            info = ("withheld. " + entry["reason"] if entry["reason"] else
                    entry["method"] + " · see person_scores")
            lines.append("External calibration only · " + info)
        lines.append("Exploratory use only")
        if "rater_dff" in self:
            row, _ = rater_dff.report(self)
            lines.append(f"Group DFF · {row['Target']} · {row['Status']} · {row['Reason']}".rstrip(" ·"))
            if row["Estimate"] is not None:
                lines.append(f"Relative severity change = {row['Estimate']:.3f} logits. "
                             "The difference alone cannot identify which rater changed.")
            if row["Lower"] is None:
                lines.append("No group contrast interval. A point alone cannot establish a difference from zero or a threshold.")
            else:
                lines.append(f"Model-based {100*row['CI_Level']:g}% interval "
                             f"[{row['Lower']:.3f}, {row['Upper']:.3f}]. Check both reference values when supplied.")
        if "anchor_sensitivity" in self:
            entry = anchor_sensitivity.reporting_entry(self)
            rows = entry["scenarios"]
            held = sum(row["estimate"] is None for row in rows)
            lines.append(f"Anchor sensitivity · {' − '.join(entry['difference'])} · "
                         f"{len(rows)} scenarios · {held} estimates withheld")
        return "\n".join(lines)

    def __repr__(self):
        try:
            return str(self)
        except project.ProjectError:
            return "<Analysis: invalid or modified, output withheld>"

    def save(self, path, *, compress=True, include_extra_data=False):
        """Save a full project with its ratings and identifiers.

        Extra input columns, unused categorical labels, custom indexes and
        metadata require explicit consent. Select and de-identify inputs
        before fitting. Saving never strips fields from an existing analysis.
        """
        project.save_project(path, self, compress=compress, include_extra_data=include_extra_data)

    def with_selection_ledger(self, ledger, *, rater, first, second):
        """Check all initial marks, decisions and second readings without releasing intervals.

        Use the person and remaining facet columns plus FirstScore, DoubleScore
        and InclusionProbability. Supply a separate ledger including unselected
        works. Only the counts and reading order are retained, not extra columns.
        """
        from ._double import check_first_marks
        project.validate_analysis(self)
        project.require_reportable_input(self)
        check = check_first_marks(self, ledger, rater, first, second)
        out = Analysis(self, selection_review=check)
        out["content_fingerprint"] = project.content_fingerprint(out)
        return out

    def with_fair_average(self, reference):
        """Return a person FairM view. Choose mean_steps, equal, or observed.

        For PCM, equal averages the predictions across all step owners. Observed
        weights them by this person's retained counts, including repeated ratings.
        Neither changes the fitted locations, FairZ or non-person predictions.
        """
        project.validate_analysis(self)
        project.require_reportable_input(self)
        cfg = self.get("result", {}).get("config", {})
        if not isinstance(reference, str) or reference not in measure_reporting.REFERENCES:
            raise ValueError("Choose mean_steps, equal or observed")
        if not self.get("report_tables") or not cfg:
            raise ValueError("Request measures with diagnose(outputs='measures') first")
        if reference != "mean_steps" and "anchor_calibration" in self:
            raise ValueError("Propagated calibration uncertainty requires the original mean_steps reference")
        out = Analysis(self)
        if cfg["model"] == "PCM" and reference != "mean_steps":
            out["person_reference"] = reference
        else:
            out.pop("person_reference", None)
        out["content_fingerprint"] = project.content_fingerprint(out)
        return out

    def with_anchor_sensitivity(self, *, rater, difference, scenarios, intervals=False,
                                important_difference=None, occasion=None):
        """Compare constraints on the same ratings.

        Set leave_one_out=True in a scenario to repeat it after omitting
        each fixed level, mapped calibration source level or group mean.
        """
        return Analysis(anchor_sensitivity.with_anchor_sensitivity(
            self, rater=rater, difference=difference, scenarios=scenarios, intervals=intervals,
            important_difference=important_difference, occasion=occasion))

    def with_rater_dff(self, *, rater, group, difference, group_difference, cell_facet,
                       planned_assignments=None, important_difference=None, interval_level=None, min_ratings=None):
        """Retain a group contrast and assignment evidence without refitting.

        important_difference is a signed, prespecified severity difference
        in logits. Interval membership is withheld when no interval is available.
        Use interval_level to select among multiple retained confidence levels.
        min_ratings flags raters below a count in either group. The count
        describes coverage and never changes the model or the contrast.
        """
        return Analysis(rater_dff.with_rater_dff(
            self, rater=rater, group=group, difference=difference, group_difference=group_difference,
            cell_facet=cell_facet, planned_assignments=planned_assignments,
            important_difference=important_difference, interval_level=interval_level, min_ratings=min_ratings))

    def jmle_bias_check(self, *, refit_repeated: bool = False) -> pd.DataFrame:
        """Check first-order point shifts for requested unanchored RSM contrasts.

        Contributions partition the shift at the full fit. With planned
        selection, refit_repeated=True also recalibrates on people with
        multiple marks. The subset is a separate sensitivity analysis.
        Both use the orientation in tables("intervals"). No adjusted SE
        or limits. A reversal indicates instability.
        """
        from ._core.jmle_bias import check, repeat_check
        if not isinstance(refit_repeated, bool):
            raise ValueError("refit_repeated must be True or False")
        full = check(self, self.tables("intervals"))
        return repeat_check(self, full) if refit_repeated else full

    category_design = _category_design

    def diagnose(self, *, outputs="standard",
                 interval_requests=None, bias_requests=None, joint_settings=None,
                 gd_settings=None, progress=None):
        """Return an analysis with selected outputs added; keep the source intact.

        Choose measures, agreement, scorefile or pca. Table names such as
        fair_average and reliability also select their shared calculation.
        The standard selection includes the first three and any explicitly
        requested PCA. Already computed sections are reused.
        For interval_requests give a facet and either a difference pair or a
        contrasts mapping of names to zero-sum severity weights. Select the
        resulting tables with kind="intervals" and plots with kind="interval".
        """
        if "bayes_analysis" in self:
            raise ValueError("Bayesian diagnostics are included at fit time. Use tables('sampling') after sampling")
        if isinstance(outputs, str) and outputs == "standard":
            outputs = basic_analysis.standard_outputs(self.get("fit_settings", {}))
        out = desktop_analysis.complete_requests(
            self, interval_requests=interval_requests, bias_requests=bias_requests,
            joint_settings=joint_settings, gd_settings=gd_settings, progress=progress, outputs=outputs)
        return self if out is self else Analysis(out)

    @jmle_boundary.reuse_calibration_rank
    def tables(self, kind=None):
        """Return (title, DataFrame, interpretation note) tuples without refitting.

        Bayesian fits add "sampling", "variance", "performances" and
        optional "predictions" where applicable. Check "design" first.

        Explicitly requesting pending diagnostics warns and returns only
        available tables. To compute the Fair Average table, use
        ``analysis.diagnose(outputs="measures").tables("fair_average")``.
        Pass ``kind`` (e.g. ``"measures"``, ``"person_scores"``, ``"steps"``, ``"reliability"``,
        ``"agreement"``, ``"categories"``, ``"design"``, ``"facets"``, ``"quadrature"``, ``"bias"``, ``"intervals"``,
        ``"interactions"``, ``"joint"``, ``"rater_dff"``, ``"anchor_sensitivity"``,
        ``"gd"``, ``"drift"``, ``"pca"``) or an iterable of kinds to filter specific tables.
        """
        return table_selection.select_tables(self, kind)

    @jmle_boundary.reuse_calibration_rank
    def summary(self) -> pd.DataFrame:
        """Show retained settings, run status and requested interval checks without refitting."""
        if reason := project.input_refit_reason(self):
            project.validate_analysis(self)
            return pd.DataFrame([("AnalysisID", self["analysis_id"]), ("RunQualificationState", "refit_required"),
                                 ("Reason", reason), ("SupportsFormalInference", "False")], columns=["Field", "Value"])
        avail_tables, interval_frames = table_selection.table_overview(self)
        avail_plots = ", ".join(plot_selection.available_plot_kinds(self))
        inventory = [("AvailableTables", avail_tables), ("AvailablePlots", avail_plots)]
        if scale := self.get("rating_scale"):
            inventory.extend([("RatingLevels", str(scale["rating_levels"])),
                              ("MissingCodes", str(scale["missing_codes"])),
                              ("CodedMissing", str(scale["missing_counts"]))])
        if entry := self.get("anchor_calibration"):
            inventory.extend([("AnchorCalibration", entry["status"]), ("CalibrationSource", entry["source"]),
                              ("CalibrationMethod", entry["method"]), ("CalibrationInput", entry["mode"]),
                              ("CalibrationRefits", str(entry["refits"])), ("CalibrationHold", entry["reason"])])
        if reference := measure_reporting.fair_reference_note(self):
            inventory.append(("PersonFairM", reference))
        if context := interval_reporting.mml_context(self):
            inventory.append(("MMLConstraints", context))
        if self.get("selection_review"):
            inventory.append(("SelectionReview", interval_reporting.selection_notice(self)))
        if rule := self.get("rating_selection"):
            inventory.append(("RatingSelection", rule))
        if avail_plots:
            try:
                distribution("matplotlib")
            except PackageNotFoundError:
                inventory.append(("PlotRequirement", plot_selection.FIGURES_HINT))

        if "bayes_analysis" in self:
            entry = self["bayes_analysis"]
            return pd.DataFrame([
                ("Workflow", "Bayesian facets"), ("AnalysisID", self["analysis_id"]),
                ("Status", entry["status"]), ("Reason", entry["reason"]),
                ("Caution", entry["tables"]["design"].iloc[0].Caution),
                ("SupportsFormalInference", "False"), ("CoverageQualified", "False"),
                *((k, str(v)) for k, v in entry["settings"].items()), *inventory,
            ], columns=["Field", "Value"])
        if "drift_analysis" in self:
            table = self["drift_analysis"]["table"]
            return pd.DataFrame([
                ("Workflow", "drift"), ("AnalysisID", self["analysis_id"]),
                ("Raters", str(table.Rater.nunique())), ("Occasions", str(table.Occasion.nunique())),
                ("Ratings", str(table.Ratings.sum())), ("UnobservedStates", str(table.Ratings.eq(0).sum())),
                ("IntervalMethod", "conditional_posterior_equal_tailed"),
                ("SupportsFormalInference", "False"), ("CoverageQualified", "False"),
                *inventory,
            ], columns=["Field", "Value"])
        if self.get("kind") == "gd-analysis-v2":
            gd_entry = self["gd_analysis"]
            gd_cfg = gd_entry["settings"]
            gd_res = gd_entry["result"]
            avail = bool(gd_res.get("available"))
            obs_c = gd_res.get("observed_coefficients") or {}
            ci = gd_res.get("coefficient_intervals", {})
            rows = [
                ("Workflow", "gd"),
                ("AnalysisID", str(self.get("analysis_id", ""))),
                ("Available", str(avail)),
                ("ReasonCode", str(gd_res.get("reason_code") or "none")),
                ("ObjectFacet", str(gd_cfg.get("object_facet", ""))),
                ("RandomFacets", ", ".join(map(str, gd_cfg.get("random_facets") or ()))),
                ("Observations", str((gd_res.get("design") or {}).get("n_observations", 0))),
                ("ObservedG", f"{float(obs_c['G']):.3f}" if avail and pd.notna(obs_c.get("G")) else ""),
                ("ObservedPhi", f"{float(obs_c['Phi']):.3f}" if avail and pd.notna(obs_c.get("Phi")) else ""),
                ("SupportsFormalInference", "False"),
                ("CoverageQualified", "False"),
                ("CIEligible", str(any(ci.get("observed", {}).get(f"{k}_interval_status")
                                       == "approximate_normal_delta" for k in ("G", "Phi")))),
                ("IntervalMethod", ci.get("method", "not_requested")),
                ("IntervalAssumption", ci.get("assumption", "none")),
                ("IntervalScope", "pointwise_normal_random_effects_approximation" if ci else "none"),
                ("GIntervalStatus", ci.get("observed", {}).get("G_interval_status", "withheld")),
                ("PhiIntervalStatus", ci.get("observed", {}).get("Phi_interval_status", "withheld")),
                *inventory,
            ]
            if avail and gd_cfg.get("selected_plan"):
                plan = gd_res.get("selected_plan") or {}
                rows.append(("SelectedPlan", str(gd_cfg["selected_plan"])))
                rows.extend((f"Projected{k}", f"{float(plan[k]):.4f}" if pd.notna(plan.get(k)) else "")
                            for k in ("G", "Phi"))
            if "score_cols" in gd_cfg:
                diagnostics = gd_res.get("multivariate", {}).get("component_diagnostics")
                rows.extend([("ScoreColumns", ", ".join(gd_cfg["score_cols"])),
                             ("ObservedCoefficientTarget", "Composite"),
                             ("CompositeWeights", str(gd_cfg["composite_weights"])),
                             ("ComponentTreatment", "clip_scalar_after_projection"),
                             ("NonPSDComponents", ", ".join(diagnostics.loc[~diagnostics.PositiveSemidefinite, "Source"])
                              if isinstance(diagnostics, pd.DataFrame) else "not_computed"),
                             ("IntervalHoldReason", "Multivariate G/Phi intervals are not implemented or qualified.")])
            if gd_cfg.get("method") == "minque0":
                design, audit = gd_res["design"], gd_res.get("estimation", {})
                rows = [row for row in rows if row[0] != "IntervalHoldReason"]
                rows.extend([("Method", "minque0"), ("MissingPolicy", design["missing"]),
                             ("OmittedRows", str(design["n_omitted_rows"])),
                             ("Nesting", str(design["nesting"])), ("ComponentRank", str(audit.get("rank", "not_checked"))),
                             ("PlanningStatus", design.get("planning_status", "unavailable")),
                             ("ObservedCoefficientHoldReason", design.get("observed_coefficient_reason", "")),
                             ("IntervalHoldReason", gd_res["bootstrap_ci"]["inference_reason"])])
            return pd.DataFrame(rows, columns=["Field", "Value"])

        result = self["result"]
        cfg = result.get("config") or {}
        prep = result.get("prep") or {}
        state = output_qualification.run_qualification_state(result)
        fnames = list(cfg.get("facet_names") or ())
        flevels = cfg.get("facet_levels") or {}
        fsigns = cfg.get("facet_signs") or {}
        pos_facets = [f for f in fnames if int(fsigns.get(f, -1)) == 1]
        unused = prep.get("unused_score_categories") or []
        rows = [("Workflow", "mfrm"),
                ("FitStatus", "Fit completed" if state["converged"] else "Convergence unverified"),
                ("Use", "Exploratory only. Formal tests are unsupported.")]
        if cfg.get("method") in {"JMLE", "MML"} and (counts := record_lengths(prep["data"])):
            rows.extend((key.title()+"RatingsPerPerson", f"{value:g}") for key, value in counts.items())
            records = support(prep["data"], prep["data"].Score, prep["rating_min"], prep["rating_max"])
            rows.extend((key, str(value)) for key, value in records.items())
        if "jmle_point_check" in cfg:
            rows.append(("JMLEPointCheck", cfg["jmle_point_check"]))
            if "jmle_objective_tolerance" in cfg:
                rows.append(("JMLEObjectiveTolerance", str(cfg["jmle_objective_tolerance"])))
            if "jmle_refined_after_iterations" in cfg:
                rows.append(("JMLERefinedAfterIterations", str(cfg["jmle_refined_after_iterations"])))
        if state["screening_block_reason"]:
            rows.append(("UncertaintyWithheld", state["screening_block_message"]))
        if (state["formal_hold_reason"] == output_qualification.MML_DISCONNECTED_HOLD_REASON
                or state["state"] == "audit_size_limit_unverified"):
            rows.append(("Caution", state["formal_hold_message"]))
        rows.extend(interval_reporting.interval_overview(self, interval_frames))
        rows.extend([
            ("HigherCoefficients", " and ".join(measure_reporting.coefficient_directions(cfg))),
            ("FairAverageDirection", "Higher values mean higher predicted scores."),
        ])
        if self.get("bias_analyses"):
            rows.append(("ObsExpAvg", "Positive means a higher score than predicted."))
        rows.extend([
            ("AnalysisID", str(self.get("analysis_id", ""))),
            ("Model", str(cfg.get("model", ""))),
            ("Method", str(cfg.get("method", ""))),
            ("RetainedRatings", str(len(prep.get("data", ())))),
            ("Persons", str(cfg.get("n_person", ""))),
            ("Facets", ", ".join(f"{f} ({len(flevels.get(f, ()))})" for f in fnames)),
            ("NoncenterFacet", str(cfg.get("noncenter_facet") or "Person")),
            ("PositiveFacets", ", ".join(pos_facets) if pos_facets else "none"),
            ("ScoreRange", f"{prep.get('rating_min')}–{prep.get('rating_max')} (unused: {', '.join(map(str, unused)) if unused else 'none'})"),
            *inventory,
        ])
        # Report the retained fit, even when today's defaults differ from an older archive.
        controls = [(label, str(cfg[key])) for key, label in (
            ("facets_xtreme", "FACETSPersonXtreme"), ("maxit", "IterationLimit"),
            ("reltol", "RelativeTolerance"),
        ) if cfg.get(key) is not None]
        if cfg["method"] == "MML":
            if reason := mml_support.Locations(result).reason:
                controls.append(("LocationHold", mml_support.MESSAGES[reason]))
            iterations = getattr(result.get("opt"), "nit", None)
            if iterations is not None:
                controls.append(("IterationsUsed", str(iterations)))
            controls.extend([
                ("MMLEngine", self["fit_settings"]["mml_engine"]),
                ("PopulationSDMode", "estimated" if cfg.get("estimate_population_sd") else "fixed"),
            ])
            if sd_reason := mml_support.sd_hold(result):
                controls.append(("PopulationSDHold", mml_support.MESSAGES[sd_reason]))
            elif cfg.get("estimate_population_sd") and cfg.get("estimated_population_sd") is not None:
                controls.append(("EstimatedPopulationSD", str(cfg["estimated_population_sd"])))
            if cfg.get("quad_points") is not None:
                controls.extend([
                    ("QuadratureRule", "adaptive" if cfg.get("adaptive_quadrature") else "fixed"),
                    ("QuadraturePoints", str(cfg["quad_points"])),
                ])
        rows.extend(controls)
        if "computed_outputs" in self:
            rows.extend([
                ("ComputedOutputs", ", ".join(self["computed_outputs"]) or "none"),
                ("PendingOutputs", ", ".join(sorted({"measures", "agreement", "scorefile", "pca"} - set(self["computed_outputs"])))),
            ])
            if "measures" not in self["computed_outputs"]:
                hint_kinds = ("fair_average, person_scores, reliability"
                              if measure_reporting.person_scores_available(self)
                              else "fair_average, reliability")
                rows.append(("MeasuresHint", f"details = analysis.diagnose(outputs='measures')  # {hint_kinds}"))
        rows.extend([
            ("OptimizerTerminated", str(bool(state["converged"]))),
            ("RunQualificationState", state["state"]),
            ("IdentifiabilityState", str(state["identifiability_state"] or "n/a")),
            ("FormalHoldReason", str(state["formal_hold_reason"] or "none")),
            ("ScreeningBlockReason", str(state["screening_block_reason"] or "none")),
            ("SupportsFormalInference", "False"),
        ])
        return pd.DataFrame(rows, columns=["Field", "Value"])

    @jmle_boundary.reuse_calibration_rank
    def plot(self, kind=None, *, level=None, index=0, facet=None,
             statistic=None, presentation=_DEFAULT_PRESENTATION, gd_swap=False, top_n=40,
             view=None, style="forest", levels=None, units=None):
        """Return a Matplotlib Figure; install the ``figures`` extra first.

        The default ``presentation="manuscript"`` leaves the overall title and
        explanatory notes outside the graphic. Use ``presentation="explained"``
        for a title and brief reading cues, or add your own title with
        ``figure.suptitle(...)``. HTML keeps longer notes under Figure notes.
        The rater_network plot counts distinct shared combinations of Person
        and all other facets. Set units=["Person", "Task"] to count works
        keyed by those columns. Use facet= for a custom rater column. For drift,
        view="network" adds the state and observation model to the timeline.
        Pathway maps support view="panels" to separate facets. Residual PCA
        loadings use a correlation circle when possible (view="pc1" for
        the signed first axis). Bias and joint panels display individual
        cells. Use view="heatmap" for bias or style="halfeye" for joint.
        Interval plots focus on a requested pair. Use view="levels" to
        include the individual MML coefficients alongside the difference.
        For group DFF and anchor sensitivity use ``view="difference"`` for
        the signed contrast or ``view="support"`` for shared works and
        assignment evidence. DFF defaults to the difference. Select one
        rater in the DFF score counts with ``level``. For a saved roster,
        ``view="restoration"`` shows which missing ratings would individually
        restore identification. Use ``level`` for a rater and ``top_n`` for rows.
        In DFF support and restoration views, ``index`` selects a zero-based
        page of up to ``top_n`` raters or assignment rows, respectively.

        Pathway and bubble plots default to posterior-integrated Infit for MML
        and ordinary Infit for JMLE. Pass statistic="Infit" for the old MML view.

        Supported ``kind`` values include ``"wright"``, ``"pathway"`` (alias
        ``"fit_pathway"``; ``statistic="InfitMnSq"|"OutfitMnSq"|"InfitZSTD"|"OutfitZSTD"``
        plus MML ``"PostInfitMnSq"|"PostOutfitMnSq"|"PostInfitZSTD"|"PostOutfitZSTD"``,
        with ``"Infit"|"Outfit"`` retained as aliases),
        ``"category"`` (alias ``"ccc"``), ``"facet"``, ``"rater_severity"``, ``"rater_network"``,
        ``"step"`` (alias ``"thresholds"``), ``"bubble"``, ``"expected"`` (alias
        ``"tcc"``), ``"information"``, ``"fair_average"``, ``"unexpected"``,
        ``"residual_qq"``, ``"bias"``, ``"bias_ranked"``, ``"interval"`` (alias ``"intervals"``),
        ``"joint"``, ``"rater_dff"``, ``"anchor_sensitivity"``, ``"gd"``, ``"drift"``, ``"pca"`` (alias ``"residual_pca"``), and
        ``"pca_loadings"``. PCM step offsets and category curves require ``level``.
        For a Wright map, ``view="panels"`` separates facets at a fixed width.
        Use ``statistic="FairM"`` or ``"FairZ"`` for rounded expected-score bands,
        and ``facet="Rater", levels=["A", "B"]`` for a separate detail panel.
        Common bands require the same reference for all people.
        ``anchor_sensitivity`` defaults to a colored forest of the selected levels.
        Choose ``view="difference"`` for the retained contrast, ``style="halfeye"``
        for a labelled normal approximation, or ``levels=[...]`` for other levels.
        No estimator is rerun to draw results.
        """
        project.validate_analysis(self)
        if "bayes_analysis" in self:
            raise ValueError("Bayesian facet results are available as tables only")
        if kind is None:
            kind = {"gd-analysis-v2": "gd", "drift-analysis-v1": "drift"}.get(self["kind"], "wright")
        from mfrmpy._core.desktop_outputs import analysis_figure
        return analysis_figure(self, kind, level=level, index=index, facet=facet,
                               statistic=statistic, presentation=presentation,
                               gd_swap=gd_swap, top_n=top_n, view=view, style=style, levels=levels, units=units)

    @jmle_boundary.reuse_calibration_rank
    def report(self, format="text", *, kind=None, **options):
        """Return text for selected tables or a complete offline HTML report.

        Use rater="R1" for a focused HTML card with no roster or plots.
        HTML requires the figures extra. Pass the same plots list as for
        ZIP export, or [] for tables only. Use the plot presentation options
        facet, statistic, language, presentation or gd_swap with HTML only.
        """
        if format == "text":
            if options:
                raise TypeError("Text reports accept only the kind selection")
            from ._reports import render_text
            return render_text(self, self.tables(kind))
        if format == "html":
            if kind is not None:
                raise ValueError("HTML reports include all tables. Use kind with text reports.")
            from ._core.desktop_outputs import report_html
            return report_html(self, **options)
        raise ValueError("Report format must be 'text' or 'html'")

    @jmle_boundary.reuse_calibration_rank
    def export(self, path, *, format, kind=None, plots=None, presentation=None):
        """Write qualified results and return the paths written.

        For csv, path names a directory. The first path in a nonempty list
        is the manifest. Other formats write one file. Use docx or latex for
        editable tables, out for text and zip for a bundle (plots=[] omits
        figures). For svg or pdf, select a plot kind or supply one entry
        in plots. For editable tables, captions are metadata by default.
        Set presentation="explained" to print table headings and notes.
        Use save() for a reopenable project.
        """
        if presentation is not None and format not in ("docx", "latex", "tex"):
            raise ValueError("Use presentation for editable tables only. For figures use plots=[dict(kind=..., presentation=...)].")
        if format == "zip":
            from ._reports import write_bundle
            return write_bundle(self, path, kind=kind, plots=plots)
        path = Path(path)
        if format in ("svg", "pdf"):
            if plots is None:
                if kind is not None and not isinstance(kind, str):
                    raise ValueError("A vector export takes one plot kind")
                options = {"kind": kind}
            else:
                requests = plot_selection.plot_requests(self, plots)
                if kind is not None or len(requests) != 1:
                    raise ValueError("Select one plot using kind or a single entry in plots")
                options = requests[0][1]
            figure = self.plot(**options)
            try:
                content = basic_analysis.figure_bytes(self, "figure", format=format, figure=figure)
            finally:
                figure.clear()
            project.write_bytes_atomic(path, content)
            return path
        if plots is not None:
            raise ValueError("Only zip, svg and pdf exports accept plots")
        if format in ("docx", "latex", "tex"):
            from ._publication import table_bytes
            project.write_bytes_atomic(path, table_bytes(self, kind, format, presentation=_DEFAULT_PRESENTATION if presentation is None else presentation))
            return path
        if format == "csv":
            from ._csv_export import write_csv
            return write_csv(self, path, self.tables(kind))
        if format == "out":
            project.write_bytes_atomic(path, self.report(kind=kind).encode("utf-8"))
            return path
        raise ValueError("Export format must be csv, out, zip, docx, latex, tex, svg or pdf")
