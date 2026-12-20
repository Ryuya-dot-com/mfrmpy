"""Dictionary-compatible analysis results and qualified output methods."""
from contextlib import contextmanager
import hashlib
import os
import tempfile
import warnings
from pathlib import Path

import pandas as pd

from . import __version__
from ._category_design import category_design as _category_design
from ._core import anchor_sensitivity, basic_analysis, desktop_analysis, drift, exports, jmle_boundary, output_qualification, project, rater_dff
from ._core.figure_presentation import DEFAULT_PRESENTATION as _DEFAULT_PRESENTATION
from ._core.facets_scoring import TITLE as _FACETS_TITLE


_TABLE_ALIASES = {
    "estimates": "measures",
    "fit": "measures",
    "category": "categories",
    "step": "steps",
    "thresholds": "steps",
    "linking": "connectivity",
    "anchors": "connectivity",
    "separation": "reliability",
    "interval": "intervals",
    "jmle_contrasts": "intervals",
    "joint_interaction": "joint",
}

_VALID_TABLE_KINDS = frozenset({
    "design", "facets", "measures", "categories", "steps", "connectivity", "reliability", "quadrature", "drift",
    "agreement", "agreement_summary", "pairwise_agreement", "rescaled",
    "bias", "intervals", "interactions", "joint", "rater_dff", "anchor_sensitivity", "gd", "gd_observed", "gd_selected",
    "gd_variance", "gd_d_study", "gd_metadata", "pca",
    "gd_covariance", "gd_component_diagnostics", "fair_average",
    "gd_estimation", "gd_component_support", "gd_kernel_gram", "gd_excluded_rows",
    *_TABLE_ALIASES,
})


def _canonical_table_kind(title: str) -> str:
    if title in {"G/D: " + s for s in ("estimation", "component_support", "kernel_gram", "excluded_rows")}:
        return "gd_" + title[5:]
    if title == "Analysis Design and Retained Ratings":
        return "design"
    if title == drift.TITLE:
        return "drift"
    if title == "MML Quadrature Review":
        return "quadrature"
    if title == _FACETS_TITLE:
        return "facets"
    if title == "Measures and Fit":
        return "measures"
    if title == "Fair Average Scores":
        return "fair_average"
    if title == "Observed Category Use":
        return "categories"
    if title == "Step Thresholds":
        return "steps"
    if title == "Connectivity and Scale Linking":
        return "connectivity"
    if title == "Separation and Reliability by Facet":
        return "reliability"
    if title == "Inter-rater Agreement and Krippendorff's Alpha":
        return "agreement_summary"
    if title.startswith("Pairwise Agreement:"):
        return "pairwise_agreement"
    if title == "Rescaled Measures (Umean / Uscale)":
        return "rescaled"
    if title.startswith("Bias:"):
        return "bias"
    if title.startswith("Specified intervals:"):
        return "intervals"
    if title in (desktop_analysis.IN_MODEL_INTERACTIONS, desktop_analysis.IN_MODEL_INTERACTION_SUPPORT):
        return "interactions"
    if title.startswith("Joint interaction:") or title == "Joint model: main effects and steps":
        return "joint"
    if title in (rater_dff.TITLE, rater_dff.OVERLAP, rater_dff.SCORES, rater_dff.PLAN, rater_dff.GAPS):
        return "rater_dff"
    if title in (anchor_sensitivity.TITLE, anchor_sensitivity.CONSTRAINTS, anchor_sensitivity.WORKS,
                 anchor_sensitivity.INTERVALS, anchor_sensitivity.OCCASIONS, anchor_sensitivity.LEVELS):
        return "anchor_sensitivity"
    if title == "G/D: observed_coefficients":
        return "gd_observed"
    if title == "G/D: selected_d_study":
        return "gd_selected"
    if title == "G/D: variance_components":
        return "gd_variance"
    if title == "G/D: covariance_components":
        return "gd_covariance"
    if title == "G/D: component_diagnostics":
        return "gd_component_diagnostics"
    if title == "G/D: d_study":
        return "gd_d_study"
    if title == "G/D: metadata":
        return "gd_metadata"
    if title.startswith("Residual PCA:"):
        return "pca"
    return "other"


def _available_plot_kinds(analysis) -> list[str]:
    kinds: list[str] = []
    if "result" in analysis:
        kinds.extend([
            "wright", "pathway", "category", "facet", "rater_severity", "step",
            "bubble", "expected", "information", "fair_average", "unexpected", "residual_qq",
        ])
        if desktop_analysis.rater_facet(analysis) is None:
            kinds.remove("rater_severity")
        else:
            kinds.append("rater_network")
    if analysis.get("bias_analyses"):
        kinds.extend(["bias", "bias_ranked"])
    if analysis.get("interval_analyses") or "jmle_contrasts" in analysis:
        kinds.append("interval")
    if "drift_analysis" in analysis:
        kinds.append("drift")
    if "gd_analysis" in analysis:
        kinds.append("gd")
    if "joint_analysis" in analysis:
        kinds.append("joint")
    if "rater_dff" in analysis:
        kinds.append("rater_dff")
    if "anchor_sensitivity" in analysis:
        kinds.append("anchor_sensitivity")
    if (analysis.get("diagnostics") or {}).get("pca_enabled"):
        kinds.extend(["pca", "pca_loadings"])
    if "computed_outputs" in analysis:
        if "measures" not in analysis["computed_outputs"]:
            kinds = [k for k in kinds if k not in {"pathway", "facet", "rater_severity", "bubble", "fair_average"}]
        if "obs" not in analysis.get("diagnostics", {}):
            kinds = [k for k in kinds if k not in {"unexpected", "residual_qq"}]
    return kinds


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
        if "drift_analysis" in self:
            table = self["drift_analysis"]["table"]
            return (f"Rater drift · {table.Rater.nunique()} raters · {table.Occasion.nunique()} occasions · "
                    f"{table.Ratings.sum()} ratings · conditional posterior smoothing")
        if self["kind"] == "gd-analysis-v2":
            gd = self["gd_analysis"]["result"]
            if not gd.get("available"):
                return f"G/D study · unavailable · {gd.get('reason_code', 'unknown')}"
            coeff = gd.get("observed_coefficients") or {}
            values = [f"{name} = {float(coeff[name]):.3f}" for name in ("G", "Phi")
                      if pd.notna(coeff.get(name))]
            return (f"G/D study · {gd['design']['n_observations']} observations\n"
                    + (", ".join(values) or "Observed coefficients unavailable"))
        result = self["result"]
        cfg = result["config"]
        state = output_qualification.run_qualification_state(result)
        lines = [f"{cfg['model']} · {cfg['method']} · {cfg['n_person']} persons · "
                 f"{len(result['prep']['data'])} ratings",
                 ", ".join(f"{f} ({len(cfg['facet_levels'][f])})" for f in cfg["facet_names"])]
        gap = ""
        detail = state["screening_block_message"].split(". ")[0] if state["screening_block_reason"] else ""
        if self.get("interval_analyses") or "jmle_contrasts" in self:
            from ._reports import _plain
            if desktop_analysis._category_hold(state["screening_block_reason"]):
                gap = desktop_analysis.category_gap(result)
                detail = _plain(gap) if gap else detail
            lines.extend(map(_plain, desktop_analysis.contrast_summary(self, common_gap=gap)))
        if state["screening_block_reason"]:
            lines.append("General uncertainty withheld · " + detail)
        elif state["state"] in {"disconnected_mml_cohorts", "audit_size_limit_unverified"}:
            lines.append(state["formal_hold_message"].split(". ")[0])
        if state["state"] == "disconnected_mml_cohorts":
            lines.append("Do not compare unlinked groups using coefficients or Fair Average scores.")
        lines.append("Exploratory use only")
        if "rater_dff" in self:
            row, _ = rater_dff.report(self)
            lines.append(f"Group DFF · {row['Target']} · {row['Status']} · {row['Reason']}".rstrip(" ·"))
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

    def save(self, path, *, compress=True):
        """Save a validated .mfrm project atomically, including its input data."""
        project.save_project(path, self, compress=compress)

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

    category_design = _category_design

    def diagnose(self, *, outputs="standard",
                 interval_requests=None, bias_requests=None, joint_settings=None,
                 gd_settings=None, progress=None):
        """Return an analysis with selected outputs added; keep the source intact.

        Choose measures, agreement, scorefile or pca. For Fair Average and
        reliability, use the result of ``diagnose(outputs="measures")``.
        The standard selection includes the first three and any explicitly
        requested PCA. Already computed sections are reused.
        For interval_requests give a facet and either a difference pair or a
        contrasts mapping of names to zero-sum severity weights. Select the
        resulting tables with kind="intervals" and plots with kind="interval".
        """
        if isinstance(outputs, str) and outputs == "standard":
            outputs = basic_analysis.standard_outputs(self.get("fit_settings", {}))
        out = desktop_analysis.complete_requests(
            self, interval_requests=interval_requests, bias_requests=bias_requests,
            joint_settings=joint_settings, gd_settings=gd_settings, progress=progress, outputs=outputs)
        return self if out is self else Analysis(out)

    @jmle_boundary.reuse_calibration_rank
    def tables(self, kind=None):
        """Return (title, DataFrame, interpretation note) tuples without refitting.

        A pending section returns an empty list. For example, use
        ``analysis.diagnose(outputs="measures").tables("fair_average")``.
        Pass ``kind`` (e.g. ``"measures"``, ``"steps"``, ``"reliability"``,
        ``"agreement"``, ``"categories"``, ``"design"``, ``"facets"``, ``"quadrature"``, ``"bias"``, ``"intervals"``,
        ``"interactions"``, ``"joint"``, ``"rater_dff"``, ``"anchor_sensitivity"``,
        ``"gd"``, ``"drift"``, ``"pca"``) or an iterable of kinds to filter specific tables.
        """
        if kind is None:
            return desktop_analysis.current_tables(self)
        requested = [kind] if isinstance(kind, str) else list(kind)
        if not requested or any(not isinstance(k, str) or not k.strip() for k in requested):
            raise ValueError("kind must be a nonblank table kind string or iterable of strings")
        target_kinds: set[str] = set()
        target_titles: set[str] = set()
        for raw_k in requested:
            norm_k = raw_k.strip().lower()
            mapped = _TABLE_ALIASES.get(norm_k, norm_k)
            if mapped == "agreement":
                target_kinds.update({"agreement_summary", "pairwise_agreement"})
            elif mapped == "gd":
                target_kinds.update({"gd_observed", "gd_selected", "gd_variance", "gd_d_study", "gd_metadata",
                                     "gd_covariance", "gd_component_diagnostics", "gd_estimation", "gd_component_support",
                                     "gd_kernel_gram", "gd_excluded_rows"})
            elif mapped in _VALID_TABLE_KINDS:
                target_kinds.add(mapped)
            else:
                target_titles.add(norm_k)
        selected = desktop_analysis.current_tables(
            self, include=lambda title: _canonical_table_kind(title) in target_kinds or title.lower() in target_titles)
        unknown = target_titles - {title.lower() for title, _, _ in selected}
        if unknown:
            raise ValueError(f"Unknown table kind {sorted(unknown)[0]!r}. See AvailableTables in analysis.summary().")
        return selected

    @jmle_boundary.reuse_calibration_rank
    def summary(self) -> pd.DataFrame:
        """Return a concise one-screen DataFrame of design, qualification, and available outputs without refitting."""
        if reason := project.input_refit_reason(self):
            project.validate_analysis(self)
            return pd.DataFrame([("AnalysisID", self["analysis_id"]), ("RunQualificationState", "refit_required"),
                                 ("Reason", reason), ("SupportsFormalInference", "False")], columns=["Field", "Value"])
        if "computed_outputs" in self:
            project.validate_analysis(self)
            available = ["design", "categories", "steps"]
            if self["result"].get("numerical_review", {}).get("attempts"):
                available.append("quadrature")
            done = self["computed_outputs"]
            if "interactions" in self["result"]:
                available.append("interactions")
            if "measures" in done:
                available.extend(["measures", "reliability", "fair_average"])
            if "agreement" in done:
                available.append("agreement")
            if "pca" in done:
                available.append("pca")
            settings = self["fit_settings"]
            if "facets_xtreme" in settings:
                available.append("facets")
            connectivity = self["result"].get("identifiability", {}).get("connectivity")
            if (settings.get("anchors") or settings.get("group_anchors")
                    or isinstance(connectivity, pd.DataFrame) and not connectivity.empty and connectivity.Components.gt(1).any()):
                available.append("connectivity")
            if "measures" in done and (settings.get("umean", 0.), settings.get("uscale", 1.)) != (0., 1.):
                available.append("rescaled")
            for key, name in (("bias_analyses", "bias"), ("interval_analyses", "intervals"), ("gd_analysis", "gd"),
                              ("jmle_contrasts", "intervals"),
                              ("joint_analysis", "joint"), ("rater_dff", "rater_dff"), ("anchor_sensitivity", "anchor_sensitivity")):
                if self.get(key):
                    available.append(name)
            avail_tables = ", ".join(available)
        else:
            all_tables = desktop_analysis.current_tables(self)
            avail_tables = ", ".join(dict.fromkeys(
                ("gd" if k.startswith("gd_") else ("agreement" if k in {"agreement_summary", "pairwise_agreement"} else k))
                for k in (_canonical_table_kind(t) for t, _, _ in all_tables)
            ))
        order = ("design", "measures", "fair_average", "categories", "steps", "connectivity", "reliability",
                 "agreement", "rescaled", "bias", "intervals", "interactions", "joint", "rater_dff", "anchor_sensitivity", "gd", "pca")
        names = set(avail_tables.split(", ")) - {""}
        avail_tables = ", ".join([k for k in order if k in names] + sorted(names-set(order)))
        avail_plots = ", ".join(_available_plot_kinds(self))

        if "drift_analysis" in self:
            table = self["drift_analysis"]["table"]
            return pd.DataFrame([
                ("Workflow", "drift"), ("AnalysisID", self["analysis_id"]),
                ("Raters", str(table.Rater.nunique())), ("Occasions", str(table.Occasion.nunique())),
                ("Ratings", str(table.Ratings.sum())), ("UnobservedStates", str(table.Ratings.eq(0).sum())),
                ("IntervalMethod", "conditional_posterior_equal_tailed"),
                ("SupportsFormalInference", "False"), ("CoverageQualified", "False"),
                ("AvailableTables", avail_tables), ("AvailablePlots", avail_plots),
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
                ("AvailableTables", avail_tables),
                ("AvailablePlots", avail_plots),
            ]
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
        snap = basic_analysis.qualification_snapshot(result)
        fnames = list(cfg.get("facet_names") or ())
        flevels = cfg.get("facet_levels") or {}
        fsigns = cfg.get("facet_signs") or {}
        pos_facets = [f for f in fnames if int(fsigns.get(f, -1)) == 1]
        unused = prep.get("unused_score_categories") or []
        rows = [
            ("Workflow", "mfrm"),
            ("AnalysisID", str(self.get("analysis_id", ""))),
            ("Model", str(cfg.get("model", ""))),
            ("Method", str(cfg.get("method", ""))),
            ("RetainedRatings", str(len(prep.get("data", ())))),
            ("Persons", str(cfg.get("n_person", ""))),
            ("Facets", ", ".join(f"{f} ({len(flevels.get(f, ()))})" for f in fnames)),
            ("NoncenterFacet", str(cfg.get("noncenter_facet") or "Person")),
            ("PositiveFacets", ", ".join(pos_facets) if pos_facets else "none"),
            ("ScoreRange", f"{prep.get('rating_min')}–{prep.get('rating_max')} (unused: {', '.join(map(str, unused)) if unused else 'none'})"),
            ("OptimizerTerminated", str(bool(snap.get("optimizer_terminated")))),
            ("RunQualificationState", str(snap.get("run_state", ""))),
            ("IdentifiabilityState", str(snap.get("identifiability_state") or "n/a")),
            ("FormalHoldReason", str(snap.get("calibration_hold_reason") or "none")),
            ("ScreeningBlockReason", str(snap.get("screening_block_reason") or "none")),
            ("SupportsFormalInference", "False"),
            ("AvailableTables", avail_tables),
            ("AvailablePlots", avail_plots),
        ]
        if "facets_xtreme" in cfg:
            rows.insert(4, ("FACETSPersonXtreme", str(cfg["facets_xtreme"])))
            rows.insert(5, ("RelativeTolerance", str(cfg["reltol"])))
        if "computed_outputs" in self:
            rows.extend([
                ("ComputedOutputs", ", ".join(self["computed_outputs"]) or "none"),
                ("PendingOutputs", ", ".join(sorted({"measures", "agreement", "scorefile", "pca"} - set(self["computed_outputs"])))),
            ])
            if "measures" not in self["computed_outputs"]:
                rows.append(("MeasuresHint", "details = analysis.diagnose(outputs='measures')  # fair_average, reliability"))
        return pd.DataFrame(rows, columns=["Field", "Value"])

    @jmle_boundary.reuse_calibration_rank
    def plot(self, kind=None, *, level=None, index=0, facet=None,
             statistic="Infit", presentation=_DEFAULT_PRESENTATION, gd_swap=False, top_n=40,
             view=None, style="forest", levels=None):
        """Return a Matplotlib Figure; install the ``figures`` extra first.

        The default ``presentation="manuscript"`` leaves the overall title and
        explanatory notes outside the graphic. Use ``presentation="explained"``
        for a title and brief reading cues, or add your own title with
        ``figure.suptitle(...)``. HTML keeps longer notes under Figure notes.
        The rater_network plot counts distinct shared combinations of Person
        and all other facets. Use facet= for a custom rater column. For drift,
        view="network" adds the state and observation model to the timeline.
        The pathway x-axis defaults to Infit mean square. Residual PCA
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

        Supported ``kind`` values include ``"wright"``, ``"pathway"`` (alias
        ``"fit_pathway"``; ``statistic="InfitMnSq"|"OutfitMnSq"|"InfitZSTD"|"OutfitZSTD"``
        plus MML ``"PostInfitMnSq"|"PostOutfitMnSq"|"PostInfitZSTD"|"PostOutfitZSTD"``,
        with ``"Infit"|"Outfit"`` retained as aliases),
        ``"category"`` (alias ``"ccc"``), ``"facet"``, ``"rater_severity"``, ``"rater_network"``,
        ``"step"`` (alias ``"thresholds"``), ``"bubble"``, ``"expected"`` (alias
        ``"tcc"``), ``"information"``, ``"fair_average"``, ``"unexpected"``,
        ``"residual_qq"``, ``"bias"``, ``"bias_ranked"``, ``"interval"``,
        ``"joint"``, ``"rater_dff"``, ``"anchor_sensitivity"``, ``"gd"``, ``"drift"``, ``"pca"`` (alias ``"residual_pca"``), and
        ``"pca_loadings"``. PCM Wright maps and category curves require ``level``.
        ``anchor_sensitivity`` defaults to a colored forest of the selected levels.
        Choose ``view="difference"`` for the retained contrast, ``style="halfeye"``
        for a labelled normal approximation, or ``levels=[...]`` for other levels.
        No estimator is rerun to draw results.
        """
        project.validate_analysis(self)
        if kind is None:
            kind = {"gd-analysis-v2": "gd", "drift-analysis-v1": "drift"}.get(self["kind"], "wright")
        from mfrmpy._core.desktop_outputs import analysis_figure
        return analysis_figure(self, kind, level=level, index=index, facet=facet,
                               statistic=statistic, presentation=presentation,
                               gd_swap=gd_swap, top_n=top_n, view=view, style=style, levels=levels)

    @jmle_boundary.reuse_calibration_rank
    def report(self, format="text", *, kind=None, **options):
        """Return text for selected tables or a complete offline HTML report.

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
            from ._reports import plot_requests
            if plots is None:
                if kind is not None and not isinstance(kind, str):
                    raise ValueError("A vector export takes one plot kind")
                options = {"kind": kind}
            else:
                requests = plot_requests(self, plots)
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
            return _export_csv(self, path, self.tables(kind))
        if format == "out":
            project.write_bytes_atomic(path, self.report(kind=kind).encode("utf-8"))
            return path
        raise ValueError("Export format must be csv, out, zip, docx, latex, tex, svg or pdf")


@contextmanager
def _manifest_lock(directory):
    # OS locks are released if a writer exits, including on Windows.
    with (directory / ".mfrmpy-export.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _previous_export(manifest):
    if not manifest.exists():
        return []
    try:
        previous = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError:
        # Earlier empty exports wrote a single line ending and owned no tables.
        if manifest.read_bytes() in (b"\n", b"\r\n"):
            return []
        raise
    required = {"AnalysisID", "TableIndex", "File", "Title", "Rows", "RunQualificationState"}
    if not required.issubset(previous):
        raise ValueError(f"{manifest} already exists and is not an mfrmpy export manifest")
    managed = []
    for record in previous.to_dict("records"):
        relative = Path(record["File"])
        index = int(record["TableIndex"])
        slug = exports.safe_export_name(record["Title"], default=f"table_{index}", max_len=64)
        if relative.name != f"{index:02d}_{slug}.csv" or relative.is_absolute():
            continue
        if len(relative.parts) > 1 and (len(relative.parts) != 2 or not relative.parts[0].startswith("mfrmpy-tables-")):
            continue
        path = manifest.parent / relative
        if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
            continue
        if "SHA256" in record:
            if hashlib.sha256(path.read_bytes()).hexdigest() != record["SHA256"]:
                continue
        else:
            # 0.2.0 wrote flat tables without digests. Verify their provenance.
            try:
                table = pd.read_csv(path, dtype=str, usecols=["AnalysisID", "Table"], keep_default_na=False)
            except (ValueError, UnicodeError):
                continue
            if (len(table) != int(record["Rows"]) or not table.AnalysisID.eq(record["AnalysisID"]).all()
                    or not table.Table.eq(record["Title"]).all()):
                continue
        managed.append(path)
    return managed


def _table_has_interval(title, frame):
    """Report whether any row actually presents an interval in this table."""
    if title.startswith("G/D: "):
        return any(frame[col].eq("approximate_normal_delta").any()
                   for col in ("G_interval_status", "Phi_interval_status") if col in frame)
    if title.startswith("Specified intervals:"):
        return "Interval" in frame and frame["Use"].eq("Approximate").any()
    if "CIEligible" in frame:
        return bool(frame["CIEligible"].eq(True).any())
    bounds = ("ScaledLower", "ScaledUpper") if _canonical_table_kind(title) == "rescaled" else ("Lower", "Upper")
    if all(col in frame for col in bounds):
        numeric = frame[list(bounds)].apply(pd.to_numeric, errors="coerce")
        return bool(numeric.notna().all(axis=1).any())
    return False


def _export_csv(analysis, directory, qualified_tables):
    if not qualified_tables:
        return []
    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)

    analysis_id = str(analysis.get("analysis_id", ""))
    has_mfrm = "result" in analysis
    current_snap = basic_analysis.qualification_snapshot(analysis["result"]) if has_mfrm else {}
    saved_snap = analysis.get("qualification_at_save") if isinstance(analysis.get("qualification_at_save"), dict) else {}

    # mkdtemp returns an absolute path on Python 3.12+ even for a relative directory.
    generation_name = Path(tempfile.mkdtemp(prefix="mfrmpy-tables-", dir=out_dir)).name
    generation = out_dir / generation_name
    try:
        manifest_rows: list[dict[str, object]] = []
        written_paths: list[Path] = [out_dir / "00_manifest.csv"]
        for idx, (title, frame, note) in enumerate(qualified_tables, start=1):
            slug = exports.safe_export_name(title, default=f"table_{idx}", max_len=64)
            filename = f"{idx:02d}_{slug}.csv"
            target = generation / filename
            out_frame = frame.copy()
            provenance = {"AnalysisID": analysis_id, "ContentFingerprint": analysis["content_fingerprint"],
                          "Table": title, "Note": note}
            for name, value in provenance.items():
                if name not in out_frame:
                    out_frame[name] = value
            payload = out_frame.to_csv(index=False).encode("utf-8")
            project.write_bytes_atomic(target, payload)
            written_paths.append(target)
            manifest_rows.append({
                "AnalysisID": analysis_id,
                "TableIndex": idx,
                "File": target.relative_to(out_dir).as_posix(),
                "SHA256": hashlib.sha256(payload).hexdigest(),
                "ContentFingerprint": analysis["content_fingerprint"],
                "PackageVersion": __version__,
                "Title": title,
                "Rows": int(len(frame)),
                "SupportsFormalInference": False,
                "CoverageQualified": False,
                "CIEligible": _table_has_interval(title, frame),
                "IntervalBasis": "conditional_posterior" if title == drift.TITLE else (analysis.get("gd_analysis", {}).get("result", {}).get(
                    "coefficient_intervals", {}).get("method", "not_requested") if title.startswith("G/D: ") else ""),
                "RunQualificationState": str(current_snap.get("run_state", "posterior_smoothing" if title == drift.TITLE else "gd_observed_scores" if not has_mfrm else "")),
                "FormalHoldReason": str(current_snap.get("calibration_hold_reason", "")),
                "ScreeningBlockReason": str(current_snap.get("screening_block_reason", "")),
                "SavedHoldReason": str(saved_snap.get("calibration_hold_reason", "")),
                "SavedHoldMessage": str(saved_snap.get("calibration_hold_message", "")),
                "Note": note,
            })

        manifest_df = pd.DataFrame(manifest_rows)
        with _manifest_lock(out_dir):
            previous = _previous_export(written_paths[0])
            project.write_bytes_atomic(written_paths[0], manifest_df.to_csv(index=False).encode("utf-8"))
    except Exception:
        for path in generation.iterdir():
            path.unlink()
        generation.rmdir()
        raise

    for path in previous:
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            warnings.warn(f"Previous export table retained: {exc}", stacklevel=2)
    for directory in {p.parent for p in previous if p.parent != out_dir}:
        try:
            directory.rmdir()
        except OSError:
            pass  # Retain any user files added to that directory.
    return written_paths
