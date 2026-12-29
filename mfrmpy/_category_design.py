"""Category design for one profile on the fitted logit scale."""
from collections.abc import Mapping
from copy import deepcopy
from numbers import Real

import numpy as np
import pandas as pd
from scipy.special import softmax

from mfrmpy._core import desktop_analysis, engine, joint_interaction, mml_support, numerical_qualification, output_qualification, project, reporting_facts


def _baseline_values(analysis, profile, step_facet, interaction_pairs, masked):
    result = analysis["result"]
    cfg, params = result["config"], result["params"]
    # Follow the public point-estimate masks, then read eligible values at
    # calculation precision. The displayed tables round to three decimals.
    measures, note = reporting_facts.publication_measure_table(result, analysis.get("diagnostics", {}), fit_note="")
    if measures.empty:
        return [], note or "Facet measures unavailable; run diagnose(analysis, outputs=['measures'])"
    allowed = pd.to_numeric(measures.set_index(["Facet", "Level"])["Estimate"], errors="coerce")
    if cfg["method"] == "MML":
        design = mml_support.Locations(result)
        if not design.supports(profile):
            return [], mml_support.MESSAGES[design.reason]
        masked.update(design.holds())
    values = []
    for facet, level in profile.items():
        if (facet, level) not in masked and not np.isfinite(allowed.get((facet, level), np.nan)):
            return [], f"Facet estimate withheld for {facet} / {level}"
        values.append(params["facets"][facet][cfg["facet_levels"][facet].index(level)])
    if interaction_pairs:
        interaction_table = desktop_analysis._in_model_interaction_table(result)
        if interaction_table is None:
            return [], "In-model interaction estimates unavailable"
        _, cells, note = interaction_table
        estimates = cells.set_index(["FacetA", "LevelA", "FacetB", "LevelB"])["Estimate"]
        for a, b in interaction_pairs:
            value = estimates.get((a, profile[a], b, profile[b]), np.nan)
            if not np.isfinite(value):
                return [], f"Interaction estimate withheld for {a} / {profile[a]}, {b} / {profile[b]}. {note}"
            values.append(value)
    table = desktop_analysis._step_thresholds_table(analysis)
    owner = profile[step_facet] if step_facet else "Common"
    if table is None:
        return [], "Step estimates unavailable"
    steps = table[1].loc[table[1]["StepFacet"].eq(owner), "Estimate"]
    if len(steps) != cfg["n_cat"] - 1 or not np.isfinite(pd.to_numeric(steps, errors="coerce")).all():
        return [], f"Step estimates withheld for {owner}"
    ladder = (params["steps_mat"][cfg["facet_levels"][step_facet].index(owner)]
              if step_facet else params["steps"])
    return [*values, *ladder], ""


def category_design(analysis, *, levels, theta=0.0, joint=False):
    """Return category weights and conditional probabilities for one facet profile.

    A uses expanded logit coefficients in the order of the terms table.
    B is the category index starting at zero. Probabilities are the softmax
    of A @ terms.Estimate + B * theta. Joint models use their own calibration.
    """
    project.validate_analysis(analysis)
    if "result" not in analysis:
        raise ValueError("Category designs require an RSM or PCM analysis")
    project.require_reportable_input(analysis)
    if not isinstance(theta, Real) or isinstance(theta, (bool, np.bool_)) or not np.isfinite(theta):
        raise ValueError("theta must be a finite ability in logits")
    if not isinstance(joint, (bool, np.bool_)):
        raise ValueError("joint must be True or False")
    result = analysis["result"]
    cfg = result["config"]
    facets = cfg["facet_names"]
    if not isinstance(levels, Mapping) or set(levels) != set(facets):
        raise ValueError(f"Select one level for every structural facet: {facets}")
    profile = {}
    for f in facets:
        level = levels[f]
        if not isinstance(level, str) or level.strip() not in cfg["facet_levels"][f]:
            raise ValueError(f"Unknown fitted level for {f}: {level!r}")
        profile[f] = level.strip()

    step_facet = cfg.get("step_facet") if cfg["model"] == "PCM" else None
    owner = profile[step_facet] if step_facet else None
    if joint:
        entry = analysis.get("joint_analysis")
        if not entry or entry["status"] != "computed":
            raise ValueError(entry["reason"] if entry else "No joint interaction was fitted")
        interaction_pairs = [(entry["settings"]["facet_a"], entry["settings"]["facet_b"])]
    else:
        interaction_pairs = [(spec["facet_a"], spec["facet_b"])
                             for spec in (cfg.get("interaction_specs") or {}).values()]
    n = cfg["n_cat"]
    if n * (len(facets) + len(interaction_pairs) + n - 1) > 5_000_000:
        raise ValueError("Selected category design exceeds five million dense entries")
    k = np.arange(n)
    columns = [cfg.get("facet_signs", {}).get(f, -1) * k for f in facets]
    terms = [dict(Kind="facet", Facet=f, Level=profile[f]) for f in facets]
    for a, b in interaction_pairs:
        terms.append(dict(Kind="interaction", Facet=a, Level=profile[a], OtherFacet=b, OtherLevel=profile[b]))
        columns.append(k)
    state = output_qualification.run_qualification_state(result)
    # Conditional point probabilities do not claim SE accuracy. Numerical
    # uncertainty holds remain in the returned qualification state.
    hold = output_qualification.calibration_screening_block_reason(result)
    masked = set()
    sd_reason = mml_support.sd_hold(result)
    if sd_reason:
        hold = mml_support.MESSAGES[sd_reason]
    joint_interval_reason = None
    values = []
    if joint:
        record = entry["record"]
        cells = joint_interaction.read_joint_interaction(result, record)
        a, b = interaction_pairs[0]
        cell = cells.loc[cells.Kind.eq("cell") & cells.LevelA.eq(profile[a]) & cells.LevelB.eq(profile[b])].iloc[0]
        main = pd.DataFrame(record["main_effects_and_steps"])
        effects = main.loc[main.kind.eq("facet")].set_index(["facet", "level"])["Estimate"]
        ladder = main.loc[main.kind.eq("step") & main.level.eq(owner if step_facet else "shared")].sort_values("step")
        values = [*(effects.at[f, profile[f]] for f in facets), cell.Estimate, *ladder.Estimate]
        hold = "" if record["optimizer_success"] else "Joint optimizer termination unverified"
        joint_interval_reason = cell.Reason
    elif not hold:
        values, hold = _baseline_values(analysis, profile, step_facet, interaction_pairs, masked)

    if not hold:
        hold = numerical_qualification.prediction_hold(result, record if joint else None)

    first = int(result["prep"]["rating_min"])
    for step in range(1, n):
        terms.append(dict(Kind="step", Facet=step_facet, Level=owner, ToScore=first + step))
        columns.append(-(k >= step).astype(int))
    terms = pd.DataFrame(terms, columns=["Kind", "Facet", "Level", "OtherFacet", "OtherLevel", "ToScore"])
    terms["ToScore"] = terms["ToScore"].astype("Int64")
    terms.index.name = "Term"
    terms["Estimate"] = np.nan if hold else values
    categories = pd.DataFrame({"B": k}, index=pd.Index(first + k, name="Score"))
    A = pd.DataFrame(np.column_stack(columns), index=categories.index, columns=terms.index)
    categories["Probability"] = np.nan
    if not hold:
        logits = A @ terms["Estimate"] + k * float(theta)
        if not np.isfinite(logits).all():
            raise ValueError("Nonfinite category logits for the supplied ability and coefficients")
        categories["Probability"] = softmax(logits.to_numpy())
        if masked:
            categories["Logit"] = logits
            for i, pair in enumerate(profile.items()):
                if pair in masked:
                    terms.loc[i, "Estimate"] = np.nan

    if grades := (analysis.get("rating_scale") or {}).get("rating_levels"):
        categories["RawScore"] = grades
        categories["RawContribution"] = categories.RawScore * categories.Probability
    origins = {}
    for facet, spec in {"Person": cfg["theta_spec"], **cfg["facet_specs"]}.items():
        origins[facet] = spec.get("origin_constraint", "sum_to_zero" if spec["centered"] else "free")
    population = None
    if cfg["method"] == "MML":
        origins["Person"] = "normal_population"
        population = dict(mean=float(result["params"].get("population", [0.0])[0])
                          if cfg.get("population_formula") else 0.0,
                          sd=None if sd_reason else engine.get_population_prior_sd(cfg))
    settings = analysis["fit_settings"]
    return dict(A=A, categories=categories, terms=terms, theta=float(theta), analysis_id=analysis["analysis_id"],
                model=cfg["model"], method=cfg["method"], calibration="joint" if joint else "baseline",
                origins=origins, population=population, step_constraint="sum_to_zero_per_ladder",
                interaction_constraint="zero_row_and_column_sums" if interaction_pairs else None,
                anchors=deepcopy(settings.get("anchors", [])), group_anchors=deepcopy(settings.get("group_anchors", [])),
                baseline_state=state["state"], withheld_reason=hold, joint_interval_reason=joint_interval_reason)
