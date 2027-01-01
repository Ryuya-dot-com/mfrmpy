"""UI-independent calibration and the original basic desktop reports.

RSM/PCM with JMLE or fixed-SD MML; the basic native figures still serve RSM.
Supplementary calculations and project requests live in desktop_analysis.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import html
import importlib.metadata
import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from mfrmpy._core import engine, jmle_boundary, output_qualification, project, reporting_facts
from .measure_reporting import MeasureReport
from mfrmpy._core._resources import metric_note
from mfrmpy._core._selection import outside_rubric, rating_frame, warn_ignored_weight


def qualification_snapshot(result):
    state = output_qualification.run_qualification_state(result)
    return {
        "schema": output_qualification.OUTPUT_QUALIFICATION_SCHEMA_VERSION,
        "optimizer_terminated": state["converged"],
        "calibration_hold_reason": state["formal_hold_reason"],
        "calibration_hold_message": state["formal_hold_message"],
        "screening_block_reason": state["screening_block_reason"],
        "identifiability_state": state["identifiability_state"],
        "run_state": state["state"],
        "supports_formal_inference": False,
        "facet_equivalence": output_qualification.facet_equivalence_qualification().to_record(),
        "bias_cell": output_qualification.bias_cell_qualification().to_record(),
        "bias_pairwise": output_qualification.bias_pairwise_qualification().to_record(),
    }


def _source_versions():
    build_record = Path(__file__).with_name("desktop_build.json")
    if build_record.exists():
        source_hashes = json.loads(build_record.read_text(encoding="utf-8"))["source_sha256"]
    else:
        paths = sorted(Path(__file__).parent.glob("*.py"))
        source_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    return {
        "mfrmpy_version": project.current_package_version(),
        "app_version": engine.APP_VERSION,
        "source_sha256": source_hashes,
        "packages": {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scipy")},
    }


def normalize_anchor_records(records, *, person_col: str, facet_cols: list[str], observed_levels: dict[str, set[str]] | None = None) -> list[dict]:
    """Validate and canonicalize fixed-logit anchor dicts (`Facet`, `Level`, `Anchor`)."""
    if not records:
        return []
    if not isinstance(records, (list, tuple)):
        raise ValueError("Anchors must be provided as a list of {Facet, Level, Anchor} mappings")
    allowed = ["Person", *facet_cols]
    out, seen = [], set()
    for item in records:
        if not isinstance(item, dict) or set(item) - {"Facet", "Level", "Anchor"} or not {"Facet", "Level", "Anchor"}.issubset(item):
            raise ValueError("Each fixed anchor requires Facet, Level and Anchor")
        raw_facet, level, val = item["Facet"], item["Level"], item["Anchor"]
        if not isinstance(raw_facet, str) or not isinstance(level, str) or not raw_facet.strip() or not level.strip():
            raise ValueError("Anchor Facet and Level must be nonblank strings")
        facet = "Person" if raw_facet.strip() in {"Person", person_col} else raw_facet.strip()
        level = level.strip()
        if facet not in allowed:
            raise ValueError(f"Anchor facet {raw_facet!r} is not in the selected model facets")
        if observed_levels is not None and level not in observed_levels.get(facet, set()):
            raise ValueError(f"Anchor level {level!r} was not observed in facet {facet!r}")
        if isinstance(val, (bool, np.bool_)):
            raise ValueError("Anchor values must be finite numbers")
        try:
            fval = float(val)
        except (TypeError, ValueError) as exc:
            raise ValueError("Anchor values must be finite numbers") from exc
        if not np.isfinite(fval):
            raise ValueError("Anchor values must be finite numbers")
        if (facet, level) in seen:
            raise ValueError(f"Duplicate anchor specified for {facet}: {level}")
        seen.add((facet, level))
        out.append({"Facet": facet, "Level": level, "Anchor": fval})
    return sorted(out, key=lambda r: (allowed.index(r["Facet"]), r["Level"]))


def normalize_group_anchor_records(
    records,
    *,
    person_col: str,
    facet_cols: list[str],
    observed_levels: dict[str, set[str]] | None = None,
    fixed_pairs: set[tuple[str, str]] | None = None,
    fixed_records: list[dict] | None = None,
) -> list[dict]:
    """Validate and canonicalize group-mean anchor dicts (`Facet`, `Level`, `Group`, `GroupValue`)."""
    if not records:
        return []
    if not isinstance(records, (list, tuple)):
        raise ValueError("Group anchors must be provided as a list of {Facet, Level, Group, GroupValue} mappings")
    allowed = ["Person", *facet_cols]
    fixed_pairs = set(fixed_pairs or set())
    if fixed_records:
        fixed_pairs |= {(r["Facet"], r["Level"]) for r in fixed_records}
    out, seen, group_means = [], set(), {}
    for item in records:
        req = {"Facet", "Level", "Group", "GroupValue"}
        if not isinstance(item, dict) or set(item) - req or not req.issubset(item):
            raise ValueError("Each group anchor requires Facet, Level, Group and GroupValue")
        raw_facet, level, group, val = item["Facet"], item["Level"], item["Group"], item["GroupValue"]
        if (not isinstance(raw_facet, str) or not isinstance(level, str) or not isinstance(group, str)
                or not raw_facet.strip() or not level.strip() or not group.strip()):
            raise ValueError("Group-anchor Facet, Level and Group must be nonblank strings")
        facet = "Person" if raw_facet.strip() in {"Person", person_col} else raw_facet.strip()
        level, group = level.strip(), group.strip()
        if facet not in allowed:
            raise ValueError(f"Group-anchor facet {raw_facet!r} is not in the selected model facets")
        if observed_levels is not None and level not in observed_levels.get(facet, set()):
            raise ValueError(f"Group-anchor level {level!r} was not observed in facet {facet!r}")
        if (facet, level) in fixed_pairs:
            raise ValueError(f"{facet}: {level} cannot have both a fixed anchor and a group anchor")
        if (facet, level) in seen:
            raise ValueError(f"Duplicate group anchor specified for {facet}: {level}")
        if isinstance(val, (bool, np.bool_)):
            raise ValueError("Group-anchor values must be finite numbers")
        try:
            fval = float(val)
        except (TypeError, ValueError) as exc:
            raise ValueError("Group-anchor values must be finite numbers") from exc
        if not np.isfinite(fval):
            raise ValueError("Group-anchor values must be finite numbers")
        prev = group_means.get((facet, group))
        if prev is not None and abs(prev - fval) > 1e-12:
            raise ValueError(f"Group {group!r} in facet {facet!r} has conflicting GroupValue numbers ({prev:g} vs {fval:g})")
        group_means[(facet, group)] = fval
        seen.add((facet, level))
        out.append({"Facet": facet, "Level": level, "Group": group, "GroupValue": fval})
    counts_by_group = {}
    for row in out:
        key = (row["Facet"], row["Group"])
        counts_by_group[key] = counts_by_group.get(key, 0) + 1
    for (facet, group), cnt in counts_by_group.items():
        if cnt < 2:
            raise ValueError(f"Group anchor {group!r} in facet {facet!r} needs at least 2 levels (use a fixed anchor for 1 level)")
    return sorted(out, key=lambda r: (allowed.index(r["Facet"]), r["Group"], r["Level"]))


def normalize_scale_orientation(
    noncenter_facet="Person",
    positive_facets=None,
    *,
    person_col: str,
    facet_cols: list[str],
) -> tuple[str, list[str]]:
    """Validate and canonicalize `noncenter_facet` and `positive_facets` against model facets."""
    allowed = ["Person", *facet_cols]
    if noncenter_facet is None:
        norm_nc = "Person"
    else:
        if not isinstance(noncenter_facet, str) or not noncenter_facet.strip():
            raise ValueError("noncenter_facet must be 'Person' or a selected facet column name")
        raw_nc = noncenter_facet.strip()
        norm_nc = "Person" if raw_nc in {"Person", person_col} else raw_nc
        if norm_nc not in allowed:
            raise ValueError(f"noncenter_facet {noncenter_facet!r} is not in the selected model facets")

    if positive_facets is None:
        return norm_nc, []
    if isinstance(positive_facets, (str, bytes)) or not isinstance(positive_facets, (list, tuple, set, frozenset)):
        raise ValueError("positive_facets must be a list or tuple of selected facet names")
    pos_set: set[str] = set()
    for item in positive_facets:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("Each positive_facets entry must be a nonblank facet name")
        raw_f = item.strip()
        mapped = "Person" if raw_f in {"Person", person_col} else raw_f
        if mapped not in allowed:
            raise ValueError(f"positive_facets entry {item!r} is not in the selected model facets")
        if mapped != "Person":
            pos_set.add(mapped)
    return norm_nc, [f for f in facet_cols if f in pos_set]


INTERACTION_METHOD_NOTE = (
    "Interaction terms in design or facet_interactions are JMLE-only. "
    "For MML, specify only main effects and use joint_settings for a separate "
    "interaction fit with unit weights and a fixed N(0, 1) population."
)


def normalize_facet_interactions(pairs, *, facet_cols: list[str]) -> list[list[str]]:
    """Validate and canonicalize in-model two-way facet interaction pairs."""
    if pairs is None:
        return []
    if isinstance(pairs, (str, bytes)) or not isinstance(pairs, (list, tuple)):
        raise ValueError("facet_interactions must be a list of (facet_a, facet_b) pairs")
    out, seen = [], set()
    for pair in pairs:
        if isinstance(pair, (str, bytes)) or not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("Each facet interaction must be a pair of two facet names")
        facet_a, facet_b = pair
        if (not isinstance(facet_a, str) or not isinstance(facet_b, str)
                or not facet_a.strip() or not facet_b.strip()):
            raise ValueError("Each facet interaction must name two nonblank facets")
        facet_a, facet_b = facet_a.strip(), facet_b.strip()
        for facet in (facet_a, facet_b):
            if facet not in facet_cols:
                raise ValueError(f"Interaction facet {facet!r} is not in the selected model facets")
        if facet_a == facet_b:
            raise ValueError("A facet interaction needs two distinct facets")
        marker = frozenset((facet_a, facet_b))
        if marker in seen:
            raise ValueError(f"Interaction {facet_a!r}:{facet_b!r} duplicates an earlier interaction")
        seen.add(marker)
        if facet_cols.index(facet_a) > facet_cols.index(facet_b):
            facet_a, facet_b = facet_b, facet_a
        out.append([facet_a, facet_b])
    keys = [engine.interaction_pair_key(*pair) for pair in out]
    if set(keys).intersection(facet_cols) or len(set(keys)) != len(keys):
        raise ValueError("Interaction names overlap with a facet or another interaction. Rename facets containing ':'.")
    return out


def normalize_dummy_facets(facets, *, facet_cols: list[str]) -> list[str]:
    """Validate facets whose main effect is fixed at zero, in facet order."""
    if facets is None:
        return []
    if isinstance(facets, (str, bytes)) or not isinstance(facets, (list, tuple, set, frozenset)):
        raise ValueError("dummy_facets must be a list of selected facet names")
    seen = set()
    for item in facets:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("Each dummy_facets entry must be a nonblank facet name")
        name = item.strip()
        if name not in facet_cols:
            raise ValueError(f"dummy_facets entry {item!r} is not in the selected model facets")
        if name in seen:
            raise ValueError(f"dummy_facets entry {item!r} is duplicated")
        seen.add(name)
    return [facet for facet in facet_cols if facet in seen]


def standard_outputs(settings):
    outputs = ("measures", "agreement", "scorefile")
    return outputs + ("pca",) if settings.get("compute_pca") else outputs


# Computation, pending-table warnings and selection use one inventory.
DIAGNOSTIC_TABLES = {
    "measures": {"measures", "fair_average", "reliability", "person_scores"},
    "agreement": {"agreement_summary", "pairwise_agreement"},
    "pca": {"pca"},
}
_TABLE_OUTPUT = {kind: output for output, kinds in DIAGNOSTIC_TABLES.items() for kind in kinds}


def _output_names(outputs):
    names = [outputs] if isinstance(outputs, str) else list(outputs)
    for i, name in enumerate(names):
        if not isinstance(name, str) or (name not in _TABLE_OUTPUT and name not in {"agreement", "scorefile"}):
            raise ValueError(f"Unknown output {name!r}. Use 'measures', 'agreement', 'scorefile' or 'pca'.")
        names[i] = _TABLE_OUTPUT.get(name, name)
    return names


def _finish_analysis(result, data, settings, progress, *, outputs=None, rating_scale=None, selection=None, origin=None):
    compute_pca = bool(settings.get("compute_pca", False))
    umean = float(settings.get("umean", 0.0))
    uscale = float(settings.get("uscale", 1.0))
    has_rescaling = (umean, uscale) != (0.0, 1.0)
    has_scale_override = (
        settings.get("noncenter_facet", "Person") != "Person"
        or bool(settings.get("positive_facets"))
    )
    has_anchors = bool(settings.get("anchors") or settings.get("group_anchors"))
    has_interactions = bool(settings.get("facet_interactions"))
    has_dummy_facets = bool(settings.get("dummy_facets"))
    analysis = {
        "kind": ("basic-rsm-jmle-v1"
                 if settings["model"] == "RSM" and settings["method"] == "JMLE"
                 and not has_anchors and not compute_pca and not has_rescaling and not has_scale_override
                 and not has_interactions and not has_dummy_facets and "facets_xtreme" not in settings
                 else "mfrm-analysis-v2"),
        "analysis_id": engine.build_result_analysis_identity(result).analysis_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": _source_versions(),
        "input_data": data,
        "fit_settings": dict(settings),
        "result": result,
        "qualification_at_save": qualification_snapshot(result),
        "scope": {"includes_input": True, "optimizer_checkpoint": False,
                  "pca": compute_pca, "marginal_fit": False, "bias_refits": False},
    }
    if origin is not None:
        analysis["mml_origin_request"] = origin
    if rating_scale or selection is not None:
        analysis.update(rating_scale=rating_scale, rating_selection=selection)
    if outputs is not None:
        analysis["kind"] = "mfrm-analysis-v3"
        analysis["computed_outputs"] = []
        analysis["scope"]["pca"] = False
    analysis["content_fingerprint"] = project.content_fingerprint(analysis)
    requested = outputs if outputs is not None else standard_outputs(settings)
    return complete_analysis(analysis, outputs=requested, progress=progress,
                             _computed_fingerprint=analysis["content_fingerprint"])


def complete_analysis(analysis, *, outputs=("measures", "agreement", "scorefile"), progress=None,
                      _computed_fingerprint=None):
    """Add selected outputs without refitting or changing the source archive.

    Work on a new envelope so a failed diagnostic leaves the fitted source
    available for saving and retry. Large retained input arrays are shared.
    """
    project.validate_analysis(analysis, _computed_fingerprint=_computed_fingerprint)
    project.require_reportable_input(analysis)
    if "result" not in analysis:
        raise ValueError("Diagnostics require an MFRM fit")
    outputs = _output_names(outputs)
    done = set(analysis.get("computed_outputs", ()))
    if "computed_outputs" not in analysis and "diagnostics" in analysis:
        done = {"measures", "agreement", "scorefile"}
        if analysis["diagnostics"].get("pca_enabled"):
            done.add("pca")
    needed = set(outputs) - done
    if not needed:
        return analysis
    progress = progress or (lambda phase: None)
    out = dict(analysis, result=dict(analysis["result"]), scope=dict(analysis["scope"]))
    if out["result"]["config"].get("method") == "MML":
        from . import numerical_qualification
        if numerical_qualification.retained_record(out["result"]) is None:
            progress("numerical_review")
            out["result"]["numerical_review"] = numerical_qualification.compute(out["result"])
    diagnostics = dict(analysis.get("diagnostics", {}))
    obs = diagnostics.get("obs")
    # Reuse probabilities within this operation, but do not retain an N x K
    # cache in the archive when no scorefile was requested.
    probs = (engine.compute_prob_matrix(out["result"])
             if obs is None or needed & {"agreement", "scorefile"} else None)
    if obs is None:
        obs = engine.compute_obs_table(out["result"], probs=probs)
    if needed & {"measures", "agreement", "pca"}:
        progress("diagnostics")
        calculated = engine.mfrm_diagnostics(
            out["result"], compute_pca="pca" in needed, compute_measures="measures" in needed,
            compute_agreement="agreement" in needed, obs_df=obs, probs=probs,
        )
        steps = calculated.pop("step_uncertainty", None)
        if isinstance(steps, pd.DataFrame):
            out["result"]["steps"] = steps
        # Unrequested sections must not erase previously computed diagnostics.
        for name, value in calculated.items():
            if name not in diagnostics or not (
                (name in engine.MEASURE_DIAGNOSTIC_KEYS and "measures" not in needed)
                or (name in {"krippendorff_alpha", "interrater_agreement"} and "agreement" not in needed)
                or (name.startswith("pca") and "pca" not in needed)
            ):
                diagnostics[name] = value
    else:
        diagnostics["obs"] = obs
    out["diagnostics"] = diagnostics
    if "measures" in needed:
        progress("tables")
        out["report_tables"] = engine.calc_facets_report_tbls(
            out["result"], diagnostics, umean=float(analysis["fit_settings"].get("umean", 0.)),
            uscale=float(analysis["fit_settings"].get("uscale", 1.)),
            rating_levels=(analysis.get("rating_scale") or {}).get("rating_levels"))
    if "scorefile" in needed:
        progress("scorefile")
        out["scorefile"] = engine.compute_scorefile(out["result"], obs=obs, probs=probs)
    if "pca" in needed:
        out["scope"]["pca"] = True
        out["fit_settings"] = dict(out["fit_settings"], compute_pca=True)
        if out["kind"] == "basic-rsm-jmle-v1":
            out["kind"] = "mfrm-analysis-v2"
    if "computed_outputs" in analysis:
        out["computed_outputs"] = sorted(done | needed)
        out["output_source"] = _source_versions()
    out["qualification_at_save"] = qualification_snapshot(out["result"])
    out["content_fingerprint"] = project.content_fingerprint(out)
    project.validate_analysis(out)
    return out


def _is_int(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def require_fixed_population(sd, *, estimate_sd, estimate_mean):
    if sd != 1. or estimate_sd or estimate_mean:
        raise ValueError("Joint interactions require a fixed N(0,1) population")


def _check_model_steps(model, step_facet, facet_cols):
    if model not in {"RSM", "PCM"}:
        raise ValueError(f"Unknown model {model!r}. Use 'RSM' or 'PCM'.")
    if model == "PCM" and step_facet not in facet_cols:
        raise ValueError("PCM requires an explicitly selected step facet")
    if model == "RSM" and step_facet is not None:
        raise ValueError("RSM uses common steps; do not select a PCM step facet")


_DEFAULT_TOLERANCE = object()


@jmle_boundary.reuse_calibration_rank
def run_basic_analysis(data, *, person_col, facet_cols, score_col, rating_min, rating_max,
                       maxit=400, reltol=_DEFAULT_TOLERANCE, model="RSM", method="JMLE", step_facet=None, facets_xtreme=None,
                       quad_points=None, population_prior_sd=1.0, keep_original=True,
                       estimate_population_sd=False, mml_engine=None, population_mean="auto",
                       population_sd="fixed", mml_engine_defaulted=None, quad_points_defaulted=None,
                       noncenter_facet=None, positive_facets=None,
                       anchors=None, group_anchors=None, design=None,
                       facet_interactions=None, dummy_facets=None,
                       compute_pca=False, umean=0.0, uscale=1.0, progress=None, outputs=None,
                       _joint_requested=False, _rating_scale=None, _selection=None):
    """Fit and retain qualified tables. Failure/unknown termination stays so.

    Progress identifies phases, not a fabricated percentage. A desktop worker
    owns cancellation; the estimator is never run in the Tk event loop.

    ``mml_engine_defaulted`` and ``quad_points_defaulted`` are recorded
    provenance, not request settings: they are accepted so stored
    fit_settings can be replayed into this function, and their values are
    always recomputed from the request itself. For an estimated population
    SD, an unspecified engine defaults to Hybrid and unspecified quadrature
    to GH61; the stored settings then carry the corresponding flag set to
    True. Explicit engine/quadrature choices are always honored.
    """
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("A nonempty long-form ratings table is required")
    if outputs is not None:
        outputs = _output_names(outputs)
    facet_cols = list(facet_cols)
    columns = [person_col, *facet_cols, score_col]
    if not facet_cols or len(set(columns)) != len(columns) or not data.columns.is_unique:
        raise ValueError("Select distinct person, facet and score columns")
    if any(column not in data for column in columns):
        raise ValueError("A selected column is missing from the input")
    if not _is_int(rating_min) or not _is_int(rating_max) or int(rating_min) >= int(rating_max):
        raise ValueError("Specify integer minimum/maximum scores with minimum < maximum")
    rating_min, rating_max = int(rating_min), int(rating_max)
    default_tolerance = reltol is _DEFAULT_TOLERANCE
    if default_tolerance:
        reltol = 1e-6
    if not _is_int(maxit) or int(maxit) < 1 or isinstance(reltol, (bool, np.bool_)) or not np.isfinite(reltol) or float(reltol) <= 0:
        raise ValueError("Invalid iteration limit or stopping tolerance")
    maxit, reltol = int(maxit), float(reltol)
    _check_model_steps(model, step_facet, facet_cols)
    if method not in {"JMLE", "MML"}:
        raise ValueError(f"Unknown method {method!r}. Use 'JMLE', 'MML' or 'FACETS'.")
    if not isinstance(keep_original, (bool, np.bool_)) or not bool(keep_original):
        raise ValueError("Requests retain original scores")
    if not isinstance(estimate_population_sd, (bool, np.bool_)) or bool(estimate_population_sd):
        raise ValueError("estimate_population_sd is not a request setting; use population_sd='estimate' to estimate the population SD")
    if mml_engine not in (None, "EM", "Direct", "Hybrid") or population_mean not in ("auto", "fixed_zero", "estimate"):
        raise ValueError("Choose mml_engine EM/Direct/Hybrid and population_mean auto/fixed_zero/estimate")
    if population_sd not in ("fixed", "estimate"):
        raise ValueError("Choose population_sd fixed/estimate")
    for provenance in (mml_engine_defaulted, quad_points_defaulted):
        if provenance is not None and not isinstance(provenance, (bool, np.bool_)):
            raise ValueError("mml_engine_defaulted and quad_points_defaulted are recorded provenance flags")
    engine_specified = mml_engine is not None
    quad_specified = quad_points is not None
    if method != "MML" and (mml_engine is not None or population_mean != "auto" or population_sd != "fixed"):
        raise ValueError("Population and MML engine options require method='MML'")
    keep_original = True
    if isinstance(population_prior_sd, (bool, np.bool_)) or not np.isfinite(population_prior_sd) or float(population_prior_sd) <= 0:
        raise ValueError("MML requires at least three quadrature points and a positive finite fixed SD")
    quad_defaulted = False
    adaptive = isinstance(quad_points, str) and quad_points == "adaptive"
    auto = adaptive or (isinstance(quad_points, str) and quad_points == "auto")
    if method == "JMLE":
        if (quad_points is not None and (not _is_int(quad_points) or int(quad_points) != 15)) or float(population_prior_sd) != 1.0:
            raise ValueError("Population SD and quadrature settings apply only to MML")
        quad_points = 15
    else:
        # An estimated SD defaults to GH61: the global grid theta = sigma*z_k
        # resolves each person's posterior with too few nodes at GH31 when
        # sigma is large, displacing the optimum in the log-SD coordinate
        # beyond the retained review limits (ROADMAP 0.3.0整備4). An explicit
        # quad_points is always honored, whatever the SD mode.
        quad_defaulted = not quad_specified and population_sd == "estimate"
        resolved_qp = (61 if population_sd == "estimate" else 31) if quad_points is None or auto else quad_points
        if not _is_int(resolved_qp) or int(resolved_qp) < 3:
            raise ValueError("MML requires at least three quadrature points and a positive finite fixed SD")
        quad_points = 15 if adaptive else int(resolved_qp)
    norm_noncenter, norm_positive = normalize_scale_orientation(
        noncenter_facet=noncenter_facet,
        positive_facets=positive_facets,
        person_col=person_col,
        facet_cols=facet_cols,
    )
    if not isinstance(compute_pca, (bool, np.bool_)):
        raise ValueError("Residual PCA option must be True or False")
    compute_pca = bool(compute_pca)
    if isinstance(umean, (bool, np.bool_)) or isinstance(uscale, (bool, np.bool_)):
        raise ValueError("Scale origin (umean) and multiplier (uscale) must be finite numbers with uscale > 0")
    try:
        f_umean = float(umean)
        f_uscale = float(uscale)
    except (TypeError, ValueError) as exc:
        raise ValueError("Scale origin (umean) and multiplier (uscale) must be finite numbers with uscale > 0") from exc
    if not np.isfinite(f_umean) or not np.isfinite(f_uscale) or f_uscale <= 0:
        raise ValueError("Scale origin (umean) and multiplier (uscale) must be finite numbers with uscale > 0")
    if f_umean == 0.0:
        f_umean = 0.0

    # Progress callbacks may edit the caller's frame between fit and review.
    original = data.copy(deep=True)
    data = rating_frame(original, score_col, [person_col, *facet_cols])
    warn_ignored_weight(data, person_col, facet_cols, score_col)
    audit_rows = engine.build_response_data_audit(data, person_col=person_col, facet_cols=facet_cols, score_col=score_col)
    engine.validate_rating_scores(audit_rows["rows"])
    retained = data.loc[audit_rows["rows"]["IncludedInLikelihood"].to_numpy(dtype=bool)]
    if outside_rubric(retained[score_col], (rating_min, rating_max)):
        raise ValueError("Observed score categories fall outside the supplied rating range. Check rating_min/rating_max.")
    observed_levels = {
        "Person": set(retained[person_col].dropna().astype(str).str.strip()) if not retained.empty else set(),
        **{
            f: set(retained[f].dropna().astype(str).str.strip()) if not retained.empty else set()
            for f in facet_cols
        },
    }
    norm_anchors = normalize_anchor_records(
        anchors, person_col=person_col, facet_cols=facet_cols, observed_levels=observed_levels
    )
    norm_groups = normalize_group_anchor_records(
        group_anchors,
        person_col=person_col,
        facet_cols=facet_cols,
        observed_levels=observed_levels,
        fixed_pairs={(r["Facet"], r["Level"]) for r in norm_anchors},
    )
    norm_interactions = normalize_facet_interactions(
        facet_interactions, facet_cols=facet_cols
    )
    norm_dummy = normalize_dummy_facets(dummy_facets, facet_cols=facet_cols)
    anchored_facets = {r["Facet"] for r in [*norm_anchors, *norm_groups]} - {"Person"}
    for facet in norm_dummy:
        if facet in anchored_facets:
            raise ValueError(
                f"Facet {facet!r} cannot be both a dummy facet (main effect "
                "fixed at zero) and anchored; remove one of the two"
            )

    mean_mode = population_mean
    engine_defaulted = False
    if method == "MML":
        if norm_interactions:
            raise ValueError(INTERACTION_METHOD_NOTE)
        # Fixing both the latent origin and every facet mean would remove
        # the common item location. Retain explicitly specified constraints.
        if (noncenter_facet is None and mean_mode == "auto" and not anchored_facets
                and not norm_dummy and not _joint_requested):
            norm_noncenter = facet_cols[0]
            if default_tolerance:
                # EM moves slowly along the newly free common location.
                reltol = 1e-11
        if mean_mode == "auto":
            mean_mode = "estimate" if anchored_facets else "fixed_zero"
        if anchored_facets and not norm_dummy and not _joint_requested:
            if default_tolerance:
                reltol = 1e-11
            if not quad_specified:
                auto = True
            if adaptive:
                raise ValueError("Adaptive quadrature requires unanchored MML. Use quad_points='auto' with anchors.")
        if auto and (norm_dummy or _joint_requested or (mean_mode != "fixed_zero" and not anchored_facets)):
            raise ValueError("Automatic quadrature requires additive MML with a fixed or anchored origin")
        if adaptive and mml_engine not in (None, "Direct"):
            raise ValueError("Adaptive quadrature requires mml_engine='Direct'")
        if _joint_requested:
            require_fixed_population(population_prior_sd, estimate_sd=population_sd == "estimate",
                                     estimate_mean=mean_mode == "estimate")
        if mean_mode == "estimate":
            if norm_noncenter == "Person" and len(anchored_facets) == 1:
                norm_noncenter = next(iter(anchored_facets))
            if norm_noncenter not in anchored_facets:
                raise ValueError("Estimating the population mean requires an anchored noncenter_facet to fix the origin")
            if mml_engine == "EM":
                raise ValueError("An estimated population mean requires mml_engine='Direct' or 'Hybrid'")
        if not engine_specified:
            if auto:
                mml_engine = "Direct"
            elif population_sd == "estimate":
                # The EM stopping rule does not reach the retained review's
                # stationarity limits on the log-SD coordinate; Hybrid's
                # Direct polish does (ROADMAP 0.3.0整備4). An explicit
                # engine choice is always honored.
                mml_engine = "Hybrid"
                engine_defaulted = True
            elif mean_mode == "estimate":
                mml_engine = "Direct"
            else:
                mml_engine = "EM"

    settings = dict(person_col=person_col, facet_cols=facet_cols, score_col=score_col,
                    rating_min=rating_min, rating_max=rating_max, maxit=maxit, reltol=reltol,
                    model=model, method=method, keep_original=True)
    if model == "PCM":
        settings["step_facet"] = step_facet
    if method == "MML":
        settings.update(quad_points=quad_points, population_prior_sd=float(population_prior_sd),
                        estimate_population_sd=(population_sd == "estimate"), population_sd=population_sd,
                        mml_engine=mml_engine, population_mean=mean_mode)
        if adaptive:
            settings["adaptive_quadrature"] = True
        if engine_defaulted:
            settings["mml_engine_defaulted"] = True
        if quad_defaulted:
            settings["quad_points_defaulted"] = True
    if norm_noncenter != "Person":
        settings["noncenter_facet"] = norm_noncenter
    if norm_positive:
        settings["positive_facets"] = norm_positive
    if norm_anchors:
        settings["anchors"] = norm_anchors
    if norm_groups:
        settings["group_anchors"] = norm_groups
    if design is not None:
        if not isinstance(design, dict) or not isinstance(design.get("source"), str):
            raise ValueError("design must be a resolved design record from analyze() or fit()")
        settings["design"] = design["source"]
        settings["design_terms"] = dict(
            facets=list(design.get("facets") or []),
            interactions=[list(pair) for pair in design.get("interactions") or []],
            dummy_facets=list(design.get("dummy_facets") or []),
        )
    if norm_interactions:
        settings["facet_interactions"] = norm_interactions
    if norm_dummy:
        settings["dummy_facets"] = norm_dummy
    if compute_pca:
        settings["compute_pca"] = True
    if (f_umean, f_uscale) != (0.0, 1.0):
        settings["umean"] = f_umean
        settings["uscale"] = f_uscale

    if facets_xtreme is not None:
        from . import facets_scoring
        facets_xtreme = facets_scoring.validate(settings, facets_xtreme)

    estimate_kwargs = {
        k: v for k, v in settings.items()
        if k not in {"anchors", "group_anchors", "compute_pca", "umean", "uscale", "population_mean", "population_sd", "design", "design_terms", "mml_engine_defaulted", "quad_points_defaulted"}
    }
    if method == "MML" and mean_mode == "estimate":
        estimate_kwargs["population_formula"] = "~ 1"
    if norm_anchors:
        estimate_kwargs["anchor_df"] = pd.DataFrame(norm_anchors)
    if norm_groups:
        estimate_kwargs["group_anchor_df"] = pd.DataFrame(norm_groups)

    progress = progress or (lambda phase: None)
    if auto:
        from . import numerical_qualification
        result = numerical_qualification.fit_auto(data, estimate_kwargs, progress)
        settings["quad_points"] = result["config"]["quad_points"]
    else:
        progress("estimating")
        result = engine.mfrm_estimate(data=data, **estimate_kwargs)
    if method == "JMLE":
        result["identifiability"]["calibration_rank"] = jmle_boundary.retained_calibration_rank(result)
    if facets_xtreme is not None:
        settings["facets_xtreme"] = result["config"]["facets_xtreme"] = facets_xtreme
        result["facets_scores"] = facets_scoring.score(result, qualification_snapshot(result))
    return _finish_analysis(result, original, settings, progress, outputs=outputs,
                            rating_scale=_rating_scale, selection=_selection,
                            origin=(dict(facet=noncenter_facet, mean=population_mean)
                                    if method == "MML" else None))


def current_tables(analysis, *, extended: bool = False, include=None, _validated=False, _measures=None):
    """Reapply current display qualification without refitting or rewriting provenance."""
    if not _validated:
        project.validate_analysis(analysis)
    result = analysis["result"]
    project.require_reportable_input(analysis)
    include = include or (lambda title: True)
    facts = (reporting_facts.observed_report_tables(result)
             if any(include(t) for t in ("Analysis Design and Retained Ratings", "Observed Category Use")) else [])
    tables = [(title, table, note) for title, table, note in facts if include(title)]
    if "facets_scores" in result:
        from . import facets_scoring
        if include(facets_scoring.TITLE):
            tables.append(facets_scoring.table(result, qualification_snapshot(result)))
    if include("MML Quadrature Review") and (result.get("numerical_review") or {}).get("attempts"):
        from . import numerical_qualification
        record = numerical_qualification.retained_record(result)
        if record:
            history = pd.DataFrame(record["attempts"])
            note = ("Automatic fitting retained the last row. Each comparison uses the same fitted "
                    "parameters. Numerical stability does not establish identification or interval coverage.")
            if "anchor_prediction" in record:
                note += " For anchored fits, acceptance covers conditional predictions only."
            if output_qualification.estimated_sd_at_bound(result["config"]):
                history["CurrentHoldReason"] = ""
                history.loc[history.index[-1], "CurrentHoldReason"] = output_qualification.MML_SD_BOUND_HOLD_REASON
                note += (" Passed and Action describe the original fit. The estimated population SD reached "
                         "a bound, so uncertainty is withheld.")
            tables.append(("MML Quadrature Review", history, note))
    if not include("Measures and Fit") or "measures" not in analysis.get("diagnostics", {}):
        return tables
    if "computed_outputs" in analysis and "measures" not in analysis["computed_outputs"]:
        return tables
    fit_note = metric_note("fit")
    report = _measures or MeasureReport(result, analysis["diagnostics"])
    measures, note = reporting_facts.measure_table(report, fit_note=fit_note, extended=extended)
    note = note.replace("Method details and source values: measures CSV.",
                        "Method details and source values are retained in this project.")
    tables.insert(1, ("Measures and Fit", measures, note))
    return tables


def category_figure(analysis):
    """Representative RSM probability curves at the net predictor, not raw scores."""
    from mfrmpy._core.visual_maps import category_probability_figure

    result = analysis["result"]
    if result["config"]["model"] != "RSM":
        raise ValueError("PCM category curves require a selected step-facet level")
    steps = np.asarray(result["params"]["steps"], dtype=float)
    if not np.isfinite(steps).all():
        raise ValueError("Category curves require finite step estimates")
    return category_probability_figure(result, steps, title="Rating scale · category probabilities", figsize=(7, 4))


def basic_figure(analysis, kind, *, facet=None, statistic="Infit"):
    from mfrmpy._core.visual_maps import wright_figure, pathway_figure
    if kind == "wright":
        return wright_figure(analysis["result"], analysis=analysis)
    if kind == "pathway":
        return pathway_figure(analysis["result"], analysis["diagnostics"], facet=facet, statistic=statistic)
    if kind == "category":
        return category_figure(analysis)
    raise ValueError(f"Unknown figure: {kind}")


def figure_bytes(analysis, kind, *, facet=None, statistic="Infit", format="svg", figure=None):
    """Export the displayed coordinates, without estimation or diagnostics."""
    from matplotlib import rc_context
    if format not in {"png", "svg", "pdf"}:
        raise ValueError("Choose PNG, SVG or PDF")
    figure = figure if figure is not None else basic_figure(analysis, kind, facet=facet, statistic=statistic)
    output = io.BytesIO()
    from .figure_presentation import caption_text
    caption = caption_text(getattr(figure, "_mfrm_caption", {}), analysis["analysis_id"])
    metadata = {"svg": {"Date": None, "Description": caption},
                "pdf": {"CreationDate": None, "Subject": caption}}
    with rc_context({"svg.hashsalt": analysis["analysis_id"] + kind, "pdf.fonttype": 42}):
        figure.savefig(output, format=format, dpi=300, metadata=metadata.get(format))
    content = output.getvalue()
    if format == "svg":
        # Fixed ids such as axes_1 also collide when three inline SVGs share a page.
        svg = content.decode("utf-8")
        ids = re.findall(r'\bid="([^"]+)"', svg)
        for old in sorted(set(ids), key=len, reverse=True):
            new = kind + "_" + old
            svg = svg.replace(f'id="{old}"', f'id="{new}"')
            svg = svg.replace(f'href="#{old}"', f'href="#{new}"')
            svg = svg.replace(f'url(#{old})', f'url(#{new})')
        content = svg.encode("utf-8")
    return content


def basic_report_html(analysis, *, pathway_statistic="Infit", pathway_facet=None):
    """Standalone HTML with qualified shared tables and three offline SVGs."""
    if analysis["kind"] != "basic-rsm-jmle-v1":
        raise ValueError("The basic HTML report supports the original RSM/JMLE workflow only")
    tables = current_tables(analysis)
    result = analysis["result"]
    current = qualification_snapshot(result)
    original = analysis["qualification_at_save"]
    escape = html.escape
    paragraphs = ["RSM / JMLE. Input data are retained in the project file.",
                  "Residual PCA, marginal diagnostics and bias refits were not run in this workflow.",
                  reporting_facts.optimizer_termination_text(result),
                  reporting_facts.recorded_method_details(result),
                  current["calibration_hold_message"],
                  "Automatic facet equivalence conclusions remain withheld."]
    if current != original:
        paragraphs.append("The conditions for interpreting this result have changed since it was saved. "
                          "The current report uses the updated conditions; the original record is retained in the project file.")
    parts = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>MFRM basic analysis</title>',
             '<style>body{font:16px sans-serif;margin:2em;max-width:1200px}table{border-collapse:collapse;font-size:12px}',
             'th,td{padding:.4em;border-bottom:1px solid #bbb}section{overflow-x:auto}svg{max-width:100%;height:auto}</style>',
             '<h1>MFRM basic analysis</h1>', '<p>Analysis ID: ' + escape(analysis["analysis_id"]) + '</p>']
    parts.extend('<p>' + escape(text) + '</p>' for text in paragraphs if text)
    parts.append('<h2>Estimation summary</h2>' + engine.qualified_estimation_summary(result).to_html(index=False, escape=True))
    for title, table, note in tables:
        parts.extend(['<h2>' + escape(title) + '</h2><section>', table.to_html(index=False, escape=True),
                      '</section><p>' + escape(note) + '</p>'])
    from mfrmpy._core.visual_maps import MAP_GUIDES_EN as MAP_GUIDES
    from mfrmpy._core.desktop_guidance import WEB_APP_URL
    for kind, (title, guide) in MAP_GUIDES.items():
        options = {"statistic": pathway_statistic, "facet": pathway_facet} if kind == "pathway" else {}
        svg = figure_bytes(analysis, kind, **options).decode("utf-8")
        parts.extend(['<h2>' + escape(title) + '</h2>', '<p>' + escape(guide) + '</p>', svg[svg.index('<svg'):]])
    parts.append('<p><a href="' + escape(WEB_APP_URL, quote=True) + '">Web application theory and help</a>: '
                 'Select Help or Tutorial. The link contains no input data or results.</p>')
    parts.append('<p>These curves describe the fitted rating scale, conditional on its assumptions; '
                 'they do not certify model fit or uncertainty coverage.</p></html>')
    return '\n'.join(parts)
