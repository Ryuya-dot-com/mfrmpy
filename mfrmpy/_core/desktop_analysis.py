"""Desktop calculation requests and retained results, independent of either UI."""
from copy import deepcopy
from datetime import datetime, timezone
from decimal import Decimal
import warnings

import numpy as np
import pandas as pd
from scipy.linalg import cho_solve
from scipy.stats import norm

from mfrmpy._core import basic_analysis as basic, bias_analysis as bias, engine, output_qualification, reporting_facts
from mfrmpy._core import generalizability as gd, gd_intervals, multivariate_gd, unbalanced_gd, project, structural_intervals as intervals, joint_interaction as joint
from mfrmpy._core import anchor_sensitivity, contrast_intervals, design_formula, interval_precision, jmle_boundary, rater_dff
from mfrmpy._core._resources import metric_note
from mfrmpy._core._selection import (
    WEIGHT_NOTE, WEIGHT_NOTE_JA, column_issue, ignored_weight, names, outside_rubric, rating_frame,
)


IN_MODEL_INTERACTIONS = "In-model Interaction Estimates"
IN_MODEL_INTERACTION_SUPPORT = "In-model Interaction Support"


def _bias_pair(settings):
    return frozenset((settings.get("facet_a"), settings.get("facet_b")))


def _bias_requests(requests, facets):
    out, seen = [], set()
    for request in requests or []:
        if not isinstance(request, dict) or set(request) - {"facet_a", "facet_b", "max_abs", "omit_extreme"}:
            raise ValueError("Unknown bias request fields")
        a, b = request.get("facet_a"), request.get("facet_b")
        if a not in facets or b not in facets or a == b or _bias_pair(request) in seen:
            raise ValueError("Select each distinct fitted bias facet pair once")
        bound, omit = request.get("max_abs", 10.), request.get("omit_extreme", True)
        if isinstance(bound, (bool, np.bool_)) or not np.isfinite(bound) or bound <= 0 or not isinstance(omit, (bool, np.bool_)):
            raise ValueError("Bias search bound must be positive and extreme-level handling explicit")
        seen.add(_bias_pair(request))
        out.append(dict(facet_a=a, facet_b=b, max_abs=float(bound), omit_extreme=bool(omit)))
    return out


def _interval_requests(requests, facets, method):
    normalized = [contrast_intervals.normalize(request, facets, method) for request in requests or []]
    if any(not .5 < (1 + request["level"]) / 2 < 1 for request in normalized):
        raise ValueError("Interval level is too close to zero or one for a finite two-sided quantile")
    return normalized


_RESERVED_GD_NAMES = gd._RESERVED_GD_NAMES
_validate_fixed_condition = gd.validate_fixed_condition
prepare_gd_input_data = gd.prepare_gd_input_data


def _gd_facet_plan_aliases(facet: str) -> tuple[str, ...]:
    if not isinstance(facet, str) or not facet:
        return ()
    plurals: list[str] = [f"{facet}s"]
    low = facet.lower()
    if low == "criterion":
        plurals.append("Criteria" if facet[0].isupper() else "criteria")
        if "Criteria" not in plurals:
            plurals.append("Criteria")
    elif len(facet) >= 2 and low.endswith("y") and low[-2] not in "aeiou":
        plurals.append(f"{facet[:-1]}ies")
    elif low.endswith(("s", "x", "z", "ch", "sh")):
        plurals.append(f"{facet}es")
    ordered: list[str] = [facet, *plurals, f"n_{facet}", *(f"n_{p}" for p in plurals)]
    seen: set[str] = set()
    out: list[str] = []
    for item in ordered:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return tuple(out)


def _normalize_selected_plan(selected, random_facets: list[str]) -> dict[str, int]:
    unique_facets = list(dict.fromkeys(random_facets))
    if not isinstance(selected, dict) or any(not isinstance(k, str) or not k.strip() for k in selected):
        raise ValueError("A selected D plan must specify positive integer counts for every random facet")
    if not unique_facets:
        if selected:
            raise ValueError("A selected D plan must specify positive integer counts for every random facet")
        return {}
    candidates = [[k for k in _gd_facet_plan_aliases(f) if k in selected] for f in unique_facets]
    missing = [f for f, c in zip(unique_facets, candidates) if not c]
    if missing:
        ex = unique_facets[0]
        raise ValueError(
            "A selected D plan must specify positive integer counts for every random facet "
            f"(missing: {', '.join(missing)}; accepted keys include {ex!r}, {ex + 's'!r}, or {'n_' + ex!r})"
        )
    if len(selected) != len(unique_facets):
        all_aliases = {a for f in unique_facets for a in _gd_facet_plan_aliases(f)}
        unknown = [k for k in selected if k not in all_aliases]
        detail = f"; unknown key(s): {', '.join(unknown)}" if unknown else "; remove duplicate aliases or extra keys"
        raise ValueError(
            "A selected D plan must specify positive integer counts for every random facet "
            f"(provide exactly one count key per random facet{detail})"
        )
    chosen: list[str | None] = [None] * len(unique_facets)
    taken: set[str] = set()
    for _ in range(len(unique_facets)):
        pending = [i for i, val in enumerate(chosen) if val is None]
        avail = [[k for k in candidates[i] if k not in taken] for i in pending]
        forced = [idx for idx, opts in enumerate(avail) if len(opts) == 1]
        if any(len(opts) == 0 for opts in avail) or not forced:
            raise ValueError(
                "A selected D plan must specify positive integer counts for every random facet "
                "(count keys must correspond one-to-one to random_facets)"
            )
        pick_i = pending[forced[0]]
        key = [k for k in candidates[pick_i] if k not in taken][0]
        chosen[pick_i] = key
        taken.add(key)
    normalized: dict[str, int] = {}
    for facet, key in zip(unique_facets, chosen):
        assert key is not None
        val = selected[key]
        if not basic._is_int(val) or int(val) < 1:
            raise ValueError("A selected D plan must specify positive integer counts for every random facet")
        normalized[facet] = int(val)
    return normalized


def _gd_settings(settings):
    if not isinstance(settings, dict) or set(settings) - {
        "object_facet", "random_facets", "score_col", "n_max_per_facet",
        "target_population", "selected_plan", "fixed_condition", "coefficient_intervals",
        "score_cols", "composite_weights", "method", "missing", "nesting",
    }:
        raise ValueError("Unknown G/D settings")
    raw = deepcopy(settings)
    multivariate = "score_cols" in raw
    if multivariate and "score_col" in raw:
        raise ValueError("Choose score_col or score_cols, not both")
    if not multivariate and "composite_weights" in raw:
        raise ValueError("composite_weights requires score_cols")
    ci_request = gd_intervals.validate_request(raw.pop("coefficient_intervals", None))
    fixed_raw = raw.pop("fixed_condition", None)
    out = dict(score_col="Score", n_max_per_facet=10, target_population="", selected_plan=None)
    out.update(raw)
    if (not isinstance(out.get("object_facet"), str)
            or not isinstance(out.get("random_facets"), (list, tuple))
            or any(not isinstance(f, str) for f in out["random_facets"])
            or not isinstance(out["score_col"], str) or not isinstance(out["target_population"], str)
            or not basic._is_int(out["n_max_per_facet"]) or int(out["n_max_per_facet"]) < 1):
        raise ValueError("G/D requires named columns, random facets and a positive integer plan limit")
    out["n_max_per_facet"] = int(out["n_max_per_facet"])
    out["random_facets"] = list(out["random_facets"])
    selected = out["selected_plan"]
    if selected is not None:
        out["selected_plan"] = _normalize_selected_plan(selected, out["random_facets"])
    if ci_request is not None:
        out["coefficient_intervals"] = ci_request
    if multivariate:
        out["score_cols"], out["composite_weights"] = multivariate_gd.validate_settings(out)
    fixed_validated = _validate_fixed_condition(
        fixed_raw, out["object_facet"], out["score_cols"][0] if multivariate else out["score_col"], out["random_facets"]
    )
    if fixed_validated is not None:
        out["fixed_condition"] = fixed_validated
    if multivariate:
        multivariate_gd.validate_settings(out)
        out.pop("score_col")
    unbalanced_gd.validate_settings(out)
    return out


def _split_interaction(connectivity, specs):
    """Mirror the fit's observed-link rule using the existing connectivity summary.

    A facet nested in Person (one level per person) can be crossed with
    its partner. The rank audit still checks that design.
    """
    split = {r.Facet: r.Components for r in connectivity.itertuples(index=False)
             if r.Components > 1 and r.MaximumRatersOrLevelsPerPerson > 1}
    for key, spec in specs.items():
        for facet in (spec["facet_a"], spec["facet_b"]):
            if facet in split:
                return key, facet, split[facet]
    return None


def preview_mfrm_connectivity(
    data,
    *,
    person_col: str,
    facet_cols: list[str],
    score_col: str,
    anchors=None,
    group_anchors=None,
    noncenter_facet="Person",
    positive_facets=None,
    facet_interactions=None,
    dummy_facets=None,
    calibration_bounds=None,
) -> dict:
    """Fast, optimization-free pre-flight check of connectivity, sparsity, and anchor linking."""
    if not isinstance(data, pd.DataFrame) or data.empty:
        return dict(
            ok=False, status="missing_data", nullity=None, density_pct=0.0, disconnected_facets=[],
            summary_ja="データを読み込んでください。",
            summary_en="Load a rating dataset first.",
        )
    if issue := column_issue(data.columns, person_col, facet_cols, score_col, calibration_bounds):
        return dict(
            ok=False, status="incomplete_selection", nullity=None, density_pct=0.0, disconnected_facets=[],
            summary_en=issue[0], summary_ja=issue[1],
        )
    facet_cols = list(facet_cols)
    try:
        data = rating_frame(data, score_col)
    except ValueError as exc:
        return dict(ok=False, status="invalid_input", nullity=None, density_pct=0.0,
                    disconnected_facets=[], summary_en=str(exc), summary_ja=f"得点列を確認してください。{exc}")
    audit = engine.build_response_data_audit(data, person_col=person_col, facet_cols=facet_cols, score_col=score_col)
    retained_mask = audit["rows"]["IncludedInLikelihood"].to_numpy(dtype=bool)
    retained = data.loc[retained_mask]
    excluded = len(audit["excluded_rows"])
    invalid_scores = audit["rows"]["ScoreNonFinite"].any() or audit["rows"]["ScoreFractional"].any()
    if not invalid_scores and calibration_bounds and outside_rubric(retained[score_col], calibration_bounds):
        lo, hi = calibration_bounds
        return dict(ok=False, status="score_out_of_range", nullity=None, density_pct=0.0,
                    disconnected_facets=[], included=len(retained), excluded=excluded,
                    summary_en=f"Scores fall outside the declared rubric range ({lo}–{hi}).",
                    summary_ja=f"採点基準の範囲（{lo}〜{hi}）外の得点があります。")
    if not invalid_scores and (retained.empty or pd.to_numeric(retained[score_col], errors="coerce").round().nunique() < 2):
        return dict(
            ok=False, status="insufficient_data", nullity=None, density_pct=0.0, disconnected_facets=[],
            included=len(retained), excluded=excluded,
            summary_ja="有効な評定行または得点段階（2種類以上）が不足しています。",
            summary_en="At least two distinct valid numeric score values are required.",
        )
    rep_audit = engine.detect_repeated_cell_omitted_facets(
        data, retained_mask, person_col=person_col, facet_cols=facet_cols, score_col=score_col,
    )
    rep_rows = int(rep_audit["n_repeated_rows"])
    omitted_facets = list(rep_audit["omitted_facets"])
    rep_note_en = f" {rep_audit['warning_en']}" if rep_rows > 0 else ""
    rep_note_ja = f" {rep_audit['warning_ja']}" if rep_rows > 0 else ""
    if calibration_bounds is None and not invalid_scores:
        # Connectivity uses assignments only. Arbitrarily spaced score codes
        # must not allocate an inferred ladder when no rubric was requested.
        data = data.copy(deep=False)
        data[score_col] = pd.to_numeric(data[score_col], errors="coerce").round().rank(method="dense")
    try:
        prep = engine.prepare_mfrm_data(data, person_col=person_col, facet_cols=facet_cols,
                                        score_col=score_col, keep_original=True)
    except ValueError as exc:
        return dict(ok=False, status="invalid_input", nullity=None, density_pct=0.0,
                    disconnected_facets=[], included=len(retained), excluded=excluded,
                    repeated_cell_rows=rep_rows, omitted_facet_candidates=omitted_facets,
                    summary_en=str(exc), summary_ja=f"入力データを確認してください。{exc}")
    observed_levels = {facet: set(levels) for facet, levels in prep["levels"].items()}
    try:
        norm_nc, norm_pos = basic.normalize_scale_orientation(
            noncenter_facet=noncenter_facet,
            positive_facets=positive_facets,
            person_col=person_col,
            facet_cols=facet_cols,
        )
        norm_a = basic.normalize_anchor_records(
            anchors, person_col=person_col, facet_cols=facet_cols, observed_levels=observed_levels
        )
        norm_g = basic.normalize_group_anchor_records(
            group_anchors,
            person_col=person_col,
            facet_cols=facet_cols,
            observed_levels=observed_levels,
            fixed_pairs={(r["Facet"], r["Level"]) for r in norm_a},
        )
        for anchor in [*norm_a, *norm_g]:
            if anchor["Facet"] in (dummy_facets or ()):
                raise ValueError(f"Facet {anchor['Facet']!r} cannot be both a dummy facet and anchored")
    except ValueError as exc:
        return dict(
            ok=False, status="anchor_error", nullity=None, density_pct=0.0, disconnected_facets=[],
            included=len(retained), excluded=excluded,
            repeated_cell_rows=rep_rows, omitted_facet_candidates=omitted_facets,
            summary_ja=f"アンカー設定エラー：{exc}",
            summary_en=f"Anchor configuration error: {exc}",
        )

    conn = engine._person_facet_connectivity_summary(prep)
    disconnected = (
        [f"{r.Facet} ({int(r.Components)})" for r in conn.itertuples(index=False) if int(r.Components) > 1]
        if not conn.empty else []
    )
    disconnected_names = (
        [str(r.Facet) for r in conn.itertuples(index=False) if int(r.Components) > 1]
        if not conn.empty else []
    )

    n_persons = max(1, len(prep["levels"]["Person"]))
    total_grid = n_persons
    for f in facet_cols:
        total_grid *= max(1, len(prep["levels"][f]))
    density = 100.0 * len(prep["data"][["Person", *facet_cols]].drop_duplicates()) / float(total_grid)

    anchor_df = pd.DataFrame(norm_a) if norm_a else None
    group_df = pd.DataFrame(norm_g) if norm_g else None
    specs = engine.prepare_constraint_specs(prep, anchor_df=anchor_df, group_anchor_df=group_df,
                                            noncenter_facet=norm_nc, dummy_facets=dummy_facets)
    pos_set = set(norm_pos)
    cfg_check = {
        "method": "JMLE",
        "model": "RSM",
        "n_cat": max(2, int(prep["rating_max"] - prep["rating_min"] + 1)),
        "facet_names": list(prep["facet_names"]),
        "facet_levels": {f: list(prep["levels"][f]) for f in prep["facet_names"]},
        "theta_spec": specs["theta_spec"],
        "facet_specs": specs["facet_specs"],
        "facet_signs": {f: (1 if f in pos_set else -1) for f in prep["facet_names"]},
        "noncenter_facet": norm_nc,
        "step_facet": None,
        "slope_facet": None,
    }
    if facet_interactions:
        try:
            pairs = engine.normalize_facet_interactions(facet_interactions, cfg_check["facet_names"])
            cfg_check["interaction_specs"] = engine.build_interaction_specs(
                pairs, cfg_check["facet_levels"], cfg_check["facet_signs"])
        except ValueError as exc:
            return dict(ok=False, status="invalid_input", nullity=None, density_pct=density,
                        disconnected_facets=disconnected_names, included=len(retained), excluded=excluded,
                        repeated_cell_rows=rep_rows, omitted_facet_candidates=omitted_facets,
                        summary_en=str(exc), summary_ja=f"交互作用の設定を確認してください。{exc}")
    ident = engine.build_jmle_eta_identifiability_audit(prep, cfg_check)
    nullity = (
        int(ident["summary"]["EtaStructuralNullity"].iloc[0])
        if ident.get("available") and not ident["summary"].empty
        else None
    )

    excl_ja = f"・除外 {excluded:,}行" if excluded else ""
    excl_en = f", {excluded:,} excluded" if excluded else ""
    anch_count = len(norm_a) + len(norm_g)
    comp_counts = {str(r.Facet): int(r.Components) for r in conn.itertuples(index=False)} if not conn.empty else {}
    n_inc = len(prep["data"])

    if nullity is None:
        return dict(ok=False, status=ident["status"], nullity=None, included=n_inc, excluded=excluded,
                    density_pct=density, component_counts=comp_counts, disconnected_facets=disconnected_names,
                    repeated_cell_rows=rep_rows, omitted_facet_candidates=omitted_facets,
                    summary_en="The exact design rank could not be verified (" + ident["status"] + ")." + rep_note_en,
                    summary_ja="設計行列の階数を確認できませんでした（" + ident["status"] + "）。" + rep_note_ja)
    if nullity > 0 and not disconnected:
        return dict(ok=False, status="rank_deficient", nullity=nullity, included=n_inc, excluded=excluded,
                    density_pct=density, component_counts=comp_counts, disconnected_facets=[],
                    repeated_cell_rows=rep_rows, omitted_facet_candidates=omitted_facets,
                    summary_en=f"Some facet effects cannot be separated despite connected ratings "
                               f"(rank deficiency = {nullity}). Check for confounded assignments.{rep_note_en}",
                    summary_ja=f"各相と対象者は連結していますが、相の割当などの交絡により線形予測子に {nullity} 自由度の未識別があります。{rep_note_ja}")
    if nullity > 0:
        disc_str = ", ".join(disconnected) if disconnected else "Person/Facet"
        return dict(
            ok=False,
            status="disconnected",
            nullity=nullity,
            included=n_inc,
            excluded=excluded,
            density_pct=density,
            component_counts=comp_counts,
            disconnected_facets=disconnected_names,
            repeated_cell_rows=rep_rows,
            omitted_facet_candidates=omitted_facets,
            summary_ja=(
                f"採点の割り当てが複数の群に分かれています（{disc_str}）。"
                f"群間を同じ尺度で比較するには、群をつなぐ評定か共通尺度上のアンカーが必要です。{rep_note_ja}"
            ),
            summary_en=(
                f"Disconnected rating groups ({disc_str}). Comparisons across groups require "
                f"ratings that link the groups or anchors on a common scale.{rep_note_en}"
            ),
        )

    if disconnected_names and facet_interactions:
        split = _split_interaction(conn, cfg_check["interaction_specs"])
        if split:
            key, facet, count = split
            return dict(
                ok=False, status="disconnected", nullity=0, included=n_inc, excluded=excluded,
                density_pct=density, component_counts=comp_counts, disconnected_facets=disconnected_names,
                repeated_cell_rows=rep_rows, omitted_facet_candidates=omitted_facets,
                summary_en=f"The predictor design has full rank. Fitting interaction {key!r} requires "
                           f"observed links across the {count} groups in {facet}. Add linking observations "
                           f"or remove the interaction.{rep_note_en}",
                summary_ja=f"設計はフルランクですが、交互作用 {key} の推定には {facet} の{count}群をつなぐ"
                           f"共通採点が必要です。共通採点を追加するか交互作用を外してください。{rep_note_ja}",
            )

    calibration = None
    if calibration_bounds is not None:
        lo, hi = calibration_bounds
        if lo <= prep["rating_min"] and hi >= prep["rating_max"]:
            calibration = jmle_boundary.calibration_rank(dict(prep, rating_min=lo, rating_max=hi), cfg_check)
            if calibration is None:
                calibration = dict(omitted_persons=0, ratings=n_inc, nullity=0)

    dummy_only = bool(disconnected_names) and set(disconnected_names).issubset(dummy_facets or ())
    if dummy_only and not anch_count:
        return dict(ok=True, status="ok", nullity=0, included=n_inc, excluded=excluded,
                    jmle_calibration=calibration,
                    density_pct=density, component_counts=comp_counts, disconnected_facets=disconnected_names,
                    repeated_cell_rows=rep_rows, omitted_facet_candidates=omitted_facets,
                    summary_en="The predictor design has full rank with dummy-facet main effects fixed at zero." + rep_note_en,
                    summary_ja="ダミー相の主効果を0に固定した設計はフルランクです。" + rep_note_ja)

    if disconnected_names or anch_count > 0:
        obs_note_ja = (
            f"観測上は群が分かれています（{', '.join(disconnected_names)}）。指定した制約の下で設計はフルランクです。"
            if disconnected_names else "すべての相が連結しています。"
        )
        obs_note_en = (
            f"Observed ratings are disconnected for {', '.join(disconnected_names)}. "
            "The predictor design has full rank under the specified constraints."
            if disconnected_names else "All facets are connected."
        )
        if dummy_only:
            obs_note_ja += "ダミー相の主効果は0に固定しています。"
            obs_note_en += " Dummy-facet main effects are fixed at zero."
        return dict(
            ok=True,
            status="anchored_ok",
            jmle_calibration=calibration,
            nullity=0,
            included=n_inc,
            excluded=excluded,
            density_pct=density,
            component_counts=comp_counts,
            disconnected_facets=disconnected_names,
            repeated_cell_rows=rep_rows,
            omitted_facet_candidates=omitted_facets,
            summary_ja=f"{obs_note_ja}アンカー {anch_count}件、有効 {n_inc:,}行{excl_ja}。{rep_note_ja}",
            summary_en=f"{obs_note_en} Active anchors = {anch_count}. Valid ratings = {n_inc:,}{excl_en}.{rep_note_en}",
        )

    return dict(
        ok=True,
        status="ok",
        jmle_calibration=calibration,
        nullity=0,
        included=n_inc,
        excluded=excluded,
        density_pct=density,
        component_counts=comp_counts,
        disconnected_facets=[],
        repeated_cell_rows=rep_rows,
        omitted_facet_candidates=omitted_facets,
        summary_ja=f"すべての相が連結しています（有効 {n_inc:,}行{excl_ja}、充填率 {density:.1f}%）。{rep_note_ja}",
        summary_en=f"All facets are connected ({n_inc:,} valid ratings{excl_en}, {density:.1f}% cell density).{rep_note_en}",
    )


def _connectivity_and_anchor_table(analysis) -> tuple[str, pd.DataFrame, str] | None:
    """Build retained connectivity & anchor linking summary without recomputation."""
    if "result" not in analysis:
        return None
    settings = analysis.get("fit_settings", {})
    anchors = settings.get("anchors") or []
    group_anchors = settings.get("group_anchors") or []
    ident = analysis["result"].get("identifiability", {})
    conn = ident.get("connectivity", pd.DataFrame())
    has_disconnected = isinstance(conn, pd.DataFrame) and not conn.empty and (conn["Components"] > 1).any()
    if not anchors and not group_anchors and not has_disconnected:
        return None

    rows = []
    if isinstance(conn, pd.DataFrame) and not conn.empty:
        for r in conn.itertuples(index=False):
            rows.append({
                "Category": "Connectivity",
                "Facet": str(r.Facet),
                "Target": "Person × " + str(r.Facet),
                "Constraint": "Connected" if int(r.Components) == 1 else f"Disconnected ({int(r.Components)} subsets)",
                "Value": float(r.Components),
                "Detail": f"Min levels/person={int(r.MinimumRatersOrLevelsPerPerson)}, Min persons/level={int(r.MinimumPersonsPerFacetLevel)}",
            })
    for a in anchors:
        rows.append({
            "Category": "FixedAnchor",
            "Facet": a["Facet"],
            "Target": a["Level"],
            "Constraint": "Fixed logit (Status A)",
            "Value": float(a["Anchor"]),
            "Detail": "Element fixed at pre-calibrated logit value",
        })
    for g in group_anchors:
        rows.append({
            "Category": "GroupAnchor",
            "Facet": g["Facet"],
            "Target": g["Level"],
            "Constraint": f"Group {g['Group']} mean (Status G)",
            "Value": float(g["GroupValue"]),
            "Detail": f"Mean of group {g['Group']} fixed at {g['GroupValue']:g} logits",
        })
    note = (
        "Retained bipartite Person × Facet connectivity counts and explicit fixed/group anchor constraints "
        "used to identify the logit scale. Anchor equating assumes invariance across administrations; review fit and drift."
    )
    return ("Connectivity and Scale Linking", pd.DataFrame(rows), note)


def _blank_na_columns(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for col in out.columns[out.isna().any()]:
        out[col] = out[col].astype(object).where(out[col].notna(), "")
    return out


def _reliability_summary_table(analysis) -> tuple[str, pd.DataFrame, str] | None:
    if "result" not in analysis:
        return None
    diagnostics = analysis.get("diagnostics")
    if not isinstance(diagnostics, dict) or (
        not isinstance(diagnostics.get("reliability"), pd.DataFrame)
        and not isinstance(diagnostics.get("measures"), pd.DataFrame)
    ):
        return None
    rel_note = metric_note("reliability")
    table, note = reporting_facts.publication_reliability_table(
        analysis["result"], diagnostics, rel_note=rel_note, four_series=True
    )
    if table.empty:
        return None
    note = note.replace(
        "Full notes and original technical values are retained in the reliability CSV.",
        "Full notes and original technical values are retained in this project.",
    )
    return ("Separation and Reliability by Facet", table, note)


def _agreement_and_alpha_tables(analysis) -> list[tuple[str, pd.DataFrame, str]]:
    if "result" not in analysis:
        return []
    result = analysis["result"]
    diagnostics = analysis.get("diagnostics")
    if not isinstance(diagnostics, dict):
        return []
    ia_bundle = diagnostics.get("interrater_agreement")
    ia_summary = ia_bundle.get("summary") if isinstance(ia_bundle, dict) else None
    ia_pairs = ia_bundle.get("pairs_by_facet", {}) if isinstance(ia_bundle, dict) else {}
    alpha_tbl = diagnostics.get("krippendorff_alpha")
    has_ia = isinstance(ia_summary, pd.DataFrame) and not ia_summary.empty
    has_alpha = isinstance(alpha_tbl, pd.DataFrame) and not alpha_tbl.empty
    if not has_ia and not has_alpha:
        return []

    cal_hold = bool(reporting_facts.current_manuscript_hold(result))
    facet_names = list(result.get("config", {}).get("facet_names", []) or [])
    rows = []
    for facet in facet_names:
        ia_row = (
            ia_summary.loc[ia_summary["RaterFacet"].astype(str) == str(facet)].head(1)
            if has_ia and "RaterFacet" in ia_summary.columns
            else pd.DataFrame()
        )
        alpha_sub = (
            alpha_tbl.loc[alpha_tbl["Facet"].astype(str) == str(facet)]
            if has_alpha and "Facet" in alpha_tbl.columns
            else pd.DataFrame()
        )
        if ia_row.empty and alpha_sub.empty:
            continue

        def _alpha_val(metric_name: str) -> float:
            if alpha_sub.empty or "DistanceMetric" not in alpha_sub.columns:
                return np.nan
            m = alpha_sub.loc[alpha_sub["DistanceMetric"].astype(str).str.lower() == metric_name]
            if m.empty or "KrippendorffAlpha" not in m.columns:
                return np.nan
            v = pd.to_numeric(m["KrippendorffAlpha"].iloc[0], errors="coerce")
            return round(float(v), 3) if pd.notna(v) and np.isfinite(v) else np.nan

        pairable_units = np.nan
        if not alpha_sub.empty and "PairableUnits" in alpha_sub.columns:
            pu = pd.to_numeric(alpha_sub["PairableUnits"].iloc[0], errors="coerce")
            if pd.notna(pu) and np.isfinite(pu):
                pairable_units = int(pu)

        if not ia_row.empty:
            r0 = ia_row.iloc[0]
            exact_pct = round(100.0 * float(r0["ExactAgreement"]), 2) if pd.notna(r0.get("ExactAgreement")) else np.nan
            exp_pct = (
                np.nan
                if cal_hold or pd.isna(r0.get("ExpectedExactAgreement"))
                else round(100.0 * float(r0["ExpectedExactAgreement"]), 2)
            )
            adj_pct = round(100.0 * float(r0["AdjacentAgreement"]), 2) if pd.notna(r0.get("AdjacentAgreement")) else np.nan
            mad = round(float(r0["MeanAbsDiff"]), 3) if pd.notna(r0.get("MeanAbsDiff")) else np.nan
            corr = round(float(r0["MeanCorr"]), 3) if pd.notna(r0.get("MeanCorr")) else np.nan
            elements = int(r0["Elements"]) if pd.notna(r0.get("Elements")) else np.nan
            contexts = int(r0["Contexts"]) if pd.notna(r0.get("Contexts")) else np.nan
            total_pairs = int(r0["TotalPairs"]) if pd.notna(r0.get("TotalPairs")) else np.nan
        else:
            r_al = alpha_sub.iloc[0]
            exact_pct = exp_pct = adj_pct = mad = corr = contexts = total_pairs = np.nan
            elements = int(r_al["Elements"]) if pd.notna(r_al.get("Elements")) else np.nan

        rows.append({
            "Facet": str(facet),
            "Elements": elements,
            "SharedContexts": contexts,
            "ComparedPairs": total_pairs,
            "ExactPct": exact_pct,
            "ExpectedExactPct": exp_pct,
            "AdjacentPct": adj_pct,
            "MeanAbsDiff": mad,
            "MeanCorr": corr,
            "AlphaOrdinal": _alpha_val("ordinal"),
            "AlphaInterval": _alpha_val("interval"),
            "AlphaNominal": _alpha_val("nominal"),
            "PairableUnits": pairable_units,
        })

    out_tables: list[tuple[str, pd.DataFrame, str]] = []
    if rows:
        summary_df = _blank_na_columns(pd.DataFrame(rows))
        total_zero_corr = 0
        if isinstance(ia_pairs, dict):
            for f_df in ia_pairs.values():
                if isinstance(f_df, pd.DataFrame) and {"N", "Corr"}.issubset(f_df.columns):
                    n_s = pd.to_numeric(f_df["N"], errors="coerce").fillna(0)
                    c_s = pd.to_numeric(f_df["Corr"], errors="coerce")
                    total_zero_corr += int(((n_s > 0) & c_s.isna()).sum())
        note = (
            "Observed exact and adjacent (+/-1 category) agreement percentages across shared rating contexts, "
            "model-expected exact agreement percentage under independence given fitted category probabilities, "
            "and Krippendorff's alpha (ordinal, interval, nominal). Agreement describes raw-score consistency "
            "across overlapping assignments; it does not adjust for severity differences or replace MFRM separation."
        )
        if total_zero_corr > 0:
            note += (
                f" {total_zero_corr} overlapping pair(s) had undefined correlation "
                "(zero score variance or fewer than 2 shared contexts) and were excluded from MeanCorr."
            )
        if cal_hold:
            note += " Model-expected exact agreement is withheld while calibration inference is on hold."
        out_tables.append(("Inter-rater Agreement and Krippendorff's Alpha", summary_df, note))

    if isinstance(ia_pairs, dict) and ia_pairs:
        from mfrmpy._core.design_assignment import infer_rater_facet

        cfg = result.get("config", {})
        roles = cfg.get("facet_roles", {})
        mapping = infer_rater_facet(
            facet_names,
            configured_rater_facet=(cfg.get("rater_facet") or (roles.get("rater") if isinstance(roles, dict) else None)),
        )
        primary = mapping.get("rater_facet")
        if not primary or primary not in ia_pairs or not isinstance(ia_pairs[primary], pd.DataFrame) or ia_pairs[primary].empty:
            primary = next(
                (f for f in facet_names if isinstance(ia_pairs.get(f), pd.DataFrame) and not ia_pairs[f].empty),
                None,
            )
        if primary is not None:
            raw_pairs = ia_pairs[primary].copy()
            pair_df = pd.DataFrame({
                "Element1": raw_pairs["Element1"].astype(str),
                "Element2": raw_pairs["Element2"].astype(str),
                "SharedContexts": pd.to_numeric(raw_pairs["N"], errors="coerce").astype("Int64"),
                "ExactPct": (100.0 * pd.to_numeric(raw_pairs["Exact"], errors="coerce")).round(2),
                "ExpectedExactPct": (
                    pd.Series(np.nan, index=raw_pairs.index, dtype=float)
                    if cal_hold
                    else (100.0 * pd.to_numeric(raw_pairs["ExpectedExact"], errors="coerce")).round(2)
                ),
                "AdjacentPct": (100.0 * pd.to_numeric(raw_pairs["Adjacent"], errors="coerce")).round(2),
                "MeanDiff": pd.to_numeric(raw_pairs["MeanDiff"], errors="coerce").round(3),
                "MAD": pd.to_numeric(raw_pairs["MAD"], errors="coerce").round(3),
                "Corr": pd.to_numeric(raw_pairs["Corr"], errors="coerce").round(3),
            })
            pair_note = (
                f"Pairwise observed and model-expected agreement across shared contexts for {primary}. "
                "Pairs without shared contexts are omitted."
            )
            p_zero_corr = int(
                (pd.to_numeric(raw_pairs["N"], errors="coerce").fillna(0).gt(0) & pd.to_numeric(raw_pairs["Corr"], errors="coerce").isna()).sum()
            )
            if p_zero_corr > 0:
                pair_note += (
                    f" {p_zero_corr} pair(s) have blank Corr because at least one element had zero score variance "
                    "or fewer than 2 shared contexts."
                )
            if cal_hold:
                pair_note += " Model-expected exact agreement is withheld while calibration inference is on hold."
            out_tables.append((f"Pairwise Agreement: {primary}", _blank_na_columns(pair_df), pair_note))

    return out_tables


def _fair_average_table(analysis):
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
        frame.loc[boundary, "StatusReason"] = "No finite reportable level estimate"
        if block:
            frame["StatusReason"] = block
        frame["SupportsFormalInference"] = False
        frames.append(frame)
    note = (
        "FairM and FairZ are model-expected ratings in the original score units, not logits or evidence of fairness. "
        "FairM holds other facet locations at their unweighted fitted means (including the person mean for nonperson targets); "
        "FairZ holds other locations at zero. These are predictions at reference locations, not averages of predictions. "
        "PCM uses the target step-owner's thresholds, or mean thresholds for other targets. "
        "An unbounded person mean makes nonperson FairM unavailable; FairZ remains a distinct zero-reference quantity. "
        "Boundary and calibration holds are retained. No fair-score SE or interval is implemented; logit SEs cannot be reused."
    )
    return "Fair Average Scores", pd.concat(frames, ignore_index=True), note


def _rescaled_measures_table(analysis) -> tuple[str, pd.DataFrame, str] | None:
    if "result" not in analysis:
        return None
    settings = analysis.get("fit_settings", {})
    umean = float(settings.get("umean", 0.0))
    uscale = float(settings.get("uscale", 1.0))
    if (umean, uscale) == (0.0, 1.0):
        return None
    result = analysis["result"]
    diagnostics = analysis.get("diagnostics", {})
    pub, _ = reporting_facts.publication_measure_table(result, diagnostics, fit_note="", extended=True)
    if pub.empty:
        return None
    qualified = engine.qualify_measures_for_reporting(diagnostics.get("measures"), result, obs_df=diagnostics.get("obs"))
    est_visible = pub["Estimate"].astype(str).ne("")
    se_visible = pub["SE / SD"].astype(str).ne("") if "SE / SD" in pub.columns else pd.Series(False, index=pub.index)
    lo_visible = pub["Lower"].astype(str).ne("") if "Lower" in pub.columns else pd.Series(False, index=pub.index)
    hi_visible = pub["Upper"].astype(str).ne("") if "Upper" in pub.columns else pd.Series(False, index=pub.index)

    raw_est = pd.to_numeric(qualified["Estimate"], errors="coerce")
    raw_se = pd.to_numeric(qualified.get("ModelSE", pd.Series(np.nan, index=qualified.index)), errors="coerce")
    raw_real_se = pd.to_numeric(qualified.get("RealSE", pd.Series(np.nan, index=qualified.index)), errors="coerce")
    raw_lo = pd.to_numeric(qualified.get("CI_Lower", pd.Series(np.nan, index=qualified.index)), errors="coerce")
    raw_hi = pd.to_numeric(qualified.get("CI_Upper", pd.Series(np.nan, index=qualified.index)), errors="coerce")

    out = pd.DataFrame({
        "Facet": pub["Facet"].astype(str),
        "Level": pub["Level"].astype(str),
        "LogitEstimate": raw_est.where(est_visible, np.nan).round(3),
        "ScaledMeasure": (raw_est * uscale + umean).where(est_visible, np.nan).round(3),
        "ScaledSE": (raw_se * uscale).where(se_visible, np.nan).round(3),
        "ScaledRealSE": (raw_real_se * uscale).where(se_visible, np.nan).round(3),
        "ScaledLower": (raw_lo * uscale + umean).where(lo_visible, np.nan).round(3),
        "ScaledUpper": (raw_hi * uscale + umean).where(hi_visible, np.nan).round(3),
    })

    fair_table = _fair_average_table(analysis)
    report_tables = ({name: group for name, group in fair_table[1].groupby("Facet", sort=False)}
                     if fair_table is not None else {})
    if isinstance(report_tables, dict) and report_tables:
        aux_frames = []
        for f_name, f_tbl in report_tables.items():
            if isinstance(f_tbl, pd.DataFrame) and "Level" in f_tbl.columns:
                sub = pd.DataFrame({
                    "Facet": str(f_name),
                    "Level": f_tbl["Level"].astype(str),
                    "FairM": pd.to_numeric(f_tbl.get("FairM"), errors="coerce").round(3),
                    "ObservedAverage": pd.to_numeric(f_tbl.get("ObservedAverage"), errors="coerce").round(3),
                    "Anchor": f_tbl.get("Anchor", pd.Series("", index=f_tbl.index)).fillna("").astype(str),
                })
                aux_frames.append(sub)
        if aux_frames:
            aux_all = pd.concat(aux_frames, ignore_index=True)
            out = out.merge(aux_all, on=["Facet", "Level"], how="left")

    out["Basis"] = pub["Basis"].astype(str).to_numpy()
    out["SEUse"] = pub["SEUse"].astype(str).to_numpy()
    out["CIUse"] = pub["CIUse"].astype(str).to_numpy()
    out["SupportsFormalInference"] = pub["SupportsFormalInference"].astype(bool).to_numpy()
    out["StatusReason"] = pub["StatusReason"].astype(str).to_numpy()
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


def _jmle_ladder_step_se(probs_sub: np.ndarray, w_sub: np.ndarray) -> np.ndarray | None:
    """Analytical conditional step threshold SEs holding person/facet locations fixed."""
    n_cat = probs_sub.shape[1] if probs_sub.ndim == 2 else 0
    n_steps = n_cat - 1
    if n_steps <= 1 or probs_sub.shape[0] == 0 or not np.any(w_sub > 0):
        return None
    d_free = n_steps - 1
    q = np.cumsum(probs_sub[:, 1:-1][:, ::-1], axis=1)[:, ::-1]
    q_sum = w_sub @ q
    idx_max = np.maximum.outer(np.arange(d_free), np.arange(d_free))
    info = q_sum[idx_max] - (q * w_sub[:, None]).T @ q
    info = 0.5 * (info + info.T)
    if not np.isfinite(info).all():
        return None
    try:
        eigs = np.linalg.eigvalsh(info)
        if eigs[0] <= 1e-10:
            return None
        lower = np.linalg.cholesky(info)
        cov_free = cho_solve((lower, True), np.eye(d_free))
    except np.linalg.LinAlgError:
        return None
    jac = np.vstack([np.eye(d_free), -np.ones((1, d_free))])
    var_steps = np.einsum("ij,jk,ik->i", jac, cov_free, jac)
    if not np.isfinite(var_steps).all() or np.any(var_steps <= 0):
        return None
    return np.sqrt(var_steps)


def _step_thresholds_table(analysis) -> tuple[str, pd.DataFrame, str] | None:
    """Qualified step threshold table from retained estimates/information without refitting."""
    if "result" not in analysis:
        return None
    result = analysis["result"]
    cfg = result.get("config") or {}
    prep = result.get("prep") or {}
    params = result.get("params") or {}
    model = str(cfg.get("model", "RSM")).upper()
    method = str(cfg.get("method", "JMLE")).upper()
    n_cat = int(cfg.get("n_cat", 0) or 0)
    n_steps = max(n_cat - 1, 0)
    data_df = prep.get("data")
    if n_steps <= 0 or not isinstance(data_df, pd.DataFrame) or data_df.empty:
        return None

    rmin = int(prep.get("rating_min", 0))
    step_facet = cfg.get("step_facet") if model == "PCM" else None
    if model == "RSM":
        raw_steps = params.get("steps")
        if raw_steps is None:
            return None
        ladders = [("Common", np.asarray(raw_steps, dtype=float))]
    else:
        sf_levels = [str(x) for x in (cfg.get("facet_levels", {}).get(step_facet) or prep.get("levels", {}).get(step_facet) or [])]
        raw_mat = params.get("steps_mat")
        if not sf_levels or raw_mat is None:
            return None
        mat = np.asarray(raw_mat, dtype=float)
        ladders = [(sf, mat[i]) for i, sf in enumerate(sf_levels) if i < mat.shape[0]]

    block_reason = output_qualification.general_uncertainty_block_reason(result)
    formal_reason = output_qualification.calibration_inference_hold_reason(result)
    cat_hold = block_reason in {
        *output_qualification.JMLE_SEPARATION_HOLDS,
        output_qualification.CATEGORY_UNSUPPORTED_HOLD_REASON,
        output_qualification.UNOBSERVED_BOUNDARY_CATEGORY_HOLD_REASON,
        output_qualification.UNOBSERVED_OWNER_ENDPOINT_HOLD_REASON,
    }
    z95 = float(norm.ppf(0.975))

    mml_lookup: dict[tuple[str, str], tuple[float, str, str]] = {}
    steps_df = result.get("steps")
    if method == "MML" and isinstance(steps_df, pd.DataFrame) and "Step" in steps_df.columns:
        for s_row in steps_df.to_dict(orient="records"):
            owner_key = str(s_row.get("StepFacet", "Common")) if model != "RSM" else "Common"
            step_key = str(s_row.get("Step", ""))
            se_v = pd.to_numeric(s_row.get("SE", np.nan), errors="coerce")
            mml_lookup[(owner_key, step_key)] = (
                float(se_v) if pd.notna(se_v) else np.nan,
                str(s_row.get("SE_CovarianceStatus", "")),
                str(s_row.get("SE_Status", "")),
            )

    jmle_probs = None
    jmle_weights = None
    if method == "JMLE" and n_steps >= 2 and not block_reason:
        jmle_probs = engine.compute_prob_matrix(result)
        w_base = pd.to_numeric(data_df["Weight"], errors="coerce").fillna(1.0).to_numpy(dtype=float) if "Weight" in data_df.columns else np.ones(len(data_df))
        b_persons = engine._boundary_person_set(result)
        p_mask = data_df["Person"].astype(str).isin(b_persons).to_numpy(dtype=bool) if "Person" in data_df.columns and b_persons else np.zeros(len(data_df), dtype=bool)
        jmle_weights = np.where(p_mask, 0.0, w_base)

    scores_int = pd.to_numeric(data_df["Score"], errors="coerce")
    rows: list[dict[str, object]] = []
    for owner_label, vec in ladders:
        mask_owner = np.ones(len(data_df), dtype=bool) if model == "RSM" else data_df[step_facet].astype(str).eq(owner_label).to_numpy(dtype=bool)
        owner_scores = scores_int.loc[mask_owner]
        cat_counts = {c: int((owner_scores == c).sum()) for c in range(rmin, rmin + n_cat)}
        owner_gap = cat_hold or any(cnt == 0 for cnt in cat_counts.values())

        jmle_se_vec = None
        if jmle_probs is not None and jmle_weights is not None and not owner_gap:
            jmle_se_vec = _jmle_ladder_step_se(jmle_probs[mask_owner], jmle_weights[mask_owner])

        for s_idx in range(n_steps):
            step_name = f"Step_{s_idx + 1}"
            c_lo, c_hi = rmin + s_idx, rmin + s_idx + 1
            n_lo, n_hi = cat_counts.get(c_lo, 0), cat_counts.get(c_hi, 0)
            est_raw = float(vec[s_idx]) if s_idx < len(vec) and np.isfinite(vec[s_idx]) else np.nan
            prev_raw = float(vec[s_idx - 1]) if s_idx > 0 and s_idx < len(vec) and np.isfinite(vec[s_idx - 1]) else np.nan

            if owner_gap or not np.isfinite(est_raw):
                est_out = spacing = se_out = lo_out = hi_out = np.nan
                disordered: object = np.nan
                basis = "Withheld"
                se_use = ci_use = "withheld"
                reason = block_reason or output_qualification.CATEGORY_UNSUPPORTED_HOLD_REASON
            else:
                est_out = round(est_raw, 3)
                diff_val = (est_raw - prev_raw) if s_idx > 0 and np.isfinite(prev_raw) else np.nan
                spacing = round(float(diff_val), 3) if np.isfinite(diff_val) else np.nan
                disordered = bool(np.isfinite(diff_val) and diff_val < -1e-12)

                if block_reason:
                    se_out = lo_out = hi_out = np.nan
                    se_use = ci_use = "withheld"
                    if block_reason == output_qualification.OPTIMIZER_TERMINATION_HOLD_REASON:
                        basis = "Withheld (non-converged)"
                    elif block_reason == output_qualification.JMLE_RANK_DEFICIENT_HOLD_REASON:
                        basis = "Withheld (unidentifiable)"
                    else:
                        basis = "Withheld"
                    reason = block_reason
                elif n_steps == 1:
                    se_out = lo_out = hi_out = np.nan
                    basis = "Fixed constraint"
                    se_use = ci_use = "not_applicable"
                    reason = "fixed_by_step_centering"
                elif method == "MML":
                    se_v, cov_st, se_st = mml_lookup.get((owner_label, step_name), (np.nan, "", ""))
                    if cov_st == "ok" and np.isfinite(se_v) and se_v > 0:
                        se_out = round(se_v, 3)
                        lo_out = round(est_raw - z95 * se_v, 3)
                        hi_out = round(est_raw + z95 * se_v, 3)
                        basis = ("Observed info (estimated-SD)" if cfg.get("estimate_population_sd")
                                 else "Observed info (fixed-SD)")
                        se_use = ci_use = "screening_only"
                        reason = formal_reason
                    elif cov_st == "regularized":
                        se_out = lo_out = hi_out = np.nan
                        basis = "Withheld (rank-deficient covariance)"
                        se_use = ci_use = "withheld"
                        reason = "stat.stat_003.covariance_rank_deficient"
                    else:
                        se_out = lo_out = hi_out = np.nan
                        basis = "Unavailable"
                        se_use = ci_use = "withheld"
                        reason = se_st or "not_available"
                else:
                    se_v = float(jmle_se_vec[s_idx]) if jmle_se_vec is not None and s_idx < len(jmle_se_vec) else np.nan
                    if np.isfinite(se_v) and se_v > 0:
                        se_out = round(se_v, 3)
                        lo_out = round(est_raw - z95 * se_v, 3)
                        hi_out = round(est_raw + z95 * se_v, 3)
                        basis = (
                            "Conditional (audit size limit)"
                            if formal_reason == "stat.jmle.identifiability_audit_size_limit"
                            else "Conditional"
                        )
                        se_use = ci_use = "screening_only"
                        reason = formal_reason
                    else:
                        se_out = lo_out = hi_out = np.nan
                        basis = "Unavailable"
                        se_use = ci_use = "withheld"
                        reason = "not_available"

            rows.append({
                "StepFacet": owner_label,
                "Step": step_name,
                "Transition": f"{c_lo}->{c_hi}",
                "LowerCount": n_lo,
                "UpperCount": n_hi,
                "Estimate": est_out,
                "SE": se_out,
                "Lower": lo_out,
                "Upper": hi_out,
                "Spacing": spacing,
                "Disordered": disordered,
                "Basis": basis,
                "SEUse": se_use,
                "CIUse": ci_use,
                "SupportsFormalInference": False,
                "StatusReason": reason,
            })

    out = pd.DataFrame(rows)
    for col in out.columns[out.isna().any()]:
        if out[col].dtype == bool:
            continue
        out[col] = out[col].astype(object).where(out[col].notna(), "")
    owner_desc = "common rating scale (StepFacet = Common)" if model == "RSM" else f"PCM step facet ({step_facet})"
    se_desc = (
        "MML full observed-information delta-method SEs (including the sum-to-zero final step)"
        if method == "MML"
        else "JMLE conditional step-information delta-method SEs holding person and facet locations fixed"
    )
    note = (
        f"Centered adjacent-category step threshold offsets in logits (sum to zero within {owner_desc}). "
        f"Displayed SEs and 95% normal bands use {se_desc} and are exploratory "
        "(SEUse = screening_only; SupportsFormalInference = FALSE). "
        "Disordered = True indicates a narrower intermediate modal zone (Spacing < 0), not an automatic category-collapsing rule."
    )
    return ("Step Thresholds", out, note)


def _pca_tables(analysis) -> list[tuple[str, pd.DataFrame, str]]:
    if "result" not in analysis:
        return []
    diagnostics = analysis.get("diagnostics", {})
    if not isinstance(diagnostics, dict) or not diagnostics.get("pca_enabled"):
        return []
    pca = diagnostics.get("pca")
    if not isinstance(pca, dict) or len(pca.get("eigenvalues", [])) == 0:
        unavail = pd.DataFrame([{
            "Status": "Unavailable",
            "Reason": "Fewer than 2 estimable facet-combination residual columns or insufficient residual variance.",
        }])
        return [(
            "Residual PCA: Eigenvalues and Stability",
            unavail,
            "Optional standardized-residual PCA was requested, but the retained rating design did not produce a valid residual correlation matrix.",
        )]

    ev = np.asarray(pca["eigenvalues"], dtype=float)
    vp = np.asarray(pca["variance_pct"], dtype=float)
    cum = np.cumsum(vp)
    stab = pca.get("stability", {}) if isinstance(pca.get("stability"), dict) else {}
    k = min(10, len(ev))
    ev_rows = []
    for idx in range(k):
        row = {
            "Component": f"PC{idx + 1}",
            "Eigenvalue": round(float(ev[idx]), 3),
            "VariancePct": round(float(vp[idx]), 2),
            "CumulativePct": round(float(cum[idx]), 2),
            "StabilityStatus": str(stab.get("PCAStabilityStatus", "")) if idx == 0 else "",
            "ResidualColumns": int(stab["ResidualColumns"]) if idx == 0 and pd.notna(stab.get("ResidualColumns")) else np.nan,
            "MissingSharePct": round(100.0 * float(stab["MissingShare"]), 1) if idx == 0 and pd.notna(stab.get("MissingShare")) else np.nan,
            "LOOEV1Range": (
                f"{float(stab['LOOEV1Min']):.2f}–{float(stab['LOOEV1Max']):.2f}"
                if idx == 0 and pd.notna(stab.get("LOOEV1Min")) and pd.notna(stab.get("LOOEV1Max"))
                else ""
            ),
            "BootstrapEV1CI90": (
                f"{float(stab['BootstrapEV1P05']):.2f}–{float(stab['BootstrapEV1P95']):.2f}"
                if idx == 0 and pd.notna(stab.get("BootstrapEV1P05")) and pd.notna(stab.get("BootstrapEV1P95"))
                else ""
            ),
            "Flags": str(stab.get("SensitivityFlagSummary", "")) if idx == 0 else "",
        }
        ev_rows.append(row)

    ev_note = (
        "Principal components of standardized observation residuals across facet-combination columns "
        "(sum of eigenvalues equals residual column count). First-contrast eigenvalues near or above 2.0 "
        "serve as an inspection prompt for secondary dimensions or local dependence, not an automatic pass/fail test; "
        "sparse cell overlap and mean-zero residual imputation can inflate contrast eigenvalues."
    )
    out = [("Residual PCA: Eigenvalues and Stability", _blank_na_columns(pd.DataFrame(ev_rows)), ev_note)]

    loadings = pca.get("loadings")
    if isinstance(loadings, pd.DataFrame) and not loadings.empty and "PC1" in loadings.columns:
        pc1 = pd.to_numeric(loadings["PC1"], errors="coerce")
        pc2 = pd.to_numeric(loadings["PC2"], errors="coerce") if "PC2" in loadings.columns else pd.Series(np.nan, index=loadings.index)
        pole = np.where(pc1 >= 0.40, "Positive (>= +0.40)", np.where(pc1 <= -0.40, "Negative (<= -0.40)", ""))
        load_df = pd.DataFrame({
            "Combination": loadings.index.astype(str),
            "PC1": pc1.round(3).to_numpy(),
            "PC2": pc2.round(3).to_numpy(),
            "AbsPC1": pc1.abs().round(3).to_numpy(),
            "ContrastPole": pole,
        }).sort_values("PC1", ascending=False, kind="mergesort").reset_index(drop=True)
        load_note = (
            "Standardized-residual loadings on the first two principal contrasts, ordered from the positive pole "
            "to the negative pole of PC1 to identify contrasting tasks, criteria, or raters."
        )
        out.append(("Residual PCA: First-Contrast Loadings", _blank_na_columns(load_df), load_note))

    return out


def preview_gd_design(data, *, object_facet, score_col, random_facets, fixed_condition=None):
    """Non-destructive pre-flight design check for the Desktop G/D-Study setup."""
    random_facets = list(random_facets or [])
    if not isinstance(data, pd.DataFrame) or data.empty:
        return dict(
            ok=False, status="missing_data", reason_code="missing_data", observed_n={}, extra_facets=[],
            summary_ja="データを読み込んでください。",
            summary_en="Load a rating dataset first.",
        )
    if not object_facet or not score_col or object_facet not in data.columns or score_col not in data.columns or object_facet == score_col:
        return dict(
            ok=False, status="incomplete_selection", reason_code="invalid_columns", observed_n={}, extra_facets=[],
            summary_ja="測定対象と観測得点にそれぞれ別の列を選択してください。",
            summary_en="Select distinct columns for the object of measurement and observed score.",
        )
    if len(random_facets) == 0:
        return dict(
            ok=False, status="incomplete_selection", reason_code="unsupported_facets", observed_n={}, extra_facets=[],
            summary_ja="ランダム相を1〜2列選択してください。",
            summary_en="Select 1 or 2 random-facet columns.",
        )
    if len(random_facets) > 2:
        return dict(
            ok=False, status="incomplete_selection", reason_code="unsupported_facets", observed_n={}, extra_facets=[],
            summary_ja=f"単変量G/D-Studyはランダム相1〜2列に対応しています（現在 {len(random_facets)} 列選択中）。残りの相は下の「固定相の扱い」で指定できます。",
            summary_en=f"Univariate G/D-Study supports 1–2 random facets ({len(random_facets)} selected). Handle a third facet under Fixed-facet handling below.",
        )
    try:
        validated_fc = _validate_fixed_condition(fixed_condition, object_facet, score_col, random_facets)
    except ValueError as exc:
        return dict(
            ok=False, status="incomplete_selection", reason_code="invalid_fixed_condition", observed_n={}, extra_facets=[],
            summary_ja=f"固定相の指定を確認してください：{exc}",
            summary_en=f"Check fixed-facet conditioning: {exc}",
        )
    pseudo_settings = dict(
        object_facet=object_facet, score_col=score_col, random_facets=random_facets,
        n_max_per_facet=10, target_population="", selected_plan=None,
    )
    if validated_fc is not None:
        pseudo_settings["fixed_condition"] = validated_fc
    prepared_df, prep_reason, fc_meta = prepare_gd_input_data(data, pseudo_settings)
    if prep_reason:
        reason_en = gd._GD_INPUT_REASONS.get(prep_reason, prep_reason)
        reason_ja_map = {
            "missing_cells": f"固定相 {validated_fc['facet']} を含む基本セルに欠測があるため集約できません（完全均衡交差が必要）。",
            "duplicate_cells": f"固定相 {validated_fc['facet']} を含めても同一セルに重複行があります。採点回等の列を確認してください。",
            "insufficient_levels": f"固定相 {validated_fc['facet']} または選択した相の水準数が不足しています（2水準以上必要）。",
            "invalid_scores": "観測得点に空欄または数値でない値が含まれています。",
            "invalid_labels": "相のラベルに空欄または表記揺れがあります。",
            "unsupported_weights": "Weight列はすべて1である必要があります。",
        }
        return dict(
            ok=False, status="incomplete", reason_code=prep_reason, observed_n={}, extra_facets=[],
            summary_ja="設計確認：" + reason_ja_map.get(prep_reason, reason_en),
            summary_en="Design check: " + reason_en,
        )

    work, design, reason = gd._prepare_g_d_data(prepared_df, object_facet, random_facets, score_col)
    if not reason and work is not None:
        levels = design["levels"]
        dims = " × ".join(f"{f} {levels[f]}" for f in [object_facet, *random_facets])
        n_cells = int(design["n_observations"])
        if fc_meta is None:
            ja = f"設計確認OK：{dims}（{n_cells:,}セル・欠測0・重複0）"
            en = f"Balanced crossed design ready: {dims} ({n_cells:,} cells, 0 missing, 0 duplicates)"
        elif fc_meta["mode"] == "level":
            ja = f"設計確認OK（{fc_meta['facet']} = {fc_meta['level']} を抽出）：{dims}（{n_cells:,}セル・欠測0）"
            en = f"Balanced slice ready ({fc_meta['facet']} = {fc_meta['level']}): {dims} ({n_cells:,} cells, 0 missing)"
        else:
            mode_ja = "合計" if fc_meta["mode"] == "sum" else "平均"
            ja = f"設計確認OK（{fc_meta['facet']} {fc_meta['n_fixed_levels']}水準の完全均衡を確認し{mode_ja}得点へ集約）：{dims}（{n_cells:,}セル）"
            en = f"Balanced {fc_meta['mode']} composite ready across {fc_meta['n_fixed_levels']} {fc_meta['facet']} levels: {dims} ({n_cells:,} cells)"
        return dict(
            ok=True, status="ready", reason_code="", observed_n=dict(design["observed_n"]),
            extra_facets=[], summary_ja=ja, summary_en=en,
        )

    if reason == "duplicate_cells" and validated_fc is None:
        used = {object_facet, score_col, *random_facets, "Weight"}
        extra = []
        for col in data.columns:
            if col not in used:
                n_lv = int(data[col].dropna().astype(str).str.strip().replace("", np.nan).dropna().nunique())
                if n_lv >= 2:
                    extra.append((col, n_lv))
        if extra:
            desc_ja = "、".join(f"{c}（{n}水準）" for c, n in extra)
            desc_en = ", ".join(f"{c} ({n} levels)" for c, n in extra)
            return dict(
                ok=False, status="duplicate_extra_facets", reason_code="duplicate_cells", observed_n={}, extra_facets=extra,
                summary_ja=f"同一セルに複数の評定があります（未選択の相：{desc_ja}）。下の「固定相の扱い」で1水準の抽出または完全均衡の合計／平均集約を指定してください。",
                summary_en=f"Multiple ratings per cell (unselected facet: {desc_en}). Choose single-level slice or verified balanced sum/mean composite under Fixed-facet handling below.",
            )

    expected = design.get("n_expected_cells", 0)
    obs = len(prepared_df) if isinstance(prepared_df, pd.DataFrame) else 0
    reason_en = gd._GD_INPUT_REASONS.get(reason, reason)
    reason_ja_map = {
        "duplicate_cells": "同一セルに複数の観測があります。反復評定を区別するか、固定相の扱いを指定してください。",
        "missing_cells": f"欠測セルがあるため完全均衡交差を満たしません（観測 {obs:,} / 期待 {expected:,} セル；欠測は0点とみなしません）。",
        "insufficient_levels": "測定対象および各ランダム相にはそれぞれ2水準以上が必要です。",
        "invalid_scores": "観測得点に空欄または数値でない値が含まれています。",
        "invalid_labels": "相のラベルに空欄または表記揺れがあります。",
        "unsupported_weights": "Weight列はすべて1である必要があります。",
    }
    return dict(
        ok=False, status="incomplete", reason_code=reason, observed_n={}, extra_facets=[],
        summary_ja="設計確認：" + reason_ja_map.get(reason, reason_en),
        summary_en="Design check: " + reason_en,
    )


def _run_gd(data, settings):
    if settings.get("method") == "minque0":
        result = unbalanced_gd.study(data, settings)
        return dict(settings=settings, result=result,
                    analysis_id=project.gd_analysis_identity(data, settings, result["calculation_version"]))
    if "score_cols" in settings:
        result = multivariate_gd.study(data, settings)
        return dict(settings=settings, result=result,
                    analysis_id=project.gd_analysis_identity(data, settings, result["calculation_version"]))
    arguments = {k: v for k, v in settings.items() if k not in {"selected_plan", "coefficient_intervals", "method"}}
    result = gd.compute_generalizability_from_data(data, **arguments)
    if result["available"]:
        counts = settings["selected_plan"] or result["design"]["observed_n"]
        coefficients = gd._g_phi_from_variance_components(
            result["variance_components"],
            object_facet=settings["object_facet"],
            facet_observations=counts,
        )
        plans = result["d_study"]
        in_grid = np.logical_and.reduce([plans[f].eq(n) for f, n in counts.items()]).any()
        if not in_grid:
            extra_row = pd.DataFrame([{
                **counts,
                "G": float(coefficients["G"]),
                "Phi": float(coefficients["Phi"]),
                "IsObservedDesign": bool(counts == result["design"]["observed_n"]),
            }])
            result["d_study"] = (
                pd.concat([plans, extra_row], ignore_index=True)
                .sort_values(list(settings["random_facets"]), kind="mergesort")
                .reset_index(drop=True)
            )
        result["selected_plan"] = {**counts, **gd._g_d_error_row(coefficients)}
    gd_intervals.add_intervals(result, settings.get("coefficient_intervals"))
    return dict(settings=settings, result=result,
                analysis_id=project.gd_analysis_identity(data, settings, result["calculation_version"]))


def _resolve_column_aliases(kwargs: dict) -> dict:
    out = dict(kwargs)
    for alias, canonical in (("person", "person_col"), ("facets", "facet_cols"), ("score", "score_col")):
        if alias in out:
            if canonical in out and out[canonical] is not None and out[alias] is not None:
                raise ValueError(f"Specify either {alias} or {canonical}, not both")
            val = out.pop(alias)
            if out.get(canonical) is None:
                out[canonical] = val
    return out


def _resolve_facet_design(data, settings, *, joint_settings=None):
    if settings.get("design") is None:
        return
    record = design_formula.parse_design(settings["design"])
    for key in ("facet_cols", "facet_interactions", "dummy_facets"):
        if settings.get(key) is not None:
            raise ValueError(f"Specify the facet design once: use either design or {key}, not both")
    if isinstance(data, pd.DataFrame):
        for name in record["facet_cols"]:
            if name not in data.columns:
                raise ValueError(f"design facet {name!r} is not a column of the input data. "
                                 f"Available columns are {names(data.columns)}.")
    if record["interactions"]:
        if joint_settings is not None:
            raise ValueError("Specify the facet design once: design already names an interaction; do not also pass joint_settings")
        if settings.get("method", "JMLE") != "JMLE":
            raise ValueError(
                "In-model facet interactions are JMLE-only in this phase; "
                "for fixed-SD MML use joint_settings instead of naming "
                "the interaction in design")
        settings["facet_interactions"] = record["interactions"]
    if record["dummy_facets"]:
        settings["dummy_facets"] = record["dummy_facets"]
    settings.update(facet_cols=record["facet_cols"], design=record)


def check_design(
    data,
    *,
    workflow="mfrm",
    person_col=None,
    facet_cols=None,
    design=None,
    score_col=None,
    rating_min=None,
    rating_max=None,
    step_facet=None,
    noncenter_facet="Person",
    positive_facets=None,
    anchors=None,
    group_anchors=None,
    gd_settings=None,
    person=None,
    facets=None,
    score=None,
) -> dict:
    """Check MFRM connectivity, structural rank and category support or G/D balance.

    For MFRM, ``design=`` accepts the same facet formula as ``fit()``,
    including JMLE interaction terms in the structural rank audit. With
    both rubric endpoints supplied and a full-rank assignment, also check
    JMLE rank after removing unconstrained persons at extreme totals.
    The assignment counts and connectivity still use all valid ratings.
    For G/D, reuse the same gd_settings as in fit(). Its column choices
    take precedence over separate arguments. Conflicting choices warn.
    """
    if workflow not in {"mfrm", "gd"}:
        raise ValueError("Choose the MFRM or observed-score G/D workflow")
    resolved = _resolve_column_aliases(
        dict(person_col=person_col, facet_cols=facet_cols, score_col=score_col,
             person=person, facets=facets, score=score, design=design)
    )
    if design is not None and workflow == "gd":
        raise ValueError("design is available for the MFRM workflow only")
    _resolve_facet_design(data, resolved)
    p_col = resolved.get("person_col")
    f_cols = resolved.get("facet_cols")
    s_col = resolved.get("score_col")

    if workflow == "gd":
        cfg = dict(gd_settings or {})
        columns = (
            ("person" if person is not None else "person_col", "object_facet", p_col),
            ("facets" if facets is not None else "facet_cols", "random_facets", f_cols),
            ("score" if score is not None else "score_col", "score_cols" if "score_cols" in cfg else "score_col", s_col),
        )
        for arg, key, value in columns:
            if key not in cfg:
                cfg[key] = "Score" if key == "score_col" and value is None else value
            elif value is not None:
                selected = cfg[key]
                if key == "random_facets" and isinstance(value, (list, tuple)) and isinstance(selected, (list, tuple)):
                    value, selected = tuple(value), tuple(selected)
                if key == "score_cols" or value != selected:
                    warnings.warn(f"G/D uses gd_settings[{key!r}] and ignores {arg}={value!r}. "
                                  "Supply the column selection once.", UserWarning, stacklevel=2)
        if any(k in cfg for k in ("method", "missing", "nesting", "score_cols")):
            cfg = _gd_settings(cfg)
        if cfg.get("method") == "minque0":
            work, design, excluded, reason = unbalanced_gd.prepare(data, cfg)
            audit = {}
            if not reason:
                audit, _, _, _ = unbalanced_gd.kernel_audit(work, design)
                if not audit["identified"]:
                    reason = "unidentified_components"
            return dict(workflow="gd", ok=not reason, status="identified" if not reason else "withheld",
                        reason_code=reason, design=design, observed_n=design.get("observed_n", {}),
                        estimation=audit, excluded_rows=excluded, score_columns=design["score_columns"],
                        summary=unbalanced_gd.REASONS.get(reason, "MINQUE(0) covariance components are identifiable; intervals remain withheld."),
                        summary_ja="成分の識別監査を実施しました。観測配置と欠測処理、D配置の指定を確認してください。")
        if "score_cols" in cfg:
            _, design, reason = multivariate_gd.prepare(data, cfg)
            return dict(workflow="gd", ok=not reason, status="balanced" if not reason else "incomplete",
                        reason_code=reason, observed_n=design.get("observed_n", {}), extra_facets=[],
                        zero_variance_levels={}, score_columns=cfg["score_cols"],
                        summary_ja=("全ての得点が同じ完全均衡交差セルにそろっています。" if not reason
                                    else "多変量G/Dの入力を確認してください：" + reason),
                        summary=gd._GD_INPUT_REASONS.get(reason, "All scores share the same complete balanced crossed cells."))
        obj_col = cfg["object_facet"]
        rf_cols = cfg["random_facets"]
        sc_col = cfg["score_col"]
        fc = cfg.get("fixed_condition")
        prev = preview_gd_design(data, object_facet=obj_col, score_col=sc_col, random_facets=rf_cols, fixed_condition=fc)
        zv_map: dict[str, list[str]] = {}
        if prev["ok"] and isinstance(data, pd.DataFrame) and not data.empty:
            prep_df, prep_r, _ = prepare_gd_input_data(
                data,
                dict(object_facet=obj_col, random_facets=list(rf_cols), score_col=sc_col, fixed_condition=fc),
            ) if fc is not None else (data, "", None)
            if not prep_r:
                work, _, w_r = gd._prepare_g_d_data(prep_df, obj_col, list(rf_cols), sc_col)
                if not w_r and work is not None:
                    for col in [obj_col, *rf_cols]:
                        stds = work.groupby(col, observed=True)[sc_col].std(ddof=0)
                        z_lvs = sorted(str(lv) for lv, v in stds.items() if pd.notna(v) and float(v) == 0.0)
                        if z_lvs:
                            zv_map[str(col)] = z_lvs
        summary_en = str(prev["summary_en"])
        if zv_map:
            desc = "; ".join(f"{f}: {', '.join(lvs)}" for f, lvs in zv_map.items())
            summary_en += f" Note: zero-variance level(s) detected ({desc})."
        return dict(
            workflow="gd",
            ok=bool(prev["ok"]),
            status=str(prev["status"]),
            reason_code=str(prev["reason_code"]),
            observed_n=dict(prev["observed_n"]),
            extra_facets=list(prev["extra_facets"]),
            zero_variance_levels=zv_map,
            summary=summary_en,
            summary_ja=str(prev["summary_ja"]),
        )

    bounds = None
    if (rating_min is None) != (rating_max is None):
        raise ValueError("Specify both rating_min and rating_max together, or omit both")
    if rating_min is not None:
        if not basic._is_int(rating_min) or not basic._is_int(rating_max) or int(rating_min) >= int(rating_max):
            raise ValueError("Specify integer minimum/maximum scores with minimum < maximum")
        bounds = (int(rating_min), int(rating_max))

    f_cols_list = list(f_cols or [])
    norm_nc, norm_pos = "Person", []
    if p_col and f_cols_list and isinstance(data, pd.DataFrame) and all(c in data.columns for c in [p_col, *f_cols_list]):
        norm_nc, norm_pos = basic.normalize_scale_orientation(
            noncenter_facet=noncenter_facet,
            positive_facets=positive_facets,
            person_col=p_col,
            facet_cols=f_cols_list,
        )

    prev = preview_mfrm_connectivity(
        data,
        person_col=p_col,
        facet_cols=f_cols if isinstance(f_cols, str) else f_cols_list,
        score_col=s_col,
        anchors=anchors,
        group_anchors=group_anchors,
        noncenter_facet=norm_nc,
        positive_facets=norm_pos,
        facet_interactions=resolved.get("facet_interactions"),
        dummy_facets=resolved.get("dummy_facets"),
        calibration_bounds=bounds,
    )
    conn_ok = bool(prev["ok"])
    can_check_categories = prev["status"] not in {"missing_data", "incomplete_selection", "invalid_input", "score_out_of_range"}
    cat_ok = can_check_categories and prev["status"] != "insufficient_data"
    unused_cats: list[int] = []
    unsupported_internal: list[int] = []
    unobserved_boundary: list[int] = []
    single_cat_levels: dict[str, list[str]] = {}
    step_owner_gaps: dict[str, list[int]] = {}
    status = str(prev["status"])
    summary_en = str(prev["summary_en"])
    summary_ja = str(prev["summary_ja"])

    if can_check_categories:
        f_list = list(f_cols or [])
        data = rating_frame(data, s_col)
        if ignored_weight(data, p_col, f_list, s_col):
            summary_en += " " + WEIGHT_NOTE
            summary_ja += " " + WEIGHT_NOTE_JA
        audit = engine.build_response_data_audit(data, person_col=p_col, facet_cols=f_list, score_col=s_col)
        retained = data.loc[audit["rows"]["IncludedInLikelihood"].to_numpy(dtype=bool)]
        scores = pd.to_numeric(retained[s_col], errors="coerce").dropna().round()
        for col_label, col_name in [("Person", p_col), *[(f, f) for f in f_list]]:
            nunq = scores.groupby(retained[col_name].astype(str).str.strip(), observed=True).nunique()
            ones = sorted(str(lv) for lv, cnt in nunq.items() if int(cnt) == 1)
            if ones:
                single_cat_levels[str(col_label)] = ones

        if bounds is not None:
            rmin, rmax = bounds
            vc = scores.value_counts()
            unused_cats = [c for c in range(rmin, rmax + 1) if int(vc.get(c, 0)) == 0]
            unsupported_internal = [c for c in range(rmin + 1, rmax) if int(vc.get(c, 0)) == 0]
            unobserved_boundary = [c for c in (rmin, rmax) if int(vc.get(c, 0)) == 0]
            if step_facet is not None:
                if step_facet not in f_list:
                    raise ValueError("PCM step_facet must be one of the selected facet columns")
                sf_s = retained[step_facet].astype(str).str.strip()
                for lv in sorted(sf_s.unique()):
                    lvc = scores.loc[sf_s.eq(lv)].value_counts()
                    missing_lv = [c for c in range(rmin, rmax + 1) if int(lvc.get(c, 0)) == 0]
                    if missing_lv or int((lvc > 0).sum()) < 2:
                        step_owner_gaps[str(lv)] = missing_lv
            if unsupported_internal or unobserved_boundary or step_owner_gaps:
                cat_ok = False
                if conn_ok:
                    status = "unsupported_categories"
                if unused_cats:
                    summary_en += " " + _missing_score_message(unused_cats)
                    summary_ja += f"全体で使われていない評点は {names(unused_cats)} です。"
                # Do not list a globally unused score again for every step owner.
                unused = set(unused_cats)
                local = {lv: [c for c in gap if c not in unused]
                         for lv, gap in step_owner_gaps.items() if len(gap) > len(unused)}
                if local:
                    lv, scores = next(iter(local.items()))
                    summary_en += " " + _missing_score_message(scores, (step_facet, lv), len(local) - 1)
                    summary_ja += f"{step_facet} {lv} で使われていない評点は {names(scores)} です。"
                    if len(local) > 1:
                        summary_ja += f"ほかに {len(local) - 1} 水準で未使用の評点があります。"
    calibration = prev.get("jmle_calibration")
    calibration_ok = calibration is None or calibration["nullity"] == 0
    if not calibration_ok:
        if calibration["nullity"] is None:
            status = "jmle_calibration_rank_unverified"
            summary_en += " JMLE calibration rank could not be verified after excluding extreme scores."
            summary_ja += "極端得点者を除いた後のJMLEの識別性は未確認です。"
        else:
            status = "jmle_calibration_rank_deficient"
            summary_en += " " + jmle_boundary.CALIBRATION_MESSAGE
            summary_ja += "全評定が最低点または満点で能力に制約のない対象者を除くと、JMLEでは一部の効果を識別できません。"
    return dict(
        workflow="mfrm",
        ok=bool(conn_ok and cat_ok and calibration_ok),
        jmle_calibration=calibration,
        connectivity_ok=conn_ok,
        category_support_ok=cat_ok,
        status=status,
        included_rows=int(prev.get("included", 0)),
        excluded_rows=int(prev.get("excluded", 0)),
        density_pct=float(prev.get("density_pct", 0.0)),
        nullity=prev.get("nullity"),
        component_counts=dict(prev.get("component_counts") or {}),
        disconnected_facets=list(prev.get("disconnected_facets") or []),
        repeated_cell_rows=int(prev.get("repeated_cell_rows", 0)),
        omitted_facet_candidates=list(prev.get("omitted_facet_candidates") or []),
        unused_categories=unused_cats,
        unsupported_internal_categories=unsupported_internal,
        unobserved_boundary_categories=unobserved_boundary,
        step_owner_gaps=step_owner_gaps,
        single_category_levels=single_cat_levels,
        noncenter_facet=norm_nc,
        positive_facets=norm_pos,
        summary=summary_en,
        summary_ja=summary_ja,
    )


def run_analysis(data, *, workflow="mfrm", bias_requests=None, interval_requests=None,
                 gd_settings=None, drift_settings=None, joint_settings=None, progress=None, outputs=None, **fit_settings):
    """Compute once in a worker and archive settings, failure states and provenance.

    An unsupported G/D design is a retained unavailable result. Interval review
    failures do not discard a fitted calibration or silently refit it.
    """
    request_progress = progress
    progress = progress or (lambda phase: None)
    if not isinstance(data, pd.DataFrame):
        raise ValueError("An input data frame is required")
    if workflow not in {"mfrm", "gd", "drift"}:
        raise ValueError("Choose the MFRM, observed-score G/D or drift workflow")
    if drift_settings is not None and workflow != "drift":
        raise ValueError("drift_settings requires workflow='drift'")
    gd_settings = _gd_settings(gd_settings) if gd_settings is not None else None
    if workflow == "drift":
        from . import drift
        if (fit_settings or bias_requests or interval_requests or joint_settings is not None
                or gd_settings is not None or outputs or outputs is None):
            raise ValueError("Standalone drift accepts only drift_settings")
        progress("drift")
        entry = drift.fit(data, drift_settings)
        analysis = dict(kind="drift-analysis-v1", analysis_id=project.drift_identity(data, entry["settings"]),
            created_at=datetime.now(timezone.utc).isoformat(), source=basic._source_versions(),
            input_data=data.copy(deep=True), drift_analysis=entry,
            scope=dict(includes_input=True, optimizer_checkpoint=False, mfrm_fitted=False))
    elif workflow == "gd":
        if fit_settings or bias_requests or interval_requests or joint_settings is not None or gd_settings is None:
            raise ValueError("Standalone G/D requires G/D settings, without MFRM requests")
        progress("generalizability")
        entry = _run_gd(data, gd_settings)
        analysis = dict(kind="gd-analysis-v2", analysis_id=entry["analysis_id"],
            created_at=datetime.now(timezone.utc).isoformat(), source=basic._source_versions(),
            input_data=data.copy(deep=True), gd_analysis=entry,
            scope=dict(includes_input=True, optimizer_checkpoint=False, mfrm_fitted=False))
    else:
        fit_settings = _resolve_column_aliases(fit_settings)
        _resolve_facet_design(data, fit_settings, joint_settings=joint_settings)
        required = {"person_col": "person", "facet_cols": "facets (or design)", "score_col": "score",
                    "rating_min": "rating_min", "rating_max": "rating_max"}
        missing = [name for key, name in required.items() if key not in fit_settings]
        if missing:
            raise TypeError(f"fit() requires {', '.join(missing)}.")
        if isinstance(data, pd.DataFrame) and not data.empty:
            bounds = (fit_settings["rating_min"], fit_settings["rating_max"])
            issue = column_issue(data.columns, fit_settings["person_col"], fit_settings["facet_cols"],
                                 fit_settings["score_col"], bounds if all(map(basic._is_int, bounds)) else None)
            if issue:
                raise ValueError(issue[0])
        if fit_settings.get("method") == "FACETS":
            fit_settings["method"] = "JMLE"
            if fit_settings.get("facets_xtreme") is None:
                fit_settings["facets_xtreme"] = 0.3
        if isinstance(fit_settings.get("quad_points"), str) and fit_settings["quad_points"] in ("auto", "adaptive"):
            fit_settings.setdefault("reltol", 1e-11)
        facets = list(fit_settings.get("facet_cols") or [])
        biases = _bias_requests(bias_requests, ["Person", *facets])
        requested_intervals = _interval_requests(interval_requests, facets, fit_settings.get("method", "JMLE"))
        joint_settings = joint.settings(joint_settings, facets, fit_settings.get("method", "JMLE"))
        analysis = basic.run_basic_analysis(data, **fit_settings, progress=progress, outputs=outputs,
                                            _joint_requested=joint_settings is not None)
        return complete_requests(analysis, bias_requests=biases, interval_requests=requested_intervals,
                                 gd_settings=gd_settings, joint_settings=joint_settings, progress=request_progress)
    analysis["content_fingerprint"] = project.content_fingerprint(analysis)
    project.validate_analysis(analysis)
    return analysis


def _checked_progress(source, callback):
    # Supplementary analyses share retained input and result objects with their
    # source. Do not seal a callback's edits into the new analysis by accident.
    original = source.get("content_fingerprint")

    def notify(phase):
        callback(phase)
        if (source.get("content_fingerprint") != original
                or project.content_fingerprint(source) != original):
            raise project.ProjectError("Analysis content changed during a progress callback")

    return notify


def complete_requests(analysis, *, bias_requests=None, interval_requests=None,
                      gd_settings=None, joint_settings=None, progress=None, outputs=None):
    """Add explicit supplementary requests without refitting the base model.

    Bias cells and joint models perform their documented separate fits.
    The source envelope and its previously saved sections remain unchanged.
    """
    if progress is not None:
        progress = _checked_progress(analysis, progress)
    if not any((bias_requests, interval_requests, gd_settings is not None, joint_settings is not None)):
        return basic.complete_analysis(analysis, outputs=outputs, progress=progress) if outputs is not None else analysis
    project.validate_analysis(analysis)
    project.require_reportable_input(analysis)
    if "result" not in analysis:
        raise ValueError("Supplementary MFRM requests require an MFRM fit")
    cfg = analysis["result"]["config"]
    facets = cfg["facet_names"]
    biases = _bias_requests(bias_requests, ["Person", *facets])
    requested_intervals = _interval_requests(interval_requests, facets, cfg["method"])
    # Keep the last occurrence within this call. A later call can recheck saved evidence.
    unique = []
    for request in reversed(requested_intervals):
        if request not in unique:
            unique.append(request)
    unique.reverse()
    derived = contrast_intervals.derived(cfg)
    # Reject invalid contrasts before starting diagnostics or separate bias fits.
    # A fixed-SD pair can instead retain an explicit unavailable result.
    for request in unique:
        if derived or "contrasts" in request:
            contrast_intervals.validate_request(cfg, request)
    joint_settings = joint.settings(joint_settings, facets, cfg["method"])
    if joint_settings is not None:
        if cfg.get("adaptive_quadrature"):
            raise ValueError("Joint interactions require a common quadrature grid")
        basic.require_fixed_population(cfg.get("population_prior_sd", 1.),
                                       estimate_sd=cfg.get("estimate_population_sd", False),
                                       estimate_mean=bool(cfg.get("population_formula")))
    gd_settings = _gd_settings(gd_settings) if gd_settings is not None else None
    if outputs is not None:
        analysis = basic.complete_analysis(analysis, outputs=outputs, progress=progress)
    progress = progress or (lambda phase: None)
    analysis = dict(analysis, scope=dict(analysis["scope"]),
                    bias_analyses=list(analysis.get("bias_analyses", [])),
                    interval_analyses=contrast_intervals.entries(analysis))
    analysis.pop("jmle_contrasts", None)
    if analysis["kind"] == "basic-rsm-jmle-v1":
        analysis["kind"] = "mfrm-analysis-v2"
    diagnostics = dict(analysis.get("diagnostics", {}))
    if cfg["method"] == "MML" and (biases or (unique and derived)):
        from . import numerical_qualification
        if numerical_qualification.retained_record(analysis["result"]) is None:
            progress("numerical_review")
            analysis["result"] = dict(analysis["result"], numerical_review=numerical_qualification.compute(analysis["result"]))
    if biases:
        if "obs" not in diagnostics:
            diagnostics["obs"] = engine.compute_obs_table(analysis["result"])
        pairs = {_bias_pair(s) for s in biases}
        analysis["bias_analyses"] = [e for e in analysis["bias_analyses"] if _bias_pair(e["settings"]) not in pairs]
    for settings in biases:
        progress("bias")
        output = bias.estimate_bias_interaction(analysis["result"], diagnostics, **settings)
        analysis["bias_analyses"].append(dict(analysis_id=analysis["analysis_id"], settings=settings, result=output))
    analysis["scope"]["bias_refits"] = bool(analysis["bias_analyses"])
    precision_cache = {}
    comparison_cache = {}
    analysis["interval_analyses"] = [e for e in analysis["interval_analyses"] if e["settings"] not in unique]
    for settings in unique:
        progress("intervals")
        if derived:
            entry = dict(record=None, status="derived", reason="")
        else:
            try:
                record = intervals.compute_structural_intervals(
                    analysis["result"], comparison_cache=comparison_cache, **settings)
                entry = dict(record=record, status="computed", reason="")
            except ValueError as exc:
                reason = contrast_intervals.level_error(cfg, settings) or str(exc)
                entry = dict(record=None, status="unavailable", reason=reason)
            except Exception as exc:
                entry = dict(record=None, status="failed", reason=f"{type(exc).__name__}: {exc}")
        if cfg["method"] == "MML" and (settings.get("difference") or settings.get("contrasts")):
            entry["precision_notices"] = interval_precision.check(analysis["result"], settings, entry, precision_cache)
        analysis["interval_analyses"].append(dict(analysis_id=analysis["analysis_id"], settings=settings, **entry))
    comparison_cache.clear()  # Release any cached exception tracebacks and their fit data.
    if joint_settings is not None:
        progress('joint_interaction')
        try:
            record = joint.fit_joint_interaction(analysis['result'], **joint_settings)
            entry = dict(record=record, status='computed', reason='')
        except ValueError as exc:
            entry = dict(record=None, status='unavailable', reason=str(exc))
        except Exception as exc:
            entry = dict(record=None, status='failed', reason=f'{type(exc).__name__}: {exc}')
        analysis['joint_analysis'] = dict(analysis_id=analysis['analysis_id'], settings=joint_settings, **entry)
    if gd_settings is not None:
        progress("generalizability")
        analysis["gd_analysis"] = _run_gd(analysis["input_data"], gd_settings)
    analysis["qualification_at_save"] = basic.qualification_snapshot(analysis["result"])
    # Only reuse the digest just computed on the new, private dictionary.
    # Validation of the incoming analysis above always computes its own.
    fingerprint = project.content_fingerprint(analysis)
    analysis["content_fingerprint"] = fingerprint
    project.validate_analysis(analysis, _computed_fingerprint=fingerprint)
    return analysis


def _interval_text(lower, upper):
    """Round for reading without losing sign or collapsing distinct limits."""
    lo, hi = f"{lower:.3f}", f"{upper:.3f}"
    if (float(lo) == float(hi) or (lower != 0 and float(lo) == 0)
            or (upper != 0 and float(hi) == 0)):
        lo, hi = repr(float(lower)), repr(float(upper))
    return f"[{lo}, {hi}]"


def _interval_labels(table):
    return [_interval_text(row.Lower, row.Upper) if row.CIEligible else ""
            for row in table.itertuples()]


def _category_hold(reason):
    return reason in (output_qualification.UNOBSERVED_OWNER_ENDPOINT_HOLD_REASON,
                      output_qualification.UNOBSERVED_BOUNDARY_CATEGORY_HOLD_REASON,
                      output_qualification.CATEGORY_UNSUPPORTED_HOLD_REASON) or (
        isinstance(reason, str) and "category_and_endpoint_support" in reason)


def category_gap(result):
    """Identify an absent score using exactly the rows used by the boundary audit."""
    missing = {}
    output_qualification.audit_boundary_and_support(result, missing_scores=missing)
    if not missing:
        return ""
    key, (scores, count) = next(iter(missing.items()))
    return _missing_score_message(scores, key, len(missing) - 1, count=count)


def _missing_score_message(scores, key=None, n=0, *, count=None):
    if count is None:
        count = len(scores)
    where = " for " + " ".join(key) if key else ""
    numbers = ", ".join(map(str, scores[:3]))
    if count > 3:
        numbers += f" and {count-3} more"
    if count == 1:
        message = f"Score {numbers} was never observed{where}."
    else:
        message = f"Scores {numbers} were never observed{where}."
    if n:
        message += f" {n} other {'level has' if n == 1 else 'levels have'} missing categories."
    return message


def _interval_table(analysis, entry, *, extended=False, display=False, common_gap=""):
    if entry["status"] == "derived":
        table, note = contrast_intervals.table(analysis, entry["settings"])
        table["Interval"] = _interval_labels(table)
    else:
        try:
            if entry["status"] != "computed":
                raise ValueError(entry["reason"])
            if "contrasts" in entry["settings"]:
                raw_iv = intervals.read_structural_intervals(analysis["result"], entry["record"])
                table, note = contrast_intervals.table(analysis, entry["settings"], structural=raw_iv)
            else:
                table, note = intervals.publication_table(analysis["result"], entry["record"])
                # Format the caption here. Editing the numerical module would invalidate
                # the source fingerprint of every saved fixed-SD interval.
                _, separator, detail = note.partition("%: ")
                if separator:
                    note = _interval_percent(entry["settings"]["level"]) + separator + detail
                raw_iv = pd.DataFrame(entry["record"]["table"])
                for col in ("Estimate", "SE", "Lower", "Upper"):
                    table[col] = raw_iv[col].astype(float)
                table["IntervalLevel"] = raw_iv["CI_Level"]
                table["CIEligible"] = raw_iv["CIEligible"]
                table["CoverageQualified"] = raw_iv["CoverageQualified"]
                table["Reason"] = raw_iv["Reason"].astype(str)
            table["Interval"] = _interval_labels(table)
            if extended:
                table["SupportsFormalInference"] = False
        except ValueError as exc:
            if "contrasts" in entry["settings"]:
                table, note = contrast_intervals.table(analysis, entry["settings"], hold_reason=str(exc))
                table["Interval"] = _interval_labels(table)
            else:
                # No numerical record exists. Recover only the requested labels,
                # in subtraction order, or each fitted level for a facet request.
                settings = entry["settings"]
                facet, pair = settings["facet"], settings.get("difference")
                targets = [" − ".join(pair)] if pair else analysis["result"]["config"]["facet_levels"][facet]
                table = pd.DataFrame(dict(Target=targets, Facet=facet, IntervalLevel=settings["level"],
                                          Use="Withheld", Reason=str(exc), CIEligible=False, CoverageQualified=False))
                if extended:
                    table["SupportsFormalInference"] = False
                pct = _interval_percent(settings["level"])
                note = f"Requested level {pct}%. The fixed-SD MML interval check was unavailable."
            if explanation := _anchor_interval_hold(analysis, str(exc)):
                note = explanation + " " + note
    note += contrast_intervals.assignment_support(analysis["result"], entry["settings"], table)
    if entry["settings"].get("difference"):
        facet = entry["settings"]["facet"]
        positive = analysis["result"]["config"]["facet_signs"][facet] > 0
        direction = "higher" if positive else "lower"
        note += (f" A positive coefficient difference favors {direction} scores for the first level"
                 " when other model terms are held constant.")
    gap = ""
    if any(_category_hold(r) for r in table.Reason.unique()):
        gap = common_gap or category_gap(analysis["result"])
        if gap:
            note += " " + gap
    if display:
        # Shorten only the private view. Public tables retain the reason codes.
        held = table.Use.eq("Withheld")
        if held.any():
            table.loc[held, "Reason"] = table.loc[held, "Reason"].map(
                lambda r: gap if gap and _category_hold(r) else _brief_hold(analysis, r))
    for item in interval_precision.notices(analysis["result"], entry, table):
        note += f" {item['target']}. " + interval_precision.warning(item, detail=True)
    return table, note


def _brief_number(x):
    return f"{x:.3f}" if x == 0 or abs(x) >= .01 else f"{x:.3g}"


def _brief_interval(row):
    lo, hi = _brief_number(row.Lower), _brief_number(row.Upper)
    return row.Interval if lo == hi else f"[{lo}, {hi}]"


def _interval_percent(level):
    # Preserve the requested decimal level without rounding it up to 100%.
    return format(Decimal(str(level)), "%").removesuffix("%")


def _anchor_interval_hold(analysis, reason):
    if reason == "Reference excludes regression, dummy facets and penalties":
        model = analysis["result"]["config"].get("population_model", {})
        settings = analysis["fit_settings"]
        if (model.get("enabled") and model.get("intercept") and not model.get("terms")
                and (settings.get("anchors") or settings.get("group_anchors"))):
            return "This fit uses anchors and estimates the population mean. The interval check excludes both."
    return ""


def _brief_hold(analysis, reason, *, fallback='See tables("intervals") for the reason.'):
    if explanation := _anchor_interval_hold(analysis, reason):
        return explanation
    if reason == contrast_intervals.REASONS["stationarity_unverified"]:
        return "The interval convergence check failed. Refit with a smaller reltol."
    if reason == output_qualification.MML_DISCONNECTED_HOLD_REASON:
        return "No observed ratings link the groups."
    if reason and ("covariance_change" in reason or "quadrature_score_shift" in reason):
        return "The estimate or its uncertainty changed with numerical precision."
    if reason and ("optimizer" in reason or "scaled_gradient" in reason or "stationarity" in reason):
        return "The fit did not pass the convergence check."
    if reason and ("_" not in reason and len(reason) < 100):
        return reason
    return fallback


def interval_overview(analysis, frames=None):
    """Summarize the requested targets using the same current checks as tables()."""
    entries = contrast_intervals.entries(analysis)
    if not entries:
        return []
    if frames is None:
        frames = (_interval_table(analysis, entry)[0] for entry in entries)
    labels = {"Withheld": "withheld", "Approximate": "exploratory", "Fixed": "fixed"}
    counts = dict.fromkeys(labels, 0)
    reasons, cautions, details = set(), set(), []
    for entry, table in zip(entries, frames, strict=True):
        settings = entry["settings"]
        pair = settings.get("difference")
        facet = settings["facet"]
        # Pair tables also contain the component levels in MML. Labels can collide.
        requested = table.tail(1) if pair else table
        if len(entries) == 1 and len(requested) == 1:
            row = requested.iloc[0]
            target = row.Target
            if target:
                details.append(("IntervalTarget", f"{facet} · {target}"))
            if row.Use == "Withheld":
                point = "retained" if pd.notna(row.get("Estimate")) else "withheld"
                details.append(("IntervalPointEstimate", point))
        for row in requested.itertuples():
            counts[row.Use] += 1
            if row.Use == "Withheld":
                reasons.add(row.Reason)
            support = getattr(row, "AssignmentSupport", "")
            if support in contrast_intervals.ASSIGNMENT_WARNINGS:
                cautions.add(contrast_intervals.ASSIGNMENT_WARNINGS[support])
        for item in interval_precision.notices(analysis["result"], entry, requested):
            cautions.add(interval_precision.warning(item))
    description = ", ".join(f"{count} {labels[key]}" for key, count in counts.items() if count)
    rows = [("RequestedIntervals", description), *details]
    if reasons:
        reason = (_brief_hold(analysis, next(iter(reasons))) if len(reasons) == 1
                  else 'Multiple reasons. See tables("intervals").')
        rows.append(("IntervalHoldReason", reason))
    if cautions:
        warning = " ".join(sorted(cautions))
        if sum(counts.values()) > 1:
            warning = warning.replace("This comparison", "At least one comparison")
        rows.append(("IntervalCaution", warning))
    return rows


def contrast_summary(analysis, *, common_gap=""):
    """Show explicitly requested comparisons without listing every fitted level."""
    lines = []
    count = held = sensitive = 0
    assignment_warnings = set()
    for entry in contrast_intervals.entries(analysis):
        settings = entry["settings"]
        if not (settings.get("difference") or settings.get("contrasts")):
            continue
        table, _ = _interval_table(analysis, entry, display=True, common_gap=common_gap)
        scale = "severity" if "contrasts" in settings else "coefficient"
        prefix = f'{settings["facet"]} {scale}'
        # Only the last row of a pair request is the comparison. A level name
        # can itself be identical to the generated comparison label.
        requested = table.tail(1) if settings.get("difference") else table
        notices = {item["target"]: item for item in interval_precision.notices(
            analysis["result"], entry, requested)}
        for row in requested.itertuples():
            status = getattr(row, "AssignmentSupport", "")
            if status in contrast_intervals.ASSIGNMENT_WARNINGS:
                assignment_warnings.add(status)
            count += 1
            if count > 3:
                held += int(row.Use == "Withheld")
                sensitive += int(row.Target in notices)
                continue
            label = f"{prefix} · {row.Target}"
            if row.CIEligible:
                bounds = _brief_interval(row)
                pct = _interval_percent(row.IntervalLevel)
                lines.append(f"{label} = {_brief_number(row.Estimate)} logits · {pct}% interval {bounds}")
                if row.Target in notices:
                    lines.append(interval_precision.warning(notices[row.Target]))
            elif row.Use == "Fixed":
                lines.append(f"{label} = {_brief_number(row.Estimate)} logits · Fixed by constraints")
            else:
                detail = "" if common_gap and row.Reason == common_gap else " " + row.Reason
                if "Estimate" in table and pd.isna(row.Estimate):
                    detail = " The point estimate is also withheld." + detail
                pct = _interval_percent(row.IntervalLevel)
                lines.append(f"{label} · Interval withheld.{detail} Requested level {pct}%.")
    if count > 3:
        details = [f'Showing 3 of {count} comparisons', 'See tables("intervals")']
        if held:
            details.append(f"{held} more withheld")
        if sensitive:
            details.append(f"Check {sensitive} more for numerical sensitivity near zero")
        lines.append(" · ".join(details))
    for status, warning in contrast_intervals.ASSIGNMENT_WARNINGS.items():
        if status in assignment_warnings:
            lines.append(warning if count == 1 else warning.replace("This comparison", "At least one comparison"))
    return lines


def current_additional_tables(analysis, *, extended: bool = False, include=None, _validated=False):
    """Reapply output guards to retained records, without estimation or ANOVA."""
    if not _validated:
        project.validate_analysis(analysis)
    include = include or (lambda title: True)
    tables = []
    for entry in analysis.get("bias_analyses", []):
        settings, result = entry["settings"], entry["result"]
        pair = settings["facet_a"] + " × " + settings["facet_b"]
        model_name = analysis["result"]["config"]["model"]
        if not include("Bias: " + pair):
            continue
        if extended:
            table = bias.bias_screening_table({pair: result}, analysis["result"])
            note = bias.bias_screening_caption(model_name, analysis["result"], (settings["facet_a"], settings["facet_b"]))
            if table is None:
                table = pd.DataFrame([dict(
                    Use="Unavailable",
                    SupportsFormalInference=False,
                    Reason=result.get("_skip_reason", "No computed cells"),
                )])
        else:
            table = bias._bias_table_for_publication({pair: result}, model_name, result=analysis["result"])
            note = bias._bias_table_caption(model_name)
            if table is None:
                table = pd.DataFrame([dict(Use="Unavailable", Reason=result.get("_skip_reason", "No computed cells"))])
        tables.append(("Bias: " + pair, table, note))
    for entry in contrast_intervals.entries(analysis):
        title = "Specified intervals: " + entry["settings"]["facet"]
        if include(title):
            table, note = _interval_table(analysis, entry, extended=extended)
            tables.append((title, table, note))
    if (entry := analysis.get("gd_analysis")) and any(include("G/D: " + name) for name in gd.GD_SECTION_ORDER):
        frame = gd.g_d_study_export_frame(entry["result"])
        by_section = {
            section: table.drop(columns="_section").dropna(axis=1, how="all")
            for section, table in frame.groupby("_section", sort=False)
        }
        ordered_sections = [s for s in gd.GD_SECTION_ORDER if s in by_section]
        ordered_sections += [s for s in by_section if s not in gd.GD_SECTION_ORDER]
        for section in ordered_sections:
            if not include("G/D: " + section):
                continue
            sec_table = by_section[section]
            note = gd.GD_SECTION_NOTES.get(section, gd._GD_CI_REASON)
            if "multivariate" in entry["result"]:
                note = multivariate_gd.CAUTION
            if entry["settings"].get("method") == "minque0":
                note = unbalanced_gd.CAUTION
            if entry["result"].get("coefficient_intervals"):
                note = note.replace(" Intervals for G and Phi are withheld.", "")
                note = note.replace("(interval_inference_allowed=False)", "(explicit normal-model interval assumptions)")
                if section in {"observed_coefficients", "selected_d_study", "d_study", "metadata"}:
                    note += " " + gd_intervals.CAUTION
            if section in {"observed_coefficients", "selected_d_study", "d_study"}:
                for coefficient in ("G", "Phi"):
                    if coefficient not in sec_table:
                        sec_table[coefficient] = np.nan
                        if entry["settings"].get("method") == "minque0":
                            note += f" {coefficient} is withheld; see its status and the design reason."
                        else:
                            note += f" {coefficient} is undefined because its denominator is zero."
            if section == "metadata" and entry["result"].get("reason_code") == "undefined_coefficients" and entry["result"].get("calculation_version") == "balanced_anova_v2":
                note += " This archived calculation withheld both coefficients. Rerun the G/D study to check each denominator separately."
            if (
                section == "variance_components"
                and "multivariate" not in entry["result"]
                and entry["settings"].get("method") != "minque0"
                and "RawVariance" in sec_table.columns
                and (pd.to_numeric(sec_table["RawVariance"], errors="coerce") < -1e-12).any()
            ):
                note = gd.GD_VARIANCE_NEGATIVE_NOTE
            tables.append(("G/D: " + section, sec_table, note))
    if (entry := analysis.get('joint_analysis')) and (include('Joint model: main effects and steps') or include('Joint interaction: '+entry['settings']['facet_a']+' × '+entry['settings']['facet_b'])):
        try:
            if entry['status'] != 'computed':
                raise ValueError(entry['reason'])
            table, note = joint.publication_table(analysis['result'], entry['record'])
            targets = entry['record']['targets']
            table.insert(1, 'Kind', [target['Kind'] for target in targets])
            table.insert(2, 'Ratings', pd.array([target['Ratings'] for target in targets], dtype='Int64'))
            note += ' Ratings counts observations per cell. An estimate for a zero-count cell depends on the fitted constraints.'
            pair = entry['settings'].get('difference')
            if pair and any(t['Ratings'] == 0 and [t['LevelA'], t['LevelB']] in pair for t in targets):
                note += ' The requested difference includes a cell with no ratings. Check the assignment and missingness before interpreting it.'
        except ValueError as exc:
            table, note = pd.DataFrame([dict(Use='Withheld', Reason=str(exc))]), joint.CAUTION
        tables.append(('Joint interaction: '+entry['settings']['facet_a']+' × '+entry['settings']['facet_b'], table, note))
        if entry['status'] == 'computed' and 'CIEligible' in table:
            tables.append(('Joint model: main effects and steps',
                pd.DataFrame(entry['record']['main_effects_and_steps']),
                'Point estimates from the separate joint model; baseline maps and tables retain the original main-effects fit.'))
    if "rater_dff" in analysis and any(include(title) for title in (rater_dff.TITLE, rater_dff.OVERLAP, rater_dff.SCORES, rater_dff.PLAN, rater_dff.GAPS)):
        tables.extend(rater_dff.tables(analysis))
    if "anchor_sensitivity" in analysis:
        tables.extend(anchor_sensitivity.tables(analysis, include=include))
    if include("Connectivity and Scale Linking") and (linking := _connectivity_and_anchor_table(analysis)):
        tables.append(linking)
    if include("Separation and Reliability by Facet") and (rel_tbl := _reliability_summary_table(analysis)):
        tables.append(rel_tbl)
    if include("Inter-rater Agreement and Krippendorff's Alpha") or any(include("Pairwise Agreement: " + f) for f in analysis.get("result", {}).get("config", {}).get("facet_names", [])):
        tables.extend(_agreement_and_alpha_tables(analysis))
    if include("Rescaled Measures (Umean / Uscale)") and (rescaled := _rescaled_measures_table(analysis)):
        tables.append(rescaled)
    if include("Fair Average Scores") and (fair := _fair_average_table(analysis)):
        tables.append(fair)
    if any(include(title) for title in ("Residual PCA: Eigenvalues and Stability", "Residual PCA: First-Contrast Loadings")):
        tables.extend(_pca_tables(analysis))
    return [(title, frame, note) for title, frame, note in tables if include(title)]


def _in_model_interaction_table(result):
    cells = result.get("interactions")
    if cells is None:
        return None
    signs = {key: spec["sign"] for key, spec in result["config"]["interaction_specs"].items()}
    estimates = cells.assign(Estimate=cells["Estimate"] * cells["Interaction"].map(signs))
    note = ("Estimate is the fitted additive logit term in the linear predictor (eta). A positive value "
            "raises the expected coded score relative to the same model with the cell term set to zero. "
            "Cell bias BiasSize is expressed on FacetA's local measure scale. Interaction terms have "
            "zero margins. Standard errors are withheld.")
    rank_status = output_qualification.identifiability_audit_state(result)
    if rank_status != "eta_identified":
        estimates["Estimate"] = np.nan
        note += f" Estimates are withheld because full structural rank was not confirmed ({rank_status or 'audit unavailable'})."
    elif reason := output_qualification.boundary_and_support_hold_reason(result):
        estimates["Estimate"] = np.nan
        note += " Estimates withheld. " + output_qualification.boundary_and_support_hold_message(reason)
    elif not output_qualification.optimizer_termination_established(result):
        note += " Optimizer termination was unverified. Estimates are technical terminal-point values."
    return IN_MODEL_INTERACTIONS, estimates, note


def rater_facet(analysis):
    """Use the retained comparison or the conventional column, never the first arbitrary facet."""
    if "anchor_sensitivity" in analysis:
        return analysis["anchor_sensitivity"]["rater"]
    if "Rater" in analysis["result"]["config"]["facet_names"]:
        return "Rater"
    return None


def current_tables(analysis, *, include=None):
    """Unified core-only qualified table list across MFRM and standalone G/D."""
    project.validate_analysis(analysis)
    include = include or (lambda title: True)
    if "drift_analysis" in analysis:
        from . import drift
        return [(drift.TITLE, analysis["drift_analysis"]["table"].copy(), drift.NOTE)] if include(drift.TITLE) else []
    base = [] if analysis.get("kind") == "gd-analysis-v2" else basic.current_tables(analysis, extended=True, include=include, _validated=True)
    if include("Step Thresholds") and (step_tbl := _step_thresholds_table(analysis)):
        base.append(step_tbl)
    result = analysis.get("result", {})
    if include(IN_MODEL_INTERACTIONS) and (table := _in_model_interaction_table(result)):
        base.append(table)
    if include(IN_MODEL_INTERACTION_SUPPORT) and (support := result.get("interaction_support")) is not None:
        base.append((IN_MODEL_INTERACTION_SUPPORT, support.copy(),
                     "Counts use ratings retained in the fit. Cells below the recorded minimum have low observation support."))
    return base + current_additional_tables(analysis, extended=True, include=include, _validated=True)
