"""Resolve table names, groups and aliases without building unrequested diagnostics."""
import warnings

import pandas as pd

from . import anchor_sensitivity, desktop_analysis, drift, project, rater_dff
from .facets_scoring import TITLE as _FACETS_TITLE
from .generalizability import GD_SECTION_ORDER
from .measure_reporting import PERSON_TITLE, person_scores_available, rescaling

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

_GD_SHORT_NAMES = {
    "observed_coefficients": "observed",
    "selected_d_study": "selected",
    "variance_components": "variance",
    "covariance_components": "covariance",
}

_TABLE_KINDS = {
    "Analysis Design and Retained Ratings": "design",
    drift.TITLE: "drift",
    "MML Quadrature Review": "quadrature",
    _FACETS_TITLE: "facets",
    "Measures and Fit": "measures",
    "Fair Average Scores": "fair_average",
    PERSON_TITLE: "person_scores",
    "Observed Category Use": "categories",
    "Step Thresholds": "steps",
    "Connectivity and Scale Linking": "connectivity",
    "Separation and Reliability by Facet": "reliability",
    "Inter-rater Agreement and Krippendorff's Alpha": "agreement_summary",
    "Rescaled Measures (Umean / Uscale)": "rescaled",
    desktop_analysis.IN_MODEL_INTERACTIONS: "interactions",
    desktop_analysis.IN_MODEL_INTERACTION_SUPPORT: "interactions",
    "Joint model: main effects and steps": "joint",
    **dict.fromkeys((rater_dff.TITLE, rater_dff.OVERLAP, rater_dff.SCORES, rater_dff.PLAN, rater_dff.GAPS), "rater_dff"),
    **dict.fromkeys((anchor_sensitivity.TITLE, anchor_sensitivity.CONSTRAINTS, anchor_sensitivity.WORKS,
                     anchor_sensitivity.INTERVALS, anchor_sensitivity.OCCASIONS, anchor_sensitivity.LEVELS),
                    "anchor_sensitivity"),
    **{"G/D: " + section: "gd_" + _GD_SHORT_NAMES.get(section, section) for section in GD_SECTION_ORDER},
}

_TABLE_PREFIXES = {
    "Pairwise Agreement:": "pairwise_agreement",
    "Bias:": "bias",
    "Specified intervals:": "intervals",
    "Joint interaction:": "joint",
    "Residual PCA:": "pca",
}

_VALID_TABLE_KINDS = frozenset(_TABLE_KINDS.values()) | frozenset(_TABLE_PREFIXES.values())
_TABLE_GROUPS = {
    "agreement": {"agreement_summary", "pairwise_agreement"},
    "gd": {kind for kind in _VALID_TABLE_KINDS if kind.startswith("gd_")},
}
_GROUP_BY_KIND = {kind: group for group, members in _TABLE_GROUPS.items() for kind in members}
_DIAGNOSTIC_TABLES = {
    "measures": {"measures", "fair_average", "reliability", "person_scores"},
    "agreement": _TABLE_GROUPS["agreement"],
    "pca": {"pca"},
}


def table_kind(title: str) -> str:
    if title in _TABLE_KINDS:
        return _TABLE_KINDS[title]
    for prefix, kind in _TABLE_PREFIXES.items():
        if title.startswith(prefix):
            return kind
    return "other"


def select_tables(analysis, kind):
    if kind is None:
        return desktop_analysis.current_tables(analysis)
    requested = [kind] if isinstance(kind, str) else list(kind)
    if not requested or any(not isinstance(k, str) or not k.strip() for k in requested):
        raise ValueError("kind must be a nonblank table kind string or iterable of strings")
    target_kinds: set[str] = set()
    target_titles: set[str] = set()
    for raw_k in requested:
        norm_k = raw_k.strip().lower()
        mapped = _TABLE_ALIASES.get(norm_k, norm_k)
        if mapped in _TABLE_GROUPS:
            target_kinds.update(_TABLE_GROUPS[mapped])
        elif mapped in _VALID_TABLE_KINDS:
            target_kinds.add(mapped)
        else:
            target_titles.add(norm_k)
    selected = desktop_analysis.current_tables(
        analysis, include=lambda title: table_kind(title) in target_kinds or title.lower() in target_titles)
    unknown = target_titles - {title.lower() for title, _, _ in selected}
    if unknown:
        raise ValueError(f"Unknown table kind {sorted(unknown)[0]!r}. See AvailableTables in analysis.summary().")
    if "computed_outputs" in analysis:
        unavailable = (
            "person_scores" in target_kinds
            and not person_scores_available(analysis)
        )
        if unavailable:
            warnings.warn(
                "person_scores is only available for unanchored additive MML fits without "
                "dummy facets or an estimated population mean.",
                UserWarning,
                stacklevel=4,
            )
        pending = []
        for output, kinds in _DIAGNOSTIC_TABLES.items():
            check_kinds = kinds - {"person_scores"} if unavailable else kinds
            if target_kinds & check_kinds and output not in analysis["computed_outputs"]:
                pending.append(output)
        if pending:
            outputs = pending[0] if len(pending) == 1 else pending
            warnings.warn(f"Output not computed. Use details = analysis.diagnose(outputs={outputs!r}), "
                          f"then call details.tables({kind if isinstance(kind, str) else requested!r}).",
                          UserWarning, stacklevel=4)
    return selected


def table_overview(analysis):
    """Use the output inventory for new projects and inspect retained tables for older ones."""
    interval_frames = None
    if "computed_outputs" in analysis:
        project.validate_analysis(analysis)
        available = ["design", "categories", "steps"]
        if (analysis["result"].get("numerical_review") or {}).get("attempts"):
            available.append("quadrature")
        done = analysis["computed_outputs"]
        if "interactions" in analysis["result"]:
            available.append("interactions")
        if "measures" in done:
            available.extend(["measures", "reliability", "fair_average"])
            if person_scores_available(analysis):
                available.append("person_scores")
        if "agreement" in done:
            available.append("agreement")
        if "pca" in done:
            available.append("pca")
        settings = analysis["fit_settings"]
        if "facets_xtreme" in settings:
            available.append("facets")
        connectivity = analysis["result"].get("identifiability", {}).get("connectivity")
        if (settings.get("anchors") or settings.get("group_anchors")
                or isinstance(connectivity, pd.DataFrame) and not connectivity.empty and connectivity.Components.gt(1).any()):
            available.append("connectivity")
        if "measures" in done and rescaling(settings):
            available.append("rescaled")
        for key, name in (("bias_analyses", "bias"), ("interval_analyses", "intervals"), ("gd_analysis", "gd"),
                          ("jmle_contrasts", "intervals"),
                          ("joint_analysis", "joint"), ("rater_dff", "rater_dff"), ("anchor_sensitivity", "anchor_sensitivity")):
            if analysis.get(key):
                available.append(name)
    else:
        available, interval_frames = [], []
        for title, frame, _ in desktop_analysis.current_tables(analysis):
            kind = table_kind(title)
            available.append(kind)
            if kind == "intervals":
                interval_frames.append(frame)
    order = ("design", "measures", "fair_average", "person_scores", "categories", "steps", "quadrature", "connectivity", "reliability",
             "agreement", "rescaled", "bias", "intervals", "interactions", "joint", "rater_dff", "anchor_sensitivity", "gd", "pca")
    names = {_GROUP_BY_KIND.get(kind, kind) for kind in available}
    avail_tables = ", ".join([k for k in order if k in names] + sorted(names-set(order)))
    return avail_tables, interval_frames
