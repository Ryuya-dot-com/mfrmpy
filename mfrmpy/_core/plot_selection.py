"""Describe available plots and validate their options without importing Matplotlib."""
from . import anchor_sensitivity, basic_analysis, contrast_intervals, rater_dff

KIND_ALIASES = {
    'fit_pathway': 'pathway',
    'ccc': 'category',
    'jmle_contrasts': 'interval',
    'intervals': 'interval',
    'thresholds': 'step',
    'tcc': 'expected',
    'residual_pca': 'pca',
}

FIGURES_HINT = ('Plots and HTML require Matplotlib. Install the figures extra or run '
                'python -m pip install "matplotlib>=3.8". You can use analysis.tables() without it.')

# The order here is also the order shown by Analysis.summary().
_MFRM_PLOTS = {
    "wright": "Wright map",
    "pathway": "Pathway map",
    "category": "Category probabilities",
    "facet": "Facet-level estimates",
    "rater_severity": "Rater severity",
    "step": "Step threshold ladder",
    "bubble": "Diagnostic bubble chart",
    "expected": "Expected score curve",
    "information": "Information and conditional SE",
    "fair_average": "Fair vs observed average",
    "unexpected": "Unexpected responses",
    "residual_qq": "Standardized residual Q-Q",
}

# Calibration holds must be independent of which plots have a reading guide.
CALIBRATION_PLOTS = frozenset(_MFRM_PLOTS) | {"pca", "pca_loadings"}


def rater_facet(analysis):
    """Use the retained comparison or the conventional column, never the first arbitrary facet."""
    if "anchor_sensitivity" in analysis:
        return analysis["anchor_sensitivity"]["rater"]
    if "Rater" in analysis["result"]["config"]["facet_names"]:
        return "Rater"
    return None


def pending_output(analysis, kind):
    if 'computed_outputs' not in analysis:
        return ''
    done = analysis['computed_outputs']
    if kind in {'pathway', 'facet', 'rater_severity', 'bubble', 'fair_average'} and 'measures' not in done:
        return 'measures'
    if kind in {'unexpected', 'residual_qq'} and 'obs' not in analysis.get('diagnostics', {}):
        return 'measures'
    if kind in {'pca', 'pca_loadings'} and 'pca' not in done:
        return 'pca'
    return ''


def available_plot_kinds(analysis) -> list[str]:
    kinds: list[str] = []
    if "result" in analysis:
        kinds.extend(_MFRM_PLOTS)
        if rater_facet(analysis) is None:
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
    return [kind for kind in kinds if not pending_output(analysis, kind)]


def figure_choices(analysis, *, language=None):
    """Each choice has explicit model/level/pair provenance, including in reports."""
    choices = []
    available = set(available_plot_kinds(analysis))
    if 'result' in analysis:
        config = analysis['result']['config']
        levels = config['facet_levels'][config['step_facet']] if config['model'] == 'PCM' else [None]
        for kind in ("wright", "category"):
            for level in levels:
                suffix = f" · {config['step_facet']} = {level}" if level is not None else ''
                choices.append((_MFRM_PLOTS[kind] + suffix, dict(kind=kind, level=level)))
        choices.insert(1, (_MFRM_PLOTS["pathway"], dict(kind="pathway")))
        # The network is opt-in. Reports show the rater profile before the general profile.
        if "rater_severity" in available:
            positive = config.get("facet_signs", {}).get(rater_facet(analysis), -1) > 0
            title = "Rater leniency" if positive else _MFRM_PLOTS["rater_severity"]
            choices.append((title, dict(kind="rater_severity")))
        for kind, title in _MFRM_PLOTS.items():
            if kind not in {"wright", "category", "pathway", "rater_severity"}:
                choices.append((title, dict(kind=kind)))
    for i, entry in enumerate(analysis.get('bias_analyses', [])):
        s = entry['settings']
        choices.append((f"Bias · {s['facet_a']} × {s['facet_b']}", dict(kind='bias', index=i)))
        choices.append((f"Bias (ranked) · {s['facet_a']} × {s['facet_b']}", dict(kind='bias_ranked', index=i)))
    for i, entry in enumerate(contrast_intervals.entries(analysis)):
        s = entry['settings']
        suffix = ' / ' + ' − '.join(s['difference']) if s.get('difference') else ''
        choices.append((f"Specified intervals {i+1} · {s['facet']}{suffix}", dict(kind='interval', index=i)))
    if "drift" in available:
        for rater in analysis['drift_analysis']['table'].Rater.unique():
            choices.append((f"Rater drift · {rater}", dict(kind="drift", level=rater)))
    if "gd" in available:
        choices.append(('D-Study · G / Phi', dict(kind='gd')))
    if "joint" in available:
        s = analysis['joint_analysis']['settings']
        choices.append((f"Joint interaction · {s['facet_a']} × {s['facet_b']}", dict(kind='joint')))
    if "rater_dff" in available:
        choices.append((rater_dff.TITLE, dict(kind='rater_dff')))
    if "anchor_sensitivity" in available:
        choices.append((anchor_sensitivity.TITLE, dict(kind='anchor_sensitivity')))
    if "pca" in available:
        choices.append(('Residual PCA · eigenvalue scree', dict(kind='pca')))
        choices.append(('Residual PCA · loadings', dict(kind='pca_loadings')))
    return [(title, options) for title, options in choices if options["kind"] in available]


def plot_requests(analysis, plots):
    """Resolve the same ordered plot selection for offline HTML and ZIP."""
    if plots is None:
        return figure_choices(analysis)
    if isinstance(plots, (str, dict)):
        raise ValueError("plots must be a list of plot kinds/options, or [] for no figures")
    requests = []
    for request in plots:
        options = {"kind": request} if isinstance(request, str) else dict(request)
        if not isinstance(options.get("kind"), str) or not options["kind"].strip():
            raise ValueError("Each plot requires a nonblank kind")
        # NumPy integers also select rows and pages. Keep the ZIP manifest JSON numeric.
        for key in ("index", "top_n"):
            if basic_analysis._is_int(options.get(key)):
                options[key] = int(options[key])
        requests.append((None, options))
    return requests


def resolve_view(canonical, *, level, view, statistic, levels, style):
    if canonical == "pathway" and view == "panels":
        if level is not None or levels is not None or style != "forest":
            raise ValueError("Pathway panels use all available levels")
        return view
    if canonical == "wright":
        if view not in (None, "panels") or style != "forest" or (levels is not None and view != "panels"):
            raise ValueError("Use view='panels' for a Wright map with a selection of levels.")
        if view == "panels" and (level is not None or statistic not in ("Infit", "FairM", "FairZ")):
            raise ValueError("Wright panels accept statistic='FairM' or 'FairZ' and no single step level.")
        if view is None and statistic in ("FairM", "FairZ"):
            raise ValueError("Fair Average bands require view='panels'.")
    elif canonical == "rater_dff":
        view = "difference" if view is None else view
        if view not in ("difference", "support", "restoration") or levels is not None:
            raise ValueError("Group DFF uses the retained pair. Choose view='difference', 'support' or 'restoration'")
        if view == "difference" and (level is not None or style not in ("forest", "halfeye")):
            raise ValueError("Use style='forest' or 'halfeye' for the DFF difference. level selects a rater in assignment views")
        if view != "difference" and style != "forest":
            raise ValueError("DFF assignment views have no distribution style")
    elif canonical == "drift":
        if view not in (None, "network") or levels is not None or style != "forest":
            raise ValueError("For drift, select view='network' or omit view")
    elif canonical in ("pca_loadings", "bias", "joint"):
        views = {"pca_loadings": (None, "circle", "pc1"),
                 "bias": (None, "panels", "heatmap"), "joint": (None, "panels")}
        styles = ("forest", "halfeye") if canonical == "joint" else ("forest",)
        if view not in views[canonical] or style not in styles or levels is not None:
            raise ValueError(f"{canonical} supports view {views[canonical]} and style {styles}")
    elif canonical == "interval":
        if view not in (None, "difference", "levels") or style != "forest" or levels is not None:
            raise ValueError("Interval plots support the default view, 'difference' or 'levels'")
    elif canonical == "anchor_sensitivity":
        view = "levels" if view is None else view
        if level is not None:
            raise ValueError("Use levels to select individual rater levels for anchor sensitivity")
    elif view is not None or style != 'forest' or levels is not None:
        raise ValueError('Use view for intervals, anchor sensitivity or group DFF comparisons')
    return view
