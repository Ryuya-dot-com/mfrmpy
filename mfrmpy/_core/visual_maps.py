"""Shared map coordinates and native, offline figures. Never refits a model."""
from __future__ import annotations

import numpy as np
import pandas as pd
import textwrap
from unicodedata import east_asian_width

from mfrmpy._core import output_qualification
from .measure_reporting import (MeasureReport, fair_scores, location_holds,
                                person_score_table, person_scores_available)
from mfrmpy._core.figure_presentation import figure_note

# Viridis (ggplot2 option D). Keep its pale end off white-background lines.
# Hex samples avoid importing the optional Matplotlib dependency at startup.
COLORS = ("#440154", "#46327e", "#365c8d", "#277f8e", "#1fa187", "#4ac16d")
PRIMARY, SECONDARY, ACCENT = COLORS[2], COLORS[0], COLORS[4]
MARKERS = ("o", "s", "^", "P", "v", "X", "<", ">")
LINE_STYLES = ("-", "--", "-.", ":", (0, (6, 2, 1, 2)), (0, (3, 1, 1, 1, 1, 1)))


def curve_style(index):
    """Keep series distinguishable in grayscale and in a printed legend."""
    return dict(color=COLORS[index % len(COLORS)], linestyle=LINE_STYLES[index % len(LINE_STYLES)],
                marker=MARKERS[index % len(MARKERS)], markersize=4, markevery=(index % 12, 22))


MAP_GUIDES = {
    "wright": (
        "Wright map",
        "左は対象者の測定値の分布、右は評価者・課題などの位置です。共通の縦軸（logit）で順序と間隔を読みます。"
        "通常の設定では上ほど対象者は高い測定値、評価者は厳しく、課題は難しくなります。\n\n"
        "相の原点は同定制約に依存します。位置の重なりだけで天井・床効果や妥当性を結論にせず、"
        "得点分布、カテゴリー境界、測定精度を合わせて確認します。保留されたSEは利用しません。\n\n"
        "位置の違いを読んでから、Pathway mapで適合度も確認できます (Boone, 2008)。\n"
        "Boone (2008), Teaching students about Rasch maps: https://www.rasch.org/rmt/rmt222a.htm",
    ),
    "pathway": (
        "Pathway map",
        "縦軸は測定値、横軸は選択した適合度です。点の大きさは推定誤差を表しません。\n\n"
        "初期表示はMMLでは事後積分によるInfit、JMLEでは通常のInfitです。MMLの通常の平均平方はモデルに従っても1を下回り得ます。"
        "大きい値は予測以上、小さい値は予測以下のばらつきを示します。固定の合格帯は設けません。\n\n"
        "近似Infit ZSTD：0を基準とする標準化値で、±2は参照線です。評定数・自由度・推定方法・"
        "多重性に依存するため、範囲内を適合の証明、範囲外を自動的な不適合としません。"
        "変換方法と打切りの有無は図の注記で確認できます。\n\n"
        "MnSq、評定数、元の評定と内容を合わせて点検します。MnSq自体の基準分布も普遍的ではありません。"
        "データの種類と推定法に合う解釈が必要です (Müller, 2020)。\n"
        "Müller (2020), Item fit statistics for Rasch analysis: can we trust them?: https://doi.org/10.1186/s40488-020-00108-7",
    ),
    "category": (
        "確率曲線",
        "横軸は対象者の測定値から評価者・課題等の効果を差し引いた位置、縦軸は各得点の予測確率です。"
        "中間カテゴリーが最も選ばれやすい範囲の有無を、実際の度数、閾値の順序、採点基準の意味と合わせて確認します。"
        "ピークが見えないことだけでカテゴリーの誤用や統合を結論にしません (Linacre, 2002b)。\n"
        "Linacre (2002), Optimizing rating scale category effectiveness: https://pubmed.ncbi.nlm.nih.gov/11997586/",
    ),
}

MAP_GUIDES_EN = {
    "wright": (
        "Wright map",
        "Read the ordering and spacing of person locations (left) and facet locations (right) on the shared logit axis. "
        "When the Fair Average scale is shown, each tile represents one person. Read colour in score units, not logits. "
        "Higher person locations predict higher scores. Facet locations are oriented so higher values predict lower scores. Positive score coefficients are reversed for this map. "
        "Facet origins depend on identification constraints. Overlap alone does not establish targeting, floor/ceiling effects or validity; "
        "inspect score distributions, category boundaries and qualified precision estimates together.\n\n"
        "After reading locations, use the Pathway map to inspect fit (Boone, 2008).\n"
        "Boone (2008), Teaching students about Rasch maps: https://www.rasch.org/rmt/rmt222a.htm",
    ),
    "pathway": (
        "Pathway map",
        "The vertical axis shows measures; the horizontal axis shows the selected fit statistic. Point size does not encode uncertainty.\n\n"
        "MML uses posterior-integrated Infit by default. JMLE uses Infit. MML plug-in mean squares can fall below 1 even for a correct model. Larger values indicate more variation, "
        "smaller values less. No fixed acceptance band is imposed. Approximate Infit ZSTD uses 0 and reference lines at ±2; "
        "counts, degrees of freedom, estimation and multiple comparisons affect interpretation. The figure note identifies the transformation and any cap.\n\n"
        "Inspect MnSq, counts and the original ratings and content together. MnSq and ZSTD are not universally calibrated tests. "
        "Interpretation must account for the data and estimation method (Müller, 2020).\n"
        "Müller (2020), Item fit statistics for Rasch analysis: can we trust them?: https://doi.org/10.1186/s40488-020-00108-7",
    ),
    "category": (
        "Category probability curves",
        "The horizontal axis is the person location adjusted for rater, task and other facet effects; the vertical axis is category probability. "
        "Inspect whether intermediate categories become most probable alongside observed frequencies, threshold order and rubric meaning. "
        "An absent peak alone does not establish category misuse or justify collapsing categories (Linacre, 2002b).\n"
        "Linacre (2002), Optimizing rating scale category effectiveness: https://pubmed.ncbi.nlm.nih.gov/11997586/",
    ),
}


def wright_map_values(person_table, facet_table):
    """Normalize finite coordinates identically for the Web and desktop maps."""
    person_table = person_table if isinstance(person_table, pd.DataFrame) else pd.DataFrame()
    persons = pd.to_numeric(person_table.get("Estimate", pd.Series(dtype=float)), errors="coerce")
    persons = persons[np.isfinite(persons)]
    facets = facet_table.copy() if isinstance(facet_table, pd.DataFrame) else pd.DataFrame()
    if "Estimate" in facets:
        facets["Estimate"] = pd.to_numeric(facets["Estimate"], errors="coerce")
        facets = facets.loc[np.isfinite(facets["Estimate"])].copy()
    return persons, facets


_FIT_STAT_SPECS: dict[str, tuple[str, str, bool, bool]] = {
    "Infit": ("Infit", "Infit", False, False),
    "InfitMnSq": ("Infit", "Infit", False, False),
    "Outfit": ("Outfit", "Outfit", False, False),
    "OutfitMnSq": ("Outfit", "Outfit", False, False),
    "InfitZSTD": ("InfitZSTD", "Infit", True, False),
    "OutfitZSTD": ("OutfitZSTD", "Outfit", True, False),
    "PostInfit": ("PostInfitMnSq", "PostInfit", False, True),
    "PostInfitMnSq": ("PostInfitMnSq", "PostInfit", False, True),
    "PostOutfit": ("PostOutfitMnSq", "PostOutfit", False, True),
    "PostOutfitMnSq": ("PostOutfitMnSq", "PostOutfit", False, True),
    "PostInfitZSTD": ("PostInfitZSTD", "PostInfit", True, True),
    "PostOutfitZSTD": ("PostOutfitZSTD", "PostOutfit", True, True),
}


def resolve_fit_statistic(
    statistic: str,
    measures: pd.DataFrame | None = None,
    result: dict | None = None,
) -> tuple[str, str, bool, bool]:
    spec = _FIT_STAT_SPECS.get(str(statistic))
    if spec is None:
        raise ValueError(
            "Choose InfitMnSq, OutfitMnSq, InfitZSTD, OutfitZSTD, "
            "PostInfitMnSq, PostOutfitMnSq, PostInfitZSTD, or PostOutfitZSTD "
            "(legacy aliases Infit and Outfit are also accepted)"
        )
    col_name, stat_base, is_zstd, is_post = spec
    if is_post and isinstance(result, dict):
        method = str((result.get("config") or {}).get("method", "")).upper()
        if method and method != "MML":
            raise ValueError(
                "Posterior-integrated fit statistics (PostInfitMnSq / PostOutfitMnSq / "
                "PostInfitZSTD / PostOutfitZSTD) require method='MML'"
            )
    if isinstance(measures, pd.DataFrame):
        if col_name == "Infit" and "Infit" not in measures.columns and "InfitMnSq" in measures.columns:
            col_name = "InfitMnSq"
        elif col_name == "Outfit" and "Outfit" not in measures.columns and "OutfitMnSq" in measures.columns:
            col_name = "OutfitMnSq"
    return col_name, stat_base, is_zstd, is_post


def fit_reference_note(result, statistic, measures):
    if result["config"]["method"] != "MML":
        return ""
    if not statistic.startswith("Post"):
        return " Plug-in fit reuses each rating in the person estimate. Even on-model mean squares can fall below 1."
    if not isinstance(measures, pd.DataFrame) or _FIT_STAT_SPECS[statistic][0] not in measures:
        return " Posterior fit was not stored. Request a plug-in statistic explicitly or refit."
    return ""


def pathway_map_values(diagnostics, statistic="Infit", *, result=None):
    measures = diagnostics.get("measures")
    col_name, _, _, _ = resolve_fit_statistic(statistic, measures=measures, result=result)
    required = {"Estimate", col_name, "Facet", "Level"}
    if not isinstance(measures, pd.DataFrame) or not required.issubset(measures):
        return pd.DataFrame(columns=sorted({"Estimate", str(statistic), "Facet", "Level"}))
    frame = MeasureReport(result, diagnostics).plot_rows(include_persons=True)
    for name in ("Estimate", col_name):
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
    out = frame.loc[np.isfinite(frame["Estimate"]) & np.isfinite(frame[col_name])].copy()
    if str(statistic) != col_name:
        out[str(statistic)] = out[col_name]
    return out


def map_caution(result, lang="en"):
    return _caution(result, lang, output_qualification.calibration_inference_hold_reason(result))


def _caution(result, lang, reason):
    if not reason:
        boundary = (result.get("person_boundary") or {}) if isinstance(result, dict) else {}
        if isinstance(boundary, dict) and boundary.get("status") == "extreme_persons_present" and _extreme_note(result):
            return ("最低点・最高点だけの人の位置は、有限のJMLEではなく計算の終端値です。個人の位置・適合度・分布は技術的な点検用として扱ってください。"
                    if lang == "ja" else "Extreme-score person locations are terminal calculation values, not finite JMLEs. Person locations, fit and distributions are for technical review only.")
        return ""
    if reason == output_qualification.OPTIMIZER_TERMINATION_HOLD_REASON:
        return ("非収束（計算の正常終了が未確認）のため、推定値・SE・区間の解釈を保留します。"
                if lang == "ja" else "Non-converged (optimizer termination unverified): estimates, SEs and intervals are withheld.")
    if reason == output_qualification.REPEATED_CELLS:
        return output_qualification.REPEATED_MESSAGE
    if reason == output_qualification.JMLE_RANK_DEFICIENT_HOLD_REASON:
        return ("識別不能（線形予測子の構造的階数欠損）が検出されました。連結性またはアンカーを確認するまで比較・誤差解釈を保留します。"
                if lang == "ja" else "Structurally unidentifiable (rank-deficient JMLE linear predictor): scale comparison and uncertainty are withheld.")
    if reason == output_qualification.JMLE_AUDIT_SIZE_LIMIT_HOLD_REASON:
        return ("密行列ランク監査は規模上限により未実施です（識別未確認）。一般表の条件付きSE・区間は screening_only（SupportsFormalInference=FALSE）として扱ってください。"
                if lang == "ja" else "Exact dense JMLE rank audit exceeded its size limit (identification unverified). Conditional SEs and intervals are screening_only (SupportsFormalInference=FALSE).")
    if reason == output_qualification.FIXED_SD_MML_INFERENCE_HOLD_REASON:
        return ("固定母集団SD MMLの一般表SE・区間は探索的（screening_only, SupportsFormalInference=FALSE）です。差の検討には対象別の指定構造区間を確認してください。"
                if lang == "ja" else "Fixed-SD MML general SEs and intervals are exploratory (screening_only; SupportsFormalInference=FALSE). Do not use these values alone to conclude differences or rankings.")
    if reason == output_qualification.ESTIMATED_SD_MML_INFERENCE_HOLD_REASON:
        return ("母集団SD推定時の一般表の標準誤差・区間は探索用です。"
                if lang == "ja" else "Estimated-SD MML general SEs and intervals are exploratory (screening_only).")
    if reason in output_qualification.JMLE_SEPARATION_HOLDS:
        return output_qualification.boundary_and_support_hold_message(reason)
    if reason in {
        output_qualification.CATEGORY_UNSUPPORTED_HOLD_REASON,
        output_qualification.UNOBSERVED_BOUNDARY_CATEGORY_HOLD_REASON,
        output_qualification.UNOBSERVED_OWNER_ENDPOINT_HOLD_REASON,
    }:
        return ("未使用カテゴリーまたは1カテゴリーのみの水準があるため、段階閾値の有限な推定値は確立されていません。有効な得点範囲の再符号化・統合を検討してください。"
                if lang == "ja" else output_qualification.boundary_and_support_hold_message(reason))
    if reason == output_qualification.MML_FACET_BOUNDARY_HOLD_REASON:
        return ("自由相水準が最低点または最高点のみで非有界方向にあるため、有限な構造推定値は確立されていません。得点分布と制約を確認してください。"
                if lang == "ja" else output_qualification.boundary_and_support_hold_message(reason))
    if reason == output_qualification.MML_DISCONNECTED_HOLD_REASON:
        return ("未アンカー相で評定集団が非連結のため、集団間の尺度接続は共通母集団分布の仮定のみに依存しています。連結評定またはアンカーを確認してください。"
                if lang == "ja" else output_qualification.boundary_and_support_hold_message(reason))
    if str(reason).startswith("stat.mml_"):
        return ("自由母集団SD MMLの数値精度と区間推定は未適格のため保留です。表示値だけから差の有無や順位を結論づけないでください。"
                if lang == "ja" else "Free-SD MML numerical accuracy and interval estimates are not sufficiently validated. Do not use these values alone to conclude differences or rankings.")
    if str(reason).startswith("stat.jmle."):
        return ("自由相水準が最低点または最高点のみのため、有限な非罰則推定値は確立されていません。評定配置と端点偏りを確認してください。"
                if lang == "ja" else "A free facet level has only endpoint scores; finite unpenalized estimates are not established. Check score coverage and constraints.")
    return ("計算の正常終了を確認できていません。結果の解釈に進む前に、分析の終了状況を確認してください。"
            if lang == "ja" else "Successful estimation has not been confirmed. Check the estimation status before interpreting results.")


def fit_convention_note(diagnostics, lang="en"):
    """Describe the plotted primary values, not the optional comparison columns."""
    ja = lang == "ja"
    frame = diagnostics.get("measures")
    if not isinstance(frame, pd.DataFrame) or "FitDfMethod" not in frame:
        frame = diagnostics.get("fit")
    row = frame.iloc[0] if isinstance(frame, pd.DataFrame) and not frame.empty else {}
    method = row.get("FitDfMethod", diagnostics.get("fit_df_method"))
    wm = method in {"facets", "facets_wright_masters"}
    known = wm or method in {"engine", "both", "engine_primary_facets_available", "engine_homogeneous_variance_approximation"}
    basis = ("Wright–Mastersの自由度" if wm else "分散・重みの総和による自由度") if ja else (
        "Wright–Masters degrees of freedom" if wm else "degrees of freedom from variance/weight totals")
    if not known:
        basis = "自由度の方式は未記録" if ja else "degrees-of-freedom method not recorded"
    transform = row.get("FitZSTDTransform", diagnostics.get("fit_zstd_transform"))
    labels = {"Wilson-Hilferty": "Wilson–Hilferty", "linear normal approximation": "線形正規近似" if ja else "linear normal approximation",
              "Wilson-Hilferty without offset": "補正項なしのWilson–Hilferty" if ja else "Wilson–Hilferty without offset"}
    transform = labels.get(transform, "変換方法は未記録" if ja else "transformation not recorded")
    cap = row.get("FitZSTDCap", diagnostics.get("facets_zstd_cap")) if wm else None
    capped = isinstance(cap, (int, float, np.number)) and np.isfinite(cap) and cap > 0
    cap_recorded = known and (not wm or "FitZSTDCap" in row or "facets_zstd_cap" in diagnostics)
    if capped:
        cap_text = f"±{cap:g}で打切り" if ja else f"capped at ±{cap:g}"
    elif cap_recorded:
        cap_text = "打切りなし" if ja else "uncapped"
    else:
        cap_text = "打切りの記録なし" if ja else "cap not recorded"
    return " · ".join((basis, transform, cap_text))


def pathway_axis_range(frame, statistic):
    _, _, is_zstd, _ = resolve_fit_statistic(statistic, measures=frame)
    x = frame[statistic]
    if not is_zstd:
        return (0., max(2., float(x.max()) + max(.1, float(x.max() - x.min()) * .12)))
    return (min(-2.8, float(x.min()) - .6), max(2.8, float(x.max()) + .6))


def _font_family():
    # User-provided Japanese labels should survive native drawing and SVG export.
    from matplotlib import font_manager
    available = {font.name for font in font_manager.fontManager.ttflist}
    families = ("Yu Gothic", "Meiryo", "Arial Unicode MS", "Hiragino Sans",
                "Noto Sans CJK JP", "Noto Sans JP", "IPAexGothic", "IPAGothic")
    return next((name for name in families if name in available), "DejaVu Sans")


def style_figure(figure):
    """Apply the package's print defaults locally, preserving data and reference lines."""
    from matplotlib.text import Text
    family = _font_family()
    figure.set_facecolor("white")
    for axes in figure.axes:
        axes.set_facecolor("white")
        if axes.get_label() != "<colorbar>":
            axes.spines[["top", "right"]].set_visible(False)
            axes.spines[["left", "bottom"]].set_color("#242424")
            axes.spines[["left", "bottom"]].set_linewidth(.8)
        axes.tick_params(labelsize=9, colors="#202020", direction="out")
        axes.grid(False, which="both")
        for label in (axes.xaxis.label, axes.yaxis.label, axes.title):
            label.set_color("#161616")
        if legend := axes.get_legend():
            legend.set_frame_on(False)
    for artist in figure.findobj(Text):
        # Keep Latin glyphs in the bundled TrueType font. CJK labels can
        # still fall back to the installed local font on each platform.
        artist.set_fontfamily(["DejaVu Sans", family] if family != "DejaVu Sans" else family)
        artist.set_fontsize(min(14, max(8, artist.get_fontsize())))
    return figure


def _record_points(figure, artist, rows):
    if not hasattr(figure, "_mfrm_hover_points"):
        figure._mfrm_hover_points = []
    figure._mfrm_hover_points.append((artist, rows.reset_index(drop=True)))


def _extreme_note(result):
    persons = result.get("facets", {}).get("person", pd.DataFrame())
    if "ExtremeScorePattern" not in persons:
        return ""
    from . import engine
    count = len(engine._boundary_person_set(result))
    return (f" {count} extreme-score persons: displayed locations are approximations; finite JMLEs do not exist."
            if count else "")


def diagnostic_note(fig, result, detail="", brief="", *, extreme=False, width=115,
                    compare_locations=False, omitted_persons=None, **style):
    """Keep active holds visible. General MML interval guidance belongs with interval displays."""
    reason = output_qualification.calibration_inference_hold_reason(result)
    caution = _caution(result, "en", reason)
    if not reason and omitted_persons is not None:
        caution = ""
    if compare_locations and reason == output_qualification.MML_DISCONNECTED_HOLD_REASON:
        # A standalone image can otherwise look like a ranking on an observed common scale.
        fig._mfrm_scale_warning = (
            "Disconnected rating groups. Do not compare unlinked groups.\n"
            "Their relative locations depend on the assumed population distribution."
        )
    endpoints = _extreme_note(result) if extreme else ""
    full = " ".join(t.strip() for t in (detail, caution, endpoints) if t.strip())
    # No generic interval warning on plots of scores or probabilities. Plots
    # showing uncertainty label the bands or SE directly in their brief cue.
    if reason in (output_qualification.FIXED_SD_MML_INFERENCE_HOLD_REASON,
                  output_qualification.ESTIMATED_SD_MML_INFERENCE_HOLD_REASON):
        caution = ""
    elif not reason and endpoints:
        caution = ""  # The counted warning covers the extreme-score case.
    shown = " ".join(t.strip() for t in (brief, caution, endpoints) if t.strip())
    figure_note(fig, textwrap.fill(full, width), shown, width=width, **style)


def wright_rows(result, *, diagnostics=None):
    """Orient estimates and both interval endpoints on the same lower-score axis."""
    from . import engine
    facets = result["facets"]
    people = facets["person"]
    finite, rows = wright_map_values(people, facets["others"])
    shown = people.loc[finite.index].copy()
    shown["Estimate"] = finite
    held = location_holds(result)
    persons = engine._boundary_person_set(result) | {level for facet, level in held if facet == "Person"}
    shown = shown[~shown.Person.astype(str).isin(persons)]
    if held:
        rows = rows.loc[~pd.MultiIndex.from_frame(rows[["Facet", "Level"]].astype(str)).isin(held)].copy()

    q = MeasureReport(result, diagnostics).qualified if diagnostics is not None else None
    if q is not None and not q.empty:
        ci = q[["Facet", "Level", "CIUse", "CI_Level", "EffectiveCI_Lower", "EffectiveCI_Upper"]]
        rows = rows.merge(ci, on=["Facet", "Level"], how="left", validate="one_to_one")

    # A positive score coefficient reverses both the sign and the endpoint order.
    direction = -rows.Facet.map(result["config"]["facet_signs"]).astype(float)
    rows["Estimate"] *= direction
    if q is not None and q.empty:
        rows["show_interval"] = False
    elif q is not None:
        lo, hi = rows.EffectiveCI_Lower, rows.EffectiveCI_Upper
        rows["lower"] = lo.where(direction.gt(0), -hi)
        rows["upper"] = hi.where(direction.gt(0), -lo)
        rows["show_interval"] = (rows.CIUse.eq("screening_only") & rows.CI_Level.eq(.95)
                                 & np.isfinite(rows.lower) & np.isfinite(rows.upper)
                                 & rows.Estimate.between(rows.lower, rows.upper)).fillna(False)
    return shown, rows, len(people)-len(shown)


def _map_labels(levels, limit):
    """Keep distinctive text beside each point. Hover retains the full ID."""
    from os.path import commonprefix

    def clip(text, budget):
        for i, c in enumerate(text):
            budget -= 2 if east_asian_width(c) in "WF" else 1
            if budget < 0:
                return text[:i]
        return text

    def shorten(name):
        if name == clip(name, limit):
            return name
        tail = clip(name[::-1], limit-1)[::-1]
        # Avoid starting partway through an English word.
        if " " in tail and name[-len(tail)-1] != " ":
            tail = tail.split(" ", 1)[1]
        return "…" + tail.lstrip()

    names = [" ".join(str(level).split()) for level in levels]
    short = [shorten(name) for name in names]
    if len(set(short)) == len(names):
        return short
    # Shared prefixes and suffixes can hide an ID in the middle.
    start = len(commonprefix(names))
    middle = ["…" + clip(name[start:], limit-2) + "…" for name in names]
    if len(set(middle)) == len(names):
        return middle
    return [f"{i} · {clip(name, limit-6)}…" for i, name in enumerate(names, 1)]


def _person_fair(analysis, persons):
    """Use the same disclosure rules and IDs as the available person table."""
    scores = fair_scores(analysis)
    if scores is None:
        return None
    if person_scores_available(analysis):
        report = MeasureReport(analysis["result"], analysis.get("diagnostics"))
        if report.identifier_hold or report.qualified.empty:
            return None
        _, table, _ = person_score_table(report, scores)
        fair = table.set_index("Person").FairM
    else:
        fair = scores.loc[scores.Facet.eq("Person")].set_index("Level").FairM
    return fair.reindex(persons.Person).to_numpy(dtype=float, na_value=np.nan)


def _person_bins(values):
    from matplotlib.ticker import MaxNLocator

    lo, hi = values.min(), values.max()
    if hi-lo < 1e-9:
        return np.array([lo-.25, hi+.25])
    # Regular logit increments, including both outer edges.
    return MaxNLocator(nbins=12, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)


def person_histogram(ax, persons, analysis, edges):
    """One unit of width per person. Colour represents a score, not a logit."""
    from matplotlib import colormaps
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.ticker import MaxNLocator

    values = persons.Estimate.to_numpy()
    bins = np.searchsorted(edges[1:-1], values, side="left")
    counts = np.bincount(bins, minlength=len(edges)-1)
    peak = int(counts.max())
    width = edges[1]-edges[0]
    centres = (edges[1:]+edges[:-1])/2
    fair = _person_fair(analysis, persons) if analysis is not None else None
    available = 0 if fair is None else np.isfinite(fair).sum()
    muted = "#aebbc3"
    if available:
        cfg = analysis["result"]["config"]
        scale = ScalarMappable(Normalize(cfg["rating_min"], cfg["rating_max"]),
                               colormaps["viridis"].with_extremes(bad=muted))
        order = np.lexsort((values, fair, bins))
        colors = scale.to_rgba(fair[order])
        if peak <= 40:
            left = np.arange(len(values)) - np.repeat(counts.cumsum()-counts, counts)
            ax.barh(centres[bins[order]], 1, left=left, height=width, color=colors,
                    edgecolor="white", linewidth=.55, zorder=2)
        else:
            # Draw crowded rows in batches so borders do not obscure the fill.
            start = 0
            for bottom, n in zip(edges[:-1], counts, strict=True):
                if n:
                    ax.broken_barh([(i, 1) for i in range(n)], (bottom, width),
                                   facecolors=colors[start:start+n], edgecolors="none", zorder=2)
                    start += n
        cax = ax.inset_axes([.03, -.22, .94, .035])
        bar = ax.figure.colorbar(scale, cax=cax, orientation="horizontal")
        bar.locator = MaxNLocator(nbins=5, integer=True)
        bar.update_ticks()
        bar.outline.set_visible(False)
        cax.tick_params(labelsize=8, length=2, color="#607789")
        label = "Fair Average" + (" (ordinal stage)" if (analysis.get("rating_scale") or {}).get("rating_levels") else "")
        if cfg.get("model") == "PCM":
            from .measure_reporting import REFERENCES
            label += "\n" + REFERENCES[analysis.get("person_reference", "mean_steps")]
        bar.set_label(label, fontsize=9, labelpad=2)
        note = ("Each tile represents one person. Colour shows FairM, the expected rating "
                "with the other facets at their fitted means.")
        if available < len(values):
            note += " Grey tiles have no reportable FairM."
            ax.set_xlabel(f"Person count · {len(values)-available} in grey without FairM", fontsize=8)
    else:
        ax.barh(centres, counts, height=width, color="#41627b", edgecolor="white", zorder=2)
        note = ("Fair Average requires retained measures. Use diagnose(outputs='measures')."
                if fair is None else "No reportable person Fair Average is available.")
    ax.set_xlim(peak*1.04, 0)
    ax.set_xticks(sorted({0, peak, peak//2} if peak >= 4 else {0, peak}))
    if not ax.get_xlabel():
        units = "logit" if np.isclose(width, 1.) else "logits"
        ax.set_xlabel(f"Person count  ·  bin width {width:.3g} {units}", fontsize=9)
    return note


def wright_figure(result, *, analysis=None, steps=()):
    from matplotlib.figure import Figure

    shown, elements, omitted = wright_rows(result)
    persons = shown.Estimate
    figure = Figure(figsize=(10, 5.7), layout="constrained")
    left, right = figure.subplots(1, 2, sharey=True, gridspec_kw={"width_ratios": [1.2, 2.5], "wspace": .05})
    note = ""
    if persons.empty:
        message = ("Posterior means unverified" if result["config"].get("method") == "MML"
                   else "No finite person locations")
        left.set_xticks([])
        left.text(.5, .5, message, ha="center", transform=left.transAxes,
                  bbox=dict(facecolor="white", edgecolor="none", pad=2))
    else:
        edges = _person_bins(persons.to_numpy())
        note = person_histogram(left, shown, analysis, edges)
    left.set(ylabel="Measure (logits)", title=f"Persons · n = {len(persons)}" + (f" · {omitted} withheld" if omitted else ""))
    names = list(elements["Facet"].drop_duplicates()) if "Facet" in elements else []
    label_limits = [0., *steps, *elements.get("Estimate", [])]
    if len(persons):
        label_limits.extend([edges[0], edges[-1]])
    span = max(1., float(np.ptp(label_limits)))
    for index, name in enumerate(names):
        rows = elements.loc[elements["Facet"].eq(name)]
        artist = right.scatter(np.full(len(rows), index), rows["Estimate"], color="#254356",
                               marker=MARKERS[index % len(MARKERS)], s=56, edgecolors="white",
                               linewidths=.7, zorder=3, label=str(name))
        _record_points(figure, artist, rows)
        # Label text may move; the scientific point coordinates never do.
        if len(rows) <= 10 and len(names) <= 4:
            ordered = rows.sort_values("Estimate")
            yvals = ordered["Estimate"].to_numpy()
            previous = -np.inf
            labels = dict(zip(rows.Level, _map_labels(rows.Level, 13), strict=True))
            for level, value in zip(ordered.Level, yvals, strict=True):
                text_y = max(float(value), previous + span * .055)
                previous = text_y
                label_limits.append(text_y)
                right.annotate(labels[level], (index, value), parse_math=False,
                               xytext=(index + .13, text_y), fontsize=8, color="#202020", va="center",
                               bbox=dict(facecolor="white", edgecolor="none", pad=.6),
                               arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=.5))
    right.set_xticks(range(len(names)), [str(name) for name in names])
    right.set_xlim(-.4, max(.6, len(names) - .15))
    right.set_ylim(min(label_limits) - .08 * span, max(label_limits) + .08 * span)
    right.set(title="Facet locations · higher predicts lower scores")
    for axes in (left, right):
        axes.axhline(0, color="#8593a4", linewidth=.8, linestyle="--", zorder=1)
    figure.suptitle("Wright map", fontsize=13, fontweight="bold", color="#17344b")
    detail = "Higher facet locations predict lower scores. Positive score coefficients are sign-reversed. " + note
    if omitted:
        detail += f" {omitted} withheld person locations excluded."
    diagnostic_note(figure, result, detail=detail, omitted_persons=omitted,
                    compare_locations=True, width=120, color="#526274")
    style_figure(figure)
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e3e9ed", linewidth=.6)
        ax.spines["bottom"].set_color("#99aab2")
    right.spines["left"].set_visible(False)
    right.tick_params(axis="y", left=False)
    return figure


def pathway_figure(result, diagnostics, *, facet=None, statistic="Infit", mnsq_range=(0.70, 1.30), panels=False):
    from matplotlib.figure import Figure
    from mfrmpy._core import decision_stability, engine

    lo_b, hi_b = decision_stability._validate_mnsq_range(mnsq_range)
    _, stat_base, is_zstd, _ = resolve_fit_statistic(statistic, measures=diagnostics.get("measures"), result=result)
    frame = pathway_map_values(diagnostics, statistic, result=result)
    if facet is not None:
        frame = frame.loc[frame["Facet"].eq(facet)]
    if panels and facet is not None:
        raise ValueError("Choose one facet or separate panels for all facets")
    order = list(dict.fromkeys([*result["config"]["facet_names"], "Person", *frame["Facet"].unique()]))
    names = [name for name in order if frame.Facet.eq(name).any()]
    count = len(names) if panels and names else 1
    cols = min(count, 3 if count != 4 else 2)
    rows_n = (count + cols - 1) // cols
    size = (4.5*cols, 3.4*rows_n) if count > 1 else (9, 4.8)
    figure = Figure(figsize=size, layout="constrained")
    grid = figure.subplots(rows_n, cols, squeeze=False, sharex=True, sharey=True).ravel()
    for ax in grid[count:]:
        ax.remove()
    for axes in grid[:count]:
        for x in ((-2.0, 2.0) if is_zstd else (lo_b, hi_b)):
            axes.axvline(x, linestyle="--", linewidth=.9, color="#8a98a7")
        axes.axvline(0 if is_zstd else 1, linestyle=":", linewidth=.8, color="#9aa8b5")
    for pos, name in enumerate(names):
        axes = grid[pos if panels else 0]
        rows = frame.loc[frame["Facet"].eq(name)]
        if panels:
            axes.set_title(str(name), fontsize=10, parse_math=False)
        index = order.index(name)
        artist = axes.scatter(rows[statistic], rows["Estimate"], s=62,
                              color=COLORS[index % len(COLORS)], marker=MARKERS[index % len(MARKERS)], alpha=.88,
                              edgecolors="white", linewidths=.7, zorder=3, label=str(name))
        _record_points(figure, artist, rows)
        if len(rows if panels else frame) <= 12:
            if panels:
                rows = rows.sort_values("Estimate", kind="stable")
            labels = _map_labels(rows.Level, 12 if panels else 20)
            for number, (_, row) in enumerate(rows.iterrows()):
                point = (row[statistic], row["Estimate"])
                if panels:
                    y = .5 if len(rows) == 1 else .14 + .72*number/(len(rows)-1)
                    axes.annotate(labels[number], point, xytext=(.98, y), textcoords="axes fraction",
                                  fontsize=8, ha="right", va="center", parse_math=False,
                                  arrowprops=dict(arrowstyle="-", color="#748696", lw=.6, shrinkB=5))
                else:
                    axes.annotate(labels[number], point, xytext=(7, 7 if number % 2 == 0 else -13),
                                  textcoords="offset points", fontsize=8, parse_math=False)
    raw_measures = diagnostics.get("measures")
    guard_detail = fit_reference_note(result, statistic, raw_measures)
    if isinstance(raw_measures, pd.DataFrame) and not raw_measures.empty:
        q_fit = engine.qualify_fit_table(raw_measures, result, obs_df=diagnostics.get("obs"))
        if facet is not None and "Facet" in q_fit.columns:
            q_fit = q_fit.loc[q_fit["Facet"].eq(facet)]
        f_statuses = set(q_fit.get("FitStatus", pd.Series(dtype=str)).astype(str))
        if is_zstd and "zstd_unavailable_boundary_proxy" in f_statuses:
            guard_detail += " JMLE extreme-score boundary proxies excluded from mean squares. ZSTD omitted in affected scopes."
        if is_zstd and "zstd_unavailable_low_df" in f_statuses:
            guard_detail += " ZSTD omitted where degrees of freedom < 1 or are undefined."
        if "unavailable" in f_statuses:
            guard_detail += " Fit omitted where variance/residuals/weights are unavailable."
    if frame.empty:
        axes.text(.5, .5, ("No finite measure / fit pairs" + (f"\n({guard_detail.strip()})" if guard_detail else "")),
                  ha="center", va="center", transform=axes.transAxes)
    else:
        axes.set_xlim(*pathway_axis_range(frame, statistic))
        axes.margins(y=.22)
        if not panels:
            axes.legend(loc="best", frameon=False, fontsize=9)
    for i, ax in enumerate(grid[:count]):
        if i + cols >= count:
            ax.set_xlabel(f"Approximate {stat_base} ZSTD" if is_zstd else f"{stat_base} MnSq")
            ax.tick_params(labelbottom=True)
        if i % cols == 0:
            ax.set_ylabel("Measure (logits)")
    if is_zstd:
        axes.text(.02, .98, "±2: reference only", va="top", fontsize=9, color="#526274", transform=axes.transAxes)
    title = "Pathway map" + (f" · {facet}" if facet else "")
    figure.suptitle(title, fontsize=13, fontweight="bold", color="#17344b")
    note = (fit_convention_note(diagnostics) + guard_detail).strip() + "\n" if (is_zstd or guard_detail) else ""
    diagnostic_note(figure, result, note, guard_detail, extreme=True, compare_locations=True,
                    width=120, color="#526274")
    return style_figure(figure)


def category_probability_figure(result, steps, *, title="Rating scale · category probabilities", figsize=(9, 4.8)):
    """Shared RSM/PCM category probability curve renderer across basic and extended workflows."""
    from matplotlib.figure import Figure
    from mfrmpy._core import engine

    steps = np.asarray(steps, dtype=float)
    if not np.isfinite(steps).all():
        raise ValueError("Category steps must be finite")
    eta = np.linspace(min(-4., float(steps.min()) - 2.), max(4., float(steps.max()) + 2.), 201)
    if result["config"]["model"] == "PCM":
        cumulative = np.r_[0., np.cumsum(steps)][None, :]
        probabilities = engine.category_prob_pcm(eta, cumulative, np.zeros(len(eta), dtype=int))
    else:
        probabilities = engine.category_prob_rsm(eta, np.r_[0., np.cumsum(steps)])
    figure = Figure(figsize=figsize, layout="constrained")
    axes = figure.subplots()
    for index, values in enumerate(probabilities.T):
        axes.plot(eta, values, label=str(index + result["prep"]["rating_min"]),
                  linewidth=1.4, **curve_style(index))
    axes.set(xlabel="Net predictor (logits)", ylabel="Category probability", ylim=(0, 1))
    axes.legend(title="Score", ncols=min(6, probabilities.shape[1]))
    figure.suptitle(title)
    diagnostic_note(figure, result, width=110)
    return style_figure(figure)


def attach_map_hover(canvas, figure, on_text):
    """Show full identifiers on hover, including when direct labels are crowded."""
    def inspect(event):
        for artist, frame in getattr(figure, "_mfrm_hover_points", []):
            if event.inaxes is not artist.axes:
                continue
            hit, info = artist.contains(event)
            if hit and len(info.get("ind", [])):
                row = frame.iloc[int(info["ind"][0])]
                text = f"{row['Facet']} / {row['Level']}  |  測定値 {row['Estimate']:.3f} logit"
                for key, label in (("InfitZSTD", "近似Infit ZSTD"), ("Infit", "Infit MnSq"), ("N_Fit", "評定数")):
                    if key in row and pd.notna(row[key]):
                        text += f"  |  {label} {row[key]:.3g}"
                on_text(text)
                return
        on_text("")
    return canvas.mpl_connect("motion_notify_event", inspect)
