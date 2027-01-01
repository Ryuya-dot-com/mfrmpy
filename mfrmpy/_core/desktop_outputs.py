"""Native figures and offline reports from retained, qualified analysis records."""
import html
import json
import textwrap
from unicodedata import east_asian_width

import numpy as np
import pandas as pd
from scipy.stats import norm

from .._rubric import selection_rule
from . import anchor_sensitivity, basic_analysis as basic, engine, interval_reporting, output_qualification, project, rater_dff
from .desktop_analysis import current_tables as current_tables, saved_pca_hold, pca_axis_holds
from . import interval_precision, visual_maps as maps
from .measure_reporting import MeasureReport, fair_scores, common_qualifications, REFERENCES
from . import contrast_intervals, joint_interaction as joint
from .figure_presentation import DEFAULT_PRESENTATION, figure_note
from .plot_selection import (
    CALIBRATION_PLOTS, FIGURES_HINT, KIND_ALIASES, figure_choices, pending_output, plot_requests, rater_facet, resolve_view,
)

try:
    from matplotlib.figure import Figure
except ModuleNotFoundError as exc:
    if exc.name != "matplotlib":
        raise
    raise ModuleNotFoundError(FIGURES_HINT, name=exc.name) from exc


DIAGNOSTIC_GUIDES = {
    'ja': {
        'facet': '各相水準の推定位置（logit）です。条件付き／固定SD MMLの区間バーは探索的スクリーニング用（screening_only, SupportsFormalInference=FALSE）であり、固定アンカー・極端得点・識別不能時は点位置のみを示します。',
        'rater_severity': '相の推定位置（logit）の順位図です。正方向の意味は横軸に示します。区間バーは探索的スクリーニング用（screening_only, SupportsFormalInference=FALSE）であり、正式な差の検定ではありません。',
        'step': '中心化された段階閾値オフセット（logit）のラダーです。閾値の逆転は中間カテゴリーの最頻領域が狭いことを示しますが、自動的にカテゴリー統合を決める規則ではありません。',
        'bubble': '縦軸は推定値（logit）、横軸は適合度です。全点で探索用の標準誤差を使える場合はその値、使えない点がある場合は全点の評定数に応じてマーカーを大きくします。0.70・1.30（またはZSTDの±2）は点検用の参照線です。',
        'expected': '正味予測子（logit）に対する期待得点曲線 E[X | eta] です。採点基準の最低点・最高点と中央値を破線で示します。',
        'information': '単一評定あたりのカテゴリーFisher情報量 I(eta) と条件付きSE = 1/sqrt(I(eta)) です。較正パラメータを固定した条件付き指標（SupportsFormalInference=FALSE）です。',
        'fair_average': '観測平均得点と、相手相の厳しさ・難しさを調整した公正平均（FairM／FairZ）の比較です。45度破線からの縦方向のずれが文脈調整量を示します。',
        'unexpected': '観測得点と期待得点の乖離が大きい評定（標準化残差 StdResidual）の上位一覧です。±2・±3は点検の目安であり、入力誤りや採点基準の解釈差を原データで確認します。',
        'residual_qq': '対象者ごとに集約した標準化残差（sum(z)/sqrt(n)）の正規Q-Qプロットです。極端得点境界の対象者は除外しています。離散評定のため45度線からの軽微な乖離は生じ得ます。',
        'pca': '標準化残差の主成分分析（PCA）における上位コントラストの固有値です。第1コントラスト固有値が2.0前後以上の場合は、負荷量の正負両極と欠測の重なりを併せて確認してください。',
        'pca_loadings': '残差PCAの相関円です。最初の2成分でよく表される採点条件を矢印で示します。第1成分だけの表示も選べます。',
        'bias_ranked': '主効果較正を固定した条件付きバイアス交互作用セルの局所尺度シフト（FacetA 尺度・logit）の順位図です。非内部解セルは除外し、検定・区間は保留としています。',
    },
    'en': {
        'facet': 'Ranked facet-level locations (logits). Displayed interval bars are exploratory screening bands (screening_only; SupportsFormalInference=FALSE); fixed, extreme-score and unidentifiable levels show point locations only.',
        'rater_severity': 'Ranked facet locations (logits); the axis shows the direction of increasing estimates. Displayed interval bars are exploratory screening bands (screening_only; SupportsFormalInference=FALSE), not formal significance tests.',
        'step': 'Centered step threshold ladder (logits). Disordered crossings indicate narrow intermediate modal zones, not an automatic category-collapsing rule.',
        'bubble': 'Marker size increases with the exploratory ModelSE when available for every displayed point. Otherwise size reflects rating count throughout the figure. The reference lines at 0.70 and 1.30 (or ±2 ZSTD) are guides for inspection.',
        'expected': 'Expected score curve E[X | eta] across the net logit predictor, bounded by rubric minimum, midpoint and maximum reference lines.',
        'information': 'Single-observation category Fisher information I(eta) and conditional SE = 1/sqrt(I(eta)), holding calibration parameters fixed (screening_only; SupportsFormalInference=FALSE).',
        'fair_average': 'Fair average (FairM / FairZ) versus observed average score across facet levels. Vertical offsets from the 45-degree identity line show context adjustment for partner-facet locations.',
        'unexpected': 'Observations with the largest standardized residuals (StdResidual). Reference lines at ±2 and ±3 guide data and rubric inspection rather than automatic deletion.',
        'residual_qq': 'Normal Q-Q plot of person-aggregated standardized residuals (sum(z)/sqrt(n)), excluding JMLE extreme-score boundary persons. Discrete ratings produce approximate normality only.',
        'pca': 'Standardized residual PCA scree plot. Inspect substantive contrast poles alongside missingness overlap when the first contrast eigenvalue approaches or exceeds 2.0.',
        'pca_loadings': 'Residual PCA correlation circle or first-component loadings. Inspect opposing directions alongside residual overlap.',
        'bias_ranked': 'Ranked descriptive local measure shifts (logits on FacetA scale) for interior bias cells with main calibration held fixed. Non-interior cells are omitted and formal tests/intervals remain withheld.',
    },
}


def request_settings(analysis):
    """The saved calculation request, independent of view choices."""
    if 'bayes_analysis' in analysis:
        return analysis['bayes_analysis']['settings']
    if 'drift_analysis' in analysis:
        return dict(workflow='drift', drift_settings=analysis['drift_analysis']['settings'])
    if analysis['kind'] == 'gd-analysis-v2':
        return dict(workflow='gd', gd_settings=analysis['gd_analysis']['settings'])
    request = dict(workflow='mfrm', **analysis['fit_settings'],
        bias_requests=[e['settings'] for e in analysis.get('bias_analyses', [])],
        interval_requests=[e['settings'] for e in contrast_intervals.entries(analysis)],
        gd_settings=analysis.get('gd_analysis', {}).get('settings'))
    if analysis.get("rating_selection"):
        request["selection"] = analysis["rating_selection"]
    if request.pop("adaptive_quadrature", False):
        request["quad_points"] = "adaptive"
    if 'joint_analysis' in analysis:
        request['joint_settings'] = analysis['joint_analysis']['settings']
    return request


def _steps(result, level):
    config = result['config']
    if config['model'] == 'RSM':
        return np.asarray(result['params']['steps']), 'RSM · common steps'
    levels = list(config['facet_levels'][config['step_facet']])
    if level not in levels:
        raise ValueError('Choose a retained PCM step-facet level')
    return np.asarray(result['params']['steps_mat'])[levels.index(level)], f"PCM · {config['step_facet']} = {level}"


def _empty(axes, reason):
    axes.text(.5, .5, textwrap.fill(str(reason), 70), ha='center', va='center', transform=axes.transAxes)
    axes.set_axis_off()


def _shared_work_bars(ax, labels, observed, *, planned=None):
    """One count per observed link. Planned works never extend an observed bar."""
    positions = np.arange(len(labels))
    bars = ax.barh(positions, observed, height=.46, color=maps.PRIMARY)
    if planned is not None:
        ax.scatter(planned, positions, marker='|', s=330, linewidths=2.5, color=maps.SECONDARY, zorder=3)
    limit = max(1, *observed, *(planned or []))
    for i, bar in enumerate(bars):
        amount = str(observed[i])
        if planned is not None:
            amount += f" observed   /   {planned[i]} planned"
        ax.text(max(observed[i], planned[i] if planned else 0) + .025*limit, i, amount,
                va='center', fontsize=9, color='#19344b')
    ax.set(yticks=positions, yticklabels=[textwrap.fill(s, 38) for s in labels],
           ylim=(len(labels)-.5, -.5), xlim=(-.01*limit, (1.55 if planned else 1.16)*limit), xticks=[])
    ax.tick_params(length=0, labelsize=9)
    ax.spines[:].set_visible(False)


def _anchor_support_figure(analysis):
    selected = {anchor_sensitivity.TITLE, anchor_sensitivity.CONSTRAINTS, anchor_sensitivity.OCCASIONS,
                anchor_sensitivity.WORKS, anchor_sensitivity.INTERVALS}
    tables = {name: frame for name, frame, _ in anchor_sensitivity.tables(analysis, include=selected.__contains__)}
    links = tables[anchor_sensitivity.WORKS]
    scenarios = tables[anchor_sensitivity.TITLE]
    constraints = tables[anchor_sensitivity.CONSTRAINTS]
    labels = [f"{r.FromRater} ↔ {r.ToRater}" for r in links.itertuples()]
    counts = links.SharedWorks.tolist()
    if anchor_sensitivity.OCCASIONS in tables:
        years = tables[anchor_sensitivity.OCCASIONS].iloc[0]
        labels.append(f"{years.FirstOccasion} ↔ {years.SecondOccasion} · all raters")
        counts.append(years.SharedWorks)
    first = scenarios.iloc[0]
    top = .5 + .53*len(labels)
    bottom = 1 + .7*len(scenarios)
    fig = Figure(figsize=(11, top+bottom+1.1), layout="constrained")
    overlap, audit = fig.subplots(2, 1, height_ratios=[top, bottom])
    _shared_work_bars(overlap, labels, counts)
    path = {"direct": "direct link", "indirect": "indirect path", "none": "no observed path"}
    overlap.set_title(f"Shared works · {path[links.Path.iloc[0]]}", loc="left", fontsize=11)
    intervals = tables.get(anchor_sensitivity.INTERVALS)
    has_calibration = intervals is not None and intervals.CalibrationWorks.notna().any()
    columns = ["Scenario", "Fixed\nlevels", "Group\nmeans"]
    widths = [2.1, .7, .7]
    if has_calibration:
        columns += ["Calibration\nworks", "Also in\nanalysis"]
        widths += [1, 1]
    columns += ["Assignment support", "Difference\n(logits)"]
    widths += [2.4, 1.1]
    positions = np.cumsum(widths) - .5*np.array(widths)
    audit.set(xlim=(0, sum(widths)), ylim=(len(scenarios)-.5, -1.7))
    audit.set_axis_off()
    for x, title in zip(positions, columns, strict=True):
        audit.text(x, -1, title, ha="center", va="center", fontsize=9, weight="bold", color="#334155")
    for i, row in enumerate(scenarios.itertuples()):
        kinds = constraints.loc[constraints.Scenario.eq(row.Scenario), "Kind"]
        values = [textwrap.fill(row.Scenario, 22), kinds.eq("fixed").sum(), kinds.eq("group_mean").sum()]
        if has_calibration:
            block = intervals.loc[intervals.Scenario.eq(row.Scenario) & intervals.CalibrationWorks.notna()]
            values += ["—", "—"] if block.empty else [
                int(block.CalibrationWorks.iloc[0]),
                "Unverified" if pd.isna(block.OverlapWorks.iloc[0]) else int(block.OverlapWorks.iloc[0])]
        held = pd.isna(row.Estimate)
        difference = "Withheld" if held else f"{row.Estimate:+.3f}"
        if difference in ("-0.000", "+0.000"):
            difference = "0.000"
        values.extend([textwrap.fill(row.AssignmentSupport.replace("_", " "), 24),
                       difference])
        audit.axhspan(i-.47, i+.47, color="#f1f5f9" if i%2 == 0 else "#f8fafc")
        for j, (x, value) in enumerate(zip(positions, values, strict=True)):
            color = ("#92400e" if held else "#075985") if j == len(values)-1 else "#19344b"
            audit.text(x, i, str(value), ha="center", va="center", fontsize=9, color=color)
    audit.set_title(textwrap.fill(f"Severity difference · {first.FirstLevel} − {first.SecondLevel}", 90),
                    loc="left", fontsize=11)
    fig.suptitle("Anchor sensitivity · shared works and constraints")
    note = ("Link counts can overlap. Shared works alone do not establish identification. "
            "Each group mean is one constraint. Differences are exploratory.")
    if has_calibration:
        note += " Calibration overlap counts calibration works used in this analysis."
    holds = [f"{', '.join(rows.Scenario)} · {reason}" for reason, rows in scenarios.groupby("Reason", sort=False)
             if reason]
    cue = "Shared works alone cannot establish identification."
    if holds:
        cue += " See the scenario table for hold reasons."
    figure_note(fig, textwrap.fill(" ".join([note, *holds]), 118), cue)
    return maps.style_figure(fig)


def _dff_page(items, top_n, index):
    if not basic._is_int(top_n) or top_n < 1:
        raise ValueError("top_n must be a positive integer")
    pages = max(1, (len(items) + int(top_n) - 1) // int(top_n))
    if not basic._is_int(index) or not 0 <= index < pages:
        raise ValueError(f"Choose a zero-based page index from 0 to {pages - 1}")
    start = int(index) * int(top_n)
    return items[start:start + int(top_n)], f"Page {index + 1} of {pages}"


def _dff_support_figure(analysis, level, top_n, index):
    if "rater_dff" not in analysis:
        raise ValueError("The analysis has no retained group DFF request")
    scores = analysis["rater_dff"]["audit"].get("score_support")
    tables = {name: frame for name, frame, _ in rater_dff.tables(analysis)}
    frame = tables.get(rater_dff.SCORES)
    plan = tables.get(rater_dff.PLAN)
    if frame is None or "SharedWorks" not in frame:
        raise ValueError("The saved analysis lacks the ratings needed for group counts")
    maximum = max(1, int(frame.Ratings.max()))
    if level is not None:
        frame = frame[frame.Rater == str(level)]
        if frame.empty:
            raise ValueError("Choose an observed or planned rater")
    left, right = analysis["rater_dff"]["settings"]["difference"]
    raters = list(frame.Rater.unique())
    raters.sort(key=lambda r: r not in (left, right))
    shown, page = _dff_page(raters, top_n, index)
    frame = frame.loc[frame.Rater.isin(shown)]
    ids = ["Rater", "Group"]
    order = pd.MultiIndex.from_product([shown, sorted(frame.Group.unique())], names=ids)
    counts = frame.drop_duplicates(ids).set_index(ids).reindex(order)
    rubric = range(scores["rating_min"], scores["rating_max"] + 1)
    frequency = frame.pivot(index=ids, columns="Score", values="Ratings")
    cells = frequency.reindex(index=counts.index, columns=rubric).fillna(0).to_numpy(int)
    height = 1.45 + .35*len(counts)
    fig = Figure(figsize=(11, height + (2.5 if plan is not None else .75)), layout="constrained")
    grid = fig.add_gridspec(2 if plan is not None else 1, 2, width_ratios=[1.15, 1],
                            height_ratios=[height, 1.65] if plan is not None else [height])
    totals = fig.add_subplot(grid[0, 0])
    heat = fig.add_subplot(grid[0, 1], sharey=totals)
    heat.tick_params(labelleft=False)
    metrics = ["GroupWorks", "RaterWorks", "SharedWorks", "RaterRatings"]
    headers = ["Group\nworks", "Rated\nworks", "Shared\nwith any", "Ratings"]
    if plan is None:
        metrics.append("PairSharedWorks")
        headers.append(f"{left} & {right}\nin group")
    if "MinRatings" in counts:
        headers.append(f"Min. {counts.MinRatings.iloc[0]}\nratings")
    totals.set_title(f"{page}   ·   {len(shown)} of {len(raters)} raters", loc="left", fontsize=11, pad=12)
    totals.set_xticks(range(len(headers)), headers, fontsize=9)
    totals.set_xlim(-.5, len(headers)-.5)
    totals.set_yticks(range(len(counts)), [f"{r}  ·  {g}" for r, g in counts.index])
    for (i, j), value in np.ndenumerate(counts[metrics].to_numpy()):
        totals.text(j, i, str(value), ha="center", va="center", color="#233953")
    for i, status in enumerate(counts.CountStatus):
        if i % 2 == 0:
            totals.axhspan(i-.5, i+1.5, color="#f1f5f9", zorder=0)
        if status in ("below_min_obs", "no_ratings"):
            totals.axhspan(i-.5, i+.5, color="#ffedd5", zorder=1)
        if "MinRatings" in counts:
            label = {"met": "Met", "below_min_obs": "Below", "no_ratings": "No data"}[status]
            totals.text(len(metrics), i, label, ha="center", va="center", fontsize=9,
                        color="#92400e" if status != "met" else "#145954")
    image = heat.imshow(cells, cmap="viridis", vmin=0, vmax=maximum, aspect="auto")
    heat.set_xticks(range(len(rubric)), list(rubric))
    heat.set_xlabel("Ratings by score")
    for (i, j), value in np.ndenumerate(cells):
        heat.text(j, i, str(value), ha="center", va="center",
                  color="white" if image.norm(value) < .45 else "#101820")
    for ax in (totals, heat):
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
    if plan is not None:
        pair = fig.add_subplot(grid[1, :])
        _shared_work_bars(pair, plan.Group.tolist(), plan.ObservedSharedWorks.tolist(),
                          planned=plan.PlannedSharedWorks.tolist())
        pair.set_title(textwrap.fill(f"Works scored by both {left} and {right} · by group", 85),
                       loc="left", fontsize=11)
    fig.suptitle("Group DFF · observed works and ratings")
    row = tables[rater_dff.TITLE].iloc[0]
    note = f"{row.Target} · {row.Status.replace('_', ' ')}. {row.Reason}".rstrip()
    if "MinRatings" in counts:
        note += " The minimum describes counts only. It does not determine whether the contrast is estimable."
    if plan is not None:
        note += " Orange marks show the plan. Only observed ratings contribute to the comparison."
    cue = row.Reason or ("Only observed ratings contribute to the comparison." if plan is not None else "")
    figure_note(fig, textwrap.fill(note, 118), cue)
    return maps.style_figure(fig)


def _dff_restoration_figure(analysis, level, top_n, index):
    project.validate_analysis(analysis)
    entry = analysis.get("rater_dff", {})
    audit = entry.get("audit", {})
    if "plan" not in audit:
        raise ValueError("Specify planned_assignments in with_rater_dff() before reviewing missing ratings")
    rater_dff._check_assignments(analysis)
    missing = audit["plan"]["missing"]
    if level is not None:
        missing = [item for item in missing if item["assignment"][audit["rater"]] == str(level)]
        if not missing:
            raise ValueError("Choose a rater with missing planned ratings")
    settings = entry["settings"]
    first, second = settings["group_difference"]
    left, right = settings["difference"]
    title = f"Group DFF · ({left} − {right}) in {first} minus {second}"
    if not missing or audit["observation_estimable"] is True:
        _dff_page([], top_n, index)
        fig = Figure(figsize=(9, 2), layout="constrained")
        message = ("No planned ratings are missing." if not missing else
                   "Observed assignments already support the contrast. Restoration was not needed.")
        _empty(fig.subplots(), message)
        fig.suptitle(title)
        return maps.style_figure(fig)

    # Keep the full cell identity even when several task or criterion facets vary.
    keys = [audit["group"], audit["person"], audit["rater"]]
    others = [f for f in analysis["fit_settings"]["facet_cols"] if f != settings["cell_facet"]]
    column = others[-1] if others else None
    if column and len({item["assignment"][column] for item in missing}) > 12:
        column = None
    keys.extend(f for f in others if f != column)
    rows = {}
    for item in missing:
        cell = item["assignment"]
        row = tuple(cell[key] for key in keys)
        rows.setdefault(row, {})[cell[column] if column else "Rating"] = item["restores_contrast"]
    ordered = sorted(rows, key=lambda key: (True not in rows[key].values(), key))
    shown, page = _dff_page(ordered, top_n, index)
    cols = sorted({c for row in ordered for c in rows[row]})
    fig = Figure(figsize=(max(8, 4 + .9*len(cols)), 2.2 + .32*len(shown)), layout="constrained")
    ax = fig.subplots()
    colors = {True: ("Yes", maps.COLORS[3], "white"), False: ("No", "#e1e8ef", "#26384c"),
              None: ("?", "#ffe5af", "#7a420c")}
    for i, row in enumerate(shown):
        for j, col in enumerate(cols):
            if col in rows[row]:
                text, color, ink = colors[rows[row][col]]
                ax.barh(i, .98, height=.93, left=j-.49, color=color)
                ax.text(j, i, text, ha="center", va="center", color=ink, fontsize=9)
    ax.set(xlim=(-.5, len(cols)-.5), ylim=(len(shown)-.5, -.5))
    ax.set_yticks(range(len(shown)), ["  ·  ".join(row) for row in shown])
    ax.set_xticks(range(len(cols)), [textwrap.fill(c, 12) for c in cols])
    ax.xaxis.tick_top()
    ax.tick_params(length=0, labelsize=9)
    ax.spines[:].set_visible(False)
    count = sum(item["restores_contrast"] is True for item in missing)
    unchecked = sum(item["restores_contrast"] is None for item in missing)
    ax.set_title(page + "    |    " + "  ·  ".join(keys) + (f"   /   {column}" if column else ""),
                 loc="left", fontsize=10, pad=12)
    ax.set_xlabel(f"Single ratings that restore identification: {count} of {len(missing)} missing"
                  f"   ·   {unchecked} unchecked   ·   {len(shown)} of {len(rows)} rows shown\n"
                  "Yes = sufficient alone    No = insufficient alone    ? = unchecked    Blank = no missing rating",
                  fontsize=9, labelpad=8, linespacing=1.6)
    fig.suptitle(textwrap.fill(title, 88))
    fig.supxlabel("Each rating is checked separately. Structural support does not guarantee precision.", fontsize=9)
    return maps.style_figure(fig)


def _difference_guides(ax, threshold):
    ax.axvline(0, color='#64748b', linewidth=.8, zorder=0)
    if threshold is None:
        return ""
    ax.axvline(threshold, color=maps.SECONDARY, linestyle='--', linewidth=1, zorder=1,
               label=f"Reference {threshold:g}")
    return f" Dashed line: prespecified important difference = {threshold:g} logits."


def _rater_dff_figure(analysis, style):
    project.validate_analysis(analysis)
    if "rater_dff" not in analysis:
        raise ValueError("The analysis has no retained group DFF request")
    row, links = rater_dff.report(analysis)
    fig = Figure(figsize=(9, 3.5 + .42*len(links)), layout='constrained')
    ax, support = fig.subplots(2, 1)
    label = row["Target"]
    if row["CI_Level"] is not None:
        label += f" · {100*row['CI_Level']:g}% model-based interval"
    ax.set_title(textwrap.fill(label, 76))
    note = rater_dff.NOTE
    guide = ""
    if row["Estimate"] is None:
        _empty(ax, row["Reason"])
    else:
        x = row["Estimate"]
        guide = _difference_guides(ax, row.get("ImportantDifference"))
        note += guide
        _forest_point(ax, x, row["Lower"], row["Upper"], 0, maps.SECONDARY, 'o', style, se=row["SE"])
        if row["SE"] is None:
            ax.text(.01, .85, textwrap.fill(row["Reason"], 72), transform=ax.transAxes, va='top', fontsize=8)
        elif style == "halfeye":
            ax.set_ylim(.08, -.32)
        ax.set(yticks=[], xlabel='Severity contrast (logits)')
    if links:
        support.set_title("Shared works by group")
    else:
        requested = []
        if row.get("RequestedIntervalLevel") is not None:
            requested.append(f"Requested interval level: {100*row['RequestedIntervalLevel']:g}%")
        if row.get("ImportantDifference") is not None:
            requested.append(f"Reference difference: {row['ImportantDifference']:g} logits")
        _empty(support, " · ".join(requested) or "Shared works could not be verified.")
    support.set_axis_off()
    for i, link in enumerate(links):
        y = 1-(i+.5)/len(links)
        for pos, label in ((.02, link["Group"]), (.24, link["FromRater"]), (.82, link["ToRater"])):
            support.text(pos, y, textwrap.fill(label, 18), transform=support.transAxes, va='center')
        count = "No observed path"
        if link["Path"] != "none":
            support.plot([.39, .78], [y, y], '-o', markersize=3, color='#64748b', transform=support.transAxes)
            count = f"{link['SharedWorks']} shared"
            if "EndpointWorks" in link:
                count += f" · {link['EndpointWorks']} at an endpoint"
        support.text(.585, y, count, transform=support.transAxes, ha='center', va='center',
                     bbox=dict(facecolor='white', edgecolor='none', pad=2), fontsize=9)
    fig.suptitle(rater_dff.TITLE)
    if style == "halfeye" and row["SE"] is not None:
        note += " Shading shows a normal approximation from the retained estimate and SE."
    cue = "Positive values mean the first rater is relatively stricter in the first group." if row["Estimate"] is not None else ""
    if style == "halfeye" and row["SE"] is not None:
        cue += " Shading shows a normal approximation."
    figure_note(fig, textwrap.fill(note, 110), cue + guide)
    return maps.style_figure(fig)


def _forest_point(ax, estimate, low, high, y, color, marker, style, height=.25, *, se=None):
    if pd.isna(estimate):
        return
    if pd.isna(low) or high == low:
        ax.plot(estimate, y, marker=marker, color=color, linestyle='none')
        return
    ax.errorbar(estimate, y, xerr=[[estimate-low], [high-estimate]], fmt=marker, capsize=4, color=color)
    if style == 'halfeye' and pd.notna(se) and se > 0:
        x = np.linspace(estimate-3.5*se, estimate+3.5*se, 161)
        ax.fill_between(x, y, y-height*np.exp(-.5*((x-estimate)/se)**2), color=color, alpha=.25)


def _contrast_figure(analysis, entry, view, presentation):
    """Use the same qualification, target order and notes as the public table."""
    settings = entry["settings"]
    facet = settings["facet"]
    pair = settings.get("difference")
    named = "contrasts" in settings
    if view == "difference" and not (pair or named):
        raise ValueError("Request a difference or named contrasts to plot comparisons")
    if view == "levels" and (named or analysis["result"]["config"]["method"] == "JMLE"):
        raise ValueError("Level views require an MML request for facet levels or a pair")
    frame, note = interval_reporting.interval_table(analysis, entry, display=True)

    pair_only = bool(pair) and view != "levels"
    if pair_only:
        frame = contrast_intervals.requested_rows(settings, frame)
    notices = {item["target"]: item for item in interval_precision.notices(
        analysis["result"], entry, frame)}
    if "ConditionalStatus" in frame:
        # Keep both estimates visible even in a figure without its caption.
        paired = frame.copy()
        finite = paired.ConditionalStatus.eq("finite")
        paired["CIEligible"] = finite
        paired["Use"] = np.where(finite, paired.ConditionalUse, "Withheld")
        paired["Reason"] = [interval_reporting.conditional_text(r) for r in frame.itertuples()]
        for column in ("Estimate", "Lower", "Upper"):
            paired[column] = paired.get("Conditional" + column, np.nan)
        paired["Interval"] = [interval_reporting.interval_text(r.Lower, r.Upper) if r.CIEligible else ""
                              for r in paired.itertuples()]
        frame = pd.concat([paired.assign(Estimator="Conditional"), frame.assign(Estimator="JMLE")])
        frame = frame.sort_index(kind="stable").reset_index(drop=True)
    labels = []
    for i, row in enumerate(frame.itertuples()):
        label = interval_reporting.contrast_label(analysis, settings, row.Target)
        if pair and not pair_only and i == len(frame)-1:
            label += " (difference)"
        if row.Use == "Fixed":
            label += " (fixed)"
        label = textwrap.fill(label, 23, break_on_hyphens=False)
        if hasattr(row, "Estimator"):
            conditional = "Conditional · exploratory" if row.SelectionHold else "Conditional · exact"
            label += "\n" + (conditional if row.Estimator == "Conditional" else "JMLE · exploratory")
        support = getattr(row, "AssignmentSupport", "")
        if support == "population_dependent":
            label += "\n(common population\nrequired)"
        elif support == "unverified":
            label += "\n(support unverified)"
        labels.append(label)
    # Allow long labels and held rows to occupy more than one line.
    heights = [max(.45, .19*(label.count("\n")+1)+.16,
                   .66 if row.Use == "Withheld" or row.Target in notices else 0.)
               for label, row in zip(labels, frame.itertuples())]
    y = np.cumsum(heights) - np.asarray(heights)/2
    caption = textwrap.fill(note, 100, break_on_hyphens=False)
    height = 1.29 + sum(heights)  # Two header lines at manuscript width.
    if presentation == "explained":
        height += .32
    fig = Figure(figsize=(7.5, height), layout="constrained")
    ax, values = fig.subplots(1, 2, width_ratios=(1.4, 1))
    values.set_axis_off()
    values.set_xlim(0, 1)
    for axis in (ax, values):
        axis.set_ylim(sum(heights), 0)
    ax.set_yticks(y, labels)
    for tick in ax.get_yticklabels():
        tick.set_parse_math(False)
    shown = frame.CIEligible | frame.Use.eq("Fixed")
    if shown.any():
        ax.axvline(0, color="#777777", linestyle="--", linewidth=.85, zorder=0)
        direction = "higher" if analysis["result"]["config"]["facet_signs"][facet] > 0 else "lower"
        if pair_only:
            label = f"{facet} (logits) · Positive = {direction} scores for {pair[0]}"
            if len(label) > 53:
                label = f"{facet} (logits)\nPositive = {direction} scores for the first level"
        elif named:
            label = f"{facet} severity contrast (logits)"
        else:
            label = f"{facet} coefficient (logits)\nHigher values predict {direction} scores"
        ax.set_xlabel(label, fontsize=9, parse_math=False)
    else:
        ax.set_xticks([])
        scale = "severity contrast" if named else "coefficient"
        if pair_only:
            scale += " difference"
        ax.set_xlabel(f"{facet} {scale}", fontsize=9, parse_math=False)
    pct = interval_reporting.interval_percent(settings["level"])
    if frame.CIEligible.any():
        scope = "" if "Estimator" in frame else "exploratory "
        values.set_title(f"Estimate\n[{pct}% {scope}interval]", fontsize=9)
    else:
        values.set_title(f"Requested level\n{pct}%", fontsize=9)
    for i, (pos, row) in enumerate(zip(y, frame.itertuples())):
        if not row.CIEligible and row.Use != "Fixed":
            ax.text(.5, pos, textwrap.fill(row.Reason, 42),
                    transform=ax.get_yaxis_transform(), ha="center", va="center",
                    fontsize=8, backgroundcolor="white", parse_math=False)
            message = "Interval withheld"
            estimate = getattr(row, "Estimate", None)
            if (getattr(row, "SelectionDiagnostic", False) and not hasattr(row, "Estimator")
                    and pd.notna(estimate) and np.isfinite(estimate)):
                message += f"\nDiagnostic estimate {interval_reporting.brief_number(estimate)} logits"
            values.text(.5, pos, message, ha="center", va="center", fontsize=9)
            continue
        fixed = row.Use == "Fixed"
        color = "#12755C" if row.Use == "Conditional" else ("#344955" if fixed else maps.PRIMARY)
        _forest_point(ax, row.Estimate, row.Lower, row.Upper, pos, color,
                      "D" if fixed or row.Use == "Conditional" else "o", "forest")
        item = notices.get(row.Target) if not pair or i == len(frame)-1 else None
        text = interval_reporting.brief_number(row.Estimate)
        if row.CIEligible:
            limits = interval_reporting.brief_interval(row)
            if len(text) + len(limits) > 30:
                limits = limits.replace(", ", ",\n") if len(limits) > 30 else limits
                text += "\n" + limits
            else:
                text += " " + limits
        values.text(.5, pos, text, ha="center", va="bottom" if item else "center", fontsize=9)
        if item:
            warning = ("Including zero depends on precision" if item["lower"] is not None
                       else "Near zero. Finer check unavailable.")
            values.text(.5, pos, warning, ha="center", va="top", fontsize=8, fontstyle="italic")
    fig.suptitle(f"Requested intervals · {facet}", parse_math=False)
    # Direction, holds and precision notices are already adjacent to the data.
    figure_note(fig, caption)
    return maps.style_figure(fig)


def _anchor_sensitivity_figure(analysis, *, view='levels', style='forest', levels=None):
    from . import anchor_levels
    project.validate_analysis(analysis)
    if 'anchor_sensitivity' not in analysis:
        raise ValueError('No retained anchor sensitivity analysis')
    if view == "support":
        if levels is not None or style != "forest":
            raise ValueError("Anchor support uses the saved pair and has no distribution style")
        return _anchor_support_figure(analysis)
    if view not in ('levels', 'difference') or style not in ('forest', 'halfeye'):
        raise ValueError("Use view='levels'|'difference'|'support' and style='forest'|'halfeye'")
    if view == 'difference':
        if levels is not None:
            raise ValueError('levels selects individual levels; the difference is retained from the analysis')
        return _anchor_difference_figure(analysis, style=style)
    entry = anchor_sensitivity.reporting_entry(analysis)
    known = analysis['result']['config']['facet_levels'][entry['rater']]
    if levels is None:
        levels = entry['difference']
    if (not isinstance(levels, (tuple, list)) or not levels or any(not isinstance(x, str) or x not in known for x in levels)
            or len(set(levels)) != len(levels)):
        raise ValueError('levels must contain distinct retained rater levels')
    table = anchor_levels.table(analysis, entry, include_covariance=False)
    table = table.loc[table.Level.isin(levels)]
    groups = list(table.groupby('Scenario', sort=False))
    heights = [max(2.2, .32*len(rows)+1.5) for _, rows in groups]
    fig = Figure(figsize=(11, sum(heights)+1.7), layout='constrained')
    axes = fig.subplots(len(groups), 1, squeeze=False, gridspec_kw={'height_ratios': heights}).ravel()
    colors = maps.COLORS
    markers = ('o', 's', '^', 'D', 'v', 'P', 'X', '*')
    spacing = .7/len(levels)
    comparable = {}
    for ax, (name, rows) in zip(axes, groups, strict=True):
        bases = rows.Basis.drop_duplicates().tolist()
        ticks = []
        for j, basis in enumerate(bases):
            block = rows.loc[rows.Basis.eq(basis)].set_index('Level')
            notes = list(dict.fromkeys(block.Reason[block.Reason.ne('')]))
            fixed = block.index[block.Status.eq('fixed')].tolist()
            if fixed:
                notes.append('Fixed: ' + ', '.join(fixed))
            ticks.append(basis.replace('_', ' ').capitalize() + ('\n' + textwrap.fill('; '.join(notes), 40) if notes else ''))
            for i, label in enumerate(levels):
                row = block.loc[label]
                y = j + (i-(len(levels)-1)/2)*spacing
                _forest_point(ax, row.Estimate, row.Lower, row.Upper, y, colors[i % len(colors)],
                              markers[i % len(markers)], style, height=spacing*.8, se=row.SE)
        for i, label in enumerate(levels):
            ax.plot([], [], marker=markers[i % len(markers)], color=colors[i % len(colors)], linestyle='none', label=label)
        ax.legend(loc='best', ncol=min(4, len(levels)), fontsize=9)
        ax.set(yticks=range(len(bases)), yticklabels=ticks, ylim=(len(bases)-.5, -.65),
               xlabel='Native rater coefficient (logits)')
        ax.set_title(textwrap.fill(name + ' · ' + rows.Origin.iloc[0], 100), fontsize=10)
        ax.grid(axis='x', alpha=.2)
        if rows.Estimate.isna().all():
            ax.set_xticks([])
            ax.text(.5, .5, 'Level estimates not available', transform=ax.transAxes, ha='center')
        else:
            # Include the origin and retain visible scale even for rounding noise.
            low, high = ax.dataLim.intervalx
            ax.set_xlim(min(-.05, low - .05), max(.05, high + .05))
            comparable.setdefault(rows.Origin.iloc[0], []).append(ax)
            ax.ticklabel_format(axis="x", useOffset=False)
            values = rows.Estimate.dropna()
            if len(values) > 1 and np.ptp(values.to_numpy()) < 1e-9:
                ax.set_xlabel("Native rater coefficient (logits) · displayed estimates differ by less than 1e-9")
    for group in comparable.values():
        lo, hi = zip(*(ax.get_xlim() for ax in group))
        for ax in group:
            ax.set_xlim(min(lo), max(hi))
    note = (f"FacetSign={int(table.FacetSign.iloc[0])}: "
            + ('larger coefficients lower predicted scores. ' if table.FacetSign.iloc[0] < 0 else 'larger coefficients raise predicted scores. ')
            + 'Origins may differ across scenarios. Interval overlap does not test the difference. '
              'Pointwise 95% model approximations; CoverageQualified=False. Fixed points have no conditional sampling interval.')
    if style == 'halfeye':
        note += ' Shading: normal approximation from estimate and SE, not posterior or empirical draws.'
    fig.suptitle('Rater levels · ' + ('color-coded forest' if style == 'forest' else 'normal-approximation half-eyes'))
    cue = "Origins may differ. Interval overlap cannot establish a difference."
    if style == "halfeye":
        cue += " Shading shows a normal approximation."
    figure_note(fig, textwrap.fill(note, 115), cue)
    return maps.style_figure(fig)


def _anchor_difference_figure(analysis, *, style='forest'):
    project.validate_analysis(analysis)
    if "anchor_sensitivity" not in analysis:
        raise ValueError("No retained anchor sensitivity analysis")
    entry = anchor_sensitivity.reporting_entry(analysis)
    rows = []
    for scenario in entry["scenarios"]:
        if "interval" in scenario:
            rows.extend(anchor_sensitivity._interval_rows(scenario, scenario.get("population_prior_sd"),
                                                          entry.get("important_difference")))
        else:
            rows.append(dict(Scenario=scenario["name"], Basis="point_only", Estimate=scenario["estimate"],
                             Lower=None, Upper=None, Reason=scenario["reason"] or "Intervals not retained"))
    fig = Figure(figsize=(11, max(4.5, .7 * len(rows) + 2)), layout='constrained')
    ax = fig.subplots()
    colors = {"shared_calibration": maps.ACCENT, "conditional": maps.SECONDARY, "no_anchors": maps.PRIMARY}
    labels = []
    for index, row in enumerate(rows):
        label = row["Scenario"]
        if row["Basis"] != "no_anchors" or label != anchor_sensitivity.REFERENCE:
            label += " · " + row["Basis"].replace("_", " ")
        if row["Reason"]:
            label += "\n" + row["Reason"]
        labels.append(textwrap.fill(label, 48))
        if row["Estimate"] is not None:
            x = row["Estimate"]
            color = colors.get(row["Basis"], "#64748b")
            _forest_point(ax, x, row["Lower"], row["Upper"], index, color, 'o', style, se=row.get("SE"))
    guide = ""
    if any(row["Estimate"] is not None for row in rows):
        guide = _difference_guides(ax, entry.get("important_difference"))
    else:
        ax.set_xticks([])
        ax.text(.5, .5, 'Contrast withheld', transform=ax.transAxes, ha='center', va='center')
    ax.set(yticks=range(len(rows)), yticklabels=labels,
           xlabel=textwrap.fill(' minus '.join(entry['difference']) + ' (severity logits)', 80))
    ax.set_ylim(len(rows)-.5, -.5)
    fig.suptitle('Anchor sensitivity · 95% model-based intervals when available')
    note = ('Conditional intervals hold anchors fixed; shared intervals include calibration, receiving and cross terms. '
            'CoverageQualified=False. Sampling-error propagation does not correct drift in the anchored raters.')
    note += guide
    if style == 'halfeye':
        note += ' Shading: normal approximation from estimate and SE, not posterior or empirical draws.'
    has_interval = any(pd.notna(row["Lower"]) for row in rows)
    cue = "Intervals do not account for anchor drift." if has_interval else ""
    if style == "halfeye" and has_interval:
        cue += " Shading shows a normal approximation."
    figure_note(fig, textwrap.fill(note, 110), cue + guide)
    return maps.style_figure(fig)


def _step_series_list(result, level):
    config = result['config']
    if config['model'] == 'RSM' or level is not None:
        steps, label = _steps(result, level)
        if not np.isfinite(steps).all():
            raise ValueError('Category steps must be finite')
        return [(label, steps)]
    levels = list(config['facet_levels'][config['step_facet']])
    mat = np.asarray(result['params']['steps_mat'], dtype=float)
    out = [(f"{config['step_facet']} = {lv}", mat[i]) for i, lv in enumerate(levels) if np.isfinite(mat[i]).all()]
    if not out:
        raise ValueError('Category steps must be finite')
    return out


def _require_mfrm(analysis, kind):
    if 'result' not in analysis:
        raise ValueError(f"Figure kind '{kind}' requires a fitted MFRM result")
    return analysis['result'], analysis.get('diagnostics') or {}


def _validate_facet_choice(facet, result, extra_facets=()):
    if facet is None:
        return
    known = {'Person', *(result.get('config', {}).get('facet_names') or []), *map(str, extra_facets)}
    if str(facet) not in known:
        raise ValueError(f'Unknown facet: {facet}')


def _facet_estimates_figure(analysis, *, facet=None, rater_default=False, top_n=40):
    result, diagnostics = _require_mfrm(analysis, 'rater_severity' if rater_default else 'facet')
    fnames = list(result.get('config', {}).get('facet_names') or [])
    if rater_default and facet is None:
        facet = rater_facet(analysis)
        if facet is None:
            raise ValueError("Specify facet= for the rater profile when no rater facet is identified")
    raw = diagnostics.get('measures')
    extra = raw['Facet'].astype(str).unique() if isinstance(raw, pd.DataFrame) and 'Facet' in raw.columns else ()
    _validate_facet_choice(facet, result, extra)
    top_n = max(1, int(top_n))
    title_base = 'Facet-level estimates'
    xlabel = 'Measure (logits)'
    if facet is not None:
        positive = result['config'].get('facet_signs', {}).get(facet, -1) > 0 or facet == 'Person'
        xlabel += ' · higher values ' + ('raise' if positive else 'lower') + ' expected scores'
        if rater_default and (facet.casefold() == 'rater' or facet == rater_facet(analysis)):
            title_base = 'Rater leniency profile' if positive else 'Rater severity profile'
        title_base += f' · {facet}'

    fig = Figure(figsize=(9, 4.8), layout='constrained')
    ax = fig.subplots()
    hold_reason = output_qualification.calibration_inference_hold_reason(result)
    if hold_reason == output_qualification.OPTIMIZER_TERMINATION_HOLD_REASON:
        _empty(ax, 'Withheld: ' + maps.map_caution(result))
        fig.suptitle(title_base)
        figure_note(fig, textwrap.fill(maps.map_caution(result), 110))
        return maps.style_figure(fig)

    report = MeasureReport(result, diagnostics)
    q = report.qualified
    if q.empty or not {'Facet', 'Level', 'Estimate'}.issubset(q.columns):
        _empty(ax, 'No facet-level estimates available')
        fig.suptitle(title_base)
        return maps.style_figure(fig)

    rows = report.plot_rows(facet)
    rows['Estimate'] = pd.to_numeric(rows['Estimate'], errors='coerce')
    rows = rows.loc[np.isfinite(rows['Estimate'])].copy()
    if rows.empty:
        _empty(ax, 'No finite estimates available for the selected facet')
        fig.suptitle(title_base)
        return maps.style_figure(fig)

    truncated = False
    if len(rows) > top_n:
        rows = rows.assign(_abs=rows['Estimate'].abs()).sort_values('_abs', ascending=False).head(top_n).drop(columns=['_abs'])
        truncated = True
    facet_order = {name: idx for idx, name in enumerate([*fnames, 'Person'])}
    rows = rows.assign(_f_ord=rows['Facet'].astype(str).map(lambda f: facet_order.get(f, 999)))
    rows = rows.sort_values(['_f_ord', 'Estimate'], kind='mergesort').drop(columns=['_f_ord']).reset_index(drop=True)

    ax.set_ylim(-.55, len(rows) - .45)
    ax.axvline(0, color='#8593a4', linestyle='--', linewidth=.8, zorder=1)
    multi_facet = rows['Facet'].astype(str).nunique() > 1
    ci_ok = (
        rows.get('CIUse', pd.Series('', index=rows.index)).astype(str).eq('screening_only')
        & np.isfinite(pd.to_numeric(rows.get('EffectiveCI_Lower', np.nan), errors='coerce'))
        & np.isfinite(pd.to_numeric(rows.get('EffectiveCI_Upper', np.nan), errors='coerce'))
    )
    rows['_y'] = np.arange(len(rows))
    for idx, fname in enumerate(dict.fromkeys(rows['Facet'].astype(str))):
        sub = rows.loc[rows['Facet'].astype(str).eq(fname)]
        color = maps.COLORS[idx % len(maps.COLORS)]
        sub_ci = sub.loc[ci_ok.loc[sub.index]]
        if not sub_ci.empty:
            x = sub_ci['Estimate'].to_numpy(dtype=float)
            lo = pd.to_numeric(sub_ci['EffectiveCI_Lower'], errors='coerce').to_numpy(dtype=float)
            hi = pd.to_numeric(sub_ci['EffectiveCI_Upper'], errors='coerce').to_numpy(dtype=float)
            ax.errorbar(
                x, sub_ci['_y'].to_numpy(), xerr=np.vstack([np.maximum(0., x - lo), np.maximum(0., hi - x)]),
                fmt='o', color=color, capsize=3, markersize=5.5, linewidth=1.1, label=fname if multi_facet else 'Screening interval',
            )
        for fixed, marker, status in ((True, 'D', 'Fixed'), (False, 'o', 'Point only')):
            points = sub.loc[~ci_ok.loc[sub.index] & sub.Fixed.eq(fixed)]
            if not points.empty:
                ax.scatter(points.Estimate, points['_y'], marker=marker, s=42, zorder=4,
                           facecolors=color if fixed else 'white', edgecolors=color,
                           label=f'{fname} ({status})' if multi_facet else status)
        artist = ax.scatter(sub['Estimate'].to_numpy(dtype=float), sub['_y'].to_numpy(), s=1, alpha=0)
        maps._record_points(fig, artist, sub)

    ylabels = []
    for row, has_interval in zip(rows.itertuples(), ci_ok, strict=True):
        label = f"{row.Facet}: {row.Level}" if multi_facet else str(row.Level)
        width = max(14, 28 * len(label) // max(1, _label_width(label)))
        label = textwrap.fill(label, width, drop_whitespace=False, break_on_hyphens=False)
        if not has_interval:
            label += '\n(fixed)' if row.Fixed else '\n(point only)'
        ylabels.append(label)
    lines = max(label.count('\n') + 1 for label in ylabels)
    fig.set_figheight(max(3.2, 1.5 + (.20 * lines + .06) * len(rows)))
    ax.set_yticks(rows['_y'].to_numpy(), ylabels, parse_math=False)
    ax.invert_yaxis()
    if ci_ok.any():
        xlabel += "\nBars show exploratory intervals"
    ax.set_xlabel(xlabel, parse_math=False)
    if multi_facet:
        ax.legend(fontsize=8, loc='best', frameon=False)
    fig.suptitle(title_base, parse_math=False)
    trunc_note = f' Showing top {top_n} levels by |Estimate|.' if truncated else ''
    band_note = (
        'Exploratory screening bands (screening_only; SupportsFormalInference=FALSE).'
        if ci_ok.any()
        else 'No screening intervals are shown.'
    )
    cue = "Bands are exploratory." if ci_ok.any() else "No screening intervals."
    if rows.Fixed.any():
        band_note += ' Diamonds mark fixed values.'
    if (~ci_ok & ~rows.Fixed).any():
        band_note += ' Open circles mark point estimates without an interval.'
    maps.diagnostic_note(fig, result, band_note + trunc_note, cue + trunc_note, compare_locations=True)
    return maps.style_figure(fig)


def _step_ladder_figure(analysis, *, level=None):
    result, _ = _require_mfrm(analysis, 'step')
    fig = Figure(figsize=(9, 4.8), layout='constrained')
    ax = fig.subplots()
    if output_qualification.calibration_inference_hold_reason(result) in {
        output_qualification.OPTIMIZER_TERMINATION_HOLD_REASON,
        output_qualification.CATEGORY_UNSUPPORTED_HOLD_REASON,
        output_qualification.UNOBSERVED_BOUNDARY_CATEGORY_HOLD_REASON,
        output_qualification.UNOBSERVED_OWNER_ENDPOINT_HOLD_REASON,
    }:
        _empty(ax, 'Withheld: ' + maps.map_caution(result))
        fig.suptitle('Step threshold ladder')
        figure_note(fig, textwrap.fill(maps.map_caution(result), 110))
        return maps.style_figure(fig)

    series_list = _step_series_list(result, level)
    ax.axhline(0, color='#8593a4', linestyle='--', linewidth=.8, zorder=1)
    rmin = int(result['prep']['rating_min'])
    disordered_groups = 0
    max_k = 0
    for idx, (lbl, steps) in enumerate(series_list):
        steps = np.asarray(steps, dtype=float)
        xs = np.arange(1, len(steps) + 1)
        max_k = max(max_k, len(steps))
        color = maps.COLORS[idx % len(maps.COLORS)]
        ax.plot(xs, steps, marker=maps.MARKERS[idx % len(maps.MARKERS)], linewidth=1.5, markersize=6, color=color, label=lbl)
        diffs = np.diff(steps)
        if np.any(diffs < -1e-12):
            disordered_groups += 1
            for k_idx in np.where(diffs < -1e-12)[0]:
                ax.plot(
                    [xs[k_idx], xs[k_idx + 1]], [steps[k_idx], steps[k_idx + 1]],
                    color='#dc2626', linestyle='--', linewidth=2.0, marker='D', markersize=6.5,
                    label='Disordered step' if disordered_groups == 1 and k_idx == np.where(diffs < -1e-12)[0][0] else None,
                )
    ax.set_xticks(range(1, max_k + 1), [f'{rmin + k - 1}->{rmin + k}' for k in range(1, max_k + 1)])
    ax.set(xlabel='Adjacent category transition', ylabel='Centered step threshold (logits)')
    if len(series_list) > 1 or disordered_groups:
        ax.legend(fontsize=8, ncols=min(3, len(series_list) + 1), frameon=False)
    disorder_txt = f' · {disordered_groups} disordered ladder(s)' if disordered_groups else ''
    fig.suptitle('Step threshold ladder' + disorder_txt)
    note = 'Centered step offsets (logits). Step disorder indicates narrow intermediate modal zones, not an automatic category-merging rule.'
    maps.diagnostic_note(fig, result, note)
    return maps.style_figure(fig)


def _bubble_figure(analysis, *, facet=None, statistic='Infit', top_n=60, mnsq_range=(0.70, 1.30)):
    from mfrmpy._core import decision_stability
    result, diagnostics = _require_mfrm(analysis, 'bubble')
    lo_b, hi_b = decision_stability._validate_mnsq_range(mnsq_range)
    raw = diagnostics.get('measures')
    col_name, stat_base, is_zstd, _ = maps.resolve_fit_statistic(statistic, measures=raw, result=result)
    extra = raw['Facet'].astype(str).unique() if isinstance(raw, pd.DataFrame) and 'Facet' in raw.columns else ()
    _validate_facet_choice(facet, result, extra)
    top_n = max(1, int(top_n))
    fig = Figure(figsize=(9, 4.8), layout='constrained')
    ax = fig.subplots()
    rows = MeasureReport(result, diagnostics).plot_rows(facet)
    guard_detail = maps.fit_reference_note(result, statistic, raw)
    if not rows.empty:
        f_statuses = set(rows.get('FitStatus', pd.Series(dtype=str)).astype(str))
        if is_zstd and 'zstd_unavailable_boundary_proxy' in f_statuses:
            guard_detail += ' ZSTD omitted where JMLE extreme-score boundary proxies are included.'
        if is_zstd and 'zstd_unavailable_low_df' in f_statuses:
            guard_detail += ' ZSTD omitted where degrees of freedom < 1 or are undefined.'
        if 'unavailable' in f_statuses:
            guard_detail += ' Fit omitted where variance/residuals/weights are unavailable.'
        rows['Estimate'] = pd.to_numeric(rows['Estimate'], errors='coerce')
        if col_name not in rows.columns:
            rows[col_name] = np.nan
        rows[col_name] = pd.to_numeric(rows[col_name], errors='coerce')
        if str(statistic) != col_name:
            rows[str(statistic)] = rows[col_name]
        rows = rows.loc[np.isfinite(rows['Estimate']) & np.isfinite(rows[col_name])].copy()

    if rows.empty:
        _empty(ax, 'No finite measure / fit pairs' + (f' ({guard_detail.strip()})' if guard_detail else ''))
        fig.suptitle(f'Diagnostic bubble chart · {statistic}')
        maps.diagnostic_note(fig, result, guard_detail or "Bubble chart unavailable.")
        return maps.style_figure(fig)

    ref_x = 0.0 if is_zstd else 1.0
    if len(rows) > top_n:
        rows = rows.assign(_dev=(rows[statistic] - ref_x).abs()).sort_values('_dev', ascending=False).head(top_n).drop(columns=['_dev'])

    se_vals = pd.to_numeric(rows.get('ModelSE', np.nan), errors='coerce')
    se_ok = rows.get('SEUse', pd.Series('', index=rows.index)).astype(str).eq('screening_only') & np.isfinite(se_vals) & (se_vals > 0)
    # Use one size variable throughout. A missing SE must never look like the smallest SE.
    if se_ok.all():
        raw_s = se_vals.to_numpy(dtype=float)
        size_key = "Size by ModelSE"
        size_note = "Marker size increases with exploratory ModelSE (SupportsFormalInference=FALSE)."
    else:
        raw_s = pd.to_numeric(rows.get('N_Fit', pd.Series(np.nan, index=rows.index)),
                              errors='coerce').to_numpy(dtype=float)
        size_key = "Size by rating count"
        size_note = "An exploratory SE is unavailable for at least one point. Marker size reflects rating count (N_Fit) throughout."
        if not np.isfinite(raw_s).all() or (raw_s <= 0).any():
            raw_s = np.ones(len(rows))
            size_key = "Uniform size"
            size_note = "Incomplete SEs and rating counts prevent size comparisons."
    s_ptp = float(np.ptp(raw_s))
    areas = np.full(len(rows), 130.0) if s_ptp < 1e-12 else 65.0 + 235.0 * (raw_s - float(raw_s.min())) / s_ptp
    rows = rows.assign(_area=areas)

    ax.axhline(0, color='#8593a4', linestyle='--', linewidth=.75, zorder=1)
    ax.axvline(ref_x, color='#9aa8b5', linestyle=':', linewidth=.85, zorder=1)
    for gx in ((-2.0, 2.0) if is_zstd else (lo_b, hi_b)):
        ax.axvline(gx, color='#8a98a7', linestyle='--', linewidth=.85, zorder=1)

    fnames = list(dict.fromkeys([*(result.get('config', {}).get('facet_names') or []), *rows['Facet'].astype(str)]))
    for idx, fname in enumerate(fnames):
        sub = rows.loc[rows['Facet'].astype(str).eq(fname)]
        if sub.empty:
            continue
        artist = ax.scatter(
            sub[statistic], sub['Estimate'], s=sub['_area'],
            color=maps.COLORS[idx % len(maps.COLORS)], marker=maps.MARKERS[idx % len(maps.MARKERS)], alpha=.75,
            edgecolors='#1e293b', linewidths=.8, zorder=3, label=fname,
        )
        maps._record_points(fig, artist, sub)
    ax.set(xlabel=f'Approximate {stat_base} ZSTD' if is_zstd else f'{stat_base} MnSq', ylabel='Measure (logits)')
    ax.set_xlim(*maps.pathway_axis_range(rows, statistic))
    ax.margins(y=.18)
    if len(rows) <= 16:
        _label_bubbles(ax, rows, statistic)
    legend = ax.legend(loc='best', frameon=False, fontsize=8, title=size_key, title_fontsize=9)
    for marker in legend.legend_handles:
        marker.set_sizes([35])
    fig.suptitle(f'Diagnostic bubble chart · {statistic}' + (f' · {facet}' if facet else ''))
    maps.diagnostic_note(fig, result, size_note + guard_detail, size_note + guard_detail, compare_locations=True)
    return maps.style_figure(fig)


def _label_bubbles(ax, rows, statistic):
    """Separate nearby labels in axis coordinates without moving the observations."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    x = (rows[statistic].to_numpy() - x0) / (x1 - x0)
    y = (rows.Estimate.to_numpy() - y0) / (y1 - y0)
    # Alternate the side of the label around the median. Face inward near the edges.
    left = ((x >= .28) & (x < np.median(x))) | (x > .72)
    for side in (True, False):
        indices = np.flatnonzero(left == side)
        order = indices[np.argsort(y[indices], kind="stable")]
        if not len(order):
            continue
        gap = min(.07, .92 / len(order))
        offsets = np.arange(len(order)) * gap
        positions = np.maximum.accumulate(y[order] - offsets)
        positions = np.clip(positions, .04, .96 - offsets[-1]) + offsets
        for i, pos in zip(order, positions, strict=True):
            row = rows.iloc[i]
            nearby = x[np.abs(y - pos) < .065]
            if side:
                label_x = max(.22, nearby.min(initial=x[i]) - .034)
            else:
                label_x = min(.78, nearby.max(initial=x[i]) + .034)
            ax.annotate(str(row.Level)[:18], (row[statistic], row.Estimate),
                        xytext=(label_x, pos), textcoords="axes fraction",
                        ha="right" if side else "left", va="center", fontsize=8,
                        arrowprops=dict(arrowstyle="-", color="#707b86", lw=.6, shrinkB=6))


def _expected_score_figure(analysis, *, level=None):
    result, _ = _require_mfrm(analysis, 'expected')
    if output_qualification.calibration_inference_hold_reason(result) in {
        output_qualification.OPTIMIZER_TERMINATION_HOLD_REASON,
        output_qualification.CATEGORY_UNSUPPORTED_HOLD_REASON,
        output_qualification.UNOBSERVED_BOUNDARY_CATEGORY_HOLD_REASON,
        output_qualification.UNOBSERVED_OWNER_ENDPOINT_HOLD_REASON,
    }:
        fig = Figure(figsize=(9, 4.8), layout='constrained')
        ax = fig.subplots()
        _empty(ax, 'Withheld: ' + maps.map_caution(result))
        fig.suptitle('Expected score curve')
        figure_note(fig, textwrap.fill(maps.map_caution(result), 110))
        return maps.style_figure(fig)
    series_list = _step_series_list(result, level)
    rmin = int(result['prep']['rating_min'])
    rmax = int(result['prep']['rating_max'])
    all_steps = np.concatenate([s for _, s in series_list])
    eta = np.linspace(min(-4., float(all_steps.min()) - 2.), max(4., float(all_steps.max()) + 2.), 201)
    scores = np.arange(rmax - rmin + 1, dtype=float)

    fig = Figure(figsize=(9, 4.8), layout='constrained')
    ax = fig.subplots()
    for bound in (rmin, rmax):
        ax.axhline(bound, color='#94a3b8', linestyle='--', linewidth=.75)
    ax.axhline(0.5 * (rmin + rmax), color='#cbd5e1', linestyle=':', linewidth=.75)
    for idx, (lbl, steps) in enumerate(series_list):
        probs = engine.category_prob_rsm(eta, np.r_[0., np.cumsum(steps)])
        expected = rmin + probs @ scores
        ax.plot(eta, expected, linewidth=1.5, label=lbl, **maps.curve_style(idx))
    ax.set(xlabel='Net predictor (logits)', ylabel='Expected score', ylim=(rmin - 0.15, rmax + 0.15))
    if len(series_list) > 1:
        ax.legend(fontsize=8, ncols=min(3, len(series_list)), frameon=False)
    title_lbl = series_list[0][0] if len(series_list) == 1 else f"PCM · {result['config']['step_facet']} levels"
    fig.suptitle(f'{title_lbl} · expected score curve')
    maps.diagnostic_note(fig, result, "Model-implied expected score on the original rating scale.")
    return maps.style_figure(fig)


def _information_figure(analysis, *, level=None):
    result, _ = _require_mfrm(analysis, 'information')
    if output_qualification.calibration_inference_hold_reason(result) in {
        output_qualification.OPTIMIZER_TERMINATION_HOLD_REASON,
        output_qualification.CATEGORY_UNSUPPORTED_HOLD_REASON,
        output_qualification.UNOBSERVED_BOUNDARY_CATEGORY_HOLD_REASON,
        output_qualification.UNOBSERVED_OWNER_ENDPOINT_HOLD_REASON,
    }:
        fig = Figure(figsize=(9.2, 4.6), layout='constrained')
        ax = fig.subplots()
        _empty(ax, 'Withheld: ' + maps.map_caution(result))
        fig.suptitle('Information and conditional SE')
        figure_note(fig, textwrap.fill(maps.map_caution(result), 110))
        return maps.style_figure(fig)
    series_list = _step_series_list(result, level)
    all_steps = np.concatenate([s for _, s in series_list])
    eta = np.linspace(min(-4., float(all_steps.min()) - 2.), max(4., float(all_steps.max()) + 2.), 201)

    fig = Figure(figsize=(9.2, 4.6), layout='constrained')
    left, right = fig.subplots(1, 2)
    sem_interior_max = 1.5
    for idx, (lbl, steps) in enumerate(series_list):
        probs = engine.category_prob_rsm(eta, np.r_[0., np.cumsum(steps)])
        ks = np.arange(probs.shape[1], dtype=float)
        mean_k = probs @ ks
        info = np.maximum((probs * (ks - mean_k[:, None]) ** 2).sum(axis=1), 1e-12)
        sem = 1.0 / np.sqrt(info)
        sem_interior_max = max(sem_interior_max, float(np.percentile(sem, 90)) * 1.35)
        left.plot(eta, info, linewidth=1.5, label=lbl, **maps.curve_style(idx))
        right.plot(eta, sem, linewidth=1.5, label=lbl, **maps.curve_style(idx))
    left.set(xlabel='Net predictor (logits)', ylabel='Fisher information per rating', title='Category information', ylim=(0, None))
    right.set(xlabel='Net predictor (logits)', ylabel='Single-rating SE (logits)', title='Conditional SE = 1 / sqrt(I)', ylim=(0, min(8.0, sem_interior_max)))
    if len(series_list) > 1:
        left.legend(fontsize=8, frameon=False)
    title_lbl = series_list[0][0] if len(series_list) == 1 else f"PCM · {result['config']['step_facet']} levels"
    fig.suptitle(f'{title_lbl} · information and conditional SE')
    note = 'Single-observation Fisher information and conditional SE holding calibration parameters fixed (screening_only; SupportsFormalInference=FALSE).'
    maps.diagnostic_note(fig, result, note, "Exploratory SE for one rating with calibration held fixed.")
    return maps.style_figure(fig)


def _fair_average_figure(analysis, *, facet=None, statistic='FairM', top_n=60):
    result, _ = _require_mfrm(analysis, 'fair_average')
    report_tables = analysis.get('report_tables') or {}
    _validate_facet_choice(facet, result, report_tables.keys())
    metric = 'FairZ' if statistic == 'FairZ' else 'FairM'
    target_facets = [str(facet)] if facet is not None else [f for f in result['config']['facet_names'] if f in report_tables]
    qualified = fair_scores(analysis)
    fig = Figure(figsize=(9, 4.8), layout='constrained')
    ax = fig.subplots()
    if qualified is None:
        _empty(ax, 'Fair-average table is unavailable')
        fig.suptitle('Fair vs observed average')
        return maps.style_figure(fig)
    df = qualified.loc[qualified.Facet.isin(target_facets)].copy()
    df['ObservedAverage'] = pd.to_numeric(df['ObservedAverage'], errors='coerce')
    fallback_note = ''
    if metric not in df.columns or not np.isfinite(pd.to_numeric(df[metric], errors='coerce')).any():
        if metric == 'FairM' and 'FairZ' in df.columns and np.isfinite(pd.to_numeric(df['FairZ'], errors='coerce')).any():
            metric = 'FairZ'
            fallback_note = 'FairM unavailable for this reference. Displaying zero-reference FairZ.'
    df[metric] = pd.to_numeric(df.get(metric, np.nan), errors='coerce')
    reasons = '; '.join(dict.fromkeys(df['StatusReason'].dropna().astype(str).loc[lambda values: values.ne('')]))
    df = df.loc[np.isfinite(df['ObservedAverage']) & np.isfinite(df[metric])].copy()
    if df.empty:
        _empty(ax, reasons or 'No finite observed/fair average pairs available')
        fig.suptitle(f'Fair ({metric}) vs observed average')
        return maps.style_figure(fig)
    if len(df) > max(1, int(top_n)):
        df = df.assign(_gap=(df[metric] - df['ObservedAverage']).abs()).sort_values('_gap', ascending=False).head(int(top_n)).drop(columns=['_gap'])

    lo = min(float(df['ObservedAverage'].min()), float(df[metric].min()))
    hi = max(float(df['ObservedAverage'].max()), float(df[metric].max()))
    pad = max(0.1, (hi - lo) * 0.08)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color='#8593a4', linestyle='--', linewidth=.9, label='Identity (Fair = Observed)')
    for _, r in df.iterrows():
        ax.plot([r['ObservedAverage'], r['ObservedAverage']], [r['ObservedAverage'], r[metric]], color='#cbd5e1', linewidth=.8, zorder=2)
    for idx, fname in enumerate(dict.fromkeys(df['Facet'].astype(str))):
        sub = df.loc[df['Facet'].astype(str).eq(fname)]
        artist = ax.scatter(
            sub['ObservedAverage'], sub[metric], s=58,
            color=maps.COLORS[idx % len(maps.COLORS)], marker=maps.MARKERS[idx % len(maps.MARKERS)],
            edgecolors='white', linewidths=.7, zorder=3, label=fname,
        )
        maps._record_points(fig, artist, sub)
    if len(df) <= 16:
        # Place labels away from the identity line. Move text only, never points.
        spacing = .047 * (hi - lo + 2 * pad)
        for above, side in df.groupby(df[metric] >= df.ObservedAverage):
            direction = 1 if above else -1
            limit = (hi if above else -lo) + .75 * pad
            last = -np.inf
            for i, (_, r) in enumerate(side.sort_values(metric, ascending=bool(above)).iterrows()):
                x, y = r['ObservedAverage'], r[metric]
                last = min(max(direction * y, last + spacing), limit - (len(side) - i - 1) * spacing)
                ax.annotate(str(r['Level'])[:18], (x, y), xytext=(x - direction * pad * .48, direction * last),
                            ha='right' if above else 'left', va='center', fontsize=8,
                            bbox=dict(facecolor='white', edgecolor='none', pad=.5),
                            arrowprops=dict(arrowstyle='-', color='#666666', lw=.55, shrinkB=4))
    label = f"Fair average ({metric})"
    if metric == "FairM" and facet == "Person" and result["config"]["model"] == "PCM":
        label += " · " + REFERENCES[analysis.get("person_reference", "mean_steps")]
    ax.set(xlim=(lo - pad, hi + pad), ylim=(lo - pad, hi + pad), xlabel="Observed average score", ylabel=label)
    ax.legend(fontsize=8, loc='best', frameon=False)
    fig.suptitle(f'Fair ({metric}) vs observed average' + (f' · {facet}' if facet else ''))
    note = 'Vertical segments show score-scale adjustment for partner-facet context.'
    maps.diagnostic_note(fig, result, " ".join((note, fallback_note)), fallback_note, compare_locations=True)
    return maps.style_figure(fig)


def _valid_obs_residuals(analysis, *, exclude_extreme_persons=False):
    result, diagnostics = _require_mfrm(analysis, 'unexpected')
    obs = diagnostics.get('obs')
    if not isinstance(obs, pd.DataFrame) or obs.empty:
        obs = analysis.get('scorefile')
    if not isinstance(obs, pd.DataFrame) or obs.empty or 'StdResidual' not in obs.columns:
        return result, pd.DataFrame(), 0
    df = obs.copy()
    total_n = len(df)
    std_r = pd.to_numeric(df['StdResidual'], errors='coerce')
    var_ok = pd.to_numeric(df.get('Var', 1.0), errors='coerce') > 1e-10
    proxy = df.get('FitBoundaryProxy', pd.Series(False, index=df.index)).fillna(False).astype(bool)
    mask = np.isfinite(std_r) & var_ok & (~proxy)
    if exclude_extreme_persons and str(result.get('config', {}).get('method', '')).upper() == 'JMLE' and 'Person' in df.columns:
        ext_p = engine._boundary_person_set(result)
        if ext_p:
            mask = mask & (~df['Person'].astype(str).isin(ext_p))
    df = df.loc[mask].assign(StdResidual=std_r.loc[mask])
    return result, df, total_n - len(df)


def _unexpected_figure(analysis, *, top_n=25):
    result, df, n_excluded = _valid_obs_residuals(analysis, exclude_extreme_persons=False)
    fig = Figure(figsize=(9, 5.0), layout='constrained')
    ax = fig.subplots()
    if df.empty:
        _empty(ax, 'Standardized residuals unavailable')
        fig.suptitle('Unexpected responses')
        return maps.style_figure(fig)
    abs_z = df['StdResidual'].abs()
    n_ge2 = int((abs_z >= 2.0).sum())
    n_ge3 = int((abs_z >= 3.0).sum())
    cap = max(1, min(int(top_n), 25))
    flagged = df.loc[abs_z >= 2.0].copy()
    if flagged.empty:
        shown = df.assign(_az=abs_z).sort_values('_az', ascending=False).head(min(cap, 15)).drop(columns=['_az'])
        rule_note = f'0 observations with |StdResidual| >= 2.0; showing {len(shown)} largest absolute residuals.'
    else:
        shown = flagged.assign(_az=flagged['StdResidual'].abs()).sort_values('_az', ascending=False).head(cap).drop(columns=['_az'])
        rule_note = f'Flagged |StdResidual| >= 2.0: {n_ge2} (|StdResidual| >= 3.0: {n_ge3}); showing top {len(shown)}.'
    shown = shown.sort_values('StdResidual', kind='mergesort').reset_index(drop=True)
    id_cols = [c for c in ['Person', *(result.get('config', {}).get('facet_names') or [])] if c in shown.columns]
    labels = []
    for _, r in shown.iterrows():
        who = '·'.join(str(r[c]) for c in id_cols)
        obs_v = r.get('Observed', r.get('Score', np.nan))
        exp_v = r.get('Expected', np.nan)
        suffix = f' ({obs_v:g} vs {exp_v:.2f})' if np.isfinite(obs_v) and np.isfinite(exp_v) else ''
        labels.append((who[:22] + ('…' if len(who) > 22 else '')) + suffix)
    ys = np.arange(len(shown))
    zs = shown['StdResidual'].to_numpy(dtype=float)
    ax.axvline(0, color='#64748b', linewidth=.8)
    for gx, ls in ((-2, '--'), (2, '--'), (-3, ':'), (3, ':')):
        ax.axvline(gx, color='#8a98a7', linestyle=ls, linewidth=.85)
    for y_i, z_i in zip(ys, zs):
        ax.plot([0, z_i], [y_i, y_i], color='#cbd5e1', linewidth=1.1, zorder=2)
    pos = zs >= 0
    if np.any(pos):
        ax.scatter(zs[pos], ys[pos], color=maps.ACCENT, s=52, zorder=3, label='Higher than expected (z > 0)')
    if np.any(~pos):
        ax.scatter(zs[~pos], ys[~pos], color=maps.PRIMARY, s=52, zorder=3, label='Lower than expected (z < 0)')
    ax.set_yticks(ys, labels, fontsize=8)
    ax.set_xlabel('Standardized residual (StdResidual)')
    lim = max(3.3, float(np.max(np.abs(zs))) * 1.12)
    ax.set_xlim(-lim, lim)
    ax.legend(fontsize=8, loc='best', frameon=False)
    fig.suptitle('Unexpected responses · standardized residuals')
    excl_note = f' Excluded {n_excluded} zero-variance/boundary row(s).' if n_excluded else ''
    cue = (f"Showing {len(shown)} of {n_ge2} ratings with |z| ≥ 2." if n_ge2
           else f"All |z| < 2. Showing the {len(shown)} largest absolute residuals.")
    maps.diagnostic_note(fig, result, rule_note + excl_note, cue + excl_note)
    return maps.style_figure(fig)


def _residual_qq_figure(analysis):
    result, df, n_excluded = _valid_obs_residuals(analysis, exclude_extreme_persons=True)
    fig = Figure(figsize=(9, 4.8), layout='constrained')
    ax = fig.subplots()
    if df.empty or 'Person' not in df.columns:
        _empty(ax, 'Person standardized residuals unavailable for Q-Q plot')
        fig.suptitle('Normal Q-Q of person standardized residuals')
        return maps.style_figure(fig)
    grouped = df.groupby(df['Person'].astype(str), sort=False)['StdResidual'].agg(
        lambda s: float(s.sum() / np.sqrt(max(1, len(s))))
    )
    grouped = grouped[np.isfinite(grouped)]
    if len(grouped) < 2:
        _empty(ax, 'At least 2 interior persons are required for a residual Q-Q plot')
        fig.suptitle('Normal Q-Q of person standardized residuals')
        return maps.style_figure(fig)
    ordered = grouped.sort_values(kind='mergesort')
    n = len(ordered)
    a = 0.375 if n <= 10 else 0.5
    theo = norm.ppf((np.arange(1, n + 1) - a) / (n + 1.0 - 2.0 * a))
    samp = ordered.to_numpy(dtype=float)
    lo = min(float(theo.min()), float(samp.min()), -2.5)
    hi = max(float(theo.max()), float(samp.max()), 2.5)
    ax.plot([lo, hi], [lo, hi], color='#8593a4', linestyle='--', linewidth=.9, label='Identity N(0, 1)')
    for gy in (-2.0, 2.0):
        ax.axhline(gy, color='#cbd5e1', linestyle=':', linewidth=.8)
    q_rows = pd.DataFrame({'Person': ordered.index, 'TheoreticalQuantile': theo, 'SampleQuantile': samp})
    artist = ax.scatter(theo, samp, color=maps.PRIMARY, s=46, alpha=.85, edgecolors='white', linewidths=.6, zorder=3, label=f'Persons (n = {n})')
    maps._record_points(fig, artist, q_rows)
    ax.set(xlabel='Theoretical N(0, 1) quantile', ylabel='One point per person · sum(z) / sqrt(n ratings)', xlim=(lo - .15, hi + .15), ylim=(lo - .15, hi + .15))
    ax.legend(fontsize=8, loc='upper left', frameon=False)
    fig.suptitle('Normal Q-Q of person standardized residuals')
    excl_txt = f' Excluded {n_excluded} boundary/zero-variance observation(s).' if n_excluded else ''
    note = f'Aggregated across ratings per interior person (n = {n}). Discrete polytomous ratings yield approximate normality.{excl_txt}'
    maps.diagnostic_note(fig, result, note, excl_txt)
    return maps.style_figure(fig)


def _pca_circle(pca, facet, top_n):
    """Map residual columns onto the first two components of the retained PCA."""
    from matplotlib import colormaps
    from matplotlib.patches import Circle

    if not basic._is_int(top_n) or top_n < 1:
        raise ValueError("top_n must be a positive integer")
    loadings = pca['loadings']
    xy = loadings[['PC1', 'PC2']].apply(pd.to_numeric, errors='coerce')
    # A positive-definiteness correction can raise the diagonal above 1.
    # Convert loadings to correlations using *all* variance of each column.
    cor = pca.get('cor_matrix')
    if isinstance(cor, pd.DataFrame):
        variance = np.diag(cor.loc[xy.index, xy.index].to_numpy(dtype=float))
        xy = xy.div(np.sqrt(np.where(variance > 0, variance, np.nan)), axis=0)
    xy = xy.loc[np.isfinite(xy).all(axis=1)]
    if xy.empty:
        return None
    quality = xy.pow(2).sum(axis=1)
    if (quality > 1 + 1e-7).any():
        return None  # A legacy record may lack the corrected diagonal.
    shown = xy.loc[quality.nlargest(top_n).index]
    nside = max((shown.PC1 < 0).sum(), (shown.PC1 >= 0).sum())
    height = max(5.6, .23*nside + 1.6)
    # Horizontal space inside the axes keeps long identifiers clear of the y title.
    margin = .17 * max(len(str(name)) for name in shown.index) / (height - 1)
    fig = Figure(figsize=(height + margin*(height-1), height), layout='constrained')
    ax = fig.subplots()
    ax.set_aspect('equal')
    ax.add_patch(Circle((0, 0), 1, fill=False, edgecolor='#77838a', lw=1))
    ax.plot([-1, 1], [0, 0], ls='--', lw=.75, color='#9aa8b5', zorder=0)
    ax.axvline(0, ls='--', lw=.75, color='#9aa8b5', zorder=0)
    # Muted unlabelled columns keep the full pattern visible.
    rest = xy.drop(shown.index)
    ax.scatter(rest.PC1, rest.PC2, s=15, color='#a5b2bb', alpha=.8, zorder=2)
    cmap = colormaps['viridis']
    for name, (x, y) in shown.iterrows():
        ax.annotate('', xy=(x, y), xytext=(0, 0),
                    arrowprops=dict(arrowstyle='-|>', lw=1.4, shrinkA=0, shrinkB=0,
                                    color=cmap(.05 + .68*quality[name]), mutation_scale=11))
    # Place labels in two ordered margins. Keep endpoints at their exact coordinates.
    for side in (-1, 1):
        part = shown.loc[shown.PC1.lt(0) == (side < 0)].sort_values('PC2')
        spacing = min(.105, 1.88/max(1, len(part)-1))
        last = -1.0 - spacing
        for j, (name, (x, y)) in enumerate(part.iterrows()):
            last = min(max(y*1.15, last+spacing), 1 - (len(part)-1-j)*spacing)
            ax.annotate(str(name), xy=(x, y), xytext=(side*1.07, last),
                        ha='left' if side > 0 else 'right', va='center', fontsize=8.5,
                        parse_math=False, arrowprops=dict(arrowstyle='-', color='#a2acb3',
                                                         lw=.65, shrinkA=3, shrinkB=4))
    ev = np.asarray(pca['eigenvalues'], dtype=float)
    pct = ev[:2] / ev.sum() * 100
    ticks = [-1, -.5, 0, .5, 1]
    ax.set(xlim=(-1.1-margin, 1.1+margin), ylim=(-1.07, 1.07), xticks=ticks, yticks=ticks,
           xlabel=f'Dim 1 ({pct[0]:.1f}%)', ylabel=f'Dim 2 ({pct[1]:.1f}%)')
    fig.suptitle('Residual PCA · correlation circle' + (f' · {facet}' if facet else ''))
    figure_note(fig, f'Arrows show the {len(shown)} best represented of {len(xy)} residual columns. '
                'Coordinates are correlations with the first two components. Longer, lighter arrows '
                'indicate greater squared correlation summed over these axes. Gray points are other columns. '
                'Axis signs are arbitrary. Check residual overlap and stability before interpreting groups.',
                'Longer arrows indicate better representation on these two axes. Axis signs are arbitrary.')
    return maps.style_figure(fig)


def _pca_loadings_figure(analysis, *, facet=None, top_n=30, view=None):
    result, diagnostics = _require_mfrm(analysis, 'pca_loadings')
    _validate_facet_choice(facet, result)
    if facet is not None:
        pca = (diagnostics.get('pca_by_facet') or {}).get(str(facet))
        reason = (diagnostics.get('pca_by_facet_reasons') or {}).get(str(facet), '')
    else:
        pca = diagnostics.get('pca')
        reason = diagnostics.get('pca_reason', '')
    frame = pca.get('loadings') if isinstance(pca, dict) else None
    holds = pca_axis_holds(pca) if isinstance(pca, dict) else {}
    if "PC1" in holds or ("PC2" in holds and view == "circle"):
        fig = Figure(figsize=(9, 3), layout='constrained')
        _empty(fig.subplots(), "Loadings withheld for unresolved or zero eigenvalues. See the residual PCA table.")
        return maps.style_figure(fig)
    if ('PC2' not in holds and view != 'pc1' and isinstance(frame, pd.DataFrame) and {'PC1', 'PC2'} <= set(frame)
            and len(pca.get('eigenvalues', ())) >= 2 and np.sum(pca['eigenvalues']) > 0):
        circle = _pca_circle(pca, facet, top_n)
        if circle is not None:
            return circle
    if view == 'circle':
        fig = Figure(figsize=(9, 3), layout='constrained')
        _empty(fig.subplots(), reason or 'Residual PCA circle unavailable: two valid components required.')
        return maps.style_figure(fig)
    fig = Figure(figsize=(9, 4.8), layout='constrained')
    ax = fig.subplots()
    loadings = pca.get('loadings') if isinstance(pca, dict) else None
    if not isinstance(loadings, pd.DataFrame) or loadings.empty or 'PC1' not in loadings.columns:
        msg = str(reason) if reason else 'Residual PCA loadings unavailable: set compute_pca=True with at least 2 valid residual columns.'
        _empty(ax, msg)
        fig.suptitle('Standardized residual PCA · Contrast 1 loadings')
        return maps.style_figure(fig)
    s = pd.to_numeric(loadings['PC1'], errors='coerce').dropna()
    if s.empty:
        _empty(ax, 'No finite Contrast 1 loadings available')
        fig.suptitle('Standardized residual PCA · Contrast 1 loadings')
        return maps.style_figure(fig)
    if len(s) > max(1, int(top_n)):
        s = s.loc[s.abs().sort_values(ascending=False).head(int(top_n)).index]
    s = s.sort_values(kind='mergesort')
    ys = np.arange(len(s))
    vals = s.to_numpy(dtype=float)
    ax.axvline(0, color='#64748b', linewidth=.8)
    for gx in (-0.4, 0.4):
        ax.axvline(gx, color='#8a98a7', linestyle='--', linewidth=.85)
    for y_i, v_i in zip(ys, vals):
        ax.plot([0, v_i], [y_i, y_i], color='#cbd5e1', linewidth=1.2, zorder=2)
    pos = vals >= 0
    if np.any(pos):
        ax.scatter(vals[pos], ys[pos], color=maps.PRIMARY, s=54, zorder=3, label='Positive pole (PC1 >= 0)')
    if np.any(~pos):
        ax.scatter(vals[~pos], ys[~pos], color=maps.ACCENT, s=54, zorder=3, label='Negative pole (PC1 < 0)')
    ax.set_yticks(ys, [str(idx)[:26] for idx in s.index], fontsize=8)
    ax.set(xlabel='Contrast 1 loading (PC1)', xlim=(-1.05, 1.05))
    ax.legend(fontsize=8, loc='best', frameon=False)
    ev1 = float(pca['eigenvalues'][0]) if len(pca.get('eigenvalues', ())) else np.nan
    ev_txt = f' (EV1 = {ev1:.2f})' if np.isfinite(ev1) else ''
    fig.suptitle('Standardized residual PCA · Contrast 1 loadings' + (f' · {facet}' if facet else '') + ev_txt)
    figure_note(fig, "Inspect substantive content contrasting opposite poles (±0.4 guides) alongside missingness overlap.")
    return maps.style_figure(fig)


def _label_width(label):
    """Approximate printed width for choosing line and panel breaks only."""
    return sum(2 if east_asian_width(c) in ('W', 'F') else 1 for c in str(label))


def _interaction_panels(table, settings, *, observed=None, direction=None, style='forest'):
    """One shared horizontal scale for retained cells, grouped by the second facet."""
    a, b = settings['facet_a'], settings['facet_b']
    conditional = observed is not None
    if conditional:
        cells = table.rename(columns={'Level A': 'LevelA', 'Level B': 'LevelB', 'Bias Size': 'Estimate'})
        allowed = cells.Calculation.eq('Interior solution')
        xlabel = f'Local {a} measure shift (logits)\nPositive = {direction} scores'
        detail = (f'Positive shifts predict {direction} scores with calibration held fixed. '
                  'See the diagnostic table for cell status and any exploratory statistics.')
        cue = 'Exploratory conditional shifts. Calibration held fixed.'
    else:
        # The optional contrast has its own target and covariance. It stays in the table.
        cells = table.loc[table.Kind.eq('cell')]
        allowed = cells.CIEligible.eq(True)
        xlabel = 'Additional predictor shift (logits)'
        pct = interval_reporting.interval_percent(settings['level'])
        detail = joint.CAUTION + f" Intervals are {pct}% pointwise model approximations."
        cue = 'Positive interactions raise expected scores. Intervals are exploratory.'
        if (allowed & cells.Ratings.eq(0)).any():
            gap_note = ' Squares mark cells with no ratings. Their estimates depend on the model constraints.'
            detail += gap_note
            cue += gap_note
        if style == 'halfeye':
            detail += ' Shading represents a normal approximation using each retained SE.'
            cue += ' Shading shows a normal approximation.'
    ok = allowed & np.isfinite(pd.to_numeric(cells.Estimate, errors='coerce'))
    if not ok.any():
        fig = Figure(figsize=(9, 3), layout='constrained')
        reason = ('No interior conditional bias estimates available' if conditional else
                  ', '.join(sorted(set(cells.Reason.dropna().astype(str)))))
        _empty(fig.subplots(), 'Withheld: ' + (reason or 'No eligible cells'))
        if not conditional:
            fig.suptitle(f'{a} × {b} · joint interaction', parse_math=False)
            detail = "No eligible cells for the joint interaction plot. Check the retained comparison and its hold reason."
        if conditional:
            fig.suptitle(f'{a} × {b} · conditional shifts', parse_math=False)
        figure_note(fig, detail)
        return maps.style_figure(fig)
    rows = list(cells.LevelA.unique())
    groups = list(cells.LevelB.unique())
    if conditional:
        # A diagnostic row can be absent from an archive even for an observed level.
        rows = list(dict.fromkeys([*rows, *observed.unique(level=0)]))
        groups = list(dict.fromkeys([*groups, *observed.unique(level=1)]))
    ncols = 2 if len(groups) == 4 else min(3, len(groups))
    if max(map(_label_width, rows)) > 16 or any(_label_width(f'{b} · {group}') > 30 for group in groups):
        ncols = 1
    nrows = (len(groups) + ncols - 1) // ncols
    fig = Figure(figsize=(max(7, 4.35*ncols), max(3.5, 1.2 + .55*len(rows))*nrows),
                 layout='constrained')
    axes = fig.subplots(nrows, ncols, squeeze=False, sharex=True)
    for i, group in enumerate(groups):
        ax = axes.flat[i]
        color = maps.COLORS[(0, 3, 4, 1, 2, 5)[i % 6]]
        subset = cells.loc[(cells.LevelB == group) & ok].set_index('LevelA')
        ax.axvline(0, color='#66727c', linewidth=.9, linestyle='--', zorder=0)
        labels = [str(r) for r in rows]
        ax.set_ylim(len(rows)-.48, -.65)
        ax.set_ylabel(a, parse_math=False)
        if len(groups) > 1:
            ax.set_title(f'{b} · {group}', fontsize=11, parse_math=False)
        else:
            ax.set_ylabel(f'{a}  ({b} = {group})', parse_math=False)
        for y, name in enumerate(rows):
            if name not in subset.index:
                status = 'Withheld'
                if conditional:
                    status = 'Shift withheld' if (name, group) in observed else 'No ratings'
                ax.text(.03, y, status, transform=ax.get_yaxis_transform(), va='center',
                        fontsize=8, backgroundcolor='white')
                continue
            row = subset.loc[name]
            x = float(row.Estimate)
            if conditional:
                ax.plot(x, y, marker='o', markersize=6, color=color)
                displayed = np.round(x, 3)
                ax.annotate(f'{displayed:+.3f}' if displayed else '0.000', (x, y),
                            xytext=(0, 9), textcoords='offset points',
                            color=color, ha='center', fontsize=9, bbox=dict(facecolor='white', edgecolor='none', pad=.5))
            else:
                marker = 's' if row.Ratings == 0 else 'o'
                if row.Ratings == 0:
                    labels[y] += '\n(no ratings)'
                _forest_point(ax, x, row.Lower, row.Upper, y, color, marker, style, height=.42, se=row.SE)
        ax.set_yticks(range(len(rows)), labels, parse_math=False)
        ax.tick_params(labelbottom=True)
        if i+ncols >= len(groups):
            ax.set_xlabel(xlabel, parse_math=False, fontsize=9 if conditional else 10)
    for ax in list(axes.flat)[len(groups):]:
        fig.delaxes(ax)
    from matplotlib.ticker import MaxNLocator
    axes[0, 0].xaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
    lo, hi = axes[0, 0].get_xlim()
    bound = 1.1*max(abs(lo), abs(hi))
    if conditional:
        # Keep numerical noise below the three-decimal label resolution.
        bound = max(bound, .005)
    axes[0, 0].set_xlim(-bound, bound)
    fig.suptitle(f"{a} × {b} · " + ('conditional shifts' if conditional else 'joint interaction'), parse_math=False)
    if not conditional and not ok.all():
        detail += ' See the source table for withheld cells and reasons.'
    figure_note(fig, detail, cue)
    return maps.style_figure(fig)


def _bias_empty_reason(entry, table):
    if table is None or table.empty:
        return entry['result'].get('_skip_reason') or 'No computed cells'
    return table['Reason'].iloc[0] if 'Reason' in table else ''


def _bias_heatmap(ax, table, settings, observed, direction):
    """Map qualified shifts and distinguish missing ratings from withheld estimates."""
    from matplotlib import colormaps

    a, b = settings["facet_a"], settings["facet_b"]
    values = table["Bias Size"].where(table.Calculation.eq("Interior solution"))
    pivot = table.assign(value=values).pivot(index="Level A", columns="Level B", values="value")
    pivot = pivot.reindex(index=pivot.index.union(observed.unique(level=0)),
                          columns=pivot.columns.union(observed.unique(level=1)))
    array = np.ma.masked_invalid(pivot.to_numpy(dtype=float))
    limit = max(1., float(np.max(np.abs(array)))) if array.count() else 1.
    cmap = colormaps["RdBu_r"].with_extremes(bad="#e1e6ec")
    artist = ax.imshow(array, cmap=cmap, vmin=-limit, vmax=limit, aspect="auto", interpolation="nearest")
    mask = np.ma.getmaskarray(array)
    if mask.any():
        # A missing diagnostic row in an older archive need not mean no ratings.
        y, x = np.nonzero(mask)
        gaps = pd.MultiIndex.from_arrays([pivot.index[y], pivot.columns[x]])
        rated = gaps.isin(observed)
        if not rated.all():
            ax.scatter(x[~rated], y[~rated], marker="o", s=32, facecolors="none",
                       edgecolors="#344955", label="No ratings")
        if rated.any():
            ax.scatter(x[rated], y[rated], marker="x", s=32, color="#344955", label="Shift withheld")
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncols=2, fontsize=9, handletextpad=.25)
    if array.size <= 100:
        for y, x in zip(*np.nonzero(~mask)):
            value = array[y, x]
            ax.text(x, y, f"{value:z.2f}", ha="center", va="center",
                    color="white" if abs(value) > .65*limit else "#172330", fontsize=9)
    ax.set_xticks(range(len(pivot.columns)), pivot.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_parse_math(False)
    ax.set_xlabel(b, parse_math=False)
    ax.set_ylabel(a, parse_math=False)
    bar = ax.figure.colorbar(artist, ax=ax)
    bar.set_label(f"Local {a} shift (logits)\nPositive = {direction} scores", parse_math=False, fontsize=9)
    figure_note(ax.figure, f"Exploratory conditional shifts on the {a} scale with calibration held fixed. "
                f"Positive shifts predict {direction} scores. Color represents the shift, not significance. "
                "Check the cell calculation and observed ratings in the table.",
                "Exploratory shifts with calibration held fixed. See the table for cell status.")


def _bias_figure(analysis, kind, index, view, top_n):
    """Select and qualify the same saved pair once for all conditional views."""
    from mfrmpy._core import bias_analysis as bias
    result, _ = _require_mfrm(analysis, kind)
    entries = analysis.get('bias_analyses') or []
    if not entries:
        raise ValueError('No bias diagnostic recorded. Pass bias_requests to fit() or analysis.diagnose().')
    if not basic._is_int(index) or not 0 <= index < len(entries):
        raise ValueError(f'Choose a zero-based bias index from 0 to {len(entries) - 1}')
    ranked = kind == 'bias_ranked'
    if ranked and (not basic._is_int(top_n) or top_n < 1):
        raise ValueError('top_n must be a positive integer')
    entry = entries[index]
    settings = entry['settings']
    a, b = settings['facet_a'], settings['facet_b']
    label = f'{a} × {b}'
    table = bias._bias_table_for_publication({label: entry['result']}, result['config']['model'], result=result)
    direction = 'higher' if result['config']['facet_signs'].get(a, 1 if a == 'Person' else -1) > 0 else 'lower'
    reason = _bias_empty_reason(entry, table)
    observed = None
    if not reason and not ranked:
        pairs = result['prep']['data'][[a, b]].drop_duplicates().astype(str)
        observed = pd.MultiIndex.from_frame(pairs)
        if view != 'heatmap':
            return _interaction_panels(table, settings, observed=observed, direction=direction)
    fig = Figure(figsize=(9, 4.8), layout='constrained')
    ax = fig.subplots()
    if reason:
        _empty(ax, reason)
        figure_note(fig, str(reason), 'Conditional shifts withheld.')
    elif ranked:
        _bias_ranked(ax, table, a, direction, top_n)
    else:
        _bias_heatmap(ax, table, settings, observed, direction)
    suffix = 'ranked conditional shifts' if ranked else 'descriptive cell estimates'
    fig.suptitle(f'{label} · {suffix}', parse_math=False)
    return maps.style_figure(fig)


def _bias_ranked(ax, table, facet, direction, top_n):
    fig = ax.figure
    interior = table.loc[table['Calculation'].eq('Interior solution')].copy()
    interior['Bias Size'] = pd.to_numeric(interior['Bias Size'], errors='coerce')
    interior = interior.loc[np.isfinite(interior['Bias Size'])].copy()
    available = len(interior)
    if not available:
        _empty(ax, 'No interior conditional bias estimates available')
        figure_note(fig, 'See the diagnostic table for cell status.', 'Conditional shifts withheld.')
        return
    if available > top_n:
        interior = interior.loc[interior['Bias Size'].abs().nlargest(top_n).index]
    interior = interior.sort_values('Bias Size', kind='mergesort').reset_index(drop=True)
    ys = np.arange(len(interior))
    vals = interior['Bias Size'].to_numpy(dtype=float)
    ax.axvline(0, color='#64748b', linewidth=.8)
    for gx in (-0.5, 0.5):
        ax.axvline(gx, color='#8a98a7', linestyle='--', linewidth=.85)
    for y_i, v_i in zip(ys, vals):
        ax.plot([0, v_i], [y_i, y_i], color='#cbd5e1', linewidth=1.2, zorder=2)
    displayed = np.round(vals, 3)
    for mask, color, marker, legend in (
        (displayed > 0, maps.ACCENT, 'o', 'Positive shift'),
        (displayed < 0, maps.PRIMARY, 's', 'Negative shift'),
        (displayed == 0, '#64748b', 'D', 'Rounds to 0.000'),
    ):
        if mask.any():
            ax.scatter(vals[mask], ys[mask], color=color, marker=marker, s=46, zorder=3, label=legend)
    cell_labels = []
    for _, row in interior.iterrows():
        left, right = str(row['Level A']), str(row['Level B'])
        if pd.notna(row.get('Ratings')):
            right += f" (n={int(row['Ratings'])})"
        # Keep both identifiers, even when two cells share a long prefix.
        split = _label_width(left + right) > 32 or '×' in left + right
        cell_labels.append(left + ('\n' if split else ' ') + '× ' + right)
    lines = max(text.count('\n') + 1 for text in cell_labels)
    fig.set_figheight(max(4.8, 1.4 + len(interior) * (.22 * lines + .08)))
    ax.set_yticks(ys, cell_labels, parse_math=False)
    lim = max(0.75, float(np.max(np.abs(vals))) * 1.15)
    ax.set_xlim(-lim, lim)
    ax.set_xlabel(f"Local {facet} measure shift (logits)\nPositive = {direction} scores", parse_math=False)
    ax.legend(fontsize=8, loc='lower center', bbox_to_anchor=(.5, 1), ncols=3,
              columnspacing=.8, handletextpad=.2)
    count = f'Showing {len(interior)} of {available} finite interior shifts'
    if available > top_n:
        count += ' with the largest absolute values'
    omitted = len(table) - available
    detail = f'{count}. Positive shifts predict {direction} scores with calibration held fixed.'
    if omitted:
        detail += f' Withheld shifts in the diagnostic table: {omitted}.'
    figure_note(fig, detail + ' The dashed lines at ±0.5 logits are visual references only.',
                f'{count}. Exploratory estimates with calibration held fixed.')


def _drift_network(rows, rater):
    """Unroll the retained random walk, aligned with its smoothed state marginals."""
    from matplotlib.patches import Ellipse, FancyArrowPatch, Rectangle

    fig = Figure(figsize=(max(7.6, 2.05*len(rows)), 5.5), layout="constrained")
    graph, estimates = fig.subplots(2, 1, sharex=True, height_ratios=[1, 1.22])
    graph.set_axis_off()
    graph.set(xlim=(-.56, len(rows)-.44), ylim=(-.07, 1.13))
    color = maps.PRIMARY
    for i, row in enumerate(rows.itertuples()):
        if i:
            graph.add_patch(FancyArrowPatch((i-.74, .81), (i-.26, .81),
                            arrowstyle="-|>", color="#526274", mutation_scale=13, lw=1.25))
            graph.text(i-.5, .89, f"SD {row.InnovationSD:g}", ha="center", fontsize=8)
        graph.add_patch(Ellipse((i, .81), .50, .38, facecolor=maps.SECONDARY, edgecolor="none"))
        graph.text(i, .81, "Severity", ha="center", va="center", color="white", fontsize=10)
        observed = row.Status == "observed"
        if observed:
            graph.add_patch(FancyArrowPatch((i, .62), (i, .375), arrowstyle="-|>",
                            color="#526274", mutation_scale=12, lw=1.15))
        box_color = color if observed else "#74828c"
        graph.add_patch(Rectangle((i-.27, .11), .54, .25, facecolor="#edf6f5" if observed else "white",
                                  edgecolor=box_color, ls="-" if observed else "--", lw=1.1))
        label = f"{row.Ratings} rating" + ("s" if row.Ratings != 1 else "") if observed else "No ratings"
        graph.text(i, .235, label, ha="center", va="center", fontsize=9, color="#183d4d")
        graph.text(i, .017, row.Status.capitalize(), ha="center", va="center", fontsize=8.5)
    x = np.arange(len(rows))
    estimates.axhline(0, color="#778590", ls="--", lw=.8)
    estimates.plot(x, rows.Severity, color=maps.COLORS[3], lw=1.4, zorder=1)
    for i, row in enumerate(rows.itertuples()):
        estimates.vlines(i, row.Lower, row.Upper, lw=1.9, color=color)
        estimates.hlines([row.Lower, row.Upper], i-.037, i+.037, lw=1.3, color=color)
        estimates.scatter(i, row.Severity, edgecolor=color, linewidth=1.6, zorder=3, s=66,
                          facecolor=color if row.Status == "observed" else "white",
                          marker="^" if row.Status == "extrapolated" else "o")
        estimates.annotate(f"{row.Severity:+.2f}", (i, row.Severity), xytext=(10, 7),
                           textcoords="offset points", fontsize=9, color="#16283d",
                           bbox=dict(facecolor="white", edgecolor="none", pad=.5))
    bound = max(1., np.ceil(max(rows.Upper.max(), -rows.Lower.min()) + .08))
    estimates.set_ylim(-bound, bound)
    estimates.set_xticks(x, rows.Occasion, rotation=30 if max(map(len, rows.Occasion)) > 10 else 0)
    estimates.set_xlabel(f"Occasion · {rater}")
    estimates.set_ylabel(f"Severity (logits)\nMean and {100*rows.Level.iloc[0]:g}% credible interval")
    fig.suptitle("Dynamic Bayesian network · rater severity")
    figure_note(fig, "Arrows describe the assumed random walk and observation model. "
                f"Initial SD {rows.InitialSD.iloc[0]:g}. Observations are conditioned on fixed work calibrations "
                "and steps. Hollow symbols mark states with no local ratings. The means and pointwise intervals "
                "use all occasions, including later ratings. An unobserved excursion cannot be recovered from "
                "the transitions alone.", "Smoothed estimates use all occasions. Open symbols have no local ratings.")
    return maps.style_figure(fig)


def analysis_figure(analysis, kind, *, level=None, index=0, facet=None, statistic=None, presentation=DEFAULT_PRESENTATION, gd_swap=False, top_n=40, view=None, style='forest', levels=None, units=None):
    from mfrmpy._core.figure_presentation import matplotlib_figure
    project.require_reportable_input(analysis)
    canonical = KIND_ALIASES.get(str(kind), str(kind))
    if statistic is None:
        method = analysis.get("result", {}).get("config", {}).get("method")
        statistic = "PostInfit" if canonical in ("pathway", "bubble") and method == "MML" else "Infit"
    view = resolve_view(canonical, level=level, view=view, statistic=statistic, levels=levels, style=style)
    if units is not None and canonical != "rater_network":
        raise ValueError("Use units only with rater_network")
    if canonical == "rater_network":
        from mfrmpy.plots import rater_network
        result, _ = _require_mfrm(analysis, canonical)
        name = facet if facet is not None else rater_facet(analysis)
        facets = result["config"]["facet_names"]
        if name not in facets:
            raise ValueError("Select the rater facet with facet=")
        keys = ["Person", *(f for f in facets if f != name)]
        if units is not None:
            keys = [units] if isinstance(units, str) else list(units)
            if "Person" not in keys or not set(keys) <= {"Person", *facets} - {name}:
                raise ValueError("Use Person and optional non-rater facets as network units")
        fig = rater_network(result["prep"]["data"], rater=name, score="Score", units=keys,
                            presentation=presentation)
        return _selection_caption(fig, analysis)
    if pending := pending_output(analysis, canonical):
        raise ValueError(f"Output not computed. Use details = analysis.diagnose(outputs='{pending}'), "
                         "then plot from details.")
    fig = _analysis_figure(analysis, canonical, level=level, index=index, facet=facet, statistic=statistic, gd_swap=gd_swap, top_n=top_n, view=view, style=style, levels=levels, presentation=presentation)
    return _selection_caption(matplotlib_figure(fig, presentation), analysis, canonical)


def _selection_caption(fig, analysis, kind=None):
    # Apply after manuscript styling so the restriction survives a standalone image.
    notice = interval_reporting.selection_notice(analysis)
    setting = interval_reporting.mml_context(analysis)
    if setting and kind in ("interval", "rater_dff") and fig._mfrm_caption["notes"]:
        fig._mfrm_caption["notes"][0] += " " + setting
    if setting and kind == "interval":
        header = textwrap.fill(setting, 65)
        fig.set_figheight(fig.get_figheight() + .17 * (1 + header.count("\n")))
        fig.axes[0].set_title(header, fontsize=8, parse_math=False)
    if notice:
        fig._mfrm_caption["notes"].insert(0, notice)
        prior = fig._supxlabel.get_text() if fig._supxlabel is not None else ""
        warning = textwrap.fill(notice, max(30, int(fig.get_figwidth() * 13)))
        fig.supxlabel("\n".join(filter(None, [prior, warning])), fontsize=8, color="#762f13",
                      parse_math=False)
        fig.set_figheight(fig.get_figheight() + .18 * (1 + warning.count("\n")))
    return fig


def _analysis_figure(analysis, kind, *, level=None, index=0, facet=None, statistic='Infit', gd_swap=False, top_n=40, view=None, style='forest', levels=None, presentation=DEFAULT_PRESENTATION):
    """Draw retained values only; unavailable intervals never become error bars."""
    if "drift_analysis" in analysis or kind == "drift":
        if "drift_analysis" not in analysis or kind != "drift":
            raise ValueError("Use kind='drift' only with a standalone drift analysis")
        table = analysis["drift_analysis"]["table"]
        name = table.Rater.iloc[0] if level is None else str(level)
        rows = table[table.Rater == name]
        if rows.empty:
            raise ValueError("Select a retained rater with level")
        if view == "network":
            return _drift_network(rows, name)
        fig = Figure(figsize=(7.5, 4.5), layout="constrained")
        ax = fig.subplots()
        x = np.arange(len(rows))
        ax.axhline(0, lw=.9, ls="--", color="#747c83")
        ax.plot(x, rows.Severity, color=maps.PRIMARY, lw=1.5)
        ax.vlines(x, rows.Lower, rows.Upper, color=maps.PRIMARY, lw=2,
                  label=f"{rows.Level.iloc[0]:.1%} credible interval")
        for state, marker, face in (("observed", "o", maps.PRIMARY), ("interpolated", "o", "white"),
                                    ("extrapolated", "^", "white")):
            mask = rows.Status.eq(state).to_numpy()
            if mask.any():
                ax.scatter(x[mask], rows.Severity[mask], marker=marker, s=65, zorder=3,
                           color=face, edgecolor=maps.PRIMARY, label=state.capitalize())
        ax.set_xticks(x, rows.Occasion, rotation=35 if len(rows) > 6 else 0)
        ax.set_ylabel("Severity (logits, higher is stricter)")
        ax.set_xlabel(f"Occasion · {name}")
        ax.spines[["right", "top"]].set_visible(False)
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.15), ncol=4, fontsize=9)
        fig.suptitle(f"Rater drift · {name}")
        fig.supxlabel("Posterior smoothing conditional on calibrations and prior SDs", fontsize=9)
        return maps.style_figure(fig)
    if kind in ('bias', 'bias_ranked'):
        if facet is not None or level is not None:
            raise ValueError("Select a saved bias pair by index, without facet or level")
        # The qualified cell table carries the calibration hold and the pair identity.
        return _bias_figure(analysis, kind, index, view, top_n)
    result = analysis.get('result', {})
    if kind in ("pca", "pca_loadings") and (
            hold := saved_pca_hold(analysis, facet if kind == "pca_loadings" else None)):
        fig = Figure(figsize=(9, 3), layout='constrained')
        _empty(fig.subplots(), hold)
        return maps.style_figure(fig)
    if (result.get('config', {}).get('method') == 'JMLE'
            and kind in CALIBRATION_PLOTS):
        if reason := output_qualification.jmle_location_hold(result):
            fig = Figure(figsize=(9, 3), layout='constrained')
            _empty(fig.subplots(), "Withheld: " + output_qualification.boundary_and_support_hold_message(reason))
            return maps.style_figure(fig)
        if (kind in {"wright", "facet", "rater_severity", "fair_average", "pathway", "bubble"}
                and output_qualification.identifiability_audit_state(result) in
                {"eta_rank_deficient", "calibration_rank_unverified"}):
            fig = Figure(figsize=(9, 3), layout='constrained')
            _empty(fig.subplots(), "Common-scale comparison withheld. "
                   + output_qualification.jmle_inference_hold_message(result))
            return maps.style_figure(fig)
    if kind == 'interval':
        entries = contrast_intervals.entries(analysis)
        if not entries:
            raise ValueError("No intervals requested. Pass interval_requests to fit() or analysis.diagnose().")
        if facet is not None or level is not None:
            raise ValueError("Select a saved interval request by index, without facet or level")
        if not basic._is_int(index) or not 0 <= index < len(entries):
            raise ValueError(f"Choose a zero-based interval index from 0 to {len(entries)-1}")
        entry = entries[index]
        return _contrast_figure(analysis, entry, view, presentation)
    if kind == 'rater_dff':
        if view == "restoration":
            return _dff_restoration_figure(analysis, level, top_n, index)
        if view == "support":
            return _dff_support_figure(analysis, level, top_n, index)
        return _rater_dff_figure(analysis, style)
    if kind == 'anchor_sensitivity':
        return _anchor_sensitivity_figure(analysis, view=view, style=style, levels=levels)
    if kind == 'pathway':
        result, diagnostics = _require_mfrm(analysis, kind)
        return maps.pathway_figure(result, diagnostics, facet=facet, statistic=statistic,
                                  panels=view == "panels")
    if kind == 'facet':
        return _facet_estimates_figure(analysis, facet=facet, rater_default=False, top_n=top_n)
    if kind == 'rater_severity':
        return _facet_estimates_figure(analysis, facet=facet, rater_default=True, top_n=top_n)
    if kind == 'step':
        return _step_ladder_figure(analysis, level=level)
    if kind == 'bubble':
        return _bubble_figure(analysis, facet=facet, statistic=statistic, top_n=top_n)
    if kind == 'expected':
        return _expected_score_figure(analysis, level=level)
    if kind == 'information':
        return _information_figure(analysis, level=level)
    if kind == 'fair_average':
        return _fair_average_figure(analysis, facet=facet, statistic=statistic, top_n=top_n)
    if kind == 'unexpected':
        return _unexpected_figure(analysis, top_n=top_n)
    if kind == 'residual_qq':
        return _residual_qq_figure(analysis)
    if kind == 'pca_loadings':
        return _pca_loadings_figure(analysis, facet=facet, top_n=top_n, view=view)
    if kind in {'wright', 'category'}:
        result, _ = _require_mfrm(analysis, kind)
        if kind == 'wright':
            block = output_qualification.calibration_screening_block_reason(result)
            if block and block != output_qualification.MML_DISCONNECTED_HOLD_REASON:
                fig = Figure(figsize=(9, 3), layout="constrained")
                reason = output_qualification.calibration_screening_block_message(result)
                if block == output_qualification.OPTIMIZER_TERMINATION_HOLD_REASON:
                    reason = "Non-converged. " + reason
                    if output_qualification.boundary_and_support_hold_reason(result) == output_qualification.MML_DISCONNECTED_HOLD_REASON:
                        reason += " Do not compare unlinked groups."
                # Withholding the map (e.g. for repeated ratings) does not
                # supersede the independent warning about the common scale.
                if (output_qualification.calibration_inference_hold_reason(result)
                        == output_qualification.MML_DISCONNECTED_HOLD_REASON):
                    maps.diagnostic_note(fig, result, compare_locations=True)
                _empty(fig.subplots(), "Wright map withheld. " + reason)
                return maps.style_figure(fig)
            if view == "panels":
                from .wright_panels import panels
                return panels(analysis, metric=None if statistic == "Infit" else statistic,
                              facet=facet, levels=levels)
        steps, label = _steps(result, level)
        if not np.isfinite(steps).all():
            raise ValueError('Category steps must be finite')
        if kind == 'wright':
            names = result["config"]["facet_names"]
            if (any(len(v) > 10 for v in result["config"]["facet_levels"].values())
                    and len(names) <= 5 and max(map(len, names)) <= 24
                    and len(analysis.get("fit_settings", {}).get("person_col") or "") <= 24):
                from .wright_panels import panels
                return panels(analysis, offsets=(steps, label))
            fig = maps.wright_figure(result, analysis=analysis, steps=steps)
            ax = fig.axes[1]
            for step in steps:
                ax.axhline(float(step), color='#656565', linestyle=':', linewidth=.8, zorder=0)
            lo, hi = ax.get_ylim()
            ax.set_ylim(min(lo, float(steps.min())-.2), max(hi, float(steps.max())+.2))
            ax.set_title('Higher facet locations predict lower scores\n' + label + ' · dotted step offsets', fontsize=10)
            return fig
        return maps.category_probability_figure(result, steps, title=label + ' · category probabilities', figsize=(9, 4.8))
    fig = Figure(figsize=(9, 4.8), layout='constrained')
    ax = fig.subplots()
    if kind == 'joint':
        entry = analysis['joint_analysis']
        try:
            if entry['status'] != 'computed':
                raise ValueError(entry['reason'])
            if output_qualification.repeated_cells(analysis['result']):
                raise ValueError(output_qualification.REPEATED_MESSAGE)
            table = joint.read_joint_interaction(analysis['result'], entry['record'])
            if hold := selection_rule(analysis.get("rating_selection"), False):
                interval_reporting.withhold_selected_intervals(table, hold)
        except ValueError as exc:
            _empty(ax, 'Withheld: '+str(exc))
        else:
            return _interaction_panels(table, entry['settings'], style=style)
    elif kind == 'gd':
        entry = analysis['gd_analysis']; result = entry['result']
        target_label = ''
        target_note = ''
        if 'multivariate' in result:
            target_label = ' · Composite' if level is None else ' · Score: '+str(level)
            if level is None:
                target_note = textwrap.fill('Composite weights (not normalized): ' + ', '.join(
                    f'{score}={weight:g}' for score, weight in result['multivariate']['weights'].items()), 110) + '\n'
            if level is not None:
                if level not in result['multivariate']['score_columns']:
                    raise ValueError('Choose a retained score column for level, or omit level for the composite')
                if result['available'] and not result['d_study'].empty:
                    multi = result['multivariate']
                    chosen = multi['d_study'].loc[multi['d_study'].TargetType.eq('score') & multi['d_study'].Target.eq(level)]
                    result = dict(result, d_study=chosen,
                                  selected_plan=chosen.loc[chosen.IsSelectedPlan].iloc[0].to_dict())
        if not result['available']:
            _empty(ax, result['reason'])
        elif result['d_study'].empty:
            _empty(ax, result['design'].get('observed_coefficient_reason', 'Specify a selected D plan.'))
        else:
            table = result['d_study']; facets = list(entry['settings']['random_facets'])
            if gd_swap and len(facets) == 2:
                facets = [facets[1], facets[0]]
            if len(facets) == 2:
                unique_levels = sorted(int(v) for v in table[facets[1]].dropna().unique())
                if len(unique_levels) > 6:
                    obs_val = int(result['design']['observed_n'].get(facets[1], unique_levels[0]))
                    sel_val = int(result['selected_plan'].get(facets[1], obs_val))
                    mandatory = sorted({unique_levels[0], unique_levels[-1], obs_val, sel_val} & set(unique_levels))
                    step = max(1, (len(unique_levels) - 1) // 5)
                    candidates = [unique_levels[idx] for idx in range(0, len(unique_levels), step)] + unique_levels
                    fill = []
                    for val in candidates:
                        if val not in mandatory and val not in fill:
                            fill.append(val)
                        if len(mandatory) + len(fill) >= 6:
                            break
                    plot_levels = sorted((mandatory + fill)[:max(6, len(mandatory))])
                    plot_table = table.loc[table[facets[1]].isin(plot_levels)]
                else:
                    plot_table = table
                groups = plot_table.groupby(facets[1], sort=True)
            else:
                groups = [(None, table)]
            for group_index, (group, rows) in enumerate(groups):
                rows = rows.sort_values(facets[0])
                suffix = f' · {facets[1]}={group}' if group is not None else ''
                line, = ax.plot(rows[facets[0]], rows.G, marker=maps.MARKERS[group_index % len(maps.MARKERS)],
                                color=maps.COLORS[group_index % len(maps.COLORS)], label='G' + suffix)
                ax.plot(rows[facets[0]], rows.Phi, marker=line.get_marker(), markerfacecolor='white',
                        linestyle='--', color=line.get_color(), label='Phi' + suffix)
                if result.get('coefficient_intervals') and (group is None or group == result['selected_plan'][facets[1]]):
                    for coefficient in ('G', 'Phi'):
                        ax.fill_between(rows[facets[0]], rows[coefficient+'_lower'], rows[coefficient+'_upper'],
                                        color=line.get_color(), alpha=.10)
            selected = result['selected_plan']
            ax.scatter([selected[facets[0]]]*2, [selected['G'], selected['Phi']], marker='*', s=130, color='black', label='Selected plan', zorder=5)
            ax.set(xlabel=facets[0] + ' count', ylabel='G (relative) and Phi (absolute)', ylim=(0, 1.03))
            ax.legend(fontsize=8, ncols=2)
            if ('multivariate' in result or 'design_study' in result) and not table[['G', 'Phi']].notna().any().any():
                _empty(ax, 'Coefficients undefined: zero total variance for this target; see retained components.')
        fc = entry['settings'].get('fixed_condition')
        cond_suffix = ''
        if fc:
            cond_suffix = f" · {fc['facet']}={fc['level']}" if fc['mode'] == 'level' else f" · {fc['facet']} ({fc['mode']})"
        fig.suptitle('D-Study · original observed scores' + target_label + cond_suffix)
        ci = result.get('coefficient_intervals')
        band_slice = (f" at {facets[1]}={result['selected_plan'][facets[1]]}" if ci and result['available'] and len(facets) == 2 else '')
        interval_note = (f"Shading: {100*ci['confidence']:g}% pointwise normal-model approximations{band_slice}; see tables for holds."
                         if ci else 'Point projections; intervals withheld.')
        if entry['settings'].get('method') == 'minque0':
            interval_note += ' Future balanced mean. ' + result['design'].get('count_convention', '')
        detail = target_note + textwrap.fill('G: relative decisions; Phi: absolute decisions. ' + interval_note, 110)
        cue = (f"Shading shows {100*ci['confidence']:g}% pointwise approximations{band_slice}."
               if ci else "Intervals withheld.")
        if entry['settings'].get('method') == 'minque0':
            cue += " Future balanced mean."
        figure_note(fig, detail, target_note + cue, width=110)
    elif kind == 'pca':
        pca = analysis.get('diagnostics', {}).get('pca')
        if not isinstance(pca, dict) or len(pca.get('eigenvalues', [])) == 0:
            _empty(ax, 'Residual PCA unavailable: fewer than 2 valid facet-combination residual columns.')
        else:
            ev = np.asarray(pca['eigenvalues'], dtype=float)
            k = min(15, len(ev))
            xs = np.arange(1, k + 1)
            ys = ev[:k]
            from matplotlib import colormaps
            bars = ax.bar(xs, ys, color=colormaps['viridis'](np.linspace(.07, .72, k)),
                          width=.68, label='Eigenvalue')
            if ev.sum() > 0:
                ax.bar_label(bars, labels=[f'{100*y/ev.sum():.1f}%' for y in ys],
                             padding=6, fontsize=8, bbox=dict(facecolor='white', edgecolor='none', pad=.3))
            ax.plot(xs, ys, color='#0f172a', marker='o', linewidth=1.4, markersize=4.5)
            ax.axhline(2.0, color=maps.SECONDARY, linestyle='--', linewidth=1.1, label='Inspection prompt (EV = 2.0)')
            ax.axhline(1.0, color='#64748b', linestyle=':', linewidth=0.9, label='Unit variance (EV = 1.0)')
            ax.set_xticks(xs, [f'PC{i}' for i in xs], rotation=0 if k <= 10 else 30)
            ax.set(
                xlabel='Residual principal contrast',
                ylabel='Eigenvalue (standardized residual units)',
                ylim=(0, max(2.4, float(ys.max()) * 1.25)),
            )
            ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(.5, 1.1), ncols=3)
        fig.suptitle('Standardized residual PCA · scree plot')
        figure_note(fig, "Percentages use all retained eigenvalues. Inspect opposite poles alongside missingness overlap.")
    else:
        raise ValueError(f"Unknown plot {kind!r}. See AvailablePlots in analysis.summary().")
    return maps.style_figure(fig)


def _report_limits(state):
    """Keep reporting limits visible even when the numerical details are closed."""
    reason = state["formal_hold_reason"]
    if reason == output_qualification.MML_DISCONNECTED_HOLD_REASON:
        yield ("Do not compare unlinked groups. Their relative locations depend on "
               "the assumed population distribution. Check for shared ratings or anchors.")
    elif reason == output_qualification.JMLE_AUDIT_SIZE_LIMIT_HOLD_REASON:
        yield "The model was too large to verify that the ratings identify all estimates."
    elif reason and reason not in (output_qualification.FIXED_SD_MML_INFERENCE_HOLD_REASON,
                                  output_qualification.ESTIMATED_SD_MML_INFERENCE_HOLD_REASON):
        yield state["formal_hold_message"]
    if state["screening_block_reason"] == "stat.mml.general_numerical_review_unavailable":
        yield ("Standard errors and intervals in the general tables are withheld. "
               "Check the numerical accuracy of the fit before using them.")
    elif state["screening_block_reason"] and state["screening_block_reason"] != reason:
        yield state["screening_block_message"]


def _interval_heading(analysis, settings, *, include_levels):
    """Name the requested target even if its estimate or interval was withheld."""
    facet = settings["facet"]
    prefix = f"Requested {interval_reporting.interval_percent(settings['level'])}%"
    if contrasts := settings.get("contrasts"):
        if len(contrasts) == 1:
            name = interval_reporting.contrast_label(analysis, settings, next(iter(contrasts)))
            return f"{prefix} Interval for the {facet} Severity Contrast “{name}”"
        return f"{prefix} Intervals for {len(contrasts)} {facet} Severity Contrasts"
    if pair := settings.get("difference"):
        difference = " − ".join(pair)
        if not include_levels or analysis["result"]["config"]["method"] == "JMLE":
            return f"{prefix} Interval for the {facet} Coefficient Difference ({difference})"
        return f"{prefix} Intervals for {facet} Coefficients and the Difference {difference}"
    return f"{prefix} Intervals for {facet} Coefficients"


def _rater_card(analysis, facet, level, style):
    """Show one qualified measurement vertically. Omit rosters and input settings."""
    tables = current_tables(analysis, include=lambda title: title == "Measures and Fit")
    result, _ = _require_mfrm(analysis, "rater card")
    name = facet if facet is not None else rater_facet(analysis)
    cfg = result["config"]
    if not tables or name not in cfg["facet_names"]:
        raise ValueError("A rater card requires measures and a rater facet. Use facet= to name it")
    _, measures, note = tables[0]
    row = measures.loc[measures.Facet.eq(name) & measures.Level.eq(level)]
    if len(row) != 1:
        raise ValueError("Choose a single retained rater level")
    data = result["prep"]["data"]
    ratings = data.loc[data[name].eq(level)]
    direction = "higher" if cfg["facet_signs"][name] > 0 else "lower"
    title = html.escape(f"{name} · {level}")
    scope = f"{cfg['model']} / {cfg['method']} · {len(ratings):,} ratings from {ratings.Person.nunique():,} people"
    notice = " ".join(filter(None, (interval_reporting.selection_notice(analysis),
                                      interval_reporting.mml_context(analysis))))
    if notice:
        note = note.removeprefix(interval_reporting.selection_notice(analysis)).strip()
        note = note.removesuffix(interval_reporting.mml_context(analysis)).strip()
    table = row.drop(columns=["Facet", "Level"]).T.reset_index()
    table.columns = ["Measure", "Value"]
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>{title} | mfrmpy</title><style>{style}</style></head><body>'
            f'<h1>{title}</h1><p class="method">{scope}</p>'
            f'<p>Coefficients are in logits. Higher coefficients predict {direction} ratings with other terms fixed. '
            'Intervals are exploratory. '
            'Use fit statistics to guide review. Ratings on the same work can be dependent. '
            'Do not infer a difference between raters from this card.</p>'
            f'<p><strong>{html.escape(notice)}</strong></p>'
            '<section class="card" tabindex="0" aria-label="Rater measures">'
            + table.to_html(index=False, escape=True, border=0, na_rep="—")
            + f'</section><p><em>Note.</em> {html.escape(note)}</p></body></html>')


def report_html(analysis, *, pathway_facet=None, pathway_statistic=None, facet=None, statistic=None,
                presentation=None, language=None, gd_swap=None, plots=None, rater=None):
    """Offline HTML with every requested table and explicitly labelled figure."""
    from mfrmpy._core.figure_presentation import REPORT_STYLE, caption_html
    from mfrmpy._core.desktop_i18n import text
    if facet is not None and pathway_facet is not None and facet != pathway_facet:
        raise ValueError('Specify either facet or pathway_facet, not both')
    if statistic is not None and pathway_statistic is not None and statistic != pathway_statistic:
        raise ValueError('Specify either statistic or pathway_statistic, not both')
    pathway_facet = facet if facet is not None else pathway_facet
    pathway_statistic = statistic if statistic is not None else pathway_statistic
    view = analysis.get('view_settings', {})
    presentation = presentation or view.get('presentation', DEFAULT_PRESENTATION)
    if language not in (None, 'en', 'ja'):
        raise ValueError('Reports use English (language must be en or the legacy ja alias)')
    language = 'en'
    if rater is not None:
        if plots or pathway_statistic is not None or gd_swap is not None or (pathway_facet and facet is None):
            raise ValueError("Rater cards accept a facet and rater without plots or plot settings")
        return _rater_card(analysis, facet, rater, REPORT_STYLE)
    gd_swap = (view.get('gd_swap') == '1') if gd_swap is None else bool(gd_swap)
    tables = current_tables(analysis)
    escape = html.escape
    if 'bayes_analysis' in analysis:
        title = 'Bayesian facet analysis'
    elif 'drift_analysis' in analysis:
        title = 'Rater drift across occasions on calibrated works'
    elif analysis['kind'] == 'gd-analysis-v2':
        title = 'Generalizability and decision studies of observed scores'
    else:
        count = len(analysis['result']['prep']['data'])
        title = f"Many-facet Rasch analysis of {count:,} {'rating' if count == 1 else 'ratings'}"
    parts = [f'<!doctype html><html lang="{language}"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        '<title>' + escape(title) + ' | mfrmpy</title>',
    ]
    style_index = len(parts)
    parts.extend(["", '<h1>' + escape(title) + '</h1>'])
    if 'result' in analysis:
        result = analysis['result']
        model, method = result['config']['model'], result['config']['method']
        model_name = {'RSM': 'Rating scale model (RSM)', 'PCM': 'Partial credit model (PCM)'}.get(model, model)
        estimator = {'MML': 'marginal maximum likelihood (MML)',
                     'JMLE': 'joint maximum likelihood estimation (JMLE)'}.get(method, method)
        parts.append('<p class="method">' + escape(f'{model_name} with {estimator}') + '</p>')
        if method == "MML":
            parts.append('<p>MML location setting · ' + escape(interval_reporting.mml_context(analysis)) + '</p>')
        parts.append('<h2>Limits on comparisons and individual scores</h2>')
        if notice := interval_reporting.selection_notice(analysis):
            parts.append('<p><b>' + escape(notice) + '</b></p>')
        state = output_qualification.run_qualification_state(result)
        parts.extend('<p><b>' + escape(note) + '</b></p>' for note in _report_limits(state) if note)
        parts.append('<p>The general tables are exploratory. Check what you can report for each '
                     'comparison and for individual scores separately. An interval that includes '
                     'zero does not prove equivalence.</p>')
        if 'joint_analysis' in analysis:
            parts.append('<p>' + escape(text('通常の表・Wright map等は元の主効果モデルです。共同交互作用は別モデルとして再推定した結果を専用の表・図に示します。', language)) + '</p>')
    parts.extend([
        '<p>' + escape(text('プロジェクトには入力データと識別子を含みます。表示・報告では再推定しません。', language)) + '</p>',
        '<details><summary>Data columns and analysis settings</summary><p>Analysis ID: ' + escape(analysis['analysis_id']) + '</p>',
        '<pre>' + escape(json.dumps(request_settings(analysis), ensure_ascii=False, indent=2)) + '</pre>'])
    if 'computed_outputs' in analysis:
        parts.append('<p>Computed outputs: ' + escape(', '.join(analysis['computed_outputs']) or 'none')
                     + '. Other diagnostics have not been computed.</p>')
    parts.append('</details>')
    if 'result' in analysis:
        original = analysis.get('qualification_at_save')
        changed = isinstance(original, dict) and (
            original.get('calibration_hold_reason') != state['formal_hold_reason']
            or original.get('calibration_hold_message') != state['formal_hold_message']
        )
        if changed:
            parts.append('<p>The reporting conditions have changed since this analysis was saved. '
                         'Review the previous and current conditions below.</p>')
        parts.append('<details><summary>Estimation and numerical checks</summary>')
        for note in (
            basic.reporting_facts.optimizer_termination_text(result),
            basic.reporting_facts.recorded_method_details(result),
            f"Run qualification: state={state['state']}; SupportsFormalInference=FALSE; "
            f"formal_hold_reason={state['formal_hold_reason'] or 'none'}; "
            f"screening_block_reason={state['screening_block_reason'] or 'none'}.",
            state['formal_hold_message'],
            state['screening_block_message'] if state['screening_block_reason'] != state['formal_hold_reason'] else '',
        ):
            if note:
                parts.append('<p>' + escape(note) + '</p>')
        if changed:
            saved_reason = str(original.get('calibration_hold_reason') or 'none')
            saved_msg = str(original.get('calibration_hold_message') or '')
            parts.append(
                '<p>' + escape(
                    f"Saved qualification at archive creation (retained): reason={saved_reason}"
                    + (f" — {saved_msg}" if saved_msg else "")
                ) + '</p>'
            )
        parts.append('</details>')
    index_position = len(parts)
    contents = []
    # Repeat column names beside cells only when printing wide tables.
    # CSS escapes keep user-provided names out of the style element's markup.
    print_headers = []
    # The table list follows request order. Figures can select any order or view.
    requests = contrast_intervals.entries(analysis)
    interval_tables = iter(requests)
    for number, (title, table, note) in enumerate(tables, 1):
        shared = ""
        if title.startswith("Specified intervals: "):
            heading = escape(_interval_heading(analysis, next(interval_tables)["settings"], include_levels=True))
            # Keep unavailable overlap counts distinct from observed zeros, as in Word and LaTeX.
            # Preserve numeric formatters on complete columns, especially IntervalLevel in pandas 2.
            table = table.assign(**{key: col.astype(object).where(col.notna(), "—")
                                    for key, col in table.items() if col.hasnans})
        else:
            heading = escape(text(title, language))
            table, shared = common_qualifications(table)
        if shared:
            shared = '<p class="scope"><b>All rows</b> · ' + escape(shared.removeprefix("All rows · ")) + '</p>'
        wide = len(table.columns) > 5
        if wide:
            for j, column in enumerate(table.columns, 1):
                name = "".join(f"\\{ord(c):x} " for c in str(column))
                print_headers.append(f'#table-{number} td:nth-child({j})::before {{content:"{name}"}}')
        section = 'class="wide" ' if wide else ''
        contents.append(f'<li><a href="#table-{number}">Table {number}. {heading}</a></li>')
        parts.extend([
            f'<div class="result" id="table-{number}"><strong>Table {number}</strong>',
            '<h2>' + heading + '</h2>' + shared + f'<section {section}tabindex="0" aria-label="Table {number}">',
            table.to_html(index=False, escape=True, border=0, formatters={"IntervalLevel": str}),
            '</section><p><em>Note.</em> ' + escape(text(note, language)) + '</p></div>',
        ])
    selected = figure_choices(analysis) if plots is None else plot_requests(analysis, plots)
    for i, (title, options) in enumerate(selected):
        options.setdefault('presentation', presentation)
        if options['kind'] == 'pathway':
            options.setdefault('facet', pathway_facet)
            options.setdefault('statistic', pathway_statistic)
        elif options['kind'] == 'gd':
            options.setdefault('gd_swap', gd_swap)
        fig = analysis_figure(analysis, **options)
        svg = basic.figure_bytes(analysis, 'figure_' + str(i), figure=fig).decode('utf-8')
        kind = KIND_ALIASES.get(options["kind"], options["kind"])
        if kind == "interval":
            settings = requests[options.get("index", 0)]["settings"]
            heading = _interval_heading(analysis, settings, include_levels=options.get("view") == "levels")
        else:
            heading = text(title, language) if title else fig._mfrm_caption['title'] or f'Figure {i+1}'
        contents.append(f'<li><a href="#figure-{i+1}">Figure {i+1}. {escape(heading)}</a></li>')
        label = escape(f"Figure {i+1}. {heading}")
        svg = svg[svg.index('<svg'):].replace('<svg ', f'<svg role="img" aria-label="{label}" ', 1)
        parts.extend([f'<figure id="figure-{i+1}"><strong>Figure {i+1}</strong>',
                      '<h2>' + escape(heading) + '</h2>', svg])
        guide = (maps.MAP_GUIDES_EN[kind][1] if kind in maps.MAP_GUIDES_EN
                 else DIAGNOSTIC_GUIDES["en"].get(kind, ""))
        parts.append(caption_html(fig._mfrm_caption, heading=heading, guide=guide,
                                  brief=fig._mfrm_display_note,
                                  explained=options["presentation"] == "explained"))
        fig.clear()
        parts.append('</figure>')
    if len(contents) > 1:
        kinds = "tables" if tables else "figures"
        if 0 < len(tables) < len(contents):
            kinds = "tables and figures"
        parts.insert(index_position, f'<details class="contents"><summary>List of {kinds}</summary>'
                     '<nav><ul>' + ''.join(contents) + '</ul></nav></details>')
    parts.append('<details class="software"><summary>Software versions and source checksums</summary><pre>' + escape(json.dumps(analysis['source'], ensure_ascii=False, indent=2))
                 + '</pre></details></main></body></html>')
    style = REPORT_STYLE + "@media print {" + "\n".join(print_headers) + "}"
    parts[style_index] = "<style>" + style + "</style></head><body><main>"
    return '\n'.join(parts)
