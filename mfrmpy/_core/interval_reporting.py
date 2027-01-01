"""Apply current holds and describe retained intervals across output formats."""
from decimal import Decimal

import numpy as np
import pandas as pd

from .._rubric import selection_rule
from . import pair_review, contrast_intervals, interval_precision, mml_support, output_qualification, structural_intervals as intervals


def mml_context(analysis):
    """Describe the resolved identification, including pre-provenance archives."""
    cfg = analysis.get("result", {}).get("config", {})
    if cfg.get("method") != "MML":
        return ""
    fit = analysis["fit_settings"]
    request = analysis.get("mml_origin_request")
    origin = cfg.get("noncenter_facet") or "Person"
    choice = ("request not recorded" if request is None else
              "automatic" if request["facet"] is None else "specified")
    if request and request["facet"] and origin != "Person" and request["facet"].strip() != origin:
        choice = "resolved from Person under anchors"
    mean = "estimated" if fit.get("population_mean") == "estimate" or cfg.get("population_formula") else "fixed at 0"
    sd = ("estimated" if cfg.get("estimate_population_sd") else
          f"fixed at {cfg.get('population_prior_sd', 1.):g}")
    note = f"Normal population, mean {mean}, SD {sd}. noncenter_facet={origin} ({choice})."
    if request and request["mean"] != "auto":
        note += f" population_mean={request['mean']}."
    if fit.get("anchors") or fit.get("group_anchors"):
        return note + " Conditional on the supplied anchor constraints."
    if fit.get("dummy_facets"):
        return note + " Dummy facet effects fixed at zero."
    if origin == "Person":
        note += " All facet sums fixed at zero. This also constrains the overall score level."
    else:
        note += f" The {origin} sum is free. Other facet sums are zero."
    return note


def selection_notice(analysis):
    """State the scope of retained diagnostics even when a comparison is withheld."""
    rule = selection_rule(analysis.get("rating_selection"), False)
    if not rule:
        return ""
    reason = {"score_selection": "Score-based selection",
              "fixed_quota": "Fixed-quota selection",
              "selection_unconfirmed": "Unknown selection"}[rule]
    notice = f"{reason} for second ratings. Diagnostics only. Do not infer population differences."
    if check := analysis.get("selection_review"):
        notice += (f" Initial ledger matched ({check['first']} then {check['second']}): "
                   f"{check['selected']}/{check['works']} second readings, "
                   f"{check['zero']} with zero inclusion probability. Intervals remain withheld.")
    return notice


def interval_text(lower, upper):
    """Round for reading without losing sign or collapsing distinct limits."""
    lo, hi = f"{lower:.3f}", f"{upper:.3f}"
    if (float(lo) == float(hi) or (lower != 0 and float(lo) == 0)
            or (upper != 0 and float(hi) == 0)):
        lo, hi = repr(float(lower)), repr(float(upper))
    return f"[{lo}, {hi}]"


def _interval_labels(table):
    return [interval_text(row.Lower, row.Upper) if row.CIEligible else ""
            for row in table.itertuples()]


def category_hold(reason):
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
    return missing_score_message(scores, key, len(missing) - 1, count=count)


def missing_score_message(scores, key=None, n=0, *, count=None):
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


def _paired_comparison(analysis, settings, table):
    """Exact binary comparison conditional on each work's unordered scores."""
    from scipy.special import logit
    from scipy.stats import binomtest

    result = analysis["result"]
    cfg, fit = result["config"], analysis["fit_settings"]
    facet = settings["facet"]
    if (cfg["method"] != "JMLE" or cfg["n_cat"] != 2 or len(cfg["facet_levels"][facet]) != 2
            or any(fit.get(k) for k in ("anchors", "group_anchors", "dummy_facets", "facet_interactions"))
            or cfg.get("interaction_specs")):
        return ""
    data = result["prep"]["data"]
    if not data.Weight.eq(1).all() or data.duplicated(["Person", facet]).any():
        return ""
    for other in cfg["facet_names"]:
        if other != facet and data.groupby("Person")[other].nunique().gt(1).any():
            return ""
    a, b = cfg["facet_levels"][facet]
    score = result["prep"].get("score_index_col", "score_k")
    pairs = data.pivot(index="Person", columns=facet, values=score)
    partial = int(pairs.isna().any(axis=1).sum())
    pairs = pairs.dropna()
    table["CompletePairs"] = len(pairs)
    table["IncompletePairs"] = partial
    hold = selection_rule(analysis.get("rating_selection"), partial > 0)
    table["ConditionalUse"] = "Exploratory" if hold else "Conditional"
    table["SelectionHold"] = hold or ""
    n = int(pairs[a].ne(pairs[b]).sum())
    wins = int(pairs[a].lt(pairs[b]).sum())
    table["DiscordantPairs"] = n
    if n == 0:
        table["ConditionalUse"] = "Withheld"
        table["ConditionalStatus"] = "no_discordance"
        return " No discordant pairs identify the conditional difference."
    if hold and analysis.get("rating_selection") is not None:
        table["ConditionalStatus"] = "withheld"
        table["ConditionalUse"] = "Withheld"
        return " Conditional comparison withheld pending review of selection."
    # Under common additive effects the nuisance person and shared facet
    # terms cancel. Invert the two binomial tails, including one-sided data.
    ci = binomtest(wins, n).proportion_ci(confidence_level=settings["level"], method="exact")
    estimate = float(logit(wins / n))
    lo, hi = logit([ci.low, ci.high])
    for index, target in table.Target.items():
        if "contrasts" in settings:
            scale = settings["contrasts"][target].get(a, 0.)
        else:
            scale = -cfg["facet_signs"][facet] * (1 if settings["difference"][0] == a else -1)
        limits = sorted([scale * lo, scale * hi])
        table.loc[index, ["ConditionalEstimate", "ConditionalLower", "ConditionalUpper"]] = [
            scale * estimate, *limits]
    table["ConditionalStatus"] = "finite" if np.isfinite(estimate) else "one_sided"
    table["ZeroDecisionDiffers"] = [
        bool((r.Lower <= 0 <= r.Upper) != (r.ConditionalLower <= 0 <= r.ConditionalUpper))
        if pd.notna(r.Lower) and pd.notna(r.Upper) else None for r in table.itertuples()]
    return (f" Complete pairs: {len(pairs)}. Single ratings: {partial}. "
            "The conditional calculation uses exact binomial limits for discordant pairs on the requested scale. "
            "This calculation assumes independent works, local independence and equal retention under score exchange.")


def conditional_text(row):
    status = getattr(row, "ConditionalStatus", "")
    if not status:
        return ""
    if status == "withheld":
        return f"Conditional comparison withheld ({row.SelectionHold})."
    if status == "no_discordance":
        return (f"Conditional comparison unavailable without discordant pairs. "
                f"{row.CompletePairs} complete, {row.IncompletePairs} single.")
    estimate = brief_number(row.ConditionalEstimate) if status == "finite" else "no finite estimate"
    limits = interval_text(row.ConditionalLower, row.ConditionalUpper)
    caveat = " Exploratory only. Check selection and losses." if row.SelectionHold else ""
    if row.ZeroDecisionDiffers:
        caveat += " The intervals disagree on inclusion of zero."
    return (f"Conditional ({row.DiscordantPairs} discordant) = {estimate} logits · "
            f"{interval_percent(row.IntervalLevel)}% exact interval {limits} · "
            f"{row.CompletePairs} complete, {row.IncompletePairs} single.{caveat}")


def _check_location_targets(result, entry, table):
    """A held fixed-SD interval can still contain an arbitrary point value."""
    if (result["config"]["method"] != "MML" or entry["status"] != "computed"
            or "Estimate" not in table):
        return ""
    design = mml_support.Locations(result)
    if not design.reason:
        return ""
    affected = []
    for row in entry["record"]["table"]:
        if row["Kind"] == "contrast":
            weights = row["Weights"]
        else:
            weights = {row["Level"]: 1.}
            if row["Kind"] == "difference":
                weights[row["Reference"]] = -1.
        affected.append(not design.supports_contrast(row["Facet"], weights))
    if not any(affected):
        return ""
    mask = np.asarray(affected)
    table.loc[mask, ["Estimate", "SE", "Lower", "Upper"]] = np.nan
    table.loc[mask, "Interval"] = ""
    table.loc[mask, "Use"] = "Withheld"
    table.loc[mask, "CIEligible"] = False
    table.loc[mask, "Reason"] = design.reason
    if "Status" in table:
        table.loc[mask, "Status"] = "withheld"
    if "CIUse" in table:
        table.loc[mask, "CIUse"] = "withheld"
    return " " + mml_support.MESSAGES[design.reason]


def withhold_selected_intervals(table, hold):
    """Mask inference only on the reporting copy. Keep any stronger structural holds."""
    mask = table.CIEligible.copy()
    for column in ("SE", "Lower", "Upper", "WaldP", "HolmP"):
        if column in table:
            table.loc[mask, column] = np.nan
    for name, value in (("Use", "Withheld"), ("Reason", hold), ("Interval", ""),
                        ("CIEligible", False), ("CIUse", "withheld"),
                        ("CoverageQualified", False), ("Status", hold)):
        if name in table:
            table.loc[mask, name] = value
    return " Exploratory values only. Inference withheld pending review of assignment and retention."


def interval_table(analysis, entry, *, extended=False, display=False, common_gap=""):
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
                    note = interval_percent(entry["settings"]["level"]) + separator + detail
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
                pct = interval_percent(settings["level"])
                note = f"Requested level {pct}%. The fixed-SD MML interval check was unavailable."
            if explanation := _anchor_interval_hold(analysis, str(exc)):
                note = explanation + " " + note
    # Reapply to every path, including computed fixed-SD records from older
    # versions. Preserve structurally withheld contrasts and fixed values.
    if output_qualification.repeated_cells(analysis["result"]):
        release = table.CIEligible
        if release.any():
            table.loc[release, ["SE", "Lower", "Upper"]] = np.nan
            table.loc[release, "Interval"] = ""
            table.loc[release, "Use"] = "Withheld"
            table.loc[release, "Reason"] = output_qualification.REPEATED_CELLS
            if "Status" in table:
                table.loc[release, "Status"] = "unresolved_repeated_ratings"
            if "CIUse" in table:
                table.loc[release, "CIUse"] = "withheld"
            table.loc[release, "CIEligible"] = False
        note += " " + output_qualification.REPEATED_MESSAGE
    note += _check_location_targets(analysis["result"], entry, table)
    note += _paired_comparison(analysis, entry["settings"], table)
    note += contrast_intervals.assignment_support(
        analysis["result"], entry["settings"], table, analysis.get("fit_settings", {}).get("person_col"))
    hold = selection_rule(analysis.get("rating_selection"), False)
    if "SelectionHold" in table and len(table):
        hold = table.SelectionHold.iloc[0]
    if hold:
        note += withhold_selected_intervals(table, hold)
    note += pair_review.annotate(analysis, entry["settings"], table, hold)
    if entry["settings"].get("difference"):
        facet = entry["settings"]["facet"]
        positive = analysis["result"]["config"]["facet_signs"][facet] > 0
        direction = "higher" if positive else "lower"
        note += (f" A positive coefficient difference favors {direction} scores for the first level"
                 " when other model terms are held constant.")
    gap = ""
    if any(category_hold(r) for r in table.Reason.unique()):
        gap = common_gap or category_gap(analysis["result"])
        if gap:
            note += " " + gap
    if display:
        # Shorten only the private view. Public tables retain the reason codes.
        held = table.Use.eq("Withheld")
        if analysis.get("selection_review"):
            table["SelectionDiagnostic"] = table.Reason.isin(
                ["selection_unconfirmed", "score_selection", "fixed_quota"])
        if held.any():
            table.loc[held, "Reason"] = table.loc[held, "Reason"].map(
                lambda r: gap if gap and category_hold(r) else brief_hold(analysis, r))
    for item in interval_precision.notices(analysis["result"], entry, table):
        note += f" {item['target']}. " + interval_precision.warning(item, detail=True)
    return table, note


def brief_number(x):
    return f"{x:.3f}" if x == 0 or abs(x) >= .01 else f"{x:.3g}"


def brief_interval(row):
    lo, hi = brief_number(row.Lower), brief_number(row.Upper)
    return row.Interval if lo == hi else f"[{lo}, {hi}]"


def interval_percent(level):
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


def brief_hold(analysis, reason, *, fallback='See tables("intervals") for the reason.'):
    if reason in ("selection_unconfirmed", "score_selection", "fixed_quota", "selection_conflict"):
        return "Review second-rating selection and losses."
    if reason in mml_support.MESSAGES:
        return mml_support.MESSAGES[reason]
    if explanation := _anchor_interval_hold(analysis, reason):
        return explanation
    if reason == output_qualification.REPEATED_CELLS:
        return output_qualification.REPEATED_MESSAGE
    if reason == output_qualification.MML_DISCONNECTED_HOLD_REASON:
        return "No observed ratings link the groups."
    if reason and ("covariance_change" in reason or "quadrature_score_shift" in reason):
        return "The estimate or its uncertainty changed with numerical precision."
    if reason and ("optimizer" in reason or "scaled_gradient" in reason or "stationarity" in reason):
        return "The fit did not pass the convergence check."
    if reason == "repeated_cells":
        return "Repeated rating keys. Check the assignment register and attempt IDs."
    if reason == "allocation_review":
        return "Check the allocation record before assuming a common population."
    if reason == "within_work_dependence":
        return "Gap signs cluster within works. Check independent ID units."
    if reason == "identical_profiles":
        return "Identical score profiles. Check the source before reporting."
    if reason and ("_" not in reason and len(reason) < 100):
        return reason
    return fallback


def interval_overview(analysis, frames=None):
    """Summarize the requested targets using the same current checks as tables()."""
    entries = contrast_intervals.entries(analysis)
    if not entries:
        return []
    if frames is None:
        frames = (interval_table(analysis, entry)[0] for entry in entries)
    labels = {"Withheld": "withheld", "Approximate": "exploratory", "Fixed": "fixed"}
    counts = dict.fromkeys(labels, 0)
    reasons, cautions, details = set(), set(), []
    comparisons = []
    for entry, table in zip(entries, frames, strict=True):
        settings = entry["settings"]
        facet = settings["facet"]
        requested = contrast_intervals.requested_rows(settings, table)
        if len(entries) == 1 and len(requested) == 1:
            row = requested.iloc[0]
            target = row.Target
            if target:
                details.append(("IntervalTarget", f"{facet} · {target}"))
            if row.get("Review"):
                details.append(("PairEvidence", row.Evidence))
            if row.get("PersonOverlap"):
                details.append(("PersonOverlap", row.PersonOverlap))
            if row.Use == "Withheld":
                point = "retained" if pd.notna(row.get("Estimate")) else "withheld"
                details.append(("IntervalPointEstimate", point))
        for row in requested.itertuples():
            if companion := conditional_text(row):
                comparisons.append(f"{facet} · {row.Target} · {companion}")
            counts[row.Use] += 1
            if row.Use == "Withheld":
                reasons.add(row.Reason)
            for warning in contrast_intervals.assignment_warnings(row):
                cautions.add(contrast_intervals.ASSIGNMENT_WARNINGS[warning])
        for item in interval_precision.notices(analysis["result"], entry, requested):
            cautions.add(interval_precision.warning(item))
    description = ", ".join(f"{count} {labels[key]}" for key, count in counts.items() if count)
    if comparisons:
        details.append(("ConditionalComparison", " / ".join(comparisons)))
        cautions.add("Two-rating JMLE can exaggerate differences. Conditional comparisons assume "
                     "independent works, local independence and equal retention under score exchange.")
    rows = [("RequestedIntervals", description), *details]
    if reasons:
        reason = (brief_hold(analysis, next(iter(reasons))) if len(reasons) == 1
                  else 'Multiple reasons. See tables("intervals").')
        rows.append(("IntervalHoldReason", reason))
    if cautions:
        warning = " ".join(sorted(cautions))
        if sum(counts.values()) > 1:
            warning = warning.replace("This comparison", "At least one comparison")
        rows.append(("IntervalCaution", warning))
    return rows


def contrast_label(analysis, settings, name):
    """Disambiguate repeated names without changing table or precision-notice keys."""
    terms = settings.get("contrasts", {}).get(name)
    if not terms:
        return name
    for entry in contrast_intervals.entries(analysis):
        other = entry["settings"]
        if other["facet"] != settings["facet"]:
            continue
        weights = other.get("contrasts", {}).get(name)
        if weights and weights != terms:
            if len(terms) == 2 and set(terms.values()) == {-1., 1.} and all(" − " not in k for k in terms):
                detail = " − ".join(sorted(terms, key=terms.get, reverse=True))
            else:
                detail = ", ".join(f"{k}={v}" for k, v in terms.items())
            return f"{name} ({detail})"
    return name


def contrast_summary(analysis, *, common_gap=""):
    """Show explicitly requested comparisons without listing every fitted level."""
    lines = []
    count = held = sensitive = 0
    assignment_warnings = set()
    for entry in contrast_intervals.entries(analysis):
        settings = entry["settings"]
        if not (settings.get("difference") or settings.get("contrasts")):
            continue
        facet = settings["facet"]
        if (count < 3 and settings.get("difference")
                and len(analysis["result"]["config"]["facet_levels"][facet]) == 2):
            lines.append(f"This fit includes only the requested {facet} pair. Check the intended roster.")
        table, _ = interval_table(analysis, entry, display=True, common_gap=common_gap)
        scale = "severity" if "contrasts" in settings else "coefficient"
        prefix = f'{settings["facet"]} {scale}'
        requested = contrast_intervals.requested_rows(settings, table)
        notices = {item["target"]: item for item in interval_precision.notices(
            analysis["result"], entry, requested)}
        for row in requested.itertuples():
            assignment_warnings.update(contrast_intervals.assignment_warnings(row))
            count += 1
            if count > 3:
                held += int(row.Use == "Withheld")
                sensitive += int(row.Target in notices)
                continue
            label = f"{prefix} · {contrast_label(analysis, settings, row.Target)}"
            if getattr(row, "Evidence", ""):
                lines.append(row.Evidence)
                if hasattr(row, "MedianScoreGap"):
                    bounds = (f" [{row.MedianLower:g}, {row.MedianUpper:g}]" if hasattr(row, "MedianLower")
                              else " (too few matched IDs for bounds)")
                    first, second = settings["difference"]
                    observed = (f"{first} scored higher" if row.MedianScoreGap > 0 else
                                f"{second} scored higher" if row.MedianScoreGap < 0 else "No median gap")
                    lines.append(f"{observed} on matched work. Median paired score gap per ID, first minus second: "
                                 f"{row.MedianScoreGap:g}{bounds} points. Check independent sampling of IDs.")
                    if row.CIEligible and row.MedianScoreGap * row.Estimate * analysis["result"]["config"]["facet_signs"][facet] < 0:
                        lines.append("Observed and model directions differ. Check the matched subset, tasks and weighting before reporting.")
            if companion := conditional_text(row):
                lines.append(f"{label} · {companion}")
                lines.append("Assumes independent works and ratings given ability, with equal retention under "
                             "score exchange. Two-rating JMLE can exaggerate differences.")
                label += " · JMLE"
            if row.CIEligible:
                bounds = brief_interval(row)
                pct = interval_percent(row.IntervalLevel)
                lines.append(f"{label} = {brief_number(row.Estimate)} logits · {pct}% interval {bounds}")
                if getattr(row, "PersonOverlap", ""):
                    lines.append(row.PersonOverlap)
                if settings.get("difference"):
                    if not any(contrast_intervals.assignment_warnings(row)) and row.Estimate != 0:
                        sign = analysis["result"]["config"]["facet_signs"][settings["facet"]]
                        direction = "higher" if row.Estimate * sign > 0 else "lower"
                        lines.append(f"At otherwise equal settings, the point estimate predicts {direction} "
                                     f"ratings for the first level. SE {brief_number(row.SE)} logits.")
                    elif any(contrast_intervals.assignment_warnings(row)):
                        sign = analysis["result"]["config"]["facet_signs"][settings["facet"]]
                        direction = "higher" if sign > 0 else "lower"
                        lines.append(f"Sign convention: positive values mean {direction} predicted scores "
                                     "for the first level.")
                if row.Target in notices:
                    lines.append(interval_precision.warning(notices[row.Target]))
            elif row.Use == "Fixed":
                lines.append(f"{label} = {brief_number(row.Estimate)} logits · Fixed by constraints")
            else:
                detail = "" if common_gap and row.Reason == common_gap else " " + row.Reason
                if "Estimate" in table and pd.isna(row.Estimate):
                    detail = " The point estimate is also withheld." + detail
                pct = interval_percent(row.IntervalLevel)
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
