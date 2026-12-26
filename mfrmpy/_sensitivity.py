"""Compare a single measurement target across user-declared assumptions."""
from collections.abc import Mapping, Sequence
import hashlib
import json
from numbers import Real

import numpy as np
import pandas as pd

from ._group_scale import GroupScale
from ._rater_model import RaterModel, _fixed_scale, _pair


def _saved_results(saved, names):
    if saved is None:
        return {}
    required = {"scenario", "comparison_id", "mean", "low95", "high95", "width95"}
    if (not isinstance(saved, pd.DataFrame) or not saved.columns.is_unique
            or not required <= set(saved.columns) or saved.scenario.duplicated().any()
            or not set(saved.scenario) <= names):
        raise ValueError("Supply saved summary rows for the requested scenarios and a single target")
    return saved.set_index("scenario").to_dict(orient="index")


def _restore(record, identity, *, ratio=False):
    if record["comparison_id"] != identity:
        message = "Saved result has a different scenario, design or comparison target"
        if ratio:
            message += ". Recompute variance ratio quantiles from the original draws."
        raise ValueError(message)
    center = "median" if ratio else "mean"
    if ratio and not pd.isna(record["mean"]):
        raise ValueError("A saved variance ratio mean is undefined. Recompute quantiles from the original draws.")
    values = {k: record.get(k, np.nan) for k in (center, "low95", "high95", "width95")}
    if all(pd.isna(v) for v in values.values()):
        return {}
    if any(not isinstance(v, Real) or isinstance(v, bool) or not np.isfinite(v) for v in values.values()):
        raise ValueError("Saved posterior summary requires a finite center, limits and width")
    lo, hi = values["low95"], values["high95"]
    if hi < lo or values["width95"] < 0 or not np.isclose(values["width95"], hi-lo, rtol=1e-10, atol=1e-12):
        raise ValueError("Saved posterior limits and width disagree")
    if ratio:
        if not 0 < lo <= values["median"] <= hi:
            raise ValueError("Invalid saved variance ratio quantiles")
        values.update(log_median=float(np.log(values["median"])), mean_status="undefined_inverse_second_moment")
    return dict(**values, posterior_source=record.get("posterior_source", "saved summary"))


def compare_assumptions(ratings: pd.DataFrame, scenarios: Mapping[str, RaterModel | GroupScale], *, target: str,
                        difference: Sequence[str] | None = None, group_difference: Sequence[str] | None = None,
                        baseline: str | None = None, traces: Mapping | None = None,
                        saved: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Summarize the same target on the same observations; no sampling is performed.

    Name bound RaterModel or GroupScale scenarios. Targets are severity_difference,
    population_mean_difference and variance_ratio. Differences use subtraction order
    (the variance ratio uses numerator, denominator). A trace or a previous summary
    row can supply the estimates for each scenario. Rows without either retain the audit.
    The ratings table in the result indexes the supplied frame by position.
    """
    if (not isinstance(ratings, pd.DataFrame) or not isinstance(scenarios, Mapping) or not scenarios
            or not all(isinstance(k, str) and k.strip() for k in scenarios)):
        raise ValueError("Supply a ratings DataFrame and named model scenarios")
    if target not in {"severity_difference", "population_mean_difference", "variance_ratio"}:
        raise ValueError("Choose severity_difference, population_mean_difference or variance_ratio")
    groups = None if group_difference is None else _pair(group_difference, "group")
    raters = None if difference is None else _pair(difference, "rater")
    if (target == "severity_difference") != (raters is not None) or (raters is None and groups is None):
        raise ValueError("Specify the rater pair for severity and the group pair for population comparisons")
    baseline = next(iter(scenarios)) if baseline is None else baseline
    traces = {} if traces is None else traces
    if baseline not in scenarios or not isinstance(traces, Mapping) or not set(traces) <= set(scenarios):
        raise ValueError("Baseline and trace names must match named scenarios")
    records = _saved_results(saved, set(scenarios))
    if set(traces) & records.keys():
        raise ValueError("Supply either a trace or a saved row for each scenario")
    ratio = target == "variance_ratio"
    rows, evidence = [], []
    common_axis = None
    for name, spec in scenarios.items():
        if not isinstance(spec, (RaterModel, GroupScale)):
            raise TypeError("Scenarios must be bound RaterModel or GroupScale objects")
        grouped = isinstance(spec, GroupScale)
        m = spec._model if grouped else spec
        positions = m._match_rows(ratings)
        axis = (m._roles, m.scores)
        if raters is None:
            if not grouped:
                raise ValueError("Population targets require a GroupScale for each scenario")
            # Locations and variances must refer to the same trait, units and Q metric.
            dim = spec._dimension
            step = len(m.scores) - 1
            weights = m._matrix[::step, :len(m.unit_levels[dim])].sum(axis=1)
            loadings = np.asarray(weights).ravel()[np.argsort(positions)]
            axis += (dim, tuple(m._unit_columns[dim]), loadings.tobytes())
        if common_axis is not None and axis != common_axis:
            raise ValueError("Scenarios must have matching rating roles, score labels and target measurement units")
        common_axis = axis
        contrast = m.contrast(raters, group_difference=groups) if raters else None
        trace = traces.get(name)
        if grouped:
            if groups is None or groups[1] != spec.groups[0]:
                raise ValueError("The second group must be the GroupScale reference for every scenario")
            label = "relative_severity_difference" if raters else target
            report = spec.report(groups[0], difference=raters, trace=trace).set_index("target").loc[label].to_dict()
        else:
            report = contrast.report(trace)
            report["support"] = report["location_support"]
        key = [name, target, groups, raters, m._roles, m._unit_columns, m._source_columns, spec._id.tolist()]
        if ratio:
            key.append("log_ratio_quantiles_v1")
        scale_spec = report.get("scale_spec", "unit")
        if not grouped:
            if name in records:
                scale_spec = records[name].get("scale_spec", "legacy")
                if not isinstance(scale_spec, str):
                    raise ValueError("Invalid saved scale specification")
                if not _fixed_scale(scale_spec) and (scale_spec != "design_only"
                                                     or not pd.isna(records[name]["mean"])):
                    report["support"] = "scale_unverified"
            if scale_spec not in {"legacy", "design_only"}:
                key.append(scale_spec)
        digest = hashlib.sha256(json.dumps(key, sort_keys=True, ensure_ascii=False).encode())
        digest.update(m._event_keys.astype("<u8", copy=False).tobytes())
        identity = digest.hexdigest()
        if name in records:
            report.update(_restore(records[name], identity, ratio=ratio))
        matches = None
        if contrast is not None:
            matches = np.isin(m.row_position, contrast.direct_rows())
        source = report.get("posterior_source", "trace" if trace is not None else None)
        evidence.append(pd.DataFrame(dict(scenario=name, row_position=positions,
                                          direct_match=pd.NA if matches is None else matches)))
        rows.append(dict(scenario=name, target=target, difference=raters, group_difference=groups,
                         baseline=baseline, n_ratings=len(positions), support=report["support"],
                         invariant_raters=spec.invariant_raters if grouped else None,
                         finite_unit_mean_estimable=report.get("finite_unit_mean_estimable", pd.NA),
                         n_direct_ratings=pd.NA if matches is None else int(matches.sum()),
                         mean=report.get("mean", np.nan), low95=report.get("low95", np.nan),
                         high95=report.get("high95", np.nan), width95=report.get("width95", np.nan),
                         comparison_id=identity, posterior_source=source))
        if ratio:
            rows[-1].update(median=report.get("median", np.nan), log_median=report.get("log_median", np.nan),
                            mean_status="undefined_inverse_second_moment")
        elif target == "population_mean_difference":
            rows[-1].update(location_support=report["location_support"],
                            marginal_support=report["marginal_support"], global_order_verified=False)
        elif raters:
            rows[-1].update(scale_spec=scale_spec, fixed_scale_support=report.get("fixed_scale_support", report["support"]))
    summary = pd.DataFrame(rows).astype({"n_direct_ratings": "Int64", "finite_unit_mean_estimable": "boolean"})
    base = summary.loc[summary.scenario.eq(baseline)].iloc[0]
    summary["mean_change"] = summary["mean"] - base["mean"]
    if ratio:
        summary["median_change"] = summary["median"] - base["median"]
        summary["log_median_change"] = summary["log_median"] - base["log_median"]
    summary["support_changed"] = summary.support.ne(base.support)
    refs = pd.concat(evidence, ignore_index=True).astype({"direct_match": "boolean"})
    return {"summary": summary, "ratings": refs}
