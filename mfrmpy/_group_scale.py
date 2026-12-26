"""Location linking and group distributions for a fixed-loading ordinal model."""
import hashlib
import json
from functools import cached_property

import numpy as np
import pandas as pd
from scipy import sparse

from ._core.design_rank import RowSpace


def posterior_prefix(trace, name, identity):
    constants = trace.constant_data if "constant_data" in trace else {}
    keys = [k for k in constants if k.split("::")[-1] == name
            and np.array_equal(constants[k].values, identity)]
    if len(keys) != 1:
        raise ValueError("Posterior was not produced with this observed rating design and scale specification")
    return keys[0].removesuffix(name)


def posterior_summary(draws):
    if set(draws.dims) != {"chain", "draw"} or not np.isfinite(draws.values).all():
        raise ValueError("Expected finite posterior draws on chain and draw axes")
    low, high = np.quantile(draws.values, [.025, .975])
    return dict(mean=float(draws.mean()), low95=float(low), high95=float(high), width95=float(high-low))


def variance_ratio_summary(other, baseline):
    """The half-normal prior leaves positive posterior density at reference SD zero."""
    for sd in (other, baseline):
        if (set(sd.dims) != {"chain", "draw"} or not sd.size
                or not np.isfinite(sd.values).all() or not (sd.values > 0).all()):
            raise ValueError("Variance ratios require finite positive population SD draws")
    logs = 2 * (np.log(other) - np.log(baseline))
    quantiles = np.quantile(logs.values, [.025, .5, .975])
    with np.errstate(over="ignore", under="ignore"):
        low, median, high = np.exp(quantiles)
    if not np.isfinite(high) or low <= 0:
        raise ValueError("Variance ratio quantiles are outside floating-point range")
    return dict(mean=np.nan, median=float(median), log_median=float(quantiles[1]),
                low95=float(low), high95=float(high), width95=float(high-low),
                mean_status="undefined_inverse_second_moment")


def _membership(index, n):
    return sparse.csr_matrix((np.ones(len(index)), (np.arange(len(index)), index)), shape=(len(index), n))


def _location_space(matrix, n_units):
    matrix = matrix.tocsr(copy=True)
    scale = abs(matrix).max(axis=0).toarray().ravel()
    scale[scale == 0] = 1
    matrix.data /= scale[matrix.indices]
    return RowSpace(matrix, n_units), scale


def _support(space, target):
    basis, scale = space
    weights = target.astype(np.longdouble) / scale
    return basis.contains(np.asarray(weights / max(abs(weights)), dtype=float))


class GroupScale:
    """One-trait normal populations on a common fixed-logit unit, reference mean zero."""

    def __init__(self, model, reference, invariant_raters):
        if model.group is None or len(model._dimensions) != 1:
            raise ValueError("group_scale needs a group column and exactly one Q dimension")
        self._model = model
        groups = sorted({g for g, _ in model.raters})
        if len(groups) < 2 or reference not in groups:
            raise ValueError("Specify an observed reference and at least two groups")
        self.groups = (reference, *(g for g in groups if g != reference))
        if isinstance(invariant_raters, str):
            raise ValueError("Supply invariant_raters as a sequence of rater labels")
        anchors = tuple(invariant_raters)
        if (not all(isinstance(r, str) for r in anchors) or len(anchors) != len(set(anchors))
                or any(sum(r == cell[1] for cell in model.raters) < 2 for r in anchors)):
            raise ValueError("Each distinct invariant rater must be observed in at least two groups")
        self.invariant_raters = tuple(sorted(anchors))
        # The same free severity is used in each observed cell of an invariant rater.
        keys = [r if r in anchors else (g, r) for g, r in model.raters]
        levels = {key: i for i, key in enumerate(dict.fromkeys(keys))}
        self._severity_index = np.array([levels[key] for key in keys])
        self._dimension, = model._dimensions
        cells = np.array([self.groups.index(g) for g, _ in model.raters])
        obs_groups = cells[model._rater_index]
        # A shared role axis can include people who only rate. Fit the group
        # hierarchy and audit finite-unit means over observed trait units.
        self._observed_units, unit_index = np.unique(model._first_unit_index, return_inverse=True)
        self._unit_group = np.empty(len(self._observed_units), dtype=int)
        self._unit_group[unit_index] = obs_groups
        if np.any(self._unit_group[unit_index] != obs_groups):
            raise ValueError("Every trait unit must be observed in exactly one group; use nested IDs if needed")
        self._n_severity = len(levels)

    @cached_property
    def _id(self):
        h = hashlib.sha256(self._model._id.tobytes())
        h.update(json.dumps([self.groups, self.invariant_raters, self._unit_group.tolist()]).encode())
        return np.frombuffer(h.digest(), dtype=np.uint8).astype("int32")

    @cached_property
    def _spaces(self):
        # Leave every group origin free in the audit. Fixing the reference for
        # sampling should not itself count as evidence for a link.
        m = self._model
        n = len(m.unit_levels[self._dimension])
        matrix = m._location_matrix()
        rater_start = matrix.shape[1] - len(m.raters)
        # Pool exactly the same cells used by the PyMC severity vector.
        severity = matrix[:, rater_start:] @ _membership(self._severity_index, self._n_severity)
        nuisance = sparse.hstack([matrix[:, n:rater_start], severity], format="csr")
        trait = matrix[:, self._observed_units]
        location = trait @ _membership(self._unit_group, len(self.groups))
        return (_location_space(sparse.hstack([trait, nuisance], format="csr"), len(self._observed_units)),
                _location_space(sparse.hstack([location, nuisance], format="csr"), len(self.groups)))

    def pymc_model(self, *, model=None):
        """Build the normal group hierarchy; all group SDs are estimated on the fixed Q scale."""
        import pymc as pm
        import pytensor.tensor as pt

        m = self._model
        with (pm.Model() if model is None else model) as graph:
            graph.add_coord("population_group", self.groups)
            graph.add_coord("nonreference_group", self.groups[1:])
            mu_free = pm.Normal("free_population_mean", 0., 2., dims="nonreference_group")
            mu = pm.Deterministic("population_mean", pt.concatenate([pt.zeros(1), mu_free]),
                                  dims="population_group")
            sd = pm.HalfNormal("population_sd", 1.5, dims="population_group")
            z = pm.Normal("unit_z", 0., 1., shape=len(self._unit_group))
            ability = mu[self._unit_group] + sd[self._unit_group] * z
            n = len(m.unit_levels[self._dimension])
            if len(self._observed_units) != n:
                ability = pt.set_subtensor(pt.zeros(n, dtype=ability.dtype)[self._observed_units], ability)
            rater = pm.Normal("severity_parameter", 0., 1., shape=self._n_severity)
            m.pymc_model(model=graph, effects={self._dimension: ability}, severity=rater[self._severity_index])
            pm.Data("group_scale_id", self._id)
        return graph

    def report(self, group: str, *, difference=None, trace=None) -> pd.DataFrame:
        """Group minus reference. Audit location shifts, finite-unit means and optional rater DFF.

        The location check holds standardized deviations and group SDs fixed.
        It does not test distribution shape, variance identification or anchor validity.
        Variance ratios use quantiles on the log scale. Their mean is undefined.
        """
        if group not in self.groups[1:]:
            raise ValueError("Choose an observed nonreference group")
        m = self._model
        ref = self.groups[0]
        g = self.groups.index(group)
        units, locations = self._spaces
        group_weights = np.zeros(locations[0].shape[1])
        group_weights[[g, 0]] = [1, -1]
        unit_weights = np.zeros(units[0].shape[1])
        for index, sign in [(g, 1), (0, -1)]:
            mask = self._unit_group == index
            unit_weights[np.flatnonzero(mask)] = sign / mask.sum()
        linked = _support(locations, group_weights)
        finite = _support(units, unit_weights)
        statuses = {True: "linked", False: "unlinked", None: "not_evaluated"}
        rows = [dict(target="population_mean_difference", support=statuses[linked],
                     finite_unit_mean_estimable=finite)]
        for label in ("reference_sd", "group_sd", "variance_ratio"):
            rows.append(dict(target=label, support="distribution_parameter"))
        contrast = None
        if difference is not None:
            contrast = m.contrast(difference, group_difference=(group, ref))
            target = np.zeros(units[0].shape[1])
            indices = self._severity_index[contrast._cells] + len(target) - self._n_severity
            np.add.at(target, indices, contrast._signs)
            support = {True: "observed", False: "assumption_dependent", None: "not_evaluated"}
            status = support[_support(units, target)] if target.any() else "fixed_by_invariance"
            rows.append(dict(target="relative_severity_difference", difference=contrast.difference, support=status))
        if trace is not None:
            prefix = posterior_prefix(trace, "group_scale_id", self._id)
            mu = trace.posterior[prefix + "population_mean"]
            sd = trace.posterior[prefix + "population_sd"]
            baseline = sd.sel(population_group=ref, drop=True)
            other = sd.sel(population_group=group, drop=True)
            draws = [mu.sel(population_group=group, drop=True)-mu.sel(population_group=ref, drop=True),
                     baseline, other, None]
            if contrast is not None:
                draw = contrast._posterior_draws(trace, prefix) if target.any() else 0. * other
                draws.append(draw)
            for row, sample in zip(rows, draws, strict=True):
                row.update(variance_ratio_summary(other, baseline) if sample is None else posterior_summary(sample))
        return pd.DataFrame(rows).assign(group=group, reference=ref, n_ratings=len(m.y),
                                         invariant_raters=[self.invariant_raters] * len(rows))
