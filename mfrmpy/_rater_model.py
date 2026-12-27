"""Observed ordinal likelihood and allocation-based severity contrasts."""
import hashlib
import json
import re
from collections.abc import Sequence
from functools import cached_property

import numpy as np
import pandas as pd
from scipy import sparse

from ._core.design_rank import RowSpace
from ._group_scale import GroupScale, posterior_prefix, posterior_summary


def _axis(events, columns):
    if len(columns) == 1:
        col = columns[0]
        return events["index"][col], events["levels"][col]
    labels = pd.MultiIndex.from_arrays([
        np.asarray(events["levels"][col])[events["index"][col]] for col in columns
    ])
    codes, levels = pd.factorize(labels, sort=False)
    return codes, tuple(levels.tolist())


def _observed_score_codes(values, scores):
    codes = pd.Index(scores).get_indexer(values)
    # True and 1 (also False and 0) compare equal during pandas deduplication.
    if (codes < 0).any() or any(isinstance(v, (bool, np.bool_)) for v in values):
        raise ValueError(f"Observed scores must be declared category labels {scores}")
    return codes


def _pair(values, name):
    if isinstance(values, str) or values is None:
        raise ValueError(f"Specify two distinct {name} labels in subtraction order")
    labels = tuple(values)
    if (len(labels) != 2 or not all(isinstance(x, str) and x.strip() for x in labels)
            or labels[0] == labels[1]):
        raise ValueError(f"Specify two distinct {name} labels in subtraction order")
    return labels


class _RaterAllocation:
    """Adjacent-category design shared by planned and observed ratings."""

    def __init__(self, events, unit_columns, group, rater, fixed_values, free):
        e = events
        self.row_position = e["row_position"]
        self.scores = e["scores"]
        self.group = group
        self._rater_index, self.raters = _axis(e, [group, rater] if group is not None else [rater])
        self._severity_signs = (1, -1) if group is None else (1, -1, -1, 1)
        self.unit_levels = {}
        self._dimensions = e["dimensions"]
        profiles = e["profile"]
        steps = len(self.scores) - 1
        n = len(profiles)
        rows = np.arange(n * steps)
        blocks = []
        # Each design row is one adjacent-category log odds for one rating.
        for d, name in enumerate(self._dimensions):
            codes, labels = _axis(e, unit_columns[name])
            self.unit_levels[name] = labels
            if d == 0:
                self._first_unit_index = codes
            values = np.diff(e["B"][:, :, d], axis=1)[profiles].ravel()
            blocks.append(sparse.csr_matrix((values, (rows, np.repeat(codes, steps))),
                                            shape=(len(rows), len(labels))))
        self.free_parameters = tuple(p for p, active in zip(e["parameters"], free) if active)
        a = np.diff(e["A"], axis=1)
        self._offset = (a @ fixed_values)[profiles].ravel()
        profile_steps = (profiles[:, None] * steps + np.arange(steps)).ravel()
        free_a = sparse.csr_matrix(a[:, :, free].reshape(len(a) * steps, free.sum()))
        blocks.append(free_a[profile_steps])
        blocks.append(sparse.csr_matrix((-np.ones(len(rows)), (rows, np.repeat(self._rater_index, steps))),
                                        shape=(len(rows), len(self.raters))))
        self._matrix = sparse.hstack(blocks, format="csr")
        self._matrix.eliminate_zeros()
        self._matrix.sort_indices()
        if not np.isfinite(self._matrix.data).all() or not np.isfinite(self._offset).all():
            raise ValueError("Rescale Q, A or the fixed coefficients to finite adjacent log odds")
        self._item = e["profiles"].iloc[profiles, 0].to_numpy()
        self._unit_columns = unit_columns
        self._source_columns = sorted(set(e["profiles"].columns) | set(e["index"]))

    def _location_matrix(self, positions=None):
        """Use the same Q loading at every step for structural rank only."""
        matrix = self._matrix
        steps = len(self.scores) - 1
        if positions is not None:
            matrix = matrix[(positions[:, None] * steps + np.arange(steps)).ravel()]
        if steps == 1:
            return matrix
        # The first increment is Q exactly. Later differences of k*Q can
        # drift by roundoff. Preserve the likelihood matrix and trace ID.
        width = matrix.shape[1] - len(self.raters) - len(self.free_parameters)
        first = np.repeat(np.arange(0, matrix.shape[0], steps), steps)
        return sparse.hstack([matrix[first, :width], matrix[:, width:]], format="csr")

    def _row_space(self, positions=None):
        matrix = self._location_matrix(positions)
        scale = np.asarray(abs(matrix).max(axis=0).toarray()).ravel()
        scale[scale == 0] = 1
        matrix = matrix.copy()
        matrix.data /= scale[matrix.indices]
        # Severity columns have unit weight, so the signed contrast is unchanged.
        return RowSpace(matrix, len(self.unit_levels[self._dimensions[0]]))

    @cached_property
    def _space(self):
        return self._row_space()

    @cached_property
    def _participating_cells(self):
        return {self.raters[i]: i for i in np.unique(self._rater_index)}

    def _cells_for(self, raters, groups):
        labels = raters if groups is None else [(g, r) for g in groups for r in raters]
        if all(label in self._participating_cells for label in labels):
            return [self._participating_cells[label] for label in labels]
        return None

    def _severity_weights(self, cells):
        weights = np.zeros(self._matrix.shape[1])
        weights[self._matrix.shape[1] - len(self.raters) + np.asarray(cells)] = self._severity_signs
        return weights

    def _matching_patterns(self, positions):
        """Ratings with the same item and nuisance terms can be compared directly."""
        steps = len(self.scores) - 1
        nuisance = self._matrix[:, :-len(self.raters)].tocsr()
        for i in positions:
            rows = slice(i * steps, (i + 1) * steps)
            block = nuisance[rows]
            yield (self._item[i], block.indptr.tobytes(), block.indices.tobytes(),
                   block.data.tobytes(), self._offset[rows].tobytes())


def _scale_spec(log_scale, size):
    # A symbolic expression may depend on free or mutable quantities. Do not
    # infer its constraints from one numerical evaluation of the graph.
    if log_scale is None:
        return "unit"
    if isinstance(log_scale, (list, tuple)) and not all(np.isscalar(v) for v in log_scale):
        return "external"
    if isinstance(log_scale, (list, tuple, np.ndarray)) and np.asarray(log_scale).dtype.kind in "iuf":
        fixed = np.asarray(log_scale, dtype="<f8")
        if fixed.shape != (size,) or not np.isfinite(fixed).all():
            raise ValueError("Supply one finite log scale per rater cell")
        with np.errstate(over="ignore", under="ignore"):
            scale = np.exp(fixed)
        if not np.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("Rater scales must be finite and positive")
        if not fixed.any():
            return "unit"
        kind = "common-" if np.all(fixed == fixed[0]) else "fixed-"
        return kind + hashlib.sha256(fixed.tobytes()).hexdigest()
    return "external"


def _fixed_scale(spec):
    return spec == "unit" or re.fullmatch("(?:fixed|common)-[0-9a-f]{64}", spec) is not None


class RaterModel(_RaterAllocation):
    """Bound Q/A model. Levels follow the order exposed by unit_levels and raters."""

    def __init__(self, events, unit_columns, group, rater, fixed_values, free, *, data, person, score):
        super().__init__(events, unit_columns, group, rater, fixed_values, free)
        self.y = events["y"]
        self._cell_labels = [json.dumps(c, ensure_ascii=False) if group is not None else c for c in self.raters]
        self._roles = (person, events["profiles"].columns[0], rater, group, score)
        self._event_keys = self._observation_keys(data.iloc[self.row_position], self.y)

    def _observation_keys(self, rows, categories):
        # Include every ID used by this model, even for a dimension inactive on a row.
        ids = pd.DataFrame(index=rows.index)
        for col in self._source_columns:
            raw = rows[col]
            labels = raw.astype("string")
            # CSV readers can silently turn a text ID into a number.
            tagged = "text:" + labels
            if pd.api.types.infer_dtype(raw.to_numpy(), skipna=False) != "string":
                tagged = tagged.where(raw.map(lambda value: isinstance(value, str)), "value:" + labels)
            ids[col] = tagged
        ids[self._roles[-1]] = categories
        return pd.util.hash_pandas_object(ids, index=False).to_numpy()

    def _match_rows(self, data):
        """Map fitted events to positions in a common source, retaining multiplicity."""
        score = self._roles[-1]
        if not data.columns.is_unique or not {*self._source_columns, score} <= set(data.columns):
            raise ValueError("Supply the original rating, profile and ID columns for each scenario")
        positions = np.flatnonzero(data[score].notna().to_numpy())
        rows = data.iloc[positions]
        categories = _observed_score_codes(rows[score], self.scores)
        keys = self._observation_keys(rows, categories)
        original = np.argsort(self._event_keys, kind="stable")
        supplied = np.argsort(keys, kind="stable")
        if not np.array_equal(self._event_keys[original], keys[supplied]):
            raise ValueError("Scenarios must use the same observed ratings, including IDs, scores and repeats")
        matched = np.empty_like(positions)
        matched[original] = positions[supplied]
        return matched

    @cached_property
    def _id(self):
        # Bind saved draws to the same measurements, scores and coefficient axes.
        metadata = [self.scores, self.group, self._dimensions, self.unit_levels, self.free_parameters,
                    self.raters, self._matrix.shape, self._item.tolist()]
        h = hashlib.sha256(json.dumps(metadata, ensure_ascii=False).encode())
        for array, dtype in [(self._matrix.indptr, "<i8"), (self._matrix.indices, "<i8"),
                             (self._matrix.data, "<f8"), (self._offset, "<f8"), (self.y, "<i8")]:
            h.update(np.asarray(array, dtype=dtype).tobytes())
        return np.frombuffer(h.digest(), dtype=np.uint8).astype("int32")

    def contrast(self, difference: Sequence[str], *, group_difference: Sequence[str] | None = None) -> "SeverityContrast":
        """Define first minus second severity, optionally differenced across two groups."""
        raters = _pair(difference, "rater")
        if self.group is None:
            if group_difference is not None:
                raise ValueError("A group difference requires a group column")
            groups = None
        else:
            groups = _pair(group_difference, "group")
        cells = self._cells_for(raters, groups)
        if cells is None:
            raise ValueError(f"The contrast needs observed ratings for raters {raters} in the requested groups {groups}")
        return SeverityContrast(self, raters, groups, cells)

    def group_scale(self, *, reference: str, invariant_raters: Sequence[str] = (),
                    origin: str = "auto") -> GroupScale:
        """Compare groups on a fixed Q scale. Auto chooses free or centered means.

        Use origin="reference" only to impose a zero mean or replay the
        earlier prior. This can change the response law on anchored scales.
        """
        return GroupScale(self, reference, invariant_raters, origin)

    def pymc_logits(self, *, effects, severity, coefficients=None, log_scale=None):
        """Build category logits with PyTensor vectors on the documented axes."""
        import pytensor
        import pytensor.sparse as ps
        import pytensor.tensor as pt

        if set(effects) != set(self._dimensions):
            raise ValueError(f"Supply effect vectors for {self._dimensions}")
        parts = [pt.specify_shape(effects[d], (len(self.unit_levels[d]),)) for d in self._dimensions]
        if self.free_parameters:
            if coefficients is None:
                raise ValueError(f"Supply coefficients in order {self.free_parameters}")
            parts.append(pt.specify_shape(coefficients, (len(self.free_parameters),)))
        elif coefficients is not None:
            raise ValueError("All A coefficients are fixed")
        parts.append(pt.specify_shape(severity, (len(self.raters),)))
        vector = pt.concatenate(parts).astype("float64")
        eta = ps.structured_dot(pytensor.shared(self._matrix), vector[:, None])[:, 0] + self._offset
        adjacent = eta.reshape((len(self.y), len(self.scores) - 1))
        if log_scale is not None:
            scale = pt.specify_shape(log_scale, (len(self.raters),))
            adjacent = adjacent / pt.exp(scale[self._rater_index, None])
        return pt.concatenate([pt.zeros_like(adjacent[:, :1]), pt.cumsum(adjacent, axis=1)], axis=1)

    def pymc_model(self, *, model=None, effects=None, severity=None, coefficients=None, log_scale=None):
        """Create a PyMC model, or add the observed likelihood to a supplied model."""
        import pymc as pm
        import pytensor.tensor as pt

        if effects is not None and not set(effects) <= set(self._dimensions):
            raise ValueError(f"Unknown effects; expected dimensions {self._dimensions}")
        scale_spec = _scale_spec(log_scale, len(self.raters))
        with (pm.Model() if model is None else model) as model:
            if scale_spec == "external":
                from pytensor.graph import ancestors
                if set(model.free_RVs).intersection(ancestors([pt.as_tensor_variable(log_scale)])):
                    scale_spec = "stochastic"
            model.add_coord("severity_cell", self._cell_labels)
            effects = dict(effects or {})
            for i, d in enumerate(self._dimensions):
                if d not in effects:
                    effects[d] = pm.Normal(f"unit_effect_{i}", 0., 1., shape=len(self.unit_levels[d]))
            if self.free_parameters and coefficients is None:
                coefficients = pm.Normal("rating_coefficient", 0., 2., shape=len(self.free_parameters))
            if severity is None:
                severity = pm.Normal("rater_severity", 0., 1., dims="severity_cell")
            else:
                severity = pm.Deterministic("rater_severity", pt.as_tensor_variable(severity), dims="severity_cell")
            logits = self.pymc_logits(effects=effects, severity=severity, coefficients=coefficients,
                                      log_scale=log_scale)
            pm.Data("rating_design_id", self._id)
            pm.Data("rating_scale_spec", np.frombuffer(scale_spec.encode("ascii"), dtype=np.uint8).astype("int32"))
            pm.Categorical("rating", logit_p=logits, observed=self.y)
        return model


class SeverityContrast:
    """One signed severity comparison for both the design audit and posterior."""

    def __init__(self, model, raters, groups, cells):
        self._model = model
        self.difference = raters
        self.group_difference = groups
        self._cells = cells
        self._signs = model._severity_signs

    def evaluate(self, severity):
        """Apply the signed contrast to a numeric or symbolic vector ordered as model.raters."""
        return sum(sign * severity[cell] for cell, sign in zip(self._cells, self._signs))

    def _posterior_draws(self, trace, prefix):
        severity = trace.posterior[prefix + "rater_severity"]
        return sum(sign * severity.sel(severity_cell=self._model._cell_labels[cell], drop=True)
                   for cell, sign in zip(self._cells, self._signs))

    def report(self, trace=None) -> dict:
        """Audit locations conditional on fixed scales and summarize optional draws.

        Without a trace this is a fixed-scale design check. Symbolic rater
        scales require a separate identification argument for the full model.
        """
        m = self._model
        support = m._space.contains(m._severity_weights(self._cells))
        status = {True: "observed", False: "assumption_dependent", None: "not_evaluated"}[support]
        result = dict(difference=self.difference, group_difference=self.group_difference,
                      n_ratings=len(m.y), estimable=support, location_support=status,
                      fixed_scale_support=status, scale_spec="design_only")
        if trace is not None:
            prefix = posterior_prefix(trace, "rating_design_id", m._id)
            if prefix + "group_scale_id" in trace.constant_data:
                raise ValueError("Use the fitted GroupScale to report a group-scale trace")
            marker = trace.constant_data.get(prefix + "rating_scale_spec")
            spec = "legacy" if marker is None else bytes(marker.values.tolist()).decode("ascii")
            result["scale_spec"] = spec
            if not _fixed_scale(spec):
                result.update(estimable=None, location_support="scale_unverified")
            result.update(posterior_summary(self._posterior_draws(trace, prefix)))
        return result

    def direct_rows(self) -> np.ndarray:
        """Original row positions for matched item and nuisance patterns within target groups."""
        m = self._model
        positions = []
        for first, second in zip(self._cells[::2], self._cells[1::2]):
            matches = {}
            selected = np.flatnonzero(np.isin(m._rater_index, [first, second]))
            for i, key in zip(selected, m._matching_patterns(selected)):
                matches.setdefault(key, []).append(i)
            for indices in matches.values():
                if len(set(m._rater_index[indices])) == 2:
                    positions.extend(indices)
        return m.row_position[np.sort(np.asarray(positions, dtype=int))]
