"""Named fixed-loading ordinal designs for inspecting and sharing rating models."""
from collections.abc import Mapping, Sequence
from numbers import Integral

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import softmax

from ._core.design_rank import RowSpace
from ._core._selection import validate_rating_values
from ._core.engine import normalized_rating_ids
from ._assignment_plans import PlannedAllocation, audit_plans
from ._rater_model import RaterModel, _observed_score_codes, _pair


def _finite_values(frame, name):
    if any(pd.api.types.is_complex_dtype(dtype) or not pd.api.types.is_numeric_dtype(dtype)
           for dtype in frame.dtypes):
        raise ValueError(f"{name} must contain real numeric values")
    values = frame.to_numpy(dtype=float, copy=True, na_value=np.nan)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must contain finite values")
    return values


def _names(labels, name):
    labels = list(labels)
    if not labels or not all(isinstance(x, str) and x.strip() for x in labels) or len(set(labels)) != len(labels):
        raise ValueError(f"{name} must have unique, nonempty string labels")
    return labels


def _vector(values, labels, name, *, partial=False):
    if not isinstance(values, (Mapping, pd.Series)):
        raise ValueError(f"Supply {name} by name")
    vector = pd.Series(values) if len(values) else pd.Series(dtype=float)
    unknown = set(vector.index) - set(labels)
    missing = set(labels) - set(vector.index)
    if vector.index.has_duplicates or unknown or (not partial and missing):
        raise ValueError(f"{name} must use the design labels {list(labels)}")
    return _finite_values(vector.reindex(labels, fill_value=0).to_frame(), name).ravel()


def _adjacent_columns(array):
    with np.errstate(over="ignore"):
        delta = np.diff(array, axis=1).reshape(-1, array.shape[-1])
    if not np.isfinite(delta).all():
        raise ValueError("Nonfinite adjacent weight differences; rescale the design")
    scale = np.abs(delta).max(axis=0)
    scale[scale == 0] = 1
    return sparse.csr_matrix(delta / scale), scale


def _event_groups(person, context, shared_ids):
    if isinstance(context, str) or isinstance(shared_ids, str):
        raise ValueError("Supply context columns and groups of shared ID columns")
    groups = []
    grouped = set()
    for group in shared_ids:
        if isinstance(group, str):
            raise ValueError("Supply a group of at least two role columns")
        names = _names(group, "shared ID columns")
        if len(names) < 2 or grouped.intersection(names):
            raise ValueError("Shared ID groups need at least two columns and must be disjoint")
        groups.append(names)
        grouped.update(names)
    context = list(context)
    if context:
        _names(context, "context columns")
    for name in dict.fromkeys([person, *context]):
        if name not in grouped:
            groups.append([name])
    return groups


class RatingDesign:
    """Fixed-Q compensatory rating model, specified before fitting.

    Q indexes items by name, with one column per trait. A indexes all
    (item, optional facets..., score) rows, with one column per free coefficient.
    All profiles share consecutive integer categories. The score origin is the
    lowest declared score. Category probabilities are softmax(A xi + B theta),
    where B[k] = k Q[item] for zero-based category k.
    """

    def __init__(self, *, q_matrix: pd.DataFrame, a_matrix: pd.DataFrame):
        if not isinstance(q_matrix, pd.DataFrame) or not isinstance(a_matrix, pd.DataFrame):
            raise TypeError("q_matrix and a_matrix must be named DataFrames")
        if (q_matrix.empty or a_matrix.empty or isinstance(q_matrix.index, pd.MultiIndex)
                or not isinstance(a_matrix.index, pd.MultiIndex) or a_matrix.index.nlevels < 2):
            raise ValueError("Q needs item rows and A needs an (item, optional facets..., score) index")
        names = _names(a_matrix.index.names, "A index levels")
        if names[0] != q_matrix.index.name:
            raise ValueError("The first index level of A must match the item index name of Q")
        self.dimensions = tuple(_names(q_matrix.columns, "Q columns"))
        self.parameters = tuple(_names(a_matrix.columns, "A columns"))
        _names(q_matrix.index, "Q items")
        for name in names[:-1]:
            _names(a_matrix.index.get_level_values(name).unique(), f"A levels of {name}")
        if a_matrix.index.has_duplicates:
            raise ValueError("Duplicate profile and score in A")
        self._profiles = a_matrix.index.droplevel(-1).unique().to_frame(index=False)
        if set(self._profiles[names[0]]) != set(q_matrix.index):
            raise ValueError("Q and A must contain the same item labels")
        levels = a_matrix.index.get_level_values(-1).unique()
        if not all(isinstance(k, Integral) and not isinstance(k, bool) for k in levels):
            raise ValueError("A score labels must be consecutive integers")
        scores = sorted(int(k) for k in levels)
        if len(scores) < 2 or scores[-1] - scores[0] != len(scores) - 1:
            raise ValueError("Declare at least two consecutive integer categories")
        self.scores = tuple(scores)
        self._score_name = names[-1]
        n, k = len(self._profiles), len(scores)
        if len(a_matrix) != n * k:
            raise ValueError("Each A profile needs one row for every declared score")
        ordered = self._profiles.loc[self._profiles.index.repeat(k)].copy()
        ordered[names[-1]] = np.tile(scores, n)
        self._a = _finite_values(a_matrix.reindex(pd.MultiIndex.from_frame(ordered)), "A").reshape(n, k, -1)
        q = _finite_values(q_matrix.loc[self._profiles[names[0]]], "Q")
        self._b = np.arange(k)[None, :, None] * q[:, None, :]
        if not np.isfinite(self._b).all():
            raise ValueError("Q produces nonfinite category weights")

    def probabilities(self, *, theta: Mapping, coefficients: Mapping) -> pd.DataFrame:
        """Category probabilities for one named ability profile at supplied coefficients."""
        logits = (self._a @ _vector(coefficients, self.parameters, "coefficients")
                  + self._b @ _vector(theta, self.dimensions, "theta"))
        if not np.isfinite(logits).all():
            raise ValueError("Nonfinite logits at the supplied parameters")
        return pd.DataFrame(softmax(logits, axis=1), index=pd.MultiIndex.from_frame(self._profiles),
                            columns=pd.Index(self.scores, name=self._score_name))

    def _observations(self, data, person, score):
        facets = self._profiles.columns.tolist()
        required = [person, *facets] + ([score] if score is not None else [])
        if (not isinstance(data, pd.DataFrame) or not data.columns.is_unique
                or len(set(required)) != len(required) or not set(required) <= set(data.columns)):
            raise ValueError(f"Supply distinct rating columns {required}")
        validate_rating_values(data, [person, *facets], included=None if score is None else data[score].notna().to_numpy())
        rows = data if score is None else data.loc[data[score].notna()]
        if rows.empty or rows[required].isna().any().any():
            raise ValueError("Supply at least one retained row and complete person and profile IDs")
        profiles = pd.MultiIndex.from_frame(self._profiles).get_indexer(pd.MultiIndex.from_frame(rows[facets]))
        if (profiles < 0).any():
            raise ValueError(f"Unknown A profile at input row {rows.index[profiles < 0][0]!r}")
        ids = normalized_rating_ids(rows[person])
        if ids.eq("").any():
            raise ValueError("Person IDs must be nonempty")
        people, labels = pd.factorize(ids, sort=False)
        codes = None if score is None else _observed_score_codes(rows[score], self.scores)
        return people, labels, profiles, codes

    def check_contrast(self, data: pd.DataFrame, *, person: str, weights: Mapping,
                       score: str | None = None) -> dict:
        """Audit a nonzero xi contrast with a separate free trait vector per person.

        With score omitted, inspect the planned rows. With score supplied, skip
        missing ratings. This structural test uses possible category log odds,
        not realized category frequencies or a population prior.
        """
        people, labels, profiles, _ = self._observations(data, person, score)
        target = _vector(weights, self.parameters, "weights", partial=True)
        if not target.any():
            raise ValueError("Specify a nonzero coefficient contrast")
        unique_pairs = np.unique(np.column_stack([people, profiles]), axis=0)
        persons, patterns = unique_pairs.T
        steps = len(self.scores) - 1
        # Adjacent differences remove arbitrary common category-logit offsets.
        used, local = np.unique(patterns, return_inverse=True)
        rows = (local[:, None] * steps + np.arange(steps)).ravel()
        # B[k] = k Q. Use the first increment for every step so floating
        # subtraction at larger k cannot introduce extra rank.
        b, _ = _adjacent_columns(self._b[used, :2])
        a, scale = _adjacent_columns(self._a[used])
        ability_rows = b[np.repeat(local, steps)].tocoo()
        ability_cols = persons[ability_rows.row // steps] * len(self.dimensions) + ability_rows.col
        personal_width = len(labels) * len(self.dimensions)
        ability = sparse.csr_matrix((ability_rows.data, (ability_rows.row, ability_cols)),
                                    shape=(ability_rows.shape[0], personal_width))
        matrix = sparse.hstack([ability, a[rows]], format="csr")
        # Changing a coefficient's units must transform its contrast too.
        target = target.astype(np.longdouble) / scale
        if not np.isfinite(target).all() or not target.any():
            raise ValueError("Rescale the contrast to the units of the design")
        target = np.asarray(target / np.abs(target).max(), dtype=float)
        estimable = RowSpace(matrix, personal_width).contains(np.r_[np.zeros(personal_width), target])
        return dict(estimable=estimable, basis="planned" if score is None else "observed",
                    n_ratings=len(people), n_persons=len(labels), n_profiles=len(set(profiles)))

    def event_inputs(self, data: pd.DataFrame, *, person: str, score: str,
                     shared_ids=(), context=()) -> dict:
        """Export observed ratings for an external likelihood, one entry per input event.

        A and B have axes (profile, category, parameter or dimension). Use profile
        to select an event's design. index[col] addresses levels[col]; role columns
        in the same shared_ids group use the same levels. row_position indexes
        the original frame by position even when row labels repeat.
        """
        if not isinstance(score, str):
            raise ValueError("Specify the observed score column")
        return self._events(data, person, score, _event_groups(person, context, shared_ids))

    def _events(self, data, person, score, groups):
        _, _, profile, y = self._observations(data, person, score)
        positions = np.arange(len(data)) if score is None else np.flatnonzero(data[score].notna().to_numpy())
        events = data.iloc[positions]
        indices, levels = {}, {}
        for group in groups:
            if score in group or not set(group) <= set(data.columns):
                raise ValueError(f"Invalid event ID columns: {group}")
            # Keep source column names, row positions and nullable validity bits.
            validate_rating_values(data, group, included=None if score is None else data[score].notna().to_numpy())
            raw = pd.concat([events[col].astype(object) for col in group], ignore_index=True)
            if raw.isna().any():
                raise ValueError(f"Missing event IDs in {group}")
            ids = normalized_rating_ids(raw)
            if ids.eq("").any():
                raise ValueError(f"Empty event IDs in {group}")
            codes, labels = pd.factorize(ids, sort=False)
            shared_levels = tuple(labels)
            for col, index in zip(group, np.split(codes, len(group))):
                indices[col], levels[col] = index, shared_levels
        return dict(A=self._a.copy(), B=self._b.copy(), profiles=self._profiles.copy(),
                    profile=profile, y=y, row_position=positions, index=indices, levels=levels,
                    scores=self.scores, dimensions=self.dimensions, parameters=self.parameters)

    def rater_model(self, data: pd.DataFrame, *, person: str, score: str, rater: str,
                    units: Mapping, group: str | None = None, fixed: Mapping | None = None,
                    shared_ids=()) -> RaterModel:
        """Bind each Q dimension to unit IDs and add severity per rater or group/rater.

        Use a tuple of columns for a nested or composite unit. Named A coefficients
        in fixed are held at their supplied values. Others remain free.
        """
        if not isinstance(score, str):
            raise ValueError("Specify the observed score column")
        unit_columns, id_groups, values, free = self._rater_settings(person, score, rater, units, group, fixed, shared_ids)
        events = self._events(data, person, score, id_groups)
        return RaterModel(events, unit_columns, group, rater, values, free, data=data, person=person, score=score)

    def _rater_settings(self, person, score, rater, units, group, fixed, shared_ids):
        if not isinstance(units, Mapping) or set(units) != set(self.dimensions):
            raise ValueError(f"Specify unit columns for every Q dimension {self.dimensions}")
        roles = [rater] if group is None else [group, rater]
        _names([person, *roles] + ([] if score is None else [score]), "person, score, rater and group columns")
        unit_columns = {d: _names([units[d]] if isinstance(units[d], str) else units[d], "unit columns")
                        for d in self.dimensions}
        context = list(dict.fromkeys([*roles, *(c for cols in unit_columns.values() for c in cols)]))
        fixed = {} if fixed is None else fixed
        values = _vector(fixed, self.parameters, "fixed", partial=True)
        free = np.array([p not in fixed for p in self.parameters])
        return unit_columns, _event_groups(person, context, shared_ids), values, free

    def compare_assignments(self, assignments: pd.DataFrame, candidates: Mapping[str, pd.DataFrame], *,
                            differences: Sequence[Sequence[str]], person: str, rater: str, units: Mapping,
                            group: str | None = None, group_difference: Sequence[str] | None = None,
                            fixed: Mapping | None = None, shared_ids=()) -> dict[str, pd.DataFrame]:
        """Audit a baseline roster and each independent addition for signed rater contrasts.

        Every supplied row is a planned rating. Scores are unused. With a group
        column, compare each rater difference in the first group minus the second.
        Evidence indexes sufficient source assignments by scenario, rater pair,
        source (baseline or candidate), and zero-based position in that source.
        """
        if not isinstance(candidates, Mapping) or "baseline" in candidates:
            raise ValueError("Supply named candidate additions; 'baseline' is reserved for the original roster")
        plans = {"baseline": assignments, **candidates}
        _names(plans, "plan names")
        if isinstance(differences, str) or not isinstance(differences, Sequence) or not differences:
            raise ValueError("Supply a sequence of ordered rater pairs")
        pairs = [_pair(pair, "rater") for pair in differences]
        if len(set(pairs)) != len(pairs):
            raise ValueError("Specify each ordered rater pair once")
        if (group is None) != (group_difference is None):
            raise ValueError("Supply both group and group_difference for a grouped contrast")
        groups = None if group is None else _pair(group_difference, "group")
        unit_columns, id_groups, values, free = self._rater_settings(person, None, rater, units, group, fixed, shared_ids)
        columns = sorted(set(self._profiles.columns).union(*id_groups))
        for name, frame in plans.items():
            if (not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique
                    or not set(columns).issubset(frame)):
                raise ValueError(f"Roster {name!r} must have unique columns including {columns}")
            plans[name] = frame[columns]

        def bind(roster):
            events = self._events(roster, person, None, id_groups)
            return PlannedAllocation(events, unit_columns, group, rater, values, free)

        return audit_plans(plans, pairs, groups, bind)

    def tam_inputs(self, data: pd.DataFrame, *, person: str, score: str) -> dict:
        """Return TAM arrays, zero-based responses and their labels in matching order.

        Each row of resp is one person. Additional ratings in the same
        person/profile cell are separate item columns sharing its A and B.
        """
        people, labels, profiles, codes = self._observations(data, person, score)
        pairs = pd.DataFrame({"person": people, "profile": profiles})
        repeats = pairs.groupby(["person", "profile"], sort=False).cumcount().to_numpy()
        sizes = np.ones(len(self._profiles), dtype=int)
        np.maximum.at(sizes, profiles, repeats + 1)
        starts = sizes.cumsum() - sizes
        source = np.repeat(np.arange(len(sizes)), sizes)
        resp = np.full((len(labels), len(source)), np.nan)
        resp[people, starts[profiles] + repeats] = codes
        return dict(A=self._a[source], B=self._b[source], resp=resp, pid=labels.to_list(),
                    profiles=self._profiles.iloc[source].reset_index(drop=True),
                    occurrence=np.arange(len(source)) - starts[source] + 1,
                    scores=self.scores, dimensions=self.dimensions, parameters=self.parameters)
