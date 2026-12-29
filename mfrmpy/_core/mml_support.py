"""Which MML point targets are invariant to changes of fitted coordinates?"""
import numpy as np
from scipy import sparse

from . import design_rank, jmle_boundary, numerical_qualification, output_qualification


ALIAS = "stat.mml.aliased_location"
UNKNOWN = "stat.mml.location_rank_unverified"
SD_ALIAS = "stat.mml.unidentified_population_sd"
SD_UNKNOWN = "stat.mml.joint_information_unverified"
SEPARATION = "stat.mml.no_finite_structural_mle"
UNVERIFIED = "stat.mml.boundary_unverified"
MESSAGES = {
    SEPARATION: "Score separation prevents finite estimates for the affected MML targets.",
    UNVERIFIED: "MML boundary directions could not be verified. Affected estimates are withheld.",
    ALIAS: "The observed profiles and constraints do not separate these facet locations.",
    UNKNOWN: "The reduced design exceeds the rank audit limit.",
    SD_ALIAS: ("A single binary rating per person with this design cannot separate "
               "population SD from the profile locations. Fix SD or obtain linked repeated ratings."),
    SD_UNKNOWN: ("Population SD and the locations estimated with it are withheld. "
                 "Positive joint information was not verified at both quadrature orders."),
}


class Locations:
    """Homogeneous equations for all observationally equivalent location shifts.

    Person effects are integrated out. Each step ladder sums to zero, so the
    endpoint logit difference eliminates its steps and isolates the location.
    """

    def __init__(self, result):
        cfg = result["config"]
        facets, levels = cfg["facet_names"], cfg["facet_levels"]
        self.labels = [(f, str(v)) for f in facets for v in levels[f]]
        self.signs = cfg["facet_signs"]
        data = result["prep"]["data"].drop_duplicates(facets)
        specs = [cfg["facet_specs"][f] for f in facets]
        constraints = design_rank.constraint_indices(specs)
        matrix = design_rank.incidence_design(data, facets, levels, self.signs, constraints)
        if cfg.get("population_model", {}).get("enabled"):
            # The public anchored MML model estimates an intercept. A
            # prediction at a specified theta does not include that intercept.
            column = np.r_[np.ones(len(data)), np.zeros(len(constraints))]
            matrix = sparse.hstack([matrix, column[:, None]], format="csr")
        self.space = design_rank.RowSpace(matrix, integer=True)
        self.patterns = len(data)
        # Fixed levels, disjoint groups and centering of remaining levels
        # have disjoint supports, so their equations are independent.
        self.constraints = len(constraints)

        self.face = self.space
        self.boundary = ""
        self.step_width = max(0, cfg["n_cat"] - 2)
        self.owners = (list(levels[cfg["step_facet"]]) if cfg["model"] == "PCM" else ["Common"])
        if ("params" not in result or not self.space.available or cfg["model"] not in ("RSM", "PCM")
                or cfg.get("facet_regularization_enabled") or cfg.get("interaction_specs")):
            return
        # Reuse a successful check. A failed or missing check (including a
        # legacy project) needs the entire cone, not just one improving ray.
        checks = (result.get("numerical_review") or {}).get("checks", ())
        if any(c["check"] == "structural_boundary" and c["passed"] for c in checks):
            return
        cells = result["prep"]["data"].drop_duplicates([*facets, "Score"])
        if len(cells) == len(data) * cfg["n_cat"]:
            return
        indices = data.set_index(facets).index.get_indexer(cells.set_index(facets).index)
        design = sparse.vstack([matrix[indices], matrix[len(data):]], format="csr")
        loss, equal = jmle_boundary.category_inequalities(cells, result["prep"], cfg, design)
        # The same structural shift applies at every quadrature node. A
        # strict gain at any observed response survives integration.
        self.face = jmle_boundary._invariant_space(loss, equal, 0, integer=True)
        if self.face is None or not self.face.available:
            self.boundary = UNVERIFIED
        elif self.face.rank < self.space.rank + self.step_width * len(self.owners):
            self.boundary = SEPARATION

    @property
    def reason(self):
        if not self.space.available:
            return UNKNOWN
        return self.boundary or ("" if self.space.rank == self.space.shape[1] else ALIAS)

    def _supports(self, row):
        if not self.face or not self.face.available:
            return False
        return self.face.contains(np.pad(row, (0, self.face.shape[1] - len(row))))

    def holds(self):
        if not self.reason:
            return set()
        if not self.face or not self.face.available:
            return set(self.labels)
        eye = sparse.eye(self.face.shape[1], format="csr")
        return {label for i, label in enumerate(self.labels) if not self.face.contains(eye[i])}

    def step_supported(self, owner, index):
        if not self.boundary or not self.step_width:
            return True
        if self.boundary == UNVERIFIED:
            return False
        offset = self.space.shape[1] + self.owners.index(owner) * self.step_width
        # Centered ladders use interior cumulative steps, endpoints fixed at zero.
        target = np.zeros(self.face.shape[1])
        if index:
            target[offset + index - 1] = -1
        if index < self.step_width:
            target[offset + index] = 1
        return self.face.contains(target)

    def supports_contrast(self, facet, weights):
        if not self.reason:
            return True
        row = np.zeros(self.space.shape[1])
        for i, (f, level) in enumerate(self.labels):
            if f == facet:
                row[i] = weights.get(level, 0.)
        # A contrast may be supplied in arbitrarily small units.
        scale = np.max(np.abs(row))
        return bool(scale and self._supports(row))

    def supports(self, profile):
        if not self.reason:
            return True
        row = np.zeros(self.space.shape[1])
        for i, (facet, level) in enumerate(self.labels):
            if profile[facet] == level:
                row[i] = self.signs[facet]
        return self._supports(row) is True


def binary_scale_alias(cfg, prep):
    """Exact design failures that do not require fitted coefficients."""
    data = prep["data"]
    if cfg["n_cat"] == 2 and data["Person"].is_unique:
        # For every SD the integrated logistic is strictly monotone and
        # onto (0, 1). With one location per observed Bernoulli probability
        # changing SD can always be undone. This is not a Hessian tolerance.
        design = Locations(dict(config=cfg, prep=prep))
        if design.space.available:
            dimension = design.space.rank - design.constraints
            if dimension == design.patterns:
                return True
            if not cfg.get("population_model", {}).get("enabled") and all(
                    np.isnan(spec["anchors"]).all()
                    and not any(isinstance(g, str) and g for g in spec["groups"])
                    for spec in cfg["facet_specs"].values()):
                if dimension == 0:
                    return True
                # Two centered locations ±b give complementary probabilities
                # at every SD by symmetry of the zero-mean normal.
                if len(cfg["facet_names"]) == 1 and dimension == 1 and design.patterns == 2:
                    return True
    return False


def sd_hold(result):
    cfg = result.get("config", {})
    if not cfg.get("estimate_population_sd") or cfg.get("mml_engine") == "joint":
        return ""
    if binary_scale_alias(cfg, result["prep"]):
        return SD_ALIAS
    if output_qualification.estimated_sd_at_bound(cfg):
        # Explicitly labelled terminal value, already blocked by the bound policy.
        return ""
    record = numerical_qualification.valid_record(result) or {}
    checks = {r["check"]: r["passed"] for r in record.get("checks", ())}
    if record.get("anchor_prediction") is False:
        return SD_UNKNOWN
    orders = record.get("points", ())
    if len(orders) != 2 or not all(checks.get(f"GH{q}:{key}") is True
                                   for q in orders for key in ("positive_information", "inverse_residual")):
        return SD_UNKNOWN
    return ""
