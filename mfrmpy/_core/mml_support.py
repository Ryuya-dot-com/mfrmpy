"""Which MML point targets are invariant to changes of fitted coordinates?"""
import numpy as np
from scipy import sparse

from . import design_rank, numerical_qualification, output_qualification


ALIAS = "stat.mml.aliased_location"
UNKNOWN = "stat.mml.location_rank_unverified"
SD_ALIAS = "stat.mml.unidentified_population_sd"
SD_UNKNOWN = "stat.mml.joint_information_unverified"
MESSAGES = {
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
        self.space = design_rank.RowSpace(matrix)
        self.patterns = len(data)
        # Fixed levels, disjoint groups and centering of remaining levels
        # have disjoint supports, so their equations are independent.
        self.constraints = len(constraints)

    @property
    def reason(self):
        if not self.space.available:
            return UNKNOWN
        return "" if self.space.rank == self.space.shape[1] else ALIAS

    def holds(self):
        if not self.reason:
            return set()
        if not self.space.available:
            return set(self.labels)
        eye = sparse.eye(self.space.shape[1], format="csr")
        return {label for i, label in enumerate(self.labels) if not self.space.contains(eye[i])}

    def supports_contrast(self, facet, weights):
        if not self.reason:
            return True
        row = np.zeros(self.space.shape[1])
        for i, (f, level) in enumerate(self.labels):
            if f == facet:
                row[i] = weights.get(level, 0.)
        # A contrast may be supplied in arbitrarily small units.
        scale = np.max(np.abs(row))
        return bool(scale and self.space.contains(row / scale))

    def supports(self, profile):
        if not self.reason:
            return True
        row = np.zeros(self.space.shape[1])
        for i, (facet, level) in enumerate(self.labels):
            if profile[facet] == level:
                row[i] = self.signs[facet]
        return self.space.contains(row) is True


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
    orders = record.get("points", ())
    if len(orders) != 2 or not all(checks.get(f"GH{q}:{key}") is True
                                   for q in orders for key in ("positive_information", "inverse_residual")):
        return SD_UNKNOWN
    return ""
