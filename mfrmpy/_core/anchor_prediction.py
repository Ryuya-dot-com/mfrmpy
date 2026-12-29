"""Numerical evidence for predictions conditional on the supplied anchors."""
from copy import copy

import numpy as np

from . import engine, mml_estimated_sd_review, mml_joint, output_qualification, structural_intervals


def anchored(cfg):
    return any(s.get("absolute_origin_identified") for s in cfg.get("facet_specs", {}).values())


def _projection(cfg, sizes, origin):
    """Translate the native constrained point to an unrestricted cell model.

    Keep the population intercept in the free coordinates. Absorb it and
    other facet means into one full facet ONLY for evaluating the likelihood.
    """
    def coordinates(x):
        p = engine.expand_params(x, sizes, cfg)
        values = []
        shift = float(p["population"][0]) if sizes["population"] else 0.
        for f, v in p["facets"].items():
            if f != origin:
                shift += cfg["facet_signs"][f] * v.mean()
        for f, v in p["facets"].items():
            values.append(v + shift/cfg["facet_signs"][f] if f == origin else (v - v.mean())[:-1])
        steps = p["steps"] if cfg["model"] == "RSM" else p["steps_mat"]
        return np.concatenate([*values, steps[..., :-1].ravel()])

    d = sum(sizes.values())
    offset = coordinates(np.zeros(d))
    return offset, np.column_stack([coordinates(v)-offset for v in np.eye(d)])


def assess(result):
    """Compare likelihood, gradient, curvature and person posteriors at q and 2q-1."""
    cfg, prep, opt = result["config"], result["prep"], result["opt"]
    data = prep["data"]
    pop = cfg.get("population_model") or {}
    if (cfg["model"] not in ("RSM", "PCM") or cfg.get("dummy_facets")
            or cfg.get("adaptive_quadrature") or cfg.get("interaction_specs")
            or cfg.get("facet_regularization_enabled") or cfg.get("facet_regularization", {}).get("enabled")
            or pop.get("enabled") and (pop["n_params"] != 1 or not np.all(pop["X"] == 1))):
        raise ValueError("Anchored predictions require an additive MML model with at most an intercept")
    sizes = engine.build_param_sizes(cfg)
    x = np.asarray(opt.x)
    sigma = engine.get_population_prior_sd(cfg)
    q = cfg["quad_points"]
    free_sd = cfg.get("estimate_population_sd")
    orders = mml_joint.review_orders(q, 2*q-1)
    if not len(x) or x.shape != (sum(sizes.values()),) or not .05 <= sigma <= 10:
        raise ValueError("Unsupported anchor model coordinates or population SD")
    if output_qualification.estimated_sd_at_bound(cfg):
        raise ValueError(output_qualification.MML_SD_BOUND_HOLD_REASON)
    origin = cfg["facet_names"][0]
    full = sum(map(len, cfg["facet_levels"].values())) - len(cfg["facet_names"]) + 1 + sizes["steps"]
    mml_joint.check_review_size(data, cfg, max(full, len(x))+1)
    native = {k: cfg[k] for k in ("model", "facet_names", "facet_levels", "facet_signs", "n_cat", "rating_min", "step_facet")}
    problem = mml_joint.GroupedMmlLikelihood(data, dict(native, noncenter_facet=origin))
    offset, jac = _projection(cfg, sizes, origin)
    point = np.r_[offset+jac@x, np.log(sigma)]
    # The homogeneous category design in the original coordinates has
    # integer coefficients even when its centered representation does not.
    reduced = copy(problem)
    design = problem.design @ jac
    if not np.allclose(design, np.rint(design), atol=1e-10, rtol=0):
        raise ValueError("Unverified anchored design")
    reduced.design = np.rint(design)
    reduced.linear_d = len(x)
    boundary = reduced.structural_recession_audit()
    J = np.zeros((len(point), len(x)+int(free_sd)))
    J[:-1, :len(x)] = jac
    if free_sd:
        J[-1, -1] = 1.
    idx = engine.build_indices(prep, step_facet=cfg.get("step_facet"))
    labels = prep["levels"]["Person"]
    lookup = {k:i for i,k in enumerate(problem.person_labels)}
    order = [lookup[str(k)] for k in labels]
    mu = x[0] if sizes["population"] else 0.
    rows = []
    for count in orders:
        quad = engine.make_mml_quadrature(cfg, count)
        nll, g = engine.mfrm_loglik_mml_value_grad(x, idx, cfg, sizes, quad, include_log_sigma=free_sd)
        ev = problem.evaluate(point, quad["nodes"]/sigma, quad["weights"], information=True)
        grad = J.T @ ev["gradient"]
        if (not np.isclose(ev["nll"], nll, atol=1e-8, rtol=1e-12)
                or not np.allclose(grad, g, atol=1e-8, rtol=1e-10)
                or count == q and not np.isclose(opt.fun, nll, atol=1e-8, rtol=1e-12)):
            raise ValueError("Constrained and row likelihood or gradient disagree")
        rows.append(dict(points=count, gradient=grad, information=J.T @ ev["information"] @ J,
                         eap=mu+ev["eap"][order], posterior_sd=ev["sd"][order]))
    persons = result["facets"]["person"].set_index("Person").loc[labels]
    for label, key in (("Estimate","eap"), ("SD","posterior_sd")):
        if not np.allclose(persons[label], rows[0][key], atol=1e-8, rtol=1e-9):
            raise ValueError("Stored and independently reconstructed person posteriors disagree")
    assess_info = mml_estimated_sd_review.assess if free_sd else structural_intervals._assess
    checks, _ = assess_info(dict(boundary=boundary, calculations=rows, coordinates=x,
                                 optimizer_success=bool(opt.success)))
    return rows, checks
