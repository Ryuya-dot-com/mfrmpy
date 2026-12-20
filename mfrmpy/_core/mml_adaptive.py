"""Person-specific adaptive Gauss-Hermite integration for unanchored RSM/PCM.

The optimizer differentiates the finite rule, including movement of its mode
and scale. The separate information calculation integrates complete-data
derivatives with theta held fixed and checks stability across two orders.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import log_softmax, logsumexp, softmax

from . import engine


_BLOCK_ELEMENTS = 1_000_000
# Limit temporary arrays allocated inside logsumexp without splitting a category sum.
_LOGSUMEXP_ELEMENTS = 131_072


def _mode(person, y, base, k, precision, n):
    """Safeguarded Newton for strictly concave log posteriors."""
    def total(x):
        return np.bincount(person, weights=x, minlength=n)

    upper = total(y)/precision
    lower = -total(k[-1]-y)/precision
    mode = np.zeros(n)
    for _ in range(80):
        p = softmax(base + mode[person, None]*k, axis=1)
        mean = p @ k
        delta = k-mean[:, None]
        variance = np.sum(p*delta**2, axis=1)
        slope = total(y-mean) - precision*mode
        curvature = total(variance) + precision
        step = slope/curvature
        done = np.abs(step) <= 1e-12*(1+np.abs(mode))
        if done.all():
            return mode, curvature, p, delta, variance
        lower = np.where(slope > 0, mode, lower)
        upper = np.where(slope < 0, mode, upper)
        candidate = mode + step
        candidate = np.where((candidate > lower) & (candidate < upper), candidate, (lower+upper)/2)
        mode = np.where(done, mode, candidate)
    raise ValueError("Adaptive quadrature could not locate all posterior modes")


def _grid(params, idx, cfg, quad):
    """Construct the adaptive rule before either likelihood calculation."""
    person, y = idx["person"], idx["score_k"]
    n, k = cfg["n_person"], np.arange(cfg["n_cat"], dtype=float)
    if cfg["model"] not in ("RSM", "PCM") or not np.all(idx["weight"] == 1):
        raise ValueError("Adaptive quadrature requires unit-weight RSM or PCM")
    cum = (np.r_[0., np.cumsum(params["steps"])] if cfg["model"] == "RSM"
           else engine._build_step_cum_mat(params["steps_mat"])[idx["step_idx"]])
    base = engine.compute_base_eta(idx, params, cfg)[:, None]*k - cum
    sigma = quad["sd"]
    precision = 1/sigma**2
    mode, curvature, p, delta, variance = _mode(person, y, base, k, precision, n)
    z = quad["nodes"]/sigma
    scale = 1/np.sqrt(curvature)
    theta = mode[:, None] + scale[:, None]*z
    # Prior density divided by the local normal proposal, including its Jacobian.
    log_mass = (engine._log_mml_quadrature_weights(quad) + .5*z**2
                + np.log(scale/sigma)[:, None] - .5*precision*theta**2)
    grid = dict(theta=theta, log_mass=log_mass, mode=mode, scale=scale)
    return grid, (base, k, precision, curvature, p, delta, variance)


def _observed_log_probs(logits, y):
    observed = logits[np.arange(len(y)), :, y]
    rows = max(1, _LOGSUMEXP_ELEMENTS // (logits.shape[1] * logits.shape[2]))
    for start in range(0, len(y), rows):
        sl = slice(start, start+rows)
        observed[sl] -= logsumexp(logits[sl], axis=2)
    return observed


def evaluate(params, idx, cfg, quad, *, gradient=False, moving=True):
    out, (base, k, precision, curvature, p, delta, variance) = _grid(params, idx, cfg, quad)
    person, y = idx["person"], idx["score_k"]
    theta, mode = out["theta"], out["mode"]
    n, points = theta.shape
    ll = np.empty_like(theta)
    red = engine._get_person_reduction(idx, n)
    width = max(1, _BLOCK_ELEMENTS // base.size)

    def logits_for(sl):
        logits = theta[person, sl, None] * k
        logits += base[:, None, :]
        return logits

    # Reuse the logits if they fit in one block. Larger rules keep the same
    # node order and block boundaries in both passes, without retaining all blocks.
    single = None
    for start in range(0, points, width):
        sl = slice(start, start+width)
        logits = logits_for(sl)
        observed = _observed_log_probs(logits, y)
        ll[:, sl] = engine._sum_2d_by_group(observed, red)
        if gradient and points <= width:
            single = logits
        del logits, observed
    posterior = out["log_mass"] + ll
    marginal = logsumexp(posterior, axis=1)
    posterior -= marginal[:, None]
    np.exp(posterior, out=posterior)
    out.update(nll=-float(marginal.sum()), posterior=posterior, ll=ll)
    if not gradient:
        return out

    bar = np.zeros_like(base)
    node_score = precision*theta
    for start in range(0, points, width):
        sl = slice(start, start+width)
        probability = single if single is not None else logits_for(sl)
        # Only these private logits are disposable. Use the same shifted softmax.
        probability -= probability.max(axis=2, keepdims=True)
        np.exp(probability, out=probability)
        probability /= probability.sum(axis=2, keepdims=True)
        bar += np.einsum("rq,rqk->rk", posterior[person, sl], probability)
        node_score[:, sl] += engine._sum_2d_by_group(probability @ k-y[:, None], red)
        del probability
    del single
    sigma_score = np.sum(posterior*(1-precision*theta**2))
    if moving:
        # Differentiate the mode equation and log scale = -log(curvature)/2.
        third = np.bincount(person, weights=np.sum(p*delta**3, axis=1), minlength=n)
        scale_term = (np.sum(posterior*node_score*(theta-mode[:, None]), axis=1)-1)/(2*curvature)
        mode_term = (np.sum(posterior*node_score, axis=1)-third*scale_term)/curvature
        bar -= p*(delta*mode_term[person, None] + (delta**2-variance[:, None])*scale_term[person, None])
        sigma_score += 2*precision*np.sum(mode*mode_term+scale_term)
    out.update(bar=bar, sigma_score=sigma_score)
    return out


def value_gradient(point, idx, cfg, sizes, quad, *, include_log_sigma, moving=True):
    params = engine.expand_params(point, sizes, cfg)
    row = evaluate(params, idx, cfg, quad, gradient=True, moving=moving)
    ones = np.ones(len(idx["person"]))
    return engine._assemble_mml_gradient_from_contractions(
        point, idx, cfg, sizes, nll=row["nll"], eff_w_sum=ones, bar_probs=row["bar"],
        slope_obs=ones, slope_row_weights=None, log_sigma_grad=row["sigma_score"],
        include_log_sigma=include_log_sigma)


def information(prepared, quad, order):
    """Independent grouped Louis sum at the person-specific nodes.

    Log sigma occurs only in the normal prior when theta is held fixed.
    The observed structural sufficient statistics cancel in the conditional
    covariance. Keep the person/score cross terms before summing people.
    """
    problem = prepared["problem"]
    cfg, idx = prepared["config"], prepared["idx"]
    point = prepared["coordinates"]
    params = engine.expand_params(point, prepared["sizes"], cfg)
    # The grouped calculation below independently computes its own likelihood
    # and posterior. Only the nodes and prior/proposal ratio are shared.
    grid = _grid(params, idx, cfg, quad)[0]
    inverse = np.argsort(order)
    theta = grid["theta"][inverse]
    design = problem.design
    n, d = len(theta), len(point)
    counts = problem.counts.tocoo()
    person = counts.row
    cell, y = np.divmod(counts.col, len(problem.k))
    if len(cell)*(d+1) > 8_000_000:
        raise ValueError("Adaptive information exceeds the synchronous memory scope")
    reduction = csr_matrix((counts.data, (person, np.arange(len(cell)))), shape=(n, len(cell)))
    base = (design @ point)[cell]
    k = problem.k
    log_joint = grid["log_mass"][inverse].copy()
    for j, x in enumerate(theta.T):
        lp = log_softmax(base + x[person, None]*k, axis=1)
        log_joint[:, j] += reduction @ lp[np.arange(len(y)), y]
    marginal = logsumexp(log_joint, axis=1)
    post = np.exp(log_joint-marginal[:, None])
    h = np.zeros((d+1, d+1))
    mean_score = np.zeros((n, d+1))
    flat = design.reshape(-1, d)
    weighted = np.zeros(design.shape[:2])
    for x, w in zip(theta.T, post.T, strict=True):
        p = softmax(base + x[person, None]*k, axis=1)
        mass = counts.data*w[person]
        mean = np.zeros((len(cell), d))
        for j in range(len(k)):
            mean += p[:, j, None]*design[cell, j]
            weighted[:, j] += np.bincount(cell, weights=mass*p[:, j], minlength=len(design))
        h[:d, :d] -= mean.T @ (mass[:, None]*mean)
        s2 = (x/quad["sd"])**2
        h[d, d] += 2*(w @ s2)
        score = np.column_stack([reduction @ mean, 1-s2])
        mean_score += w[:, None]*score
        h -= score.T @ (w[:, None]*score)
    h[:d, :d] += flat.T @ (weighted.reshape(-1, 1)*flat)
    h += mean_score.T @ mean_score
    gradient = mean_score.sum(axis=0)
    gradient[:-1] -= (problem.counts @ flat).sum(axis=0)
    eap = np.sum(post*theta, axis=1)
    sd = np.sqrt(np.sum(post*(theta-eap[:, None])**2, axis=1))
    return dict(nll=-float(marginal.sum()), gradient=gradient, information=h,
                eap=eap, sd=sd, mode=grid["mode"], scale=grid["scale"])
