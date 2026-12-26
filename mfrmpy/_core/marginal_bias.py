"""One local logit shift with nuisance calibration held fixed.

Integrate all responses of a person together. Relative to the null posterior,
the likelihood ratio is the posterior mean of the *product* of the changed
response probabilities divided by their null probabilities.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp
from scipy.stats import chi2

from . import engine


METHOD = "person_marginal_shift_v1"


class MarginalCells:
    def __init__(self, result, idx):
        cfg, params = result["config"], result["params"]
        self.idx = idx
        self.k = np.arange(cfg["n_cat"])
        self.person = idx["person"]
        n = engine._mml_person_count(idx, cfg)
        self.base = (engine.compute_base_eta(idx, params, cfg)
                     + engine._mml_pop_mu_per_person(params, cfg, n)[self.person])
        self.grids = []
        for order in result["numerical_review"]["points"]:
            quad = engine.make_mml_quadrature(cfg, order)
            nodes, logpost = engine.posterior_grid(params, idx, cfg, quad, n)
            self.grids.append((nodes, logpost))

    def evaluate(self, grid, rows, steps, weights, bound):
        nodes, logpost = grid
        people, group = np.unique(self.person[rows], return_inverse=True)
        group = group.ravel()
        prior = logpost[people]
        y = self.idx["score_k"][rows]
        k = self.k
        # Limit temporary storage for the category dimension.
        batch = max(1, 1_000_000 // (len(k) * prior.shape[1]))

        def parts(shift):
            ll, score, var = np.zeros((3, *prior.shape))
            for start in range(0, len(rows), batch):
                s = slice(start, start+batch)
                x = nodes if nodes.ndim == 1 else nodes[:, self.person[rows[s]]].T
                eta = self.base[rows[s], None] + x + shift
                tau = steps if steps.ndim == 1 else steps[s, None, :]
                logits = eta[:, :, None] * k - tau
                norm = logsumexp(logits, axis=2)
                p = np.exp(logits - norm[:, :, None])
                mean = p @ k
                w = weights[s, None]
                # The step for the observed category cancels in the ratio.
                np.add.at(ll, group[s], w * (shift*y[s, None] - norm))
                np.add.at(score, group[s], w * (y[s, None] - mean))
                np.add.at(var, group[s], w * (p * (k - mean[:, :, None])**2).sum(axis=2))
            return ll, score, var

        baseline, score0, _ = parts(0.)
        expected = float(weights @ y - np.sum(np.exp(prior) * score0))
        def objective(b):
            ll, score, var = parts(b)
            log_joint = prior + (ll - baseline)
            ratio = logsumexp(log_joint, axis=1)
            post = np.exp(log_joint - ratio[:, None])
            g = (post * score).sum(axis=1)
            # Observed marginal information includes the missing-information term.
            info = np.sum(post * (var - (score - g[:, None])**2))
            return float(g.sum()), float(info), float(ratio.sum())

        if np.all(y == 0) or np.all(y == k[-1]):
            return dict(status="no_finite_mle", expected=expected)
        def gradient(b):
            return objective(b)[0]
        if gradient(-bound) <= 0 or gradient(bound) >= 0:
            return dict(status="search_range_limited", expected=expected)
        b = brentq(gradient, -bound, bound, xtol=1.e-12)
        g, info, gain = objective(b)
        if (not np.isfinite([g, info, gain, expected]).all() or info <= 0
                or abs(g) > 1.e-9 * max(1., weights.sum()*k[-1]) or gain < -1.e-8):
            return dict(status="stationarity_failed", expected=expected)
        return dict(status="interior", expected=expected, estimate=b, candidate=b,
                    information=info, score=g, se=1/np.sqrt(info), lr=2*max(0., gain))

    def fit(self, rows, steps, weights, bound):
        out = dict(estimate=np.nan, candidate=np.nan, expected=np.nan,
                   score=np.nan, information=np.nan, se=np.nan, lr=np.nan, p=np.nan,
                   reference_status="not_available", probabilities=None, error="",
                   ci=dict(lower=np.nan, upper=np.nan, level=.95, status="not available"))
        try:
            a, b = (self.evaluate(grid, rows, steps, weights, bound) for grid in self.grids)
            stable = (a["status"] == b["status"]
                      and abs(a["expected"]-b["expected"]) <= 1.e-5 * weights.sum()
                      and all(np.isclose(a[key], b[key], atol=1.e-4, rtol=1.e-3)
                              for key in ("estimate", "se", "lr") if key in a))
            if not stable:
                return dict(out, status="integration_unverified")
            out.update(b)
            if b["status"] == "interior" and np.all(weights == 1.):
                out.update(p=float(chi2.sf(b["lr"], 1)), reference_status="marginal_lr_candidate")
        except (ValueError, FloatingPointError, RuntimeError) as exc:
            out.update(status="calculation_failed", error=str(exc))
        return out
