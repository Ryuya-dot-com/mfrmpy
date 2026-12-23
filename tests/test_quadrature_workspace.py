"""Numerical identities for MML work arrays, including both block boundaries."""
import numpy as np
import pytest
from scipy.special import logsumexp, softmax

from mfrmpy._core import engine, mml_adaptive


def problem(model):
    levels = ["a", "b", "c"]
    item = np.array([1, 0, 0, 2, 0, 2, 1, 1, 2])
    idx = dict(person=np.array([0, 1, 0, 2, 2, 0, 1, 3, 3]),
               score_k=np.array([1, 0, 0, 2, 3, 3, 3, 1, 0]), weight=np.ones(len(item)),
               facets={"Item": item}, step_idx=item, slope_idx=item)
    cfg = dict(method="MML", model=model, n_person=4, n_cat=4, facet_names=["Item"],
               facet_signs={"Item": -1}, facet_levels={"Item": levels},
               facet_specs={"Item": engine.build_facet_constraint(levels)},
               step_facet="Item", slope_facet="Item")
    sizes = engine.build_param_sizes(cfg)
    point = np.linspace(-.3, .25, sum(sizes.values()))
    return idx, cfg, sizes, point, engine.gauss_hermite_normal(11, 1.6)


@pytest.mark.parametrize("model", ["RSM", "PCM", "GPCM"])
def test_fixed_rule_matches_node_loop_and_preserves_inputs(model, monkeypatch):
    idx, cfg, sizes, x, rule = problem(model)
    idx["weight"] = np.linspace(.5, 1.5, len(idx["person"]))
    params = engine.expand_params(x, sizes, cfg)
    post = np.tile(rule["weights"], (cfg["n_person"], 1))
    arrays = [x, post, rule["nodes"], rule["weights"], idx["weight"], idx["score_k"],
              idx["facets"]["Item"], params["slopes"]]
    saved = [v.copy() for v in arrays]
    for v in arrays:
        v.flags.writeable = False

    def evaluate(limit):
        monkeypatch.setattr(engine, "_MML_MAX_TENSOR_ELEMENTS", limit)
        ll, _ = engine._compute_mml_person_node_loglik(idx, cfg, params, rule)
        nll, grad = engine.mfrm_loglik_mml_value_grad(x, idx, cfg, sizes, rule, include_log_sigma=True)
        expected, m_grad = engine._m_step_expected_ll_value_grad(
            x, idx, cfg, sizes, rule, post, include_log_sigma=True)
        return ll, nll, grad, expected, m_grad

    for fast, slow in zip(evaluate(10_000), evaluate(0), strict=True):
        np.testing.assert_allclose(fast, slow, rtol=2e-13, atol=2e-13)
    for v, original in zip(arrays, saved, strict=True):
        np.testing.assert_array_equal(v, original)


@pytest.mark.parametrize("model", ["RSM", "PCM"])
def test_adaptive_scores_across_blocks_and_against_category_sums(model, monkeypatch):
    idx, cfg, sizes, x, rule = problem(model)
    params = engine.expand_params(x, sizes, cfg)
    whole = mml_adaptive.evaluate(params, idx, cfg, rule, gradient=True)
    # Three nodes at a time, one row per category reduction, and a short last block.
    monkeypatch.setattr(mml_adaptive, "_BLOCK_ELEMENTS", len(idx["person"])*cfg["n_cat"]*3)
    monkeypatch.setattr(mml_adaptive, "_LOGSUMEXP_ELEMENTS", 1)
    split = mml_adaptive.evaluate(params, idx, cfg, rule, gradient=True)
    for field in whole:
        np.testing.assert_allclose(split[field], whole[field], atol=2e-13, rtol=2e-13)

    person, item = idx["person"], idx["step_idx"]
    steps = (np.r_[0., params["steps"].cumsum()] if model == "RSM" else
             np.column_stack([np.zeros(3), params["steps_mat"].cumsum(axis=1)])[item, None])
    eta = whole["theta"][person]-params["facets"]["Item"][item, None]
    logits = eta[:, :, None]*np.arange(cfg["n_cat"])-steps
    observed = logits[np.arange(len(item)), :, idx["score_k"]]-logsumexp(logits, axis=2)
    ll = np.stack([observed[person == i].sum(axis=0) for i in range(cfg["n_person"])])
    expected = softmax(whole["log_mass"]+ll, axis=1)
    np.testing.assert_allclose(whole["ll"], ll, atol=2e-13, rtol=0)
    np.testing.assert_allclose(whole["posterior"], expected, atol=2e-13, rtol=0)
    fixed = mml_adaptive.evaluate(params, idx, cfg, rule, gradient=True, moving=False)
    bar = np.einsum("rq,rqk->rk", expected[person], softmax(logits, axis=2))
    np.testing.assert_allclose(fixed["bar"], bar, atol=2e-13, rtol=0)


def test_extreme_logits_and_category_ties():
    logits = np.array([[[800., 800., -800.], [0., 0., 0.]], [[-999., 0., 2.], [8., -6., 4.]]])
    y = np.array([2, 1])
    expected = logits[np.arange(2), :, y]-logsumexp(logits, axis=2)
    np.testing.assert_array_equal(mml_adaptive._observed_log_probs(logits, y), expected)
    work = logits.copy()
    denom, prob = engine._log_denom_and_probs(work, overwrite=True)
    assert np.shares_memory(prob, work)
    np.testing.assert_allclose(denom, logsumexp(logits, axis=2))
    np.testing.assert_allclose(prob, softmax(logits, axis=2))
