"""Nested integration for repeated works under a common rating scale."""
import numpy as np

from ._impression import _normalize, _rule


def evaluate(model, b, order):
    """Integrate reader, then work, then person. Reverse the same sums for scores."""
    (x, px), (y, py), (u, pu) = map(_rule, order)
    sd = np.sqrt(np.expm1(b[-3:]))
    z = (sd[0]*x[:, None] + sd[1]*y).ravel()
    v = (z[:, None] + sd[2]*u).ravel()
    n = model.design.shape[1]
    eta = v - (model.design @ b[:n])[:, None]
    den, p = _normalize(eta[:, :, None]*model.scale + np.r_[0., b[n:-3], 0.])
    kernel = model.totals[:, None]*v - model.mask @ den
    block, inner = _normalize(kernel.reshape(-1, len(z), len(u)) + pu)
    work, mid = _normalize((model.incidence @ block).reshape(-1, len(x), len(y)) + py)
    person = np.add.reduceat(work, model.first_work, axis=0)
    loglik, outer = _normalize(person + px)
    value = model.observed @ b[:-3] + loglik.sum()
    mid *= outer[model.owners, :, None]
    mass = model.incidence.T @ mid.reshape(model.works, -1)
    inner *= mass[:, :, None]
    joint = inner.reshape(len(model.mask), -1)
    weighted = model.mask.T @ joint
    mean = p @ model.scale.astype(float)
    expected = np.einsum("ij,ijk->k", weighted, p)
    grad = model.observed - np.r_[-(weighted*mean).sum(axis=1) @ model.design, expected[1:-1]]
    residual = (model.totals @ joint - (weighted*mean).sum(axis=0)).reshape(len(x), len(y), len(u))
    ds = np.array([residual.sum(axis=(1, 2)) @ x, residual.sum(axis=(0, 2)) @ y,
                   residual.sum(axis=(0, 1)) @ u])
    return -value, -np.r_[grad, ds*(1+sd**2)/(2*sd)]
