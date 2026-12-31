"""Gaussian pair integrals for wide panels, restricted to the observed pairs."""
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix

from ._impression import _normalize, _rule
from ._crossed import _SHARED


@lru_cache(maxsize=4)
def _basis(order):
    # Normalized probabilists' Hermite polynomials times quadrature weights.
    x, logw = _rule(order)
    h = np.empty((len(x), order))
    h[:, 0] = np.exp(logw)
    h[:, 1] = h[:, 0]*x
    for j in range(2, order):
        h[:, j] = (x*h[:, j-1] - np.sqrt(j-1)*h[:, j-2])/np.sqrt(j)
    return x, h


def _dots(a, b, i, j):
    out = np.empty(len(i))
    for start in range(0, len(i), 4096):
        block = slice(start, start+4096)
        out[block] = np.einsum("ij,ij->i", a[i[block]], b[j[block]])
    return out


def project(model, b, order, *, individual):
    """Use E[h_j(X) h_k(Y)] = I(j=k) rho**j for standard normal pairs.

    The joint probability is the dot product of two sets of marginal
    coefficients with powers of the shared variance fraction. For a
    perfectly shared shift the discrete sum recovers the one-node-axis
    quadrature by orthogonality. Check against a finer rule in the solver.
    """
    x, basis = _basis(order)
    v = np.expm1(b[-4:])
    total = v.sum()
    n, grades = model.design.shape[1], len(model.scale)
    z = np.sqrt(total)*x
    eta = z - (model.design @ b[:n])[:, None]
    intercepts = model.category_offsets(b)
    if model.steps == "criterion":
        intercepts = intercepts[:, None, :]
    p = _normalize(eta[..., None]*model.scale + intercepts)[1]
    count = len(p)*grades

    def transform(values):
        return values.transpose(0, 2, 1).reshape(count, -1) @ basis

    f = transform(p)
    prob = np.empty(len(model.weights))
    if individual:
        jac = np.zeros((len(prob), len(b)))
        slope = p*(model.scale - (p @ model.scale.astype(float))[..., None])
        location = transform(-slope)
        variance = transform(slope*z[None, :, None]/(2*total))
        offsets = [transform(-p*p[:, :, k:k+1]) for k in range(1, grades-1)]
    else:
        adjoint = np.zeros_like(f)
        cov_grad = np.zeros(4)

    for kind, group in enumerate(model.parts):
        if not len(group):
            continue
        a, other = model.left[group], model.right[group]
        if kind == 4:
            prob[group] = f[a, 0]
            if individual:
                jac[group, :n] = location[a, 0, None]*model.design[a//grades]
                jac[group, -4:] = variance[a, 0, None]*(1+v)
                for k, d in enumerate(offsets, 1):
                    jac[group, n+k-1+(grades-2)*model.step_group[a//grades]] = d[a, 0]+(a % grades == k)*prob[group]
            else:
                np.add.at(adjoint[:, 0], a, model.weights[group]/prob[group])
            continue
        common = _SHARED[kind]
        rho = common @ v/total
        powers = rho**np.arange(order)
        prime = np.r_[0., np.arange(1, order)*powers[:-1]]
        scaled = f*powers
        mass = prob[group] = _dots(f, scaled, a, other)
        if not np.all(mass > 0):
            raise FloatingPointError
        if individual:
            for i, j in ((a, other), (other, a)):
                jac[group, :n] += _dots(location, scaled, i, j)[:, None]*model.design[i//grades]
                jac[group, -4:] += _dots(variance, scaled, i, j)[:, None]*(1+v)
                for k, d in enumerate(offsets, 1):
                    jac[group, n+k-1+(grades-2)*model.step_group[i//grades]] += _dots(d, scaled, i, j)+(i % grades == k)*mass
            jac[group, -4:] += _dots(f, f*prime, a, other)[:, None]*(common-rho)*(1+v)/total
        else:
            # Differentiate the sum without building a cases-by-parameters tensor.
            edges = csr_matrix((model.weights[group]/mass, (a, other)), shape=(count, count))
            right = edges @ f
            cov_grad += (np.einsum("ij,ij,j->", right, f, prime)/total)*(common-rho)
            adjoint += (right + edges.T @ f)*powers

    if individual:
        return prob, jac
    back = (adjoint @ basis.T).reshape(len(p), grades, -1).transpose(0, 2, 1)
    logits = p*(back - np.sum(p*back, axis=2, keepdims=True))
    grad = logits @ model.scale.astype(float)
    cov_grad += grad.sum(axis=0) @ z/(2*total)
    if model.steps == "criterion":
        steps = np.zeros((len(model.criteria), grades-2))
        np.add.at(steps, model.step_group, logits.sum(axis=1)[:, 1:-1])
    else:
        steps = logits.sum(axis=(0, 1))[1:-1]
    score = np.r_[-grad.sum(axis=1) @ model.design, steps.ravel(), cov_grad*(1+v)]
    return -model.weights @ np.log(prob), -score
