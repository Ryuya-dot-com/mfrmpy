"""Independent continuous-integration checks for the sparse coverage designs."""
import argparse
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
from scipy.integrate import quad_vec
from scipy.sparse import csr_matrix
from scipy.special import softmax

study = runpy.run_path(str(Path(__file__).with_name("adaptive_coverage.py")))


def continuous_se(a, *, allow_missing_second=False):
    """Integrate the marginal likelihood and observed information at the fitted point.

    Use an independent parametrization with cumulative logits as free step
    coordinates. Center each facet by eliminating its last level. Differentiate
    the population density at fixed ability, then integrate on the real line.
    """
    data = a["input_data"]
    if allow_missing_second:
        assert data.loc[data.Score.isna(), "position"].eq(1).all()
        data = data.dropna(subset=["Score"])
    cfg = a["result"]["config"]
    params = a["result"]["params"]
    estimated = cfg["estimate_population_sd"]
    sigma = cfg["population_prior_sd"]
    pcm = cfg["model"] == "PCM"
    k = np.arange(cfg["n_cat"])
    person, ids = pd.factorize(data.Person)
    cells, profiles = pd.factorize(pd.MultiIndex.from_frame(data[cfg["facet_names"]]))
    counts = csr_matrix((np.ones(len(data)), (person, cells)), shape=(len(ids), len(profiles)))
    if allow_missing_second:
        assert np.isin(np.bincount(person), [1, 2]).all()
        assert len(ids) == a["input_data"].Person.nunique()
    else:
        assert np.array_equal(person, np.tile(np.arange(len(ids)), 2))
    steps = params["steps_mat"] if pcm else params["steps"][None, :]
    n = len(profiles)
    d = sum(len(cfg["facet_levels"][f])-1 for f in cfg["facet_names"])
    d += len(steps)*(len(k)-2)
    design = np.zeros((n, len(k), d))
    intercept = np.zeros((n, len(k)))
    start = 0
    contrast = np.zeros(d + int(estimated))
    owner = None
    for j, f in enumerate(cfg["facet_names"]):
        labels = list(cfg["facet_levels"][f])
        idx = np.array([labels.index(p[j]) for p in profiles])
        levels = len(labels)-1
        basis = np.vstack([np.eye(levels), -np.ones(levels)])
        if f == "Rater":
            contrast[start:start+levels] = basis[labels.index("R01")] - basis[labels.index("R00")]
        if pcm and f == cfg["step_facet"]:
            owner = idx
        sign = cfg["facet_signs"][f]
        design[:, :, start:start+levels] = sign*k[:, None]*basis[idx, None, :]
        intercept += sign*params["facets"][f][idx, None]*k
        start += levels
    if pcm and owner is None:
        raise ValueError("Missing step facet in the integration design")
    for i, step in enumerate(steps):
        use = owner == i if pcm else np.ones(n, dtype=bool)
        intercept[use, 1:] -= np.cumsum(step)
        design[use, 1:-1, start:start+len(k)-2] = -np.eye(len(k)-2)
        start += len(k)-2
    if start != d or not contrast.any():
        raise ValueError("Incomplete contrast design")
    flat = design.reshape(-1, d)

    def density(z):
        probs = softmax(intercept + sigma*z*k, axis=1)
        observed = probs[cells, data.Score.to_numpy(dtype=int)]
        # A missing second observation contributes a factor of one.
        likelihood = np.ones(len(ids))
        np.multiply.at(likelihood, person, observed)
        mass = likelihood*np.exp(-.5*z*z)/np.sqrt(2*np.pi)
        return mass, probs

    def integrate(fn):
        value, error, info = quad_vec(fn, -np.inf, np.inf, norm="max", epsrel=2e-10,
                                     epsabs=1e-12, full_output=True)
        assert info.success and np.isfinite(error)
        return value

    marginal = integrate(lambda z: density(z)[0])

    def derivatives(z):
        mass, probs = density(z)
        w = mass/marginal
        expected = np.einsum("ij,ijk->ik", probs, design)
        weight = counts.T @ w
        negative_score = counts @ expected
        h = np.zeros((d+int(estimated), d+int(estimated)))
        h[:d, :d] = flat.T @ ((weight[:, None]*probs).reshape(-1, 1)*flat)
        h[:d, :d] -= expected.T @ (weight[:, None]*expected)
        if estimated:
            negative_score = np.column_stack([negative_score, np.full(len(ids), 1-z*z)])
            h[d, d] = 2*z*z*w.sum()
        # Observed category sufficient statistics cancel in the conditional covariance.
        h -= negative_score.T @ (w[:, None]*negative_score)
        return np.vstack([h, w[:, None]*negative_score])

    parts = integrate(derivatives)
    m = d+int(estimated)
    information = parts[:m] + parts[m:].T @ parts[m:]
    np.linalg.cholesky(information)
    return np.sqrt(contrast @ np.linalg.solve(information, contrast)), -np.log(marginal).sum()


def check(name, rep, reference):
    df = study["dataset"](name, rep)
    a = study["fit"](name, df)
    values = study["interval"](a)
    row = reference.loc[(name, rep)]
    assert values[-1] == ""
    np.testing.assert_allclose(values[:4], row[["estimate", "se", "lower", "upper"]].astype(float),
                               rtol=0, atol=1e-9)
    se, nll = continuous_se(a)
    return dict(design=name, rep=rep, points=row.points, adaptive_se=values[1],
                continuous_se=se, relative_error=abs(values[1]/se-1),
                nll_difference=a["result"]["opt"].fun-nll)


def controls():
    for name in ("direct", "estimated"):
        df = study["dataset"](name, 0)
        n = len(df)//2
        df.loc[n:, "Rater"] = [f"R{(int(i)+2)%60:02}" for i in df.Person[n:]]
        result = study["interval"](study["fit"](name, df))
        assert result[:4] == [None]*4 and result[-1]
        print(name, "disconnected", result[-1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    df = pd.read_csv(args.path)
    study["validate"](df, complete=False)
    data = df.set_index(["design", "rep"])
    # First replicate of each design and first successful wide-SD refinement.
    refined = df[(df.design == "wide") & (df.attempts > 1) & df.reason.isna()]
    cases = [(name, 1) for name in study["DESIGNS"]]
    if not refined.empty:
        cases.append(("wide", int(refined.rep.min())))
    results = []
    for name, rep in dict.fromkeys(cases):
        row = check(name, rep, data)
        results.append(row)
        print(row, flush=True)
    pd.DataFrame(results).to_csv(args.out, index=False)
    controls()
