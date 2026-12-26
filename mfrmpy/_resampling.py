"""Person bootstrap with calibration repeated before every residual PCA."""
import math
from numbers import Integral

import numpy as np
import pandas as pd

from ._core import desktop_analysis as desktop, engine
from ._core.presentation_order import schedule_ids
from ._double import _columns, _integer


def _components(frame, settings, axes, labels):
    from . import fit
    analysis = fit(frame, outputs=["scorefile"], **settings)
    result = analysis["result"]
    if not result["convergence"].Converged.all():
        return "nonconvergence"
    if not result["identifiability"]["inference_ready"]:
        return "identification_unverified"
    obs = analysis["diagnostics"]["obs"]
    matrix = engine._residual_matrix(obs, settings["facets"])
    core = engine._pca_core_from_residual_matrix(matrix)
    if core is None or len(core["loadings"]) != matrix.shape[1]:
        return "insufficient_residuals"
    hold = desktop.saved_pca_hold(dict(diagnostics=dict(pca=core)))
    if hold:
        return hold
    loadings = core["loadings"]
    if labels is not None:
        if not labels.equals(loadings.index):
            return "changed_columns"
    ev = core["eigenvalues"]
    tolerance = np.sqrt(np.finfo(float).eps)*max(1., ev[0])
    if axes[-1] >= len(ev) or ev[axes[-1]] <= tolerance:
        return "insufficient_rank"
    holds = desktop.pca_axis_holds(core)
    for i in axes:
        start, end = holds.get(f"PC{i+1}", (i, i+1))
        if start < axes[0] or end > axes[-1]+1:
            return "unresolved_boundary"
    vectors = loadings.to_numpy()[:, axes]/np.sqrt(ev[axes])
    resolved = np.array([f"PC{i+1}" not in holds for i in axes])
    return loadings.index, vectors, resolved, ev[axes]


def bootstrap_residual_pca(data: pd.DataFrame, *, person: str, facets: list[str],
                           score: str, rating_min: int, rating_max: int,
                           axes: tuple[int, ...], replicates: int, seed: int,
                           method: str = "JMLE") -> dict:
    """Refit an ordinary unanchored RSM within each person bootstrap sample.

    Sample independently within assignment patterns, preserving all rows
    of a selected person under a fresh ID. Request consecutive one-based
    axes. Compare spaces even when individual axes inside them are tied.
    Top-share ties split one vote. All summaries are exploratory.
    """
    if not isinstance(facets, (list, tuple)) or not facets or method not in ("JMLE", "MML"):
        raise ValueError("Use ordinary facets and method JMLE or MML")
    _columns(data, person, score, *facets)
    if (not isinstance(axes, (list, tuple)) or not axes
            or any(isinstance(i, bool) or not isinstance(i, Integral) or i < 1 for i in axes)
            or any(b-a != 1 for a, b in zip(axes, axes[1:]))):
        raise ValueError("Use consecutive positive axis numbers")
    repeats = _integer(replicates, "replicates")
    rng = np.random.default_rng(_integer(seed, "seed", 0))
    frame = data[[person, *facets, score]].reset_index(drop=True).copy()
    if frame.empty or frame[score].isna().any() or frame[score].astype(str).str.strip().eq("").any():
        raise ValueError("Supply the observed ratings with complete IDs and scores")
    for col in [person, *facets]:
        frame[col] = schedule_ids(frame[col])
    if frame.duplicated([person, *facets]).any():
        raise ValueError("Resolve repeated person by facet cells before resampling")
    strata = {}
    assignments = list(frame[list(facets)].itertuples(index=False, name=None))
    for indices in frame.groupby(person, sort=True).indices.values():
        key = tuple(sorted(assignments[i] for i in indices))
        strata.setdefault(key, []).append(indices)
    settings = dict(person=person, facets=list(facets), score=score, rating_min=rating_min,
                    rating_max=rating_max, method=method)
    ix = np.asarray(axes, int)-1
    reference = _components(frame, settings, ix, None)
    result = dict(replicates=repeats, returned=0, strata=len(strata),
                  singletons=sum(len(s) == 1 for s in strata.values()),
                  axes=tuple(axes), draws=pd.DataFrame(), contributions=pd.DataFrame())
    if isinstance(reference, str):
        return dict(result, status=reference)
    if len(strata) == result["singletons"]:
        return dict(result, status="no_exchangeable_persons")
    labels, basis, resolved, ev = reference
    result["eigenvalues"] = ev.tolist()
    draws, projections, votes = [], [], []
    for i in range(repeats):
        parts = [pool[j] for pool in strata.values() for j in rng.integers(len(pool), size=len(pool))]
        sample = frame.iloc[np.concatenate(parts)].reset_index(drop=True)
        sample[person] = np.repeat(np.arange(len(parts)), [len(p) for p in parts]).astype(str)
        row = dict(replicate=i+1)
        draws.append(row)
        try:
            draw = _components(sample, settings, ix, labels)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            row.update(status="refit_failed", reason=str(exc))
            continue
        if isinstance(draw, str):
            row.update(status=draw)
            continue
        _, vectors, identifiable, _ = draw
        cross = basis.T @ vectors
        cosines = np.linalg.svd(cross, compute_uv=False)
        row.update(status="estimated", max_angle_degrees=math.degrees(math.acos(np.clip(cosines[-1], 0., 1.))))
        for axis, cosine, valid in zip(axes, np.diag(cross), resolved & identifiable):
            row[f"PC{axis}_abs_cosine"] = abs(cosine) if valid else np.nan
        projection = np.sum(vectors**2, axis=1)
        top = np.isclose(projection, projection.max(), rtol=1e-10, atol=1e-12)
        projections.append(projection)
        votes.append(top/top.sum())
    result.update(returned=len(votes), draws=pd.DataFrame(draws))
    if not votes:
        return dict(result, status="no_valid_refits")
    result["contributions"] = pd.DataFrame(dict(combination=labels,
        original=np.sum(basis**2, axis=1), mean_projection=np.mean(projections, axis=0),
        top_share=np.mean(votes, axis=0)))
    return dict(result, status="estimated" if len(votes) == repeats else "partial")
