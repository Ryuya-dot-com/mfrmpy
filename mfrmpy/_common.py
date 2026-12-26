"""Same works scored by both panels, conditional on each pair total."""
import numpy as np


# Each row represents a possible first/second score pair. Totals 0 and 4
# have only one possible split and contribute no conditional information.
_I, _J = np.array([(0, 1), (1, 0), (0, 2), (1, 1), (2, 0), (1, 2), (2, 1)]).T
_STRATUM = _I + _J - 1
_START = [0, 2, 5]
_DESIGN = np.column_stack((_I == 1, _J == 1, -_I)).astype(float)
_INDEX = [2, 5, 6]  # first step, second step, first minus second severity


def support(table):
    """A finite severity estimate needs room in both directions at fixed totals."""
    counts = table[_I, _J]
    totals = np.add.reduceat(counts, _START)
    out = dict(n=int(table.sum()), informative=int(counts.sum()),
               by_total=[int(table[0, 0]), *totals.astype(int).tolist(), int(table[2, 2])],
               pair_counts=table.astype(int).tolist())
    if not counts.sum():
        out["status"] = "no_common_information"
    elif not counts[[1, 3, 4, 6]].sum() or not counts[[0, 2, 3, 5]].sum():
        out["status"] = "common_separation"
    else:
        out["status"] = "supported"
    return out


def conditional(theta, table):
    """Loss, score and information for separate, independent calibration works."""
    counts = table[_I, _J]
    totals = np.add.reduceat(counts, _START)
    eta = _DESIGN @ theta[_INDEX]
    # Parameters are bounded by the profile search. Normalize each total separately.
    mass = np.exp(eta)
    denominator = np.add.reduceat(mass, _START)
    probs = mass/denominator[_STRATUM]
    expected = totals[_STRATUM]*probs
    means = np.add.reduceat(probs[:, None]*_DESIGN, _START, axis=0)
    centered = _DESIGN-means[_STRATUM]
    gradient = np.zeros(7)
    info = np.zeros((7, 7))
    gradient[_INDEX] = (expected-counts) @ _DESIGN
    info[np.ix_(_INDEX, _INDEX)] = (centered.T*expected) @ centered
    return -counts @ np.log(probs), gradient, info


def joint_support(missing, table):
    """Detect rays that improve any observed logit without hurting another.

    Coordinates are local location and step for each population, then
    severity difference. At fixed variance a location shift changes every
    latent node by the same amount. Ties between observed categories must
    persist, in both the population and the conditional calibration rows.
    """
    from scipy.optimize import linprog

    rows = []
    for g, absent in enumerate(missing):
        scores = np.zeros((3, 5))
        scores[:, 2*g:2*g+2] = [[0, 0], [1, 1], [2, 0]]
        for k in range(3):
            if k not in absent:
                rows.extend(scores-scores[k])
    design = np.zeros((len(_I), 5))
    design[:, [1, 3, 4]] = _DESIGN
    for k in np.flatnonzero(table[_I, _J]):
        rows.extend(design[_STRATUM == _STRATUM[k]]-design[k])
    matrix = np.unique(rows, axis=0)
    if np.linalg.matrix_rank(matrix) < 5:
        return "joint_rank_deficient"
    lp = linprog(matrix.sum(0), A_ub=matrix, b_ub=np.zeros(len(matrix)),
                 bounds=(-1, 1), method="highs")
    if not lp.success:
        return "support_unresolved"
    return "joint_separation" if lp.fun < -1e-7 else "supported"
