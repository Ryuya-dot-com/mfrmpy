"""Symmetric search coordinates for sum-constrained JMLE locations."""

from itertools import groupby

import numpy as np


def location_transform(config, sizes):
    """Map search increments to stored increments without a dense basis.

    B = [I; -1'] expands a block of k free values. Its Gram matrix
    I + 11' has eigenvalue k+1 along the mean and 1 on contrasts.
    B (B'B)^(-1/2) is an isometry. The same symmetric transform pulls
    the gradient back. For interactions apply it along both margins.
    """
    from . import engine

    slices = engine._build_param_slices(sizes)
    axes = []
    origin = np.zeros(sum(sizes.values()))
    for key in ["theta", *config["facet_names"]]:
        spec = config["theta_spec"] if key == "theta" else config["facet_specs"][key]
        if not sizes[key] or not (spec["centered"] or any(spec["groups"])):
            continue
        labels = engine._constraint_free_labels_for_identifiability(spec)
        offset = slices[key].start
        # A group-mean target is shared equally among its non-fixed
        # members at the start, including the derived member.
        base = engine.expand_facet_with_constraints(np.zeros(sizes[key]), spec)
        baseline = dict(zip(spec["levels"], base))
        for derived, members in groupby(labels, key=lambda row: row["DerivedCounterpart"]):
            k = sum(1 for _ in members)
            if derived:
                part = slice(offset, offset+k)
                origin[part] = baseline[derived] / (k+1)
                axes.append((part, (k,), 0))
            offset += k
    for key, spec in config.get("interaction_specs", {}).items():
        shape = (spec["n_levels_a"]-1, spec["n_levels_b"]-1)
        axes.extend((slices[key], shape, axis) for axis in (0, 1))

    def transform(vector, *, inverse=False):
        result = np.array(vector, dtype=float, copy=True)
        for part, shape, axis in axes:
            block = result[part].reshape(shape)
            scale = np.sqrt(shape[axis]+1.)
            block += ((scale if inverse else 1./scale)-1.) * block.mean(axis=axis, keepdims=True)
        return result

    return origin, transform
