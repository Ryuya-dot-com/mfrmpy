"""Rasch agreement given the observed total within a shared rating context."""
from collections import Counter, defaultdict

import numpy as np

from . import engine


NOTE = (
    "ExpectedExactPct conditions on each shared context's total using fitted Rasch facet and step "
    "parameters. With two binary ratings the total determines agreement, so this check gives no "
    "evidence of fit. PlugInExactPct reuses fitted person scores and can overstate agreement. "
    "Neither value predicts independent replication."
)


def _expected_counts(log_weights, totals):
    """Sum conditional probabilities over the histogram of observed totals.

    The person term cancels for every response vector of a given total.
    Prefix coefficients and backward sums marginalize the other ratings in
    log space. At the selected pair we add two equal scores in a single step.
    """
    n, categories = log_weights.shape
    high = categories - 1
    prefix = [np.zeros(1)]
    for row in log_weights:
        prev = prefix[-1]
        out = np.full(len(prev) + high, -np.inf)
        for k, weight in enumerate(row):
            target = out[k:k+len(prev)]
            np.logaddexp(target, prev + weight, out=target)
        prefix.append(out)
    # For each total t start with log(count[t] / partition[t]).
    end = np.full_like(prefix[-1], -np.inf)
    for t, count in totals.items():
        end[t] = np.log(count) - prefix[-1][t]
    for i in range(1, n):
        suffix = end
        for j in reversed(range(n)):
            if j == i:
                continue
            if j < i:
                left = prefix[j]
                mass = -np.inf
                for k, weight in enumerate(log_weights[i] + log_weights[j]):
                    mass = np.logaddexp(mass, weight + np.logaddexp.reduce(
                        left + suffix[2*k:2*k+len(left)]))
                yield i, j, np.exp(mass)
            if j:
                out = np.full(len(suffix) - high, -np.inf)
                for k, weight in enumerate(log_weights[j]):
                    np.logaddexp(out, suffix[k:k+len(out)] + weight, out=out)
                suffix = out


def conditional_percentages(result, facet, pairs, total_pairs):
    """Return a pooled percent and aligned pair percents only for identical units."""
    cfg = result["config"]
    if (cfg.get("method") != "JMLE" or cfg.get("model") not in ("RSM", "PCM")
            or pairs is None or pairs.empty or not total_pairs):
        return None
    prep, params = result["prep"], result["params"]
    data = prep["data"]
    idx = engine.build_indices(prep, step_facet=cfg.get("step_facet"))
    base = engine.compute_base_eta(idx, params, cfg)
    if cfg["model"] == "RSM":
        steps = np.asarray(params["steps"])[None, :]
        steps = np.broadcast_to(steps, (len(data), steps.shape[1]))
    else:
        steps = np.asarray(params["steps_mat"])[idx["step_idx"]]
    if not np.isfinite(base).all() or not np.isfinite(steps).all():
        return None
    codes = idx["facets"][facet]
    labels = list(map(str, cfg["facet_levels"][facet]))
    context = ["Person", *(f for f in cfg["facet_names"] if f != facet)]
    designs = defaultdict(Counter)
    for positions in data.groupby(context, observed=True, sort=False).indices.values():
        if len(positions) < 2:
            continue
        pos = positions[np.argsort(codes[positions])]
        panel = tuple(codes[pos])
        if len(set(panel)) != len(panel):
            return None
        # The same step rows and relative logits give the same conditional law.
        offsets = base[pos] - base[pos[0]]
        key = (panel, tuple(offsets), steps[pos].tobytes())
        designs[key][int(idx["score_k"][pos].sum())] += 1
    counts, expected = Counter(), Counter()
    for (panel, offsets, step_bytes), totals in designs.items():
        rows = np.frombuffer(step_bytes, dtype=steps.dtype).reshape(len(panel), -1)
        logits = np.cumsum(np.asarray(offsets)[:, None] - rows, axis=1)
        weights = np.column_stack((np.zeros(len(panel)), logits))
        for i, j, mass in _expected_counts(weights, totals):
            pair = tuple(sorted((labels[panel[i]], labels[panel[j]])))
            counts[pair] += sum(totals.values())
            expected[pair] += mass
    if sum(counts.values()) != total_pairs:
        return None
    values = []
    for a, b, n in zip(pairs.Element1, pairs.Element2, pairs.N, strict=True):
        pair = tuple(sorted((str(a), str(b))))
        if counts[pair] != n or not np.isfinite(expected[pair]) or not 0 <= expected[pair] <= n+1e-8:
            return None
        values.append(round(100 * expected[pair] / n, 2) if n else np.nan)
    return round(100 * sum(expected.values()) / total_pairs, 2), values
