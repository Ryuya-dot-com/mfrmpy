"""Normal intercepts for each reader-work, work and optionally person."""
from functools import lru_cache
from itertools import combinations

import numpy as np
from scipy.optimize import minimize
from scipy.special import roots_hermitenorm

from ._core.engine import normalized_rating_ids
from ._core.rater_contrast import _observed_assignments


@lru_cache(maxsize=8)
def _rule(order):
    x, w = roots_hermitenorm(order)
    # Extreme Hermite weights can underflow at high orders.
    w = w / w.sum()
    positive = w > 0
    return x[positive], np.log(w[positive])


def _normalize(x):
    top = x.max(axis=-1, keepdims=True)
    p = np.exp(x - top)
    total = p.sum(axis=-1, keepdims=True)
    return (top + np.log(total))[..., 0], p / total


class _Likelihood:
    """Group blocks by reader, observed criterion set and raw total.

    Each mark contributes a category intercept and a linear predictor.
    Conditional on the intercepts the denominator is common to all
    response patterns with the same design. Keep the actual observed
    sufficient statistics separately, including those for the steps.
    """

    def __init__(self, rows, scores, reader, criterion, maximum, task=None, *, pairs=False):
        people, readers, criteria = (np.unique(rows[f], return_inverse=True)
                                     for f in ("Person", reader, criterion))
        self.names, j = readers
        self.criteria, k = criteria
        self.n = len(people[0])
        self.effects = ("work", "impression")
        person = people[1]
        self.owners = np.arange(self.n)
        work = person
        r, c = len(self.names), len(self.criteria)
        h, task_id = 1, np.zeros_like(person)
        if task is not None:
            self.effects = ("person", "work", "impression")
            labels, task_id = np.unique(rows[task], return_inverse=True)
            h = len(labels)
            keys, work = np.unique(person*h + task_id, return_inverse=True)
            self.owners = keys // h
            self.first_work = np.flatnonzero(np.r_[True, np.diff(self.owners) != 0])
            if len(keys) == self.n:
                raise ArithmeticError("no_repeated_people")
        self.works = len(self.owners)
        if task is not None and c < 2:
            raise ArithmeticError("no_repeated_criteria")
        if c < 2 or r < 2:
            raise ArithmeticError("insufficient_blocks")
        if pairs:
            if maximum > 20 or r+c+h+maximum > 84 or r*c*h*(maximum+1) > 10_000:
                raise ArithmeticError("impression_size")
        elif (maximum > 20 or r*c*h > (128 if task is None else 256) or r+c+h-1+maximum > 64
                or r*c*h*(maximum+1) > (640 if task is None else 1024)):
            raise ArithmeticError("impression_size")
        self.scale = np.arange(maximum+1)
        y = scores.astype(int)
        hist = np.bincount(y, minlength=maximum+1)
        if not hist.all():
            raise ArithmeticError("unused_category")
        # Mean work location and both endpoint offsets are zero.
        # Reference criterion at zero, one location for each reader.
        cells, index = np.unique((task_id*r+j)*c+k, return_inverse=True)
        self.person_index, self.cell_index = person, index
        self.design = np.column_stack((np.eye(r)[cells//c % r], np.eye(c)[cells%c, 1:],
                                       np.eye(h)[cells//(r*c), 1:]))
        if np.linalg.matrix_rank(self.design) < r+c+h-2:
            raise ArithmeticError("rank_deficient")
        self.observed = np.r_[-y @ self.design[index], hist[1:-1]]
        groups = {}
        for i, a, cell, grade in zip(work, j, index, y, strict=True):
            groups.setdefault((i, a), []).append((cell, grade))
        if task is not None:
            if len(groups) == self.works:
                raise ArithmeticError("no_shared_works")
            if len(groups) == len(y):
                raise ArithmeticError("no_repeated_criteria")
        if len(groups) <= self.works or len(groups) == len(y):
            raise ArithmeticError("insufficient_blocks")
        self.blocks = len(groups)
        self.groups = groups.values()
        if pairs:
            self.cell_criterion = cells % c
            self.shared_works = int((np.bincount([key[0] for key in groups]) > 1).sum())
            return
        types = {}
        work, block = [], []
        for (i, _), marks in groups.items():
            key = (tuple(sorted(x for x, _ in marks)), sum(v for _, v in marks))
            work.append(i)
            block.append(types.setdefault(key, len(types)))
        if len(types) > 512 or self.works * len(types) > 5_000_000:
            raise ArithmeticError("impression_size")
        self.incidence = np.zeros((self.works, len(types)))
        self.incidence[work, block] = 1.
        self.mask = np.zeros((len(types), len(cells)))
        for m, (pattern, _) in enumerate(types):
            self.mask[m, list(pattern)] = 1.
        self.totals = np.array([t for _, t in types])

    def category_offsets(self, b):
        return np.r_[0., b[self.design.shape[1]:-len(self.effects)], 0.]

    def tie_check(self, b):
        """Compare exact ties at fixed pair totals. All shared random shifts cancel."""
        n = self.design.shape[1]
        offsets = self.category_offsets(b)
        by_cell = np.broadcast_to(offsets, (len(self.design), len(self.scale)))
        strata = {}
        location = self.design @ b[:n]
        maximum = self.scale[-1]
        observed = count = 0
        expected = 0.
        cache = {}
        for marks in self.groups:
            for (i, x), (j, y) in combinations(marks, 2):
                t = x + y
                if t % 2 or t == 0 or t == 2*maximum:
                    continue
                key = i, j, t
                if key not in cache:
                    a = np.arange(max(0, t-maximum), min(maximum, t)+1)
                    logp = by_cell[i,a]+by_cell[j,t-a] + (location[j]-location[i])*a
                    cache[key] = _normalize(logp)[1][len(a)//2]
                count += 1
                observed += int(x == y)
                expected += cache[key]
                if len(self.effects) == 4:
                    left, right = sorted((self.cell_criterion[i], self.cell_criterion[j]))
                    cell = strata.setdefault((left, right, t), [0, 0, 0.])
                    cell[0] += 1
                    cell[1] += int(x == y)
                    cell[2] += cache[key]
        result = dict(eligible_pairs=count, ties=observed, expected_ties=float(expected))
        if len(self.effects) == 4:
            result["tie_cells"] = [
                dict(First=str(self.criteria[i]), Second=str(self.criteria[j]), Total=int(t)+2*self.low,
                     Pairs=num, Observed=ties, Expected=float(mean), Excess=float(ties-mean))
                for (i, j, t), (num, ties, mean) in sorted(strata.items())]
        return result

    def evaluate(self, b, order):
        """Negative marginal log likelihood and analytic gradient on the same nodes."""
        if len(self.effects) == 3:
            from ._multitask import evaluate
            return evaluate(self, b, order)
        outer_order, inner_order = order if isinstance(order, tuple) else (order, order)
        work_nodes, work_logw = _rule(outer_order)
        nodes, logw = _rule(inner_order)
        outer_order, inner_order = len(work_nodes), len(nodes)
        sd = np.sqrt(np.expm1(b[-2:]))
        z = (sd[0]*work_nodes[:, None] + sd[1]*nodes).ravel()
        n = self.design.shape[1]
        eta = z - (self.design @ b[:n])[:, None]
        den, p = _normalize(eta[:, :, None]*self.scale + np.r_[0., b[n:-len(self.effects)], 0.])
        kernel = self.totals[:, None]*z - self.mask @ den
        # Integrate each reader block before multiplying blocks for one work.
        log_block, inner = _normalize(kernel.reshape(-1, outer_order, inner_order) + logw)
        log_work, outer = _normalize(self.incidence @ log_block + work_logw)
        value = self.observed @ b[:-2] + log_work.sum()
        inner *= (self.incidence.T @ outer)[:, :, None]
        mass = inner.reshape(len(self.mask), -1)
        weighted = self.mask.T @ mass
        mean = p @ self.scale.astype(float)
        expected = np.einsum("ij,ijk->k", weighted, p)
        grad = self.observed - np.r_[-(weighted*mean).sum(axis=1) @ self.design, expected[1:-1]]
        residual = (self.totals @ mass - (weighted*mean).sum(axis=0)).reshape(outer_order, inner_order)
        ds = np.array([residual.sum(axis=1) @ work_nodes, residual.sum(axis=0) @ nodes])
        return -value, -np.r_[grad, ds*(1+sd**2)/(2*sd)]


def _information(model, b, order):
    directions = np.eye(len(b))*1.e-5
    matrix = np.array([(model.evaluate(b+d, order)[1] - model.evaluate(b-d, order)[1])/2.e-5
                       for d in directions])
    return (matrix + matrix.T)/2


def _solve(model, pair):
    m = len(model.effects)
    c = np.zeros(len(model.observed)+m)
    for label, sign in zip(pair, (1, -1), strict=True):
        c[list(model.names).index(label)] = sign
    b = np.r_[np.zeros(len(model.observed)), np.log1p([1., .5] if m == 2 else [1., .5, .5])]
    # Optimize log(1+variance). A tiny positive floor keeps the SD derivative finite.
    floor = 1.e-6
    bounds = [(-30., 30.)]*len(model.observed) + [(floor, np.log(101.))]*m
    history = []
    for points in (13, 25, 49, 97, 193, 385):
        # A work with many readers can require much finer outer integration.
        inner = points
        if m == 2 and points > 49 and b[-1] < np.log(2.):
            inner = 25 if points == 97 else 49
        order = (points, inner)
        check = (2*points-1, 2*inner-1)
        if m == 3:
            order = (points,)*3
            check = (2*points-1,)*3
        size = max(len(model.mask), len(model.design)*len(model.scale))
        if m == 3 and size*np.prod(check) > 6_000_000:
            # The same blanket order can be prohibitive on large rubrics.
            # Refine near-zero shifts more slowly. Always check every axis.
            sd = np.sqrt(np.expm1(b[-3:]))
            work = 7 if sd[1] < .2 else 13 if sd[1] < .6 else 25
            inner = 5 if sd[2] < .2 else 9 if sd[2] < .8 else 13
            scale = max(1, (points-1)//96)
            order = (points, 3 if sd[1] < .025 else min(points, (work-1)*scale+1),
                     3 if sd[2] < .025 else (inner-1)*scale+1)
            check = tuple(2*q-1 for q in order)
            if points == 193 and size*np.prod(check) > 6_000_000:
                # Redirect points to a broader work or reader distribution.
                if sd[0] < .025:
                    order = (3, order[1], order[2])
                elif sd[2] > 1.:
                    order = (49, 13, 37) if sd[1] < .6 else (49, 19, 25)
                elif sd[1] > 1.:
                    order = (25, 49, 13)
                check = tuple(2*q-1 for q in order)
        if (size*np.prod(check) > 6_000_000 or model.works*np.prod(check[:-1]) > 6_000_000):
            break
        opt = minimize(model.evaluate, b, args=(order,), jac=True, bounds=bounds,
                       method="L-BFGS-B", options=dict(ftol=1.e-13, gtol=1.e-7, maxiter=400))
        if m == 3 and not opt.success and np.isfinite(opt.fun):
            opt = minimize(model.evaluate, opt.x, args=(order,), jac=True, bounds=bounds,
                           method="L-BFGS-B",
                           options=dict(ftol=1.e-13, gtol=1.e-7, maxiter=400, maxls=60))
        b = opt.x
        if not opt.success or not np.isfinite(opt.fun):
            return dict(reason="impression_convergence", history=history)
        if np.any(abs(b[:-m]) >= 30.-1.e-6) or np.any(b[-m:] >= np.log(101.)-1.e-6):
            return dict(reason="impression_limit", history=history)
        value, gradient = model.evaluate(b, check)
        boundary = b[-m:] <= 2.e-5
        projected = gradient.copy()
        projected[-m:] = np.where((b[-m:] <= floor*1.01) & (gradient[-m:] > 0), 0., gradient[-m:])
        row = dict(points=points, inner_points=inner, likelihood_change=float(abs(value-opt.fun)),
                   scaled_score=float(abs(projected).max()/np.sqrt(model.n)))
        if m == 3:
            row.update(points=order[0], inner_points=order[-1], orders=order, check_orders=check)
        history.append(row)
        if row["likelihood_change"] > .001 or row["scaled_score"] > .001:
            continue
        sd = np.sqrt(np.expm1(b[-m:]))
        report = dict(history=history, estimate=float(c @ b), work_sd=float(sd[-2]),
                      impression_sd=float(sd[-1]), loglik=float(-value),
                      works=model.works, reader_works=model.blocks, **model.tie_check(b))
        if m == 3:
            report.update(person_sd=float(sd[0]), people=model.n,
                          repeated_people=int((np.bincount(model.owners) > 1).sum()),
                          shared_works=int((model.incidence.sum(axis=1) > 1).sum()),
                          multi_criterion_blocks=sum(len(group) > 1 for group in model.groups))
        if boundary.any():
            return dict(report, reason="variance_boundary", boundary=tuple(
                name for name, flag in zip(model.effects, boundary) if flag))
        info = _information(model, b, order)
        fine = _information(model, b, check)
        if np.linalg.eigvalsh(fine)[0] <= 1.e-8 or np.linalg.cond(fine) > 1.e9:
            return dict(reason="weak_information", history=history)
        cov = np.linalg.inv(fine)
        root = np.linalg.cholesky(cov)
        row["curvature_change"] = float(np.linalg.norm(root.T @ (fine-info) @ root, 2))
        row["score_step"] = float(np.linalg.norm(root.T @ gradient))
        if m == 3:
            # First-order displacement under the finer rule. Diagnostic only.
            step = -(cov @ gradient)[-m:]*(1+sd**2)/(2*sd)
            row["sd_step"] = dict(zip(model.effects, map(float, step), strict=True))
        if row["curvature_change"] <= .02 and row["score_step"] <= .005:
            if m == 3:
                # Delta method on log(1 + variance), accounting for all nuisance parameters.
                sd_se = np.sqrt(np.diag(cov)[-m:])*(1+sd**2)/(2*sd)
                report["sd_se"] = dict(zip(model.effects, map(float, sd_se), strict=True))
            se = float(np.sqrt(c @ cov @ c))
            point = report["estimate"]
            return dict(report, reason="", se=se, lower=point-1.95996398454*se,
                        upper=point+1.95996398454*se)
    return dict(reason="impression_quadrature", history=history)


def estimate(data, person, facets, score, reader, pair, low, high, task=None, *, crossed=False, weighting="person", steps="shared"):
    rows, y, keep = _observed_assignments(data, person, facets, score, low, high)
    if not keep.all():
        return dict(reason="reconcile_roster")
    for name in rows:
        rows[name] = normalized_rating_ids(rows[name])
    if rows.duplicated().any():
        return dict(reason="repeated_cells")
    criterion, = [f for f in facets if f not in (reader, task)]
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            if crossed:
                from ._crossed import _Pairs, fit
                return fit(_Pairs(rows, y-low, reader, criterion, int(high)-int(low), task,
                                  weighting=weighting, steps=steps, low=int(low)), pair)
            model = _Likelihood(rows, y-low, reader, criterion, int(high)-int(low), task)
            return _solve(model, pair)
    except (np.linalg.LinAlgError, FloatingPointError):
        return dict(reason="weak_information")
    except ArithmeticError as error:
        return dict(reason=str(error))
