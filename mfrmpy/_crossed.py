"""Person-weighted pairwise likelihood for persistent and work-specific shifts."""
from itertools import combinations

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

from ._impression import _Likelihood, _information, _normalize, _rule


# Columns are person, reader-by-person, work, reader-by-work.
# Rows are indexed by same task + 2 * same reader within a person.
_SHARED = np.array([[1, 0, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1]])
_LABELS = ("different_reader_task", "shared_work", "returning_reader", "within_reader_work")


def returns(data, planned, person, facets, score, reader, task, audit, low, high):
    """Describe assignment losses using complete keys, including explicit blank grades."""
    import pandas as pd
    from ._core.engine import _blank_or_na_mask, normalized_rating_ids
    from ._core.rater_contrast import _planned_rows

    def keys(frame):
        raw = _planned_rows(frame, person, facets)
        return raw.apply(normalized_rating_ids).reset_index(drop=True)

    roster = keys(planned)
    if roster.duplicated().any():
        raise ValueError("Supply a planned roster with one row per person, task, reader and criterion")
    if audit["excluded_rows"] and any(_blank_or_na_mask(data[col]).any() for col in [person, *facets]):
        return dict(verified=False)
    actual = keys(data) if len(data) else roster.iloc[:0]
    blank = _blank_or_na_mask(data[score]).to_numpy()
    if (actual.duplicated().any() or blank.sum() != audit["excluded_rows"] or
            not pd.MultiIndex.from_frame(actual).isin(pd.MultiIndex.from_frame(roster)).all()):
        return dict(verified=False)
    observed = actual.loc[~blank]
    block = ["Person", task, reader]
    expected = roster.groupby(block).size()
    received = observed.groupby(block).size().reindex(expected.index, fill_value=0)

    # Align values to the pre-scoring plan, including omitted rows. The
    # reference mean excludes the focal mark even when it was returned.
    criterion, = [f for f in facets if f not in (reader, task)]
    values = pd.Series(pd.to_numeric(data.loc[~blank, score]).to_numpy(dtype=float),
                       index=pd.MultiIndex.from_frame(observed))
    grades = values.reindex(pd.MultiIndex.from_frame(roster)).reset_index(drop=True)
    by_block = grades.groupby([roster[col] for col in block])
    others = by_block.transform("count") - grades.notna().astype(int)
    reference = (by_block.transform("sum") - grades.fillna(0))/others.where(others > 0)
    table = []
    for label, idx in roster.groupby(criterion).groups.items():
        marked = grades.loc[idx]
        missing = marked.isna()
        absent = reference.loc[idx][missing].dropna()
        present = reference.loc[idx][~missing].dropna()
        table.append(dict(Criterion=label, Planned=len(idx), Missing=int(missing.sum()),
                          NoOtherWhenMissing=int(missing.sum())-len(absent),
                          OtherCountWhenMissing=len(absent), OtherCountWhenReturned=len(present),
                          OtherMeanWhenMissing=float(absent.mean()) if len(absent) else None,
                          OtherMeanWhenReturned=float(present.mean()) if len(present) else None,
                          MinimumMean=float(marked.fillna(low).mean()),
                          MaximumMean=float(marked.fillna(high).mean())))
    audit["returns_by_criterion"] = table

    def returning(frame):
        repeated = frame.groupby(["Person", reader])[task].nunique().gt(1)
        return set(repeated[repeated].index.get_level_values(0))

    return dict(verified=True, lost_people=roster.Person.nunique()-observed.Person.nunique(),
                lost_reader_works=int((received == 0).sum()),
                partial_reader_works=int(((received > 0) & (received < expected)).sum()),
                lost_returning_people=len(returning(roster)-returning(observed)))


class _Pairs(_Likelihood):
    def __init__(self, rows, scores, reader, criterion, maximum, task, *, weighting="person", steps="shared", low=0):
        super().__init__(rows, scores, reader, criterion, maximum, task, pairs=True)
        self.effects = ("person", "persistent", "work", "impression")
        self.steps, self.low = steps, low
        self.step_group = self.cell_criterion if steps == "criterion" else np.zeros(len(self.design), int)
        if steps == "criterion":
            if maximum == 1:
                raise ArithmeticError("binary_steps")
            # Keep the two endpoint offsets at zero within each criterion.
            size = len(self.criteria)*(maximum+1)
            counts = np.bincount(self.step_group[self.cell_index]*(maximum+1) + scores.astype(int),
                                 minlength=size).reshape(-1, maximum+1)
            if not counts.all():
                raise ArithmeticError("unused_criterion_category")
            self.observed = np.r_[self.observed[:self.design.shape[1]], counts[:, 1:-1].ravel()]
            if len(self.observed)+4 > 96:
                raise ArithmeticError("impression_size")
        repetitions = rows.groupby(["Person", reader], observed=True)[task].nunique().gt(1)
        self.returns = {str(a): int(n) for a, n in repetitions.groupby(level=1).sum().items()}
        by_person = [[] for _ in range(self.n)]
        for i, a, t, cell, grade in zip(self.person_index, rows[reader], rows[task],
                                       self.cell_index, scores.astype(int), strict=True):
            by_person[i].append((a, t, cell*(maximum+1)+grade))
        if sum(len(m)**2 for m in by_person) > 2_000_000:
            raise ArithmeticError("impression_size")
        cases = {}
        people, indices, weights = [], [], []
        support = np.zeros((self.n, 4), dtype=int)
        for i, marks in enumerate(by_person):
            if len(marks) == 1:
                people.append(i)
                indices.append(cases.setdefault((4, marks[0][2], -1), len(cases)))
                weights.append(1.)
                continue
            weight = 2/(len(marks)*(len(marks)-1))
            for (a, t, x), (b, u, y) in combinations(marks, 2):
                kind = int(t == u) + 2*int(a == b)
                support[i, kind] += 1
                people.append(i)
                indices.append(cases.setdefault((kind, min(x,y), max(x,y)), len(cases)))
                weights.append(weight)
        self.units = csr_matrix((weights, (people, indices)), shape=(self.n, len(cases)))
        if weighting == "rating":
            counts = np.bincount(self.person_index)
            self.units = self.units.multiply((counts/counts.mean())[:, None]).tocsr()
        # Dense products over every possible pair can dwarf the observed panel.
        cells = len(self.design)*len(self.scale)
        self.wide = cells**2*(len(self.observed)+4) > 4_000_000
        self.weighting = weighting
        self.weights = np.asarray(self.units.sum(axis=0)).ravel()
        kind, self.left, self.right = np.array(list(cases)).T
        self.parts = [np.flatnonzero(kind == i) for i in range(5)]
        self.support = {label: dict(people=int(np.count_nonzero(col)), pairs=int(col.sum()))
                        for label, col in zip(_LABELS, support.T, strict=True)}

    def category_offsets(self, b):
        if self.steps == "shared":
            return super().category_offsets(b)
        inner = b[self.design.shape[1]:-4].reshape(len(self.criteria), -1)
        return np.pad(inner, ((0, 0), (1, 1)))[self.step_group]

    def probabilities(self, b, order):
        """Joint probabilities and their derivatives on the same Gaussian rule."""
        if self.wide:
            from ._wide_pairs import project
            return project(self, b, order, individual=True)
        nodes, logw = _rule(order)
        w = np.exp(logw)
        v = np.expm1(b[-4:])
        n = self.design.shape[1]
        shift = self.design @ b[:n]
        offsets = self.category_offsets(b)
        if self.steps == "criterion":
            offsets = offsets[:, None, None, :]
        out = np.empty(len(self.weights))
        jac = np.empty((len(out), len(b)))
        for kind, group in enumerate(self.parts):
            if not len(group):
                continue
            common = _SHARED[min(kind, 3)]
            s = np.sqrt(common @ v)
            r = np.sqrt((1-common) @ v)
            independent = nodes if r else np.zeros(1)
            pw = w if r else np.ones(1)
            z = s*nodes[:,None] + r*independent
            eta = z - shift[:,None,None]
            p = _normalize(eta[...,None]*self.scale + offsets)[1]
            weighted = p*pw[:,None]
            f = weighted.sum(axis=2)
            slope = weighted*(self.scale - (p @ self.scale.astype(float))[...,None])
            grad = slope.sum(axis=2)
            d = np.empty((*f.shape, len(b)))
            d[...,:n] = -grad[...,None]*self.design[:,None,None,:]
            intercept = (f[...,None]*np.eye(len(self.scale))[:,1:-1]
                         - np.einsum("cxyk,cxyl->cxkl", weighted, p[...,1:-1]))
            if self.steps == "shared":
                d[...,n:-4] = intercept
            else:
                d[...,n:-4] = 0.
                blocks = d[...,n:-4].reshape(*f.shape, len(self.criteria), len(self.scale)-2)
                blocks[np.arange(len(f)), :, :, self.step_group, :] = intercept
            shared = grad*nodes[:,None]/(2*s)
            separate = np.einsum("cxyk,y->cxk", slope, independent)/(2*r) if r else 0.
            d[...,-4:] = np.where(common, shared[...,None],
                                   np.expand_dims(separate, -1))*(1+v)
            # Integrate products of conditional grade probabilities. A singleton
            # contributes its univariate probability with the same total variance.
            f = f.transpose(0,2,1).reshape(-1,len(w))
            d = d.transpose(0,2,3,1).reshape(-1,len(b),len(w))
            a = self.left[group]
            if kind == 4:
                out[group] = (f @ w)[a]
                jac[group] = (d @ w)[a]
                continue
            other = self.right[group]
            fw = f*w
            out[group] = (fw @ f.T)[a,other]
            direction = d @ fw.T
            jac[group] = direction[a,:,other] + direction[other,:,a]
        if not np.all(out > 0):
            raise FloatingPointError
        return out, jac

    def evaluate(self, b, order):
        if self.wide:
            from ._wide_pairs import project
            return project(self, b, order, individual=False)
        p, d = self.probabilities(b, order)
        return -self.weights @ np.log(p), -(self.weights/p) @ d


def fit(model, pair):
    support = model.support
    for key, reason in zip(_LABELS, ("no_cross_link", "no_shared_works", "no_returning_reader",
                                     "no_repeated_criteria"), strict=True):
        if not support[key]["people"]:
            return dict(reason=reason, support=support, returning_by_reader=model.returns)
    b = np.r_[np.zeros(len(model.observed)), np.log1p([1., .36, .49, .36])]
    c = np.zeros_like(b)
    for name, sign in zip(pair, (1,-1), strict=True):
        c[list(model.names).index(name)] = sign
    floor = 1.e-6
    bounds = [(-30.,30.)]*len(model.observed)+[(floor,np.log(101.))]*4
    history = []
    report = dict(steps=model.steps, weighting=model.weighting, history=history, support=support,
                  returning_by_reader=model.returns, integration="hermite_projection" if model.wide else "nested",
                  people=model.n, works=model.works,
                  reader_works=model.blocks, repeated_people=int((np.bincount(model.owners)>1).sum()),
                  shared_works=model.shared_works,
                  multi_criterion_blocks=sum(len(group)>1 for group in model.groups))
    scale = model.n if model.wide else 1

    def objective(x, order):
        value, score = model.evaluate(x, order)
        return value/scale, score/scale

    for order in (13,25,49,97,193):
        check = 2*order-1
        cells = len(model.design)*len(model.scale)
        if model.wide and order < 49:
            continue
        if not model.wide and max(cells*check**2, cells**2*len(b), cells*check*len(b)) > 4_000_000:
            break
        opt = minimize(objective, b, args=(order,), method="L-BFGS-B", jac=True,
                       bounds=bounds, options=dict(ftol=1.e-13, gtol=1.e-7/scale, maxiter=400,
                                                   maxls=60, maxcor=30 if model.wide else 10))
        b = opt.x
        if not opt.success or not np.isfinite(opt.fun):
            return dict(report, reason="impression_convergence")
        if np.any(abs(b[:-4]) >= 30.-1.e-6) or np.any(b[-4:] >= np.log(101.)-1.e-6):
            return dict(report, reason="impression_limit")
        value, g = model.evaluate(b, check)
        projected = g.copy()
        projected[-4:] = np.where((b[-4:] <= floor*1.01) & (g[-4:] > 0), 0., g[-4:])
        row = dict(points=order, likelihood_change=float(abs(opt.fun*scale-value)),
                   scaled_score=float(abs(projected).max()/np.sqrt(model.n)))
        history.append(row)
        if row["likelihood_change"] > .001 or row["scaled_score"] > .001:
            continue
        sd = np.sqrt(np.expm1(b[-4:]))
        # Small changes in variance can move an SD across the boundary
        # even when the overall objective barely changes. Refine the fit
        # before deciding whether an interval is available.
        if min(sd) < .1 and (order < 49 or row["scaled_score"] > 1.e-5):
            continue
        point = dict(report, estimate=float(c @ b), composite_loglik=float(-value),
                     **{key+"_sd":float(x) for key,x in zip(model.effects,sd,strict=True)},
                     **model.tie_check(b))
        offsets = model.category_offsets(b)
        if model.steps == "criterion":
            first = np.unique(model.step_group, return_index=True)[1]
            point["centered_steps"] = {str(label): (-np.diff(offsets[index])).tolist()
                                       for label, index in zip(model.criteria, first, strict=True)}
        else:
            point["centered_steps"] = {"shared": (-np.diff(offsets)).tolist()}
        # A positive slope of the negative objective means that increasing
        # this variance alone makes the fit worse. This is not a test.
        point["variance_diagnostics"] = [
            dict(Component=key, SD=float(s), AtFloor=bool(x <= floor*1.01),
                 NearZero=bool(x <= 2.e-5), LossSlope=float(grad/np.exp(x)))
            for key, x, s, grad in zip(model.effects, b[-4:], sd, g[-4:], strict=True)]
        boundary = tuple(key for key,x in zip(model.effects,b[-4:],strict=True) if x <= 2.e-5)
        if boundary:
            return dict(point, reason="variance_boundary", boundary=boundary)
        if min(x["people"] for x in support.values()) < 2:
            return dict(point, reason="single_replication")
        if model.n <= len(b):
            return dict(point, reason="few_clusters")
        h = _information(model, b, check)
        if np.linalg.eigvalsh(h)[0] <= 1.e-8 or np.linalg.cond(h) > 1.e9:
            return dict(report, reason="weak_information")
        bread = np.linalg.inv(h)
        root = np.linalg.cholesky(bread)
        row["score_step"] = float(np.linalg.norm(root.T @ g))
        row["curvature_change"] = float(np.linalg.norm(root.T @ (h-_information(model,b,order)) @ root, 2))
        if row["score_step"] > .005 or row["curvature_change"] > .02:
            continue
        p, d = model.probabilities(b, check)
        scores = model.units @ (d/p[:,None])
        if np.linalg.matrix_rank(scores-scores.mean(axis=0)) < len(b):
            return dict(point, reason="few_clusters")
        # H is for the sum of person objectives, hence n times the sample
        # covariance of the individual influences estimates H^-1 J H^-1.
        influence = scores @ bread
        cov = np.cov(influence, rowvar=False)*model.n
        se = float(np.sqrt(c @ cov @ c))
        sd_se = np.sqrt(np.diag(cov)[-4:])*(1+sd**2)/(2*sd)
        return dict(point, reason="", se=se, lower=point["estimate"]-1.95996398454*se,
                    upper=point["estimate"]+1.95996398454*se,
                    sd_se=dict(zip(model.effects,map(float,sd_se),strict=True)))
    return dict(report, reason="impression_quadrature")
