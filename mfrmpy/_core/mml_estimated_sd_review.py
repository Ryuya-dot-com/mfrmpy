"""Same-point numerical review for ordinary estimated-SD MML, without refitting.

Mirror of :mod:`mfrmpy._core.mml_fixed_sd_review` for fits whose population
SD was estimated by an ordinary engine (EM Bock-Aitkin M-step or the
Direct/Hybrid log-SD coordinate). The SD is an estimated nuisance parameter
here, so the review keeps the full joint (structural + log-SD) gradient and
Louis information: stationarity is assessed on all coordinates, and the
covariance released to general tables is the structural block of the full
inverse, which is the nuisance-adjusted structural covariance. The joint
(grouped-kernel) engine keeps its own qualification path and is excluded.

This is a same-point sensitivity check, not an integration error bound or a
coverage certificate.
"""
from copy import deepcopy
import hashlib
import importlib.metadata
import operator
from pathlib import Path
import sys

import numpy as np

from . import engine, mml_joint
from . import mml_fixed_sd_review as fixed_review
from .structural_intervals import POLICY


def prepare_estimated_sd_check(result):
    """Validate and identify an estimated-SD fitted result without evaluating."""
    cfg, prep = deepcopy(result['config']), deepcopy(result['prep'])
    if cfg.get('method') != 'MML' or cfg.get('model') not in ('RSM', 'PCM'):
        raise ValueError('The estimated-SD review requires MML RSM or PCM')
    if not cfg.get('estimate_population_sd'):
        raise ValueError('Population SD must be estimated for this review')
    if cfg.get('mml_engine') == 'joint':
        raise ValueError('Joint MML retains its own numerical qualification path')
    q = cfg.get('quad_points')
    if isinstance(q, (bool, np.bool_)):
        raise ValueError('Quadrature order must be an integer')
    q = operator.index(q)
    if not 3 <= q <= 121:
        raise ValueError('The synchronous review supports fitted GH orders 3–121')
    sigma = cfg.get('estimated_population_sd')
    if isinstance(sigma, (bool, np.bool_)) or not np.isfinite(sigma) or not .05 <= float(sigma) <= 10:
        raise ValueError('The estimated-SD review requires a fitted SD in [0.05, 10]')
    sigma = float(sigma)
    if float(engine.get_population_prior_sd(cfg)) != sigma:
        raise ValueError('Fitted population SD disagrees with the recorded estimate')
    if prep['facet_names'] != cfg['facet_names']:
        raise ValueError('Prepared facets disagree with the fitted model')
    data = prep['data']
    if not len(data):
        raise ValueError('Same-point GH comparison requires observed responses')
    for facet in ['Person', *cfg['facet_names']]:
        levels = list(prep['levels'][facet])
        if (list(data[facet].cat.categories) != levels or data[facet].isna().any()
                or set(data[facet].astype(str)) != set(levels)):
            raise ValueError('Prepared category order or observed levels disagree with the fitted level map')
        if facet != 'Person' and (levels != list(cfg['facet_levels'][facet])
                                  or levels != list(cfg['facet_specs'][facet]['levels'])):
            raise ValueError('Configuration and prepared facet levels disagree')
    if cfg['n_person'] != len(prep['levels']['Person']):
        raise ValueError('Person count disagrees with observed levels')
    raw = np.asarray(data['Score'], dtype=float) - cfg['rating_min']
    if not np.isin(raw, np.arange(cfg['n_cat'])).all() or not np.array_equal(raw, data[prep.get('score_index_col', 'score_k')]):
        raise ValueError('Prepared scores disagree with original responses')
    sizes = engine.build_param_sizes(cfg)
    point = np.asarray(result['opt'].x, dtype=float).copy()
    if point.shape != (sum(sizes.values()),) or not np.isfinite(point).all():
        raise ValueError('Structural coordinates are nonfinite or inconsistent')
    if not len(point):
        raise ValueError('The numerical review requires free structural coordinates')
    # Bound arrays BEFORE constructing the grouped counts/design. Distinct
    # observed facet combinations bound the number of grouped cells from above.
    cells = len(data[cfg['facet_names']].drop_duplicates())
    if (max(121, 2*q-1) * cells * cfg['n_cat'] * (len(point)+1) > 8_000_000
            or cfg['n_person'] * cells * cfg['n_cat'] > 2_000_000
            or len(data)*cfg['n_cat']*(len(point)+1) > 8_000_000
            or cfg['n_person']*max(121, 2*q-1)*(len(point)+1) > 8_000_000
            or (len(point)+2)**2 > 8_000_000):
        raise ValueError('Information calculation exceeds the synchronous memory scope')
    # This constructor checks unit weights, simple centering, anchors, dummy
    # facets, regression and penalties. It evaluates no likelihood or optimizer.
    problem = mml_joint.GroupedMmlLikelihood(data, cfg, allow_all_centered=True)
    if problem.dimension != len(point)+1:
        raise ValueError('Grouped design disagrees with structural coordinate dimensions')
    params = engine.expand_params(point, sizes, cfg)
    for key in ('facets', 'steps', 'steps_mat'):
        actual, expected = result['params'].get(key), params[key]
        pairs = [(actual[f], expected[f]) for f in cfg['facet_names']] if key == 'facets' else [(actual, expected)]
        for left, right in pairs:
            if right is None:
                consistent = left is None
            else:
                consistent = np.array_equal(np.asarray(left), right)
            if not consistent:
                raise ValueError('Stored structural parameters disagree with returned coordinates')
    implementation = dict(
        source_sha256={Path(module.__file__).name: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
                       for module in (sys.modules[__name__], engine, mml_joint)},
        python=sys.version, packages={name: importlib.metadata.version(name) for name in ('numpy', 'scipy', 'pandas')})
    inputs = dict(config=cfg, prep=prep, params=result['params'], coordinates=point,
                  reported_nll=float(result['opt'].fun),
                  optimizer_success=getattr(result['opt'], 'success', None),
                  optimizer_message=str(getattr(result['opt'], 'message', '')))
    input_hash = engine.stable_json_fingerprint(inputs, 64)
    return dict(config=cfg, prep=prep, sizes=sizes, coordinates=point, problem=problem,
                idx=engine.build_indices(prep, step_facet=cfg.get('step_facet')),
                reported_nll=inputs['reported_nll'], implementation=implementation,
                input_sha256={'fitted_result': input_hash},
                input_id=engine.stable_json_fingerprint(dict(inputs=input_hash, implementation=implementation), 64),
                estimated_sd=sigma)


def _joint_targets(config, sizes, dimension):
    """Structural linear maps (zero log-SD column) plus the log-SD target row."""
    labels, jacobian = fixed_review._targets(config, sizes)
    padded = np.column_stack([jacobian, np.zeros(len(jacobian))])
    sigma_row = np.zeros((1, dimension))
    sigma_row[0, -1] = 1.0
    labels = [*labels, dict(kind='population_sd', facet='Population', level='log_sd')]
    return labels, np.vstack([padded, sigma_row])


def evaluate_estimated_sd_quadrature_check(prepared, *, comparison_points=None):
    """Evaluate all rules at the same fitted point, SD included; no refitting."""
    cfg, idx, sizes, point, problem = (prepared[k] for k in ('config', 'idx', 'sizes', 'coordinates', 'problem'))
    primary = cfg['quad_points']
    sigma = float(prepared['estimated_sd'])
    joint = np.r_[point, np.log(sigma)]
    labels, targets = _joint_targets(cfg, sizes, len(joint))
    person_order = list(prepared['prep']['levels']['Person'])
    person_label_map = {lbl: i for i, lbl in enumerate(problem.person_labels)}
    order = [person_label_map[str(label)] for label in person_order]
    boundary = problem.structural_recession_audit()
    rows = []
    orders = {primary, 31, 61, 121} if comparison_points is None else {primary, comparison_points}
    if any(isinstance(q, (bool, np.bool_)) or operator.index(q) != q or not 3 <= q <= 241 for q in orders):
        raise ValueError('Comparison GH order must be an integer in [3, 241]')
    if max(orders) > max(121, 2*primary-1):
        raise ValueError('Comparison order exceeds the prepared array budget')
    for q in sorted(orders):
        quad = engine.make_mml_quadrature(cfg, q)
        nll, gradient = engine.mfrm_loglik_mml_value_grad(
            point, idx, cfg, sizes, quad, include_log_sigma=True)
        evaluated = problem.evaluate(joint, quad['nodes']/sigma, quad['weights'], information=True)
        if (not np.isfinite(nll) or not np.isfinite(gradient).all()
                or abs(nll-evaluated['nll']) > 1e-9
                or np.max(np.abs(gradient-evaluated['gradient'])) > 1e-8):
            raise ValueError('Grouped and row likelihood/gradient disagree or are nonfinite')
        if q == primary and (not np.isfinite(prepared['reported_nll']) or abs(nll-prepared['reported_nll']) > 1e-9):
            raise ValueError('Reported NLL does not match the current observations, parameters and fitted rule')
        # Sigma is an estimated nuisance parameter here: keep the complete
        # joint information, including structural/log-SD cross derivatives.
        hessian = evaluated['information']
        if boundary['structural_design_rank'] < len(point):
            review = dict(status='rank_deficient_design', positive_definite=False, regularized=False,
                          covariance=None, target_se=None, newton_correction=None,
                          target_newton_correction=None, max_target_newton_over_se=None,
                          curvature_scaled_gradient=None, inverse_residual=None)
        else:
            review = fixed_review._information_review(hessian, gradient, targets)
        eap, sd = evaluated['eap'][order], evaluated['sd'][order]
        if not np.isfinite(eap).all() or not np.isfinite(sd).all():
            raise ValueError('Nonfinite posterior scores')
        rows.append(dict(points=int(q), raw_nll=float(nll), gradient=np.asarray(gradient).tolist(),
                         gradient_supnorm=float(np.max(np.abs(gradient))),
                         nodes=quad['nodes'].tolist(), weights=quad['weights'].tolist(),
                         eap=eap.tolist(), posterior_sd=sd.tolist(),
                         information=hessian.tolist() if np.isfinite(hessian).all() else None,
                         information_review=review))
    baseline = next(row for row in rows if row['points'] == primary)
    base_se = baseline['information_review']['target_se']
    for row in rows:
        se = row['information_review']['target_se']
        relative_se_change = None
        if base_se is not None and se is not None:
            selected = np.asarray(base_se) > 0
            relative_se_change = float(np.max(np.abs(np.asarray(se)[selected]/np.asarray(base_se)[selected]-1)))
        row.update(nll_change=row['raw_nll']-baseline['raw_nll'],
                   max_eap_change=float(np.max(np.abs(np.asarray(row['eap'])-baseline['eap']))),
                   max_posterior_sd_change=float(np.max(np.abs(np.asarray(row['posterior_sd'])-baseline['posterior_sd']))),
                   max_target_relative_se_change=relative_se_change)
    return dict(schema='mfrm_estimated_sd_same_point_gh_v1', input_id=prepared['input_id'],
                input_sha256=prepared['input_sha256'], implementation=prepared['implementation'],
                coordinates=point.tolist(), joint_coordinates=joint.tolist(),
                coordinate_blocks=[*(dict(name=k, count=int(v)) for k, v in sizes.items()),
                                   dict(name='log_population_sd', count=1)],
                raw_nll=baseline['raw_nll'], reported_nll=prepared['reported_nll'],
                gradient=baseline['gradient'], gradient_supnorm=baseline['gradient_supnorm'],
                gradient_reference=1e-8,
                quadrature=dict(points=int(primary), sigma=sigma, sigma_mode='estimated'),
                person_order=person_order,
                targets=labels, target_jacobian=targets.tolist(),
                target_estimates=(targets @ joint).tolist(),
                structural_boundary=boundary,
                comparison=dict(scope='same_point_estimated_sd', primary_points=int(primary), rows=rows,
                                refitted=False, continuous_reference_checked=False, accuracy_pass=None),
                stationarity_pass=None, quadrature_sensitivity_pass=None, inference_ready=False)


def assess(record):
    """Qualification checks over the joint coordinates, mirroring the fixed-SD assess.

    Structural identification is judged on the structural design rank, while
    positive-definiteness, stationarity and quadrature sensitivity use the
    full joint gradient/information so the log-SD coordinate is covered.
    Returns ``(checks, joint_covariance)``; the covariance is the inverse of
    the primary rule's full joint information when it is positive definite.
    """
    checks = []

    def check(name, passed, value=None, limit=None):
        checks.append(dict(check=name, passed=bool(passed), value=value, limit=limit))

    boundary = record['boundary']
    structural_p = len(record['coordinates'])
    check('optimizer_termination', record['optimizer_success'] is True)
    check('structural_identification', boundary['structural_design_rank'] == structural_p)
    check('structural_boundary', boundary['status'] == 'no_structural_ray_detected'
          and not boundary['no_finite_mle_certified'])
    if 'person_facet_connected' in boundary:
        check('person_facet_connected', boundary['person_facet_connected'] is True)
    if 'category_support_ok' in boundary:
        check('category_and_endpoint_support', boundary['category_support_ok'] is True)
    rows = record['calculations']
    inverses, gradients = [], []
    for row in rows:
        h, g = np.asarray(row['information'], dtype=float), np.asarray(row['gradient'], dtype=float)
        p = structural_p + 1
        valid = h.shape == (p, p) and g.shape == (p,) and np.isfinite(h).all() and np.isfinite(g).all()
        information = fixed_review._information_review(h, g, np.eye(p)) if valid else {}
        prefix = f"GH{row['points']}:"
        ok = information.get('positive_definite', False)
        check(prefix+'positive_information', ok)
        if not ok:
            inverses.append(None)
            gradients.append(g)
            continue
        v = np.asarray(information['covariance'])
        residual = h @ v - np.eye(p)
        residual = float(max(np.linalg.norm(residual, 1), np.linalg.norm(residual, np.inf)))
        scaled = information['curvature_scaled_gradient']
        check(prefix+'inverse_residual', np.isfinite(residual) and residual <= POLICY['inverse_residual'],
              residual, POLICY['inverse_residual'])
        check(prefix+'scaled_gradient', np.isfinite(scaled) and scaled <= POLICY['scaled_gradient'],
              scaled, POLICY['scaled_gradient'])
        # The log-SD coordinate's own stationarity: its marginal Newton step
        # in units of its nuisance-adjusted standard error.
        sd_step = float(abs(g[-1]) * np.sqrt(v[-1, -1])) if v[-1, -1] > 0 else float('nan')
        check(prefix+'population_sd_stationarity',
              np.isfinite(sd_step) and sd_step <= POLICY['scaled_gradient'],
              sd_step, POLICY['scaled_gradient'])
        inverses.append(v)
        gradients.append(g)
    if all(v is not None for v in inverses) and len(inverses) == 2:
        v, fine = inverses
        delta = gradients[1]-gradients[0]
        shift = float(np.sqrt(max(0., delta @ v @ delta)))
        root = np.linalg.cholesky(rows[0]['information'])
        change = float(np.linalg.norm(root.T @ (fine-v) @ root, 2))
        check('quadrature_score_shift', shift <= POLICY['quadrature_score_shift'],
              shift, POLICY['quadrature_score_shift'])
        check('full_covariance_change', change <= POLICY['covariance_change'],
              change, POLICY['covariance_change'])
    return checks, (inverses[0] if inverses and inverses[0] is not None else None)
