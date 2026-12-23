"""Bounded, pointwise fixed-SD MML intervals and replay without optimization.

Numerical availability is separate from finite-sample coverage qualification.
These objects do not change the eligibility of Person scores or other tests.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import engine, mml_fixed_sd_review as review, output_qualification


POLICY = dict(version='fixed_sd_structural_intervals_v1', scaled_gradient=.01,
              inverse_residual=1e-6, quadrature_score_shift=.01, covariance_change=.01)
METHOD = 'Pointwise asymptotic normal interval from full fixed-SD MML observed information'
CAUTION = ('Conditional on the specified fixed normal population and response model, independent Persons, '
           'ignorable assignment/missingness, an identified interior parameter and information growth. '
           'Numerical checks are sensitivity checks, not continuous-integration error bounds or finite-sample '
           'coverage guarantees. Not simultaneous intervals or equivalence tests. Person calibration '
           'uncertainty and estimated population SD are outside this output.')


def _source_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _fingerprint(record):
    return engine.stable_json_fingerprint({k: v for k, v in record.items() if k != 'record_hash'}, 64)


def _assess(record):
    checks = []
    def check(name, passed, value=None, limit=None):
        checks.append(dict(check=name, passed=bool(passed), value=value, limit=limit))
    boundary = record['boundary']
    check('optimizer_termination', record['optimizer_success'] is True)
    check('structural_identification', boundary['structural_design_rank'] == len(record['coordinates']))
    check('structural_boundary', boundary['status'] == 'no_structural_ray_detected'
          and not boundary['no_finite_mle_certified'])
    if 'person_facet_connected' in boundary:
        check('person_facet_connectivity', boundary['person_facet_connected'] is True)
    if 'category_support_ok' in boundary:
        check('category_and_endpoint_support', boundary['category_support_ok'] is True)
    rows = record['calculations']
    inverses, gradients = [], []
    for row in rows:
        h, g = np.asarray(row['information'], dtype=float), np.asarray(row['gradient'], dtype=float)
        p = len(record['coordinates'])
        valid = h.shape == (p, p) and g.shape == (p,) and np.isfinite(h).all() and np.isfinite(g).all()
        information = review._information_review(h, g, np.eye(p)) if valid else {}
        prefix = f"GH{row['points']}:"
        ok = information.get('positive_definite', False)
        check(prefix+'positive_information', ok)
        if not ok:
            inverses.append(None); gradients.append(g)
            continue
        v = np.asarray(information['covariance'])
        residual = h @ v - np.eye(p)
        residual = float(max(np.linalg.norm(residual, 1), np.linalg.norm(residual, np.inf)))
        scaled = information['curvature_scaled_gradient']
        check(prefix+'inverse_residual', np.isfinite(residual) and residual <= POLICY['inverse_residual'], residual, POLICY['inverse_residual'])
        check(prefix+'scaled_gradient', np.isfinite(scaled) and scaled <= POLICY['scaled_gradient'], scaled, POLICY['scaled_gradient'])
        inverses.append(v); gradients.append(g)
    if all(v is not None for v in inverses):
        v, fine = inverses
        delta = gradients[1]-gradients[0]
        shift = float(np.sqrt(max(0., delta @ v @ delta)))
        root = np.linalg.cholesky(rows[0]['information'])
        change = float(np.linalg.norm(root.T @ (fine-v) @ root, 2))
        check('quadrature_score_shift', shift <= POLICY['quadrature_score_shift'], shift, POLICY['quadrature_score_shift'])
        check('full_covariance_change', change <= POLICY['covariance_change'], change, POLICY['covariance_change'])
    return checks, inverses[0]


def _table(record):
    checks, covariance = _assess(record)
    passed = all(check['passed'] for check in checks)
    reason = '; '.join(check['check'] for check in checks if not check['passed'])
    matrix = np.asarray(record['target_jacobian'])
    point = np.asarray(record['coordinates'])
    estimates = matrix @ point
    target_covariance = matrix @ covariance @ matrix.T if covariance is not None else None
    z = norm.ppf((1+record['level'])/2)
    rows = []
    for i, target in enumerate(record['targets']):
        fixed = not np.any(matrix[i])
        variance = None if target_covariance is None else float(target_covariance[i, i])
        usable = passed and not fixed and variance is not None and np.isfinite(variance) and variance > 0
        se = float(np.sqrt(variance)) if usable else None
        rows.append(dict(**target, Estimate=float(estimates[i]), SE=se,
            Lower=float(estimates[i]-z*se) if usable else None,
            Upper=float(estimates[i]+z*se) if usable else None, CI_Level=record['level'],
            CIEligible=bool(usable), CoverageQualified=False,
            Status='model_approximation' if usable else ('fixed' if fixed else 'withheld'),
            Reason='' if usable else ('constraint_fixed' if fixed else reason or 'target_variance'),
            Method=METHOD, Caution=CAUTION))
    return rows, checks, target_covariance.tolist() if passed and target_covariance is not None else None


def _comparison(result, prepared):
    """Reuse checked derivatives only for the same fit, implementation and rules."""
    from . import numerical_qualification
    q = prepared['config']['quad_points']
    record = numerical_qualification.valid_record(result) or {}
    cached = record.get('fixed_comparison', {})
    if (record.get('passed') and cached.get('input_id') == prepared['input_id']
            and record.get('points') == [q, 2*q-1] and cached['fine']['points'] == 2*q-1):
        primary = dict(points=q, raw_nll=cached['raw_nll'], gradient=cached['gradient'],
                       information=record['information'])
        return cached['boundary'], [primary, cached['fine']]
    evaluated = review.evaluate_fixed_sd_quadrature_check(prepared, comparison_points=2*q-1)
    return evaluated['structural_boundary'], evaluated['comparison']['rows']


def _shared_comparison(result, prepared, cache):
    """One success or failure per fitted point within an explicit request batch."""
    if cache is None:
        return _comparison(result, prepared)
    key = prepared["input_id"]
    if key not in cache:
        try:
            cache[key] = _comparison(result, prepared)
        except Exception as exc:
            # The caller distinguishes unavailable inputs from computation failures.
            # A transient failure must not let the next target retry this same check.
            cache[key] = exc
            raise
    if isinstance(cache[key], Exception):
        raise cache[key].with_traceback(None)
    return cache[key]


def compute_structural_intervals(result, *, facet, difference=None, contrasts=None, level=.95,
                                 comparison_cache=None):
    """Intervals for facet levels, a coefficient difference or named severity contrasts.

    Uses the returned point unchanged. Insufficient stationarity refuses
    intervals; there is no hidden refit, model change or fallback covariance.
    """
    if isinstance(level, (bool, np.bool_)) or not np.isfinite(level) or not 0 < level < 1:
        raise ValueError('Interval level must be between zero and one')
    prepared = review.prepare_fixed_sd_check(result)
    cfg, sizes = prepared['config'], prepared['sizes']
    if facet not in cfg['facet_names']:
        raise ValueError('Select a fitted structural facet')
    labels, jacobian = review._targets(cfg, sizes)
    positions = [i for i, row in enumerate(labels) if row['kind'] == 'facet' and row['facet'] == facet]
    levels = [labels[i]['level'] for i in positions]
    matrix = jacobian[positions].copy()
    targets = [dict(Target=level_name, Kind='level', Facet=facet, Level=level_name, Reference='') for level_name in levels]
    if contrasts is not None:
        if difference is not None:
            raise ValueError("Use separate requests for differences and named contrasts")
        # Coefficients for positive facets run in the opposite direction to severity.
        weights = np.array([[terms.get(label, 0.) for label in levels] for terms in contrasts.values()])
        matrix = (-cfg["facet_signs"][facet] * weights) @ matrix
        targets = [dict(Target=name, Kind="contrast", Facet=facet, Weights=dict(terms))
                   for name, terms in contrasts.items()]
    elif difference is not None:
        if (not isinstance(difference, (list, tuple)) or len(difference) != 2
                or any(x not in levels for x in difference) or difference[0] == difference[1]):
            raise ValueError('A difference requires two distinct observed levels of the selected facet')
        a, b = difference
        matrix = np.vstack([matrix, matrix[levels.index(a)]-matrix[levels.index(b)]])
        targets.append(dict(Target=f'{a} − {b}', Kind='difference', Facet=facet, Level=a, Reference=b))
    boundary, rows = _shared_comparison(result, prepared, comparison_cache)
    b_audit = output_qualification.audit_boundary_and_support(result)
    person_facet_connected = not (b_audit['active'] and (
        int(b_audit['hypergraph_components']) > 1 or facet in b_audit['disconnected_facets']
    ))
    category_support_ok = not (b_audit['active'] and (
        b_audit['unsupported_internal']
        or b_audit['unobserved_global_boundary']
        or bool(b_audit['unobserved_owner_endpoints'])
        or bool(b_audit['unbounded_facet_levels'])
    ))
    boundary_rec = dict(
        boundary,
        person_facet_connected=bool(person_facet_connected),
        category_support_ok=bool(category_support_ok),
    )
    record = dict(schema=POLICY['version'], policy=dict(POLICY), source_hash=_source_hash(),
        source_input_id=prepared['input_id'], implementation=prepared['implementation'],
        optimizer_success=output_qualification.optimizer_termination_established(result),
        coordinates=prepared['coordinates'].tolist(), targets=targets, target_jacobian=matrix.tolist(),
        level=float(level), boundary=boundary_rec,
        calculations=[{k: row[k] for k in ('points', 'raw_nll', 'gradient', 'information')} for row in rows],
        scope=dict(model=cfg['model'], population_sd=engine.get_population_prior_sd(cfg),
                   noncenter_facet=cfg['noncenter_facet'], ratings=len(prepared['prep']['data']),
                   persons=cfg['n_person'], coverage_qualified=False))
    record['table'], record['checks'], record['target_covariance'] = _table(record)
    record['record_hash'] = _fingerprint(record)
    return record


def read_structural_intervals(result, record):
    """Validate source/content and derive the table again, without a refit."""
    if not isinstance(record, dict) or record.get('schema') != POLICY['version']:
        raise ValueError('Unsupported structural interval record')
    if record.get('record_hash') != _fingerprint(record):
        raise ValueError('Structural interval record changed')
    if record.get('policy') != POLICY or record.get('source_hash') != _source_hash():
        raise ValueError('Structural interval policy or numerical source changed')
    prepared = review.prepare_fixed_sd_check(result)
    if record['source_input_id'] != prepared['input_id']:
        raise ValueError('Structural intervals belong to different inputs, estimates or runtime')
    b_audit = output_qualification.audit_boundary_and_support(result)
    facet_name = str(record['targets'][0]['Facet']) if record.get('targets') else ''
    expected_conn = not (b_audit['active'] and (
        int(b_audit['hypergraph_components']) > 1 or facet_name in b_audit['disconnected_facets']
    ))
    expected_cat = not (b_audit['active'] and (
        b_audit['unsupported_internal']
        or b_audit['unobserved_global_boundary']
        or bool(b_audit['unobserved_owner_endpoints'])
        or bool(b_audit['unbounded_facet_levels'])
    ))
    if (record.get('boundary', {}).get('person_facet_connected') is not bool(expected_conn)
            or record.get('boundary', {}).get('category_support_ok') is not bool(expected_cat)):
        raise ValueError('Stored structural interval boundary audit disagrees with retained data')
    level = record.get('level')
    if isinstance(level, bool) or not isinstance(level, (int, float)) or not np.isfinite(level) or not 0 < level < 1:
        raise ValueError('Invalid stored interval level')
    q = prepared['config']['quad_points']
    if ([row['points'] for row in record['calculations']] != [q, 2*q-1]
            or not all(np.isfinite(row['raw_nll']) for row in record['calculations'])
            or not np.array_equal(record['coordinates'], prepared['coordinates'])
            or record['optimizer_success'] is not output_qualification.optimizer_termination_established(result)
            or abs(record['calculations'][0]['raw_nll']-prepared['reported_nll']) > 1e-9):
        raise ValueError('Stored numerical review disagrees with the fitted point or rule')
    rows, checks, covariance = _table(record)
    if engine.stable_json_fingerprint([rows, checks, covariance], 64) != engine.stable_json_fingerprint(
            [record['table'], record['checks'], record['target_covariance']], 64):
        raise ValueError('Stored interval table or qualification disagrees with its numerical evidence')
    return pd.DataFrame(rows)


def interval_json(record):
    return json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2)


def publication_table(result, record):
    table = read_structural_intervals(result, record)
    out = table[['Target', 'Estimate', 'SE']].copy()
    out['Interval'] = [f'[{row.Lower:.3f}, {row.Upper:.3f}]' if row.CIEligible else ''
                       for row in table.itertuples()]
    out['Use'] = table.Status.map({'model_approximation':'Approximate', 'fixed':'Fixed', 'withheld':'Withheld'})
    out[['Estimate', 'SE']] = out[['Estimate', 'SE']].round(3)
    caption = f"{100*record['level']:g}%: {METHOD}. {CAUTION}"
    if table.Reason.ne('').any():
        caption += ' Unavailable: '+', '.join(sorted(set(table.loc[table.Reason.ne(''), 'Reason'])))+'.'
    return out, caption
