"""Review counterexamples: numerical availability is separate from inference."""
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import mfrmpy
from mfrmpy._core import engine, project
from mfrmpy._core.design_rank import RowSpace, incidence_design


def test_mixed_ids_cannot_create_a_link_across_raters_or_rosters():
    data = pd.DataFrame({"Person": [1, 2, "1", "2"], "Rater": ["A", "A", "B", "B"], "Score": [1, 2, 2, 1]})
    cfg = dict(person="Person", facets=["Rater"], score="Score", rating_min=1, rating_max=2)
    contrast = dict(rater="Rater", difference=["B", "A"])
    with pytest.raises(ValueError, match="Ambiguous IDs"):
        mfrmpy.fit(data, **cfg)
    with pytest.raises(ValueError, match="Ambiguous IDs"):
        mfrmpy.check_rater_contrast(data, **cfg, **contrast)
    assert mfrmpy.check_design(data, **cfg)["status"] == "invalid_input"
    with pytest.raises(ValueError, match="Ambiguous IDs"):
        mfrmpy.check_rater_contrast(data.iloc[:2], **cfg, **contrast, planned_assignments=data.iloc[2:])

    separate = data.assign(Person=["n1", "n2", "s1", "s2"])
    assert not mfrmpy.check_rater_contrast(separate, **cfg, **contrast)["observation_estimable"]
    shared = data.assign(Person=[1, 2, 1, 2])
    assert mfrmpy.check_rater_contrast(shared, **cfg, **contrast)["observation_estimable"]
    works = data.rename(columns={"Person": "Unit"}).assign(Work=["w1", "w2", "w3", "w4"]).drop(columns="Rater")
    with pytest.raises(ValueError, match="Ambiguous IDs"):
        mfrmpy.generate_rating_schedule(works, task=None, window_sizes={"early": 2, "late": 2})


def test_saved_fit_with_merged_ids_requires_refit(tmp_path, monkeypatch):
    data = pd.DataFrame({"Person": [1, 2, "1", "2"], "Rater": ["A", "A", "B", "B"], "Score": [1, 2, 2, 1]})
    # Produce the earlier preparation behavior and its original fingerprint.
    with monkeypatch.context() as patch:
        patch.setattr(engine, "normalized_rating_ids", lambda ids: ids.astype(str).str.strip())
        a = mfrmpy.fit(data, person="Person", facets=["Rater"], score="Score", rating_min=1, rating_max=2)
        path = tmp_path / "merged.mfrm"
        a.save(path)
    with pytest.warns(UserWarning, match="Ambiguous IDs"):
        restored = mfrmpy.load_project(path)
    assert restored.summary().set_index("Field").at["RunQualificationState", "Value"] == "refit_required"
    with pytest.raises(mfrmpy.ProjectError, match="Assign distinct IDs"):
        restored.tables()


@pytest.mark.parametrize("kept", [0, 4])
def test_preflight_counts_rows_and_categories_with_insufficient_scores(kept):
    data = pd.DataFrame({"Person": range(6), "Rater": ["A"]*6, "Score": [2]*kept + [None]*(6-kept)})
    result = mfrmpy.check_design(data, person="Person", facets=["Rater"], score="Score", rating_min=1, rating_max=5)
    assert result["status"] == "insufficient_data"
    assert not result["category_support_ok"] and not result["ok"]
    assert (result["included_rows"], result["excluded_rows"]) == (kept, 6-kept)
    assert result["unused_categories"] == ([1, 3, 4, 5] if kept else [1, 2, 3, 4, 5])


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("compress", [False, True])
def test_nullable_float_keeps_nan_distinct_from_missing(tmp_path, dtype, compress):
    data = pd.DataFrame({"Person": ["A", "A", "B", "B"], "Rater": ["X", "Y"] * 2, "Score": [0, 1, 1, 0]})
    data["Aux"] = pd.arrays.FloatingArray(np.array([np.nan, 1., 2., 3.], dtype=dtype),
                                          np.array([False, False, False, True]))
    fit = mfrmpy.fit(data, person="Person", facets=["Rater"], score="Score", rating_min=0, rating_max=1)
    path = tmp_path / "aux.mfrm"
    fit.save(path, compress=compress, include_extra_data=True)
    restored = mfrmpy.load_project(path)
    aux = restored["input_data"]["Aux"]
    assert aux.dtype == data.Aux.dtype
    assert np.isnan(aux.iloc[0]) and aux.iloc[3] is pd.NA
    assert aux.isna().tolist() == [False, False, False, True]
    assert restored["content_fingerprint"] == fit["content_fingerprint"]


def test_project_rejects_unsupported_array_before_replacing_existing_file(tmp_path):
    data = pd.DataFrame({"Person": ["A", "A", "B", "B"], "Rater": ["X", "Y"] * 2, "Score": [0, 1, 1, 0]})
    options = dict(person="Person", facets=["Rater"], score="Score", rating_min=0, rating_max=1)
    path = tmp_path / "original.mfrm"
    mfrmpy.fit(data, **options).save(path)
    original = path.read_bytes()
    data.attrs["raw"] = np.zeros(2, dtype="V4")
    with pytest.raises(mfrmpy.ProjectError, match="dtype"):
        mfrmpy.fit(data, **options).save(path)
    assert path.read_bytes() == original
    mfrmpy.load_project(path)


def test_project_roundtrip_with_array_attrs_and_regional_timestamps(tmp_path):
    data = pd.DataFrame({"Person": ["A", "A", "B", "B"], "Rater": ["X", "Y"]*2, "Score": [0, 1, 3, 5]})
    winter = pd.Timestamp("2024-01-31 10:00", tz="America/New_York").as_unit("ns")
    data.attrs.update(weights=np.array([0.4, 0.6]), spectrum=np.array([1+2j, -3j]), session=winter)
    a = mfrmpy.fit(data, workflow="gd", gd_settings=dict(object_facet="Person", random_facets=["Rater"]))
    path = tmp_path / "session.mfrm"
    a.save(path, include_extra_data=True)
    loaded = mfrmpy.load_project(path)
    assert loaded["content_fingerprint"] == a["content_fingerprint"]
    attrs = loaded["input_data"].attrs
    np.testing.assert_array_equal(attrs["weights"], data.attrs["weights"])
    np.testing.assert_array_equal(attrs["spectrum"], data.attrs["spectrum"])
    assert str(attrs["session"].tz) == "America/New_York" and attrs["session"].unit == winter.unit
    assert attrs["session"] + pd.DateOffset(months=6) == winter + pd.DateOffset(months=6)


def test_project_timestamp_attrs_preserve_instants_across_dst_fallback(tmp_path):
    from datetime import timedelta, timezone
    from zoneinfo import ZoneInfo

    zone = ZoneInfo("America/New_York")
    early = pd.Timestamp("2024-11-03 05:30:00.123456789", tz="UTC").tz_convert(zone)
    late = early + pd.Timedelta(hours=1)
    assert early.hour == late.hour and early.utcoffset() != late.utcoffset()
    data = pd.DataFrame({"Person": ["A", "A", "B", "B"], "Rater": ["X", "Y"] * 2, "Score": [0, 1, 3, 5]})
    data.attrs.update(start=early, end=late, seconds_offset=early.tz_convert(timezone(timedelta(seconds=42))))
    fit = mfrmpy.fit(data, workflow="gd", gd_settings=dict(object_facet="Person", random_facets=["Rater"]))
    path = tmp_path / "session.mfrm"
    fit.save(path, include_extra_data=True)
    restored = mfrmpy.load_project(path)
    attrs = restored["input_data"].attrs
    for key in ("start", "end", "seconds_offset"):
        assert attrs[key] == data.attrs[key]
        assert attrs[key].utcoffset() == data.attrs[key].utcoffset()
    assert attrs["end"] - attrs["start"] == pd.Timedelta(hours=1)
    assert restored["content_fingerprint"] == fit["content_fingerprint"]


def test_unkeyed_timestamp_scalar_encoding_preserves_both_offsets():
    from mfrmpy._core import project
    from importlib.resources import files
    from pathlib import Path
    from zoneinfo import TZPATH, ZoneInfo

    # Load a regional zone without an IANA key to exercise scalar offset fallback.
    # The system tzdb is used on Unix; Windows usually supplies the tzdata wheel.
    zone_file = next((Path(root) / "America/New_York" for root in TZPATH
                      if (Path(root) / "America/New_York").is_file()), None)
    if zone_file is None:
        zone_file = files("tzdata.zoneinfo.America").joinpath("New_York")
    with zone_file.open("rb") as stream:
        zone = ZoneInfo.from_file(stream)
    assert zone.key is None
    for utc in ("2024-11-03 05:30:00", "2024-11-03 06:30:00"):
        stamp = pd.Timestamp(utc, tz="UTC").tz_convert(zone)
        restored = project._decode(project._encode(stamp))
        assert restored == stamp and restored.utcoffset() == stamp.utcoffset()


@pytest.mark.parametrize("facet", ["Table", "Note", "AnalysisID", "ContentFingerprint"])
def test_csv_preserves_facet_counts_when_provenance_names_collide(facet, tmp_path):
    data = pd.DataFrame({"Person": ["A", "A", "B", "B"], facet: ["X", "Y"]*2, "Score": [0, 1, 3, 5]})
    a = mfrmpy.fit(data, workflow="gd", gd_settings=dict(object_facet="Person", random_facets=[facet],
                                                              n_max_per_facet=3))
    title, table, note = a.tables("gd_d_study")[0]
    manifest, exported = a.export(tmp_path, format="csv", kind="gd_d_study")
    pd.testing.assert_frame_equal(pd.read_csv(exported)[table.columns], table.reset_index(drop=True), check_dtype=False)
    record = pd.read_csv(manifest).iloc[0]
    assert (record.Title, record.Note) == (title, note)
    assert (record.AnalysisID, record.ContentFingerprint) == (a["analysis_id"], a["content_fingerprint"])


def test_plot_and_tables_reject_the_same_modified_d_study():
    data = pd.DataFrame({"Person": ["A", "A", "B", "B"], "Rater": ["X", "Y"]*2, "Score": [0, 1, 3, 5]})
    a = mfrmpy.fit(data, workflow="gd", gd_settings=dict(object_facet="Person", random_facets=["Rater"]))
    a["gd_analysis"]["result"]["d_study"].loc[:, "G"] = 0.11
    for read, kind in [(a.plot, "gd"), (a.tables, "gd_d_study")]:
        with pytest.raises(mfrmpy.ProjectError, match="content changed"):
            read(kind)


def test_sparse_incidence_preserves_interaction_order_and_constraint_rows():
    levels = dict(Person=["p"], Group=["A", "B", "C"], Rater=["r1", "r2"])
    data = pd.DataFrame(dict(Person=["p", "p"], Group=["C", "A"], Rater=["r1", "r2"]))
    expected = np.zeros((4, 12))
    expected[0, [0, 3, 10]] = 1
    expected[0, 4] = -1
    expected[1, [0, 1, 7]] = 1
    expected[1, 5] = -1
    expected[2, [1, 4]] = [2, 1]
    for rows in (2, 0):
        matrix = incidence_design(data.iloc[:rows], list(levels), levels, dict(Person=1, Group=1, Rater=-1),
                                  [[4, 1, 1], []], interaction=("Rater", "Group"))
        assert matrix.has_canonical_format
        np.testing.assert_array_equal(matrix.toarray(), np.vstack([expected[:rows], expected[2:]]))


@pytest.mark.parametrize('number', range(4))
def test_vectorized_diagnostics_preserve_saved_reference(number):
    import json
    from pathlib import Path
    fixture = json.loads(Path(__file__).with_name('diagnostic_reference.json').read_text())['scenarios'][number]
    data = pd.DataFrame(**fixture['input'])
    data.Rater = pd.Categorical(data.Rater, categories=['X','Y','unused'])
    computed = dict(fit=engine.calc_facet_fit(data,['Person','Rater']),
                    bias=engine.calc_bias_facet(data,['Person','Rater']),
                    se=engine.calc_facet_se(data,['Person','Rater']),
                    agreement=engine.calc_interrater_agreement(data,['Person','Rater'],'Rater')['pairs'])
    for name, result in computed.items():
        expected = pd.DataFrame(**fixture['expected'][name])
        if name == "fit" and expected.FitBoundaryRows.gt(0).any():
            # The original fixture included free endpoints as zero residuals.
            # Check just those scopes against the actual finite observations.
            affected = expected.FitBoundaryRows.gt(0)
            for row in result[affected].itertuples():
                group = data.loc[data[row.Facet].eq(row.Level) & ~data.FitBoundaryProxy]
                reference = engine.calc_overall_fit(group).iloc[0]
                assert row.FitAvailableRows == len(group) == row.FitResponseRows - row.FitBoundaryRows
                assert row.FitBoundaryRows == 1 and row.FitUnavailableRows == 0
                assert row.N == len(group)
                assert row.FitStatus == "zstd_unavailable_boundary_proxy"
                assert np.isnan(row.InfitZSTD) and np.isnan(row.OutfitZSTD)
                for col in ("Infit", "Outfit", "DF_Infit", "DF_Outfit", "DF_Infit_ENGINE", "DF_Outfit_ENGINE"):
                    assert getattr(row, col) == pytest.approx(reference[col])
            result, expected = result[~affected], expected[~affected]
        for column in result.select_dtypes(include='number'):
            expected[column] = pd.to_numeric(expected[column], errors='coerce')
        pd.testing.assert_frame_equal(result, expected, check_dtype=False, check_categorical=False, rtol=1e-11, atol=1e-11)


def test_repeated_rows_do_not_relax_estimability():
    row = sparse.csr_matrix([[1., 0.]])
    for count in (1, 100_000):
        space = RowSpace(sparse.vstack([row]*count))
        assert space.contains([1., 0.])
        assert not space.contains([1., 1e-12])
        assert space.tolerance == RowSpace(row).tolerance


def test_small_gd_interval_is_not_formal_inference(tmp_path):
    data = pd.DataFrame(dict(Person=['A','A','B','B'], Rater=['X','Y','X','Y'], Score=[0,1,3,5]))
    a = mfrmpy.fit(data, workflow='gd', gd_settings=dict(object_facet='Person', random_facets=['Rater'],
                    coefficient_intervals=dict(method='normal_delta', assumption='normal')))
    summary = a.summary().set_index('Field').Value
    assert summary.SupportsFormalInference == summary.CoverageQualified == 'False'
    assert summary.CIEligible == 'True'
    meta = a.tables('gd_metadata')[0][1].set_index('Field').Value
    assert meta.interval_inference_allowed == 'False'
    assert meta.interval_numerically_available == 'True'
    files = a.export(tmp_path/'nested'/'tables', format="csv", kind='gd_observed')
    manifest = pd.read_csv(files[0])
    assert len(manifest) == 1 and not manifest.SupportsFormalInference.any()
    assert not manifest.CoverageQualified.any()
    path = tmp_path/'another'/'result.mfrm'
    a.save(path)
    pd.testing.assert_frame_equal(mfrmpy.load_project(path).summary(), a.summary())


@pytest.fixture(scope='module')
def example_fits():
    cfg = dict(person='Person', facets=['Rater','Task','Criterion'], score='Score',
               rating_min=0, rating_max=5, method='MML', noncenter_facet='Person')
    data = mfrmpy.load_example()
    return (mfrmpy.fit(data, **cfg),
            mfrmpy.fit(data, **cfg, quad_points=121, reltol=1e-12, maxit=1000))


def test_general_uncertainty_uses_retained_numerical_checks(example_fits, tmp_path, monkeypatch):
    coarse, fine = example_fits
    assert 'numerical_review' not in coarse['result']
    assert 'numerical_review' not in fine['result']
    monkeypatch.setattr(engine, 'mfrm_estimate', lambda *a, **k: pytest.fail('Unexpected refit'))
    for source, expected in ((coarse, False), (fine, True)):
        fingerprint = source['content_fingerprint']
        steps = source['result']['steps'].copy(deep=True)
        a = source.diagnose(outputs=['measures'], interval_requests=[dict(facet='Rater')])
        assert a['result']['numerical_review']['passed'] == expected
        assert project.content_fingerprint(source) == fingerprint
        pd.testing.assert_frame_equal(source['result']['steps'], steps)
        table = a.tables('measures')[0][1]
        assert table.SEUse.eq('screening_only').any() == expected
        assert pd.to_numeric(table.ModelSE, errors='coerce').notna().any() == expected
        reliability = a.tables('reliability')[0][1]
        assert pd.to_numeric(reliability.Reliability, errors='coerce').notna().any() == expected
        path = tmp_path/f'{expected}.mfrm'
        a.save(path)
        restored = mfrmpy.load_project(path)
        pd.testing.assert_frame_equal(restored.tables('measures')[0][1], table)
        if expected:
            raw = a['interval_analyses'][0]['record']
            np.testing.assert_allclose(a['result']['numerical_review']['covariance'],
                                      np.linalg.inv(raw['calculations'][0]['information']), rtol=1e-10)


def test_missing_numerical_evidence_holds_legacy_uncertainty(example_fits):
    source = example_fits[1]
    a = source.diagnose(outputs=['measures'])
    a = mfrmpy.Analysis(a, result={k:v for k,v in a['result'].items() if k != 'numerical_review'})
    a['content_fingerprint'] = project.content_fingerprint(a)
    table = a.tables('measures')[0][1]
    assert pd.to_numeric(table.ModelSE, errors='coerce').isna().all() and table.Estimate.notna().any()


def test_diagnostic_failure_does_not_mutate_fit(example_fits, monkeypatch):
    source = example_fits[1]
    monkeypatch.setattr(engine, 'compute_mml_step_se_table', lambda *a, **k: (_ for _ in ()).throw(ValueError('step failure')))
    with pytest.raises(ValueError, match='step failure'):
        source.diagnose(outputs=['measures'])
    assert project.content_fingerprint(source) == source['content_fingerprint']


def test_expected_agreement_uses_weighted_probability_means():
    data = pd.DataFrame(dict(Person=['A','A','A','B','B'], Rater=['X','X','Y','X','Y'],
                             Observed=[0.,1.,1.,0.,1.], Weight=[1.,3.,2.,1.,1.]))
    probs = np.array([[.8,.2],[.2,.8],[.3,.7],[.9,.1],[.4,.6]])
    got = engine.calc_interrater_agreement(data, ['Person','Rater'], 'Rater', res={}, _precomputed_probs=probs)
    expected = (np.dot((probs[0]+3*probs[1])/4,probs[2])+np.dot(probs[3],probs[4]))/2
    assert got['pairs'].ExpectedExact.item() == pytest.approx(expected)
    probs[0] = np.nan
    got = engine.calc_interrater_agreement(data.drop(columns='Weight'), ['Person','Rater'], 'Rater', res={}, _precomputed_probs=probs)
    assert got['pairs'].ExpectedExact.item() == pytest.approx(np.dot(probs[3],probs[4]))


def test_anchor_mean_and_calibration_metadata_select_same_model():
    from scipy.special import softmax
    rng = np.random.default_rng(81)
    data = pd.DataFrame([(str(p),r,int(rng.choice(3,p=softmax(np.arange(3)*(ability-shift)))))
                         for p,ability in enumerate(rng.normal(.7,1,60))
                         for r,shift in [('X',-.6),('Y',.4)]],columns=['Person','Rater','Score'])
    cfg = dict(person='Person',facets=['Rater'],score='Score',rating_min=0,rating_max=2,
               method='MML',quad_points=61,reltol=1e-12)
    fixed = [dict(Facet='Rater',Level='X',Anchor=-.6,Source='Known simulation coefficient')]
    anchored = mfrmpy.fit(data,**cfg,anchors=[{k:v for k,v in fixed[0].items() if k!='Source'}])
    assert anchored['fit_settings']['population_mean'] == 'estimate'
    assert anchored['fit_settings']['mml_engine'] == 'Direct'
    base = mfrmpy.fit(data,**cfg)
    a = base.with_anchor_sensitivity(rater='Rater',difference=('Y','X'),intervals=True,
            scenarios={'No metadata':dict(anchors=fixed),'Known':dict(anchors=fixed,calibration={'kind':'known'})})
    table = a.tables('anchor_sensitivity')[0][1].set_index('Scenario')
    expected = anchored['result']['params']['facets']['Rater'][1] + .6
    assert table.loc['No metadata','Estimate'] == pytest.approx(expected)
    assert table.loc['Known','Estimate'] == pytest.approx(expected)
    levels = a.tables('Anchor sensitivity levels')[0][1]
    assert levels.loc[levels.Scenario.eq('No metadata'),'Origin'].str.contains('estimated person mean').all()
    constrained = mfrmpy.fit(data,**cfg,anchors=[dict(Facet='Rater',Level='X',Anchor=-.6)],population_mean='fixed_zero')
    assert not constrained['result']['config'].get('population_formula')


def test_memory_scope_allows_more_than_64_coordinates():
    from mfrmpy._core import mml_fixed_sd_review
    data = pd.DataFrame([(str(p),str(r),(p+r)%3) for p in range(6) for r in range(70)],
                        columns=['Person','Rater','Score'])
    a = mfrmpy.fit(data,person='Person',facets=['Rater'],score='Score',rating_min=0,rating_max=2,
                  method='MML',maxit=1,quad_points=3)
    prepared = mml_fixed_sd_review.prepare_fixed_sd_check(a['result'])
    assert len(prepared['coordinates']) > 64


def test_dff_extended_scale_and_early_method_validation(monkeypatch):
    data = pd.DataFrame([(f'{g}{p}',g,r,str(t),str(c),(p+r+t+c)%6)
                         for g in ['A','B'] for p in range(9) for r in range(2)
                         for t in range(2) for c in range(2)],
                        columns=['Person','Group','Rater','Task','Criterion','Score'])
    data.Rater = data.Rater.astype(str)
    data = mfrmpy.prepare_rater_dff_data(data,rater='Rater',group='Group',cell_facet='Cell')
    opts = dict(person='Person',facets=['Task','Criterion','Cell'],score='Score',rating_min=0,rating_max=5)
    args = dict(rater='Rater',group='Group',cell_facet='Cell',difference=('1','0'),group_difference=('B','A'))
    jmle = mfrmpy.fit(data,**opts)
    with pytest.raises(ValueError,match='MML'):
        jmle.with_rater_dff(**args)
    a = mfrmpy.fit(data,**opts,method='MML',population_prior_sd=1.2,noncenter_facet='Cell',reltol=1e-12)
    monkeypatch.setattr(engine,'mfrm_estimate',lambda *a,**k: pytest.fail('Unexpected refit'))
    a = a.diagnose(outputs=[],interval_requests=[dict(facet='Cell')])
    a = a.with_rater_dff(**args)
    table = a.tables('rater_dff')[0][1]
    assert not table.CoverageQualified.any() and not table.SupportsFormalInference.any()


@pytest.mark.figures
def test_legacy_language_alias_emits_english(example_fits):
    import re
    from mfrmpy._core.desktop_outputs import figure_choices
    a = example_fits[1].diagnose(outputs=['measures'])
    report = a.report("html", language='ja')
    assert '<html lang="en">' in report
    assert not re.search('[一-龯ぁ-ゖァ-ヶ]',report)
    assert all(not re.search('[一-龯ぁ-ゖァ-ヶ]',title) for title,_ in figure_choices(a))
