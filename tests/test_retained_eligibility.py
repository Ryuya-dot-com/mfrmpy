"""Reporting invariants shared by current fits and reopened evidence."""
from copy import deepcopy
import gzip

import numpy as np
import pandas as pd
import pytest

import mfrmpy as mf
from mfrmpy._core import engine, jmle_boundary, numerical_qualification, visual_maps

BINARY = dict(person="p", facets=["r"], score="y", rating_min=0, rating_max=1)
WRITING = dict(person="Person", facets=["Rater", "Task", "Criterion"],
               score="Score", rating_min=0, rating_max=5, method="MML")
PANEL = ["10--", "10--", "01--", "--10", "--01", "--01"]
COMPLETE = ["101", "100", "101", "100", "010", "001", "110", "001"]


def ratings(rows):
    return pd.DataFrame([(f"p{i}", r, int(y)) for i, row in enumerate(rows)
                         for r, y in zip("ABCD", row) if y != "-"], columns=["p", "r", "y"])


def reopen(a, tmp_path, monkeypatch):
    path = tmp_path / "test.mfrm"
    a.save(path)
    with monkeypatch.context() as patch:
        patch.setattr(engine, "mfrm_estimate", lambda **kw: pytest.fail("unexpected refit"))
        b = mf.load_project(path)
        for key in ("measures", "intervals"):
            for original, restored in zip(a.tables(key), b.tables(key), strict=True):
                pd.testing.assert_frame_equal(original[1], restored[1])
    return b


@pytest.mark.parametrize("rename", [False, True])
@pytest.mark.parametrize("connected", [False, True])
def test_common_scale_depends_on_informative_links(tmp_path, monkeypatch, rename, connected):
    d = ratings(PANEL + (["-10-", "-01-"] if connected else ["-00-"]))
    left = "Z" if rename else "A"
    d["r"] = d.r.replace({"A": left})
    contrasts = {"within": {left: 1, "B": -1}, "between": {"B": 1, "C": -1}}
    a = mf.fit(d, **BINARY, outputs="measures", interval_requests=[dict(facet="r", contrasts=contrasts)])
    b = reopen(a, tmp_path, monkeypatch)
    t = b.tables("measures")[0][1]
    iv = b.tables("intervals")[0][1].set_index("Target")
    assert iv.at["within", "CIEligible"]
    if connected:
        assert iv.at["between", "CIEligible"]
        assert t.Estimate.ne("").all()
    else:
        assert iv.at["between", "Status"] == "unidentified_contrast"
        assert t.Estimate.eq("").all()
        csv = b.export(tmp_path / "csv", format="csv", kind="measures")[1]
        assert pd.read_csv(csv).Estimate.isna().all()


@pytest.mark.figures
@pytest.mark.parametrize("tol", [1e-6, 1e-12])
@pytest.mark.parametrize("reverse", [False, True])
def test_centered_endpoint_moves_other_locations(tmp_path, monkeypatch, tol, reverse):
    d = ratings(["001", "010"] * 3)
    if reverse:
        d["y"] = 1 - d.y
    a = mf.fit(d, **BINARY, outputs="measures", reltol=tol,
               interval_requests=[dict(facet="r", difference=["B", "C"])])
    b = reopen(a, tmp_path, monkeypatch)
    t = b.tables("measures")[0][1]
    assert t.Estimate.eq("").all()
    assert not b.plot("facet", facet="r").axes[0].collections
    assert b.tables("interval")[0][1].Status.item() == "contrast_invariant_covariance_unverified"
    assert np.isfinite(b["result"]["params"]["facets"]["r"]).all()


def test_location_certificate_respects_fixed_values_and_fails_closed(monkeypatch):
    a = mf.fit(ratings(["001", "010"] * 3), **BINARY, outputs="measures",
               anchors=[dict(Facet="r", Level="B", Anchor=.25)])
    monkeypatch.setattr(jmle_boundary, "_invariant_space", lambda *args: None)
    t = a.tables("measures")[0][1].query("Facet == 'r'").set_index("Level")
    assert t.at["B", "Estimate"] == .25
    assert t.loc[["A", "C"], "Estimate"].eq("").all()


@pytest.mark.parametrize("model", ["JMLE", "MML", "estimated"])
def test_duplicate_information_never_narrows_a_reported_interval(tmp_path, monkeypatch, model):
    d = ratings(COMPLETE)
    settings = dict(BINARY, outputs="measures", reltol=1e-11,
                    interval_requests=[dict(facet="r", difference=["A", "B"])])
    if model != "JMLE":
        settings.update(method="MML", quad_points=61)
    if model == "estimated":
        settings["population_sd"] = "estimate"
        d = ratings(COMPLETE + ["111", "000"] * 4)
    control = mf.fit(d, **settings)
    assert control.tables("interval")[0][1].iloc[-1].CIEligible
    with pytest.warns(UserWarning, match="Repeated"):
        a = mf.fit(pd.concat([d, d], ignore_index=True), **settings)
    b = reopen(a, tmp_path, monkeypatch)
    iv = b.tables("intervals")[0][1]
    assert not iv.CIEligible.any() and iv.Use.eq("Withheld").all()
    assert iv.Reason.str.contains("unresolved_repeats").all()
    assert iv[["SE", "Lower", "Upper"]].isna().all().all()
    assert "Repeated ratings" in str(b)
    assert b.tables("measures")[0][1].SEUse.eq("withheld").all()
    csv = b.export(tmp_path / "csv", kind="intervals", format="csv")[1]
    assert pd.read_csv(csv)[["Lower", "Upper", "SE"]].isna().all().all()


def test_distinct_scoring_occasions_remain_available():
    d = ratings(COMPLETE)
    separate = pd.concat([d.assign(wave=w) for w in ("I", "II")], ignore_index=True)
    a = mf.fit(separate, **dict(BINARY, facets=["r", "wave"]),
               interval_requests=[dict(facet="r", difference=["A", "B"])])
    assert a.tables("interval")[0][1].CIEligible.item()


@pytest.mark.parametrize("rule", [3, 31, "adaptive"])
def test_numerical_eligibility_is_shared_by_person_outputs(tmp_path, monkeypatch, rule):
    a = mf.fit(mf.load_example(), **WRITING, outputs="measures", quad_points=rule)
    a.save(tmp_path / "eap.mfrm")
    monkeypatch.setattr(engine, "mfrm_estimate", lambda **kw: pytest.fail("unexpected refit"))
    b = mf.load_project(tmp_path / "eap.mfrm")
    t = b.tables("person_scores")[0][1]
    m = b.tables("measures")[0][1].query("Facet == 'Person'")
    shown, _, omitted = visual_maps.wright_rows(b["result"], diagnostics=b["diagnostics"])
    assert set(t.Person[t.EAP.notna()]) == set(m.Level[m.Estimate.ne("")]) == set(shown.Person)
    assert omitted == (0 if rule == "adaptive" else len(t))
    if rule == "adaptive":
        assert t.ReviewPassed.all() and t.PosteriorSD.notna().all()
    else:
        assert t.HoldReason.str.contains("Posterior mean").all() and t.FairM.isna().all()
        assert not b.tables("fair_average")[0][1].FairM.notna().any()


def test_mixed_eap_and_legacy_evidence(monkeypatch):
    a = mf.fit(mf.load_example(), **WRITING, outputs="measures", quad_points="adaptive")
    result = a["result"]
    review = deepcopy(result["numerical_review"])
    # Simulate a failed posterior-only check, with one failed person.
    review["passed"] = False
    next(c for c in review["checks"] if c["check"] == "posterior_mean_change")["passed"] = False
    review["eap_stable"][0] = False
    first = result["prep"]["levels"]["Person"][0]
    monkeypatch.setattr(numerical_qualification, "valid_record", lambda _: review)
    table = a.tables("person_scores")[0][1].set_index("Person")
    assert pd.isna(table.at[first, "EAP"])
    assert table.EAP.notna().sum() == len(table) - 1
    assert table.PosteriorSD.isna().all()
    del review["eap_stable"]
    assert a.tables("person_scores")[0][1].EAP.isna().all()
    # The maximum from a passing earlier review certifies the entire set.
    next(c for c in review["checks"] if c["check"] == "posterior_mean_change")["passed"] = True
    assert a.tables("person_scores")[0][1].EAP.notna().all()


@pytest.mark.parametrize("identifier", ["p", "r"])
def test_unused_categorical_identifiers_require_explicit_consent(tmp_path, identifier):
    data = ratings(COMPLETE)
    secret = "EXCLUDED-SYNTHETIC-ID"
    data[identifier] = data[identifier].astype("category").cat.add_categories([secret])
    issues = mf.check_design(data, **BINARY)["save_input_issues"]
    assert issues == ["1 unused categorical label(s)"]
    fit = mf.fit(data, **BINARY)
    path = tmp_path / "roster.mfrm"
    with pytest.raises(mf.ProjectError, match="unused categorical") as exc:
        fit.save(path)
    assert not path.exists() and secret not in str(exc.value)
    fit.save(path, include_extra_data=True)
    previous = path.read_bytes()
    assert secret.encode() in gzip.decompress(previous)
    with pytest.raises(mf.ProjectError, match="unused categorical"):
        mf.load_project(path).save(path)
    assert path.read_bytes() == previous
    data[identifier] = data[identifier].cat.remove_unused_categories()
    assert not mf.check_design(data, **BINARY)["save_input_issues"]
    mf.fit(data, **BINARY).save(path)
    assert secret.encode() not in gzip.decompress(path.read_bytes())
