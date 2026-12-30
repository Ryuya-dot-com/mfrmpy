"""One reader on one work and conditional small-sample sensitivity."""
import numpy as np
import pandas as pd
import pytest
import mfrmpy as mf
from mfrmpy import _person_total

def two_criteria():
    g = np.random.default_rng(1806)
    return pd.DataFrame([(i, r, c, int(g.integers(3))) for i in range(40)
                         for r in "AB" for c in "XY"], columns=["ID","Reader","Scale","Mark"])

def check(data, **extra):
    opts = dict(person="ID", rater="Reader", facets=["Reader","Scale"], score="Mark",
                rating_min=0, rating_max=2, difference=("A","B"), work_facets=[],
                target="severity", reader_errors="independent", allocation="independent", selection="planned")
    return mf.compare_raters(data, **(opts | extra))


@pytest.mark.parametrize("method", ["MML", "CML"])
@pytest.mark.parametrize("assumption", ["unknown", "dependent"])
def test_declared_concern_overrides_a_negative_screen(monkeypatch, method, assumption):
    def fail(*args, **kwargs):
        pytest.fail("Pooled fits must not run with unresolved dependence")
    monkeypatch.setattr(mf, "fit", fail)
    monkeypatch.setattr(_person_total, "estimate", fail)
    q = check(two_criteria(), estimator=method, criterion_errors=assumption)
    assert q.details["pair_evidence"]["DependenceCheck"] == "no_flag"
    assert q.status == "withheld" and q.reasons == ("criterion_errors",)
    assert q.evidence.loc[method,["Estimate","Lower","Upper","SE"]].isna().all()
    assert q.evidence.loc["Median","Use"] == "descriptive"
    assert q.evidence.CriterionErrors.eq(assumption).all()
    assert q.evidence.MultiMarkReaderWorks.eq(80).all()
    assert "People with multiple readers · 40" in str(q)
    assert q.evidence.ComparisonReasons.eq("criterion_errors").all()
    assert not q.less_severe_reader and "criterion" in q.summary


def test_multiple_marks_and_multiple_readers_are_distinct():
    d = two_criteria()
    extra = pd.DataFrame([(50,"A","X",1), (51,"B","X",1), (51,"B","Y",2)],columns=d.columns)
    d = pd.concat([d,extra],ignore_index=True)
    req = dict(facet="Reader",difference=("A","B"),work_facets=[],allocation="independent")
    report = mf.check_design(d,person="ID",facets=["Reader","Scale"],score="Mark",
                            rating_min=0,rating_max=2,selection="planned",interval_requests=[req])
    support = report["comparisons"][0]["record_support"]
    assert support["SingleRatingShare"] == pytest.approx(1/42)
    assert support["MultiReaderPeople"] == 40 and support["RepeatedPeople"] == 41
    assert support["MultiMarkReaderWorks"] == 81 and support["ReaderWorks"] == 82
    assert "2.4%" in report["comparisons"][0]["estimator_guidance"]
    assert "criterion_errors" in report["comparisons"][0]["estimator_guidance"]
    # Splitting the work key changes the count, not the rubric scales.
    assert check(d,work_facets=["Scale"],estimator="CML",criterion_errors="unknown").evidence.MultiMarkReaderWorks.eq(0).all()


def test_omitted_assumption_and_single_ratings():
    d = two_criteria()
    for method in ["MML","CML"]:
        original = check(d,estimator=method)
        explicit = check(d,estimator=method,criterion_errors="independent")
        assert "criterion_errors" in original.summary
        pd.testing.assert_frame_equal(original.evidence.drop(columns="CriterionErrors"),
                                      explicit.evidence.drop(columns="CriterionErrors"))
        one = d[d.Scale=="X"]
        q = check(one,facets=["Reader"],estimator=method,criterion_errors="unknown")
        assert pd.notna(q.evidence.loc[method,"Estimate"]) and "criterion_errors" not in q.reasons
    with pytest.raises(ValueError,match="criterion_errors"):
        check(d,criterion_errors="no")


def test_matched_sensitivity_never_restores_a_direction():
    d = mf.load_example().rename(columns={"Person":"ID","Rater":"Reader","Score":"Mark"})
    kw = dict(facets=["Reader","Task","Criterion"],work_facets=["Task"],difference=("R1","R2"),
              target="matched_severity",criterion_errors="dependent",rating_max=5)
    a = check(d,**kw)
    assert a.status=="direction_held" and not a.less_severe_reader
    assert a.evidence.loc["Paired","Lower"] > 0 and "criterion_errors" in a.reasons
    assert "Paired sensitivity only" in a.summary
    b = check(d,reader_errors="shared",**kw)
    assert b.status=="withheld" and pd.isna(b.evidence.loc["Paired","Estimate"])
    assert {"reader_errors","criterion_errors"} <= set(b.reasons)


def test_conditional_bias_in_binary_pairs_and_single_record_invariance():
    d = pd.DataFrame({"ID":np.repeat(range(12),2),"Reader":list("AB"*12),"Mark":[0,1]*9+[1,0]*3})
    kw = dict(estimator="CML",facets=["Reader"],rating_max=1)
    first = check(d,**kw)
    ordinary = np.log(3)
    adjusted = ordinary + (1-2*.75)/(2*12*.75*.25)
    row = first.evidence.loc["CML"]
    assert row.Estimate == pytest.approx(-ordinary)
    assert row.SensitivityPointOnly == pytest.approx(-adjusted)
    assert row.AdjustmentUse == "sensitivity_only" and "ordinary CML" in first.summary
    more = pd.DataFrame({"ID":range(20,80),"Reader":"A","Mark":1})
    second = check(pd.concat([d,more]), difference=("B","A"),**kw)
    other = second.evidence.loc["CML"]
    assert other.SensitivityPointOnly == pytest.approx(adjusted)
    assert other.Lower == pytest.approx(-row.Upper) and other.SE == pytest.approx(row.SE)
    assert check(d,selection="score",**kw).evidence.loc["CML","AdjustmentUse"] == "withheld"


def test_no_adjustment_on_reduced_support_or_numerical_failure(monkeypatch):
    d = pd.DataFrame({"ID":np.repeat(range(12),2),"Reader":list("AB"*12),"Mark":[0,1]*9+[1,0]*3})
    kw = dict(estimator="CML",facets=["Reader"])
    reduced = check(d,**kw).evidence.loc["CML"]
    assert pd.notna(reduced.Estimate) and pd.isna(reduced.SensitivityPointOnly)
    assert reduced.AdjustmentReason == "rank_deficient"
    def fail(*a):
        raise np.linalg.LinAlgError
    monkeypatch.setattr(_person_total,"_sensitivity",fail)
    result = check(d,rating_max=1,**kw).evidence.loc["CML"]
    assert pd.notna(result.Lower) and result.AdjustmentReason=="weak_information"
    assert pd.isna(result.SensitivityPointOnly)


def test_evidence_reorders_and_an_unmatched_work_can_change_the_pool():
    d = two_criteria()
    q = check(d,estimator="CML")
    rev = check(d.sample(frac=1,random_state=30),estimator="CML",difference=("B","A"))
    assert q.evidence.loc["CML","SensitivityPointOnly"] == pytest.approx(
        -rev.evidence.loc["CML","SensitivityPointOnly"],abs=1e-7)
    only = d[d.Scale=="X"]
    extra = pd.DataFrame([(42,"C","X",1),(42,"C","Y",2)],columns=d.columns)
    a = check(pd.concat([only,extra]),criterion_errors="dependent")
    assert a.details["record_support"]["MultiMarkReaderWorks"] == 1 and "criterion_errors" in a.reasons
    assert "sensitivity" not in a.details


def test_direction_guard_and_csv_survive_a_reversal(monkeypatch, tmp_path):
    monkeypatch.setattr(_person_total,"_sensitivity",lambda terms,theta: -theta[0])
    d = pd.DataFrame({"ID":np.repeat(range(30),2),"Reader":list("AB"*30),"Mark":[0,1]*26+[1,0]*4})
    x = check(d,estimator="CML",facets=["Reader"],rating_max=1)
    assert x.evidence.loc["CML","Upper"]<0 and "conditional_bias_reversal" in x.reasons
    assert x.status=="direction_held" and not x.less_severe_reader
    file = tmp_path/"review.csv"
    x.evidence.to_csv(file)
    back = pd.read_csv(file,index_col=0)
    assert back.ComparisonReasons.str.contains("conditional_bias_reversal").all()
    assert back.loc["CML","SensitivityPointOnly"]>0


def test_adaptive_sd_rechecks_stationarity_and_preserves_history(tmp_path):
    from scipy.special import softmax
    rep=8
    rng=np.random.default_rng(rep)
    eta=rng.normal(0,3,(90,1))-np.array([-.6,.6])
    p=softmax(eta[:,:,None]*np.arange(4)+[0,.9,.9,0],axis=2)
    scores=(rng.random((90,2,1))>p.cumsum(2)[:,:,:3]).sum(2)
    d=pd.DataFrame([(i,"AB"[j],x) for i,pair in enumerate(scores) for j,x in enumerate(pair)
                    if i<40 or i%2==j],columns=["Work","Rater","Grade"])
    a=mf.fit(d,person="Work",facets=["Rater"],score="Grade",rating_min=0,rating_max=3,
             method="MML",outputs=[],quad_points="adaptive",population_sd="estimate",selection="planned",
             interval_requests=[dict(facet="Rater",difference=("B","A"),work_facets=[],allocation="independent")])
    records=a["result"]["numerical_review"]["attempts"]
    assert [r["Action"] for r in records] == ["refit","accepted"]
    assert "GH15:population_sd_stationarity" in records[0]["Reason"]
    assert records[0]["ScoreShift"]<.01 and records[0]["CovarianceChange"]>.01
    assert records[1]["Points"]==29 and records[1]["ComparisonPoints"]==57
    assert all(r["passed"] for r in a["result"]["numerical_review"]["checks"])
    interval=a.tables("intervals")[0][1].iloc[-1]
    assert interval.Estimate==pytest.approx(1.35376,abs=.0001)
    assert interval.CIEligible and not interval.SupportsFormalInference
    f=tmp_path/"refined.mfrm"
    a.save(f)
    loaded=mf.load_project(f)
    pd.testing.assert_frame_equal(loaded.tables("quadrature")[0][1],a.tables("quadrature")[0][1])


@pytest.mark.parametrize("adaptive,estimated,failed,retry", [
    (True,True,["GH15:population_sd_stationarity"],True),
    (False,True,["GH15:population_sd_stationarity"],False),
    (True,False,["GH15:scaled_gradient","full_covariance_change"],False),
    (True,True,["GH15:scaled_gradient","GH29:scaled_gradient"],False),
    (True,True,["GH15:scaled_gradient","full_covariance_change","structural_boundary"],False),
    (True,True,["GH15:scaled_gradient","full_covariance_change","optimizer_termination"],False),
])
def test_only_quadrature_sensitive_failures_can_refine(monkeypatch,adaptive,estimated,failed,retry):
    from mfrmpy._core import numerical_qualification as nq
    monkeypatch.setattr(nq.engine,"mfrm_estimate",lambda **kw:dict(q=kw["quad_points"]))
    def review(result, **kw):
        problems=failed if result["q"]==15 else []
        checks=[dict(check=k,passed=k not in problems) for k in
                sorted(set(failed)|{"GH29:scaled_gradient","GH29:population_sd_stationarity"})]
        return dict(record_hash="",checks=checks,passed=not problems,reason=", ".join(problems))
    monkeypatch.setattr(nq,"compute",review)
    a=nq.fit_auto(None,dict(quad_points=15,adaptive_quadrature=adaptive,
                            estimate_population_sd=estimated),lambda x:None)
    assert a["q"]==(29 if retry else 15)
    assert a["numerical_review"]["passed"]==retry
