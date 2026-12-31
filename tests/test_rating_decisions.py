"""Acceptance cases from the five field failures. All scores here are synthetic."""
from math import log

import numpy as np
import pandas as pd
import pytest
from scipy.special import logit
from scipy.stats import beta

import mfrmpy as mf

PAIR = dict(work="id", difference=("A", "B"))
LONG = dict(person="id", facets=["r"], score="s")
REQUEST = [dict(facet="r", difference=("A", "B"))]


def frame(pairs):
    return pd.DataFrame(pairs, columns=["A", "B"]).rename_axis("id").reset_index()


def long(d):
    return d.melt(id_vars="id", var_name="r", value_name="s")


@pytest.mark.parametrize("code", [99, -9])
def test_unknown_missing_codes_cannot_reverse_a_conclusion(code):
    d = frame([(0,1),(1,0)]*10)
    d.loc[:5, "B"] = code
    with pytest.raises(ValueError, match="rating_levels"):
        mf.paired_rater_interval(d, **PAIR)
    with pytest.raises(ValueError, match="outside rating_levels"):
        mf.paired_rater_interval(d, **PAIR, rating_levels=(0,1))
    original = d.copy()
    args = dict(rating_levels=[0,1], missing_codes=code)
    held = mf.paired_rater_interval(d, **PAIR, **args)
    assert held.status == "selection_unconfirmed" and held.estimate is held.lower is None
    ok = mf.paired_rater_interval(d, **PAIR, **args, selection="planned")
    assert ok.complete == 14 and ok.estimate == 0 and ok.lower < 0 < ok.upper
    assert mf.conditional_rater_contrast(d, **PAIR, **args)["status"] == held.status
    assert mf.check_design(long(d), **LONG, **args)["rating_scale"]["missing_counts"] == (6,)
    check = mf.check_rater_contrast(long(d), **LONG, **args, rater="r", difference=("B","A"))
    assert check["rating_scale"]["missing_counts"] == (6,)
    pd.testing.assert_frame_equal(d, original)


@pytest.mark.parametrize("levels,codes", [
    ([0,1,1],[]),([1,0],[]),([1,2],[1]),([0,1],[9,9]),([0,np.inf],[]),([True,2],[]),([],[])])
def test_bad_rubric(levels, codes):
    with pytest.raises(ValueError):
        mf.paired_rater_interval(frame([(0,1)]), **PAIR, rating_levels=levels, missing_codes=codes)


@pytest.mark.parametrize("model", ["RSM","PCM"])
def test_raw_scale_fit_reopen_and_probability_weighting(tmp_path, model):
    rng = np.random.default_rng(97)
    data = pd.DataFrame(dict(id=np.arange(300)//3,r=list("ABC")*100,s=rng.integers(0,3,300)))
    grades = [1,1.5,4]
    data.loc[0, "s"] = np.nan
    raw = data.assign(s=data.s.map(dict(enumerate(grades))).fillna(-9))
    options = dict(**LONG, model=model, method="MML", quad_points=41, reltol=1e-11,
                   **({"step_facet": "r"} if model == "PCM" else {}))
    a = mf.fit(raw, **options, rating_levels=grades, missing_codes=-9, selection="planned")
    path = tmp_path / "grades.mfrm"
    a.save(path)
    reopened = mf.load_project(path)
    assert reopened["rating_scale"]["original"].s.tolist() == raw.s.tolist()
    assert reopened["rating_selection"] == "planned"
    b = mf.fit(data, **options, rating_min=0, rating_max=2, outputs="measures")
    a = reopened.diagnose(outputs="measures")
    ta, tb = [m.tables("fair_average")[0][1] for m in (a,b)]
    np.testing.assert_allclose(ta.FairM,tb.FairM,atol=1e-10)
    cell = a.category_design(levels={"r":"A"},theta=0)
    assert not cell["withheld_reason"]
    prob = cell["categories"].Probability
    observed = ta.loc[(ta.Facet=="r") & (ta.Level=="A")].iloc[0]
    assert observed.RawFairZ == pytest.approx(prob @ grades)
    assert observed.RawObservedAverage == pytest.approx(raw.loc[raw.r.eq("A") & raw.s.ne(-9),"s"].mean())
    assert "RawFairM" in a.tables("person_scores")[0][1]
    pytest.importorskip("matplotlib")
    assert "RawFairM" in a.report("html")


def test_assignment_role_is_independent_of_subtraction_order():
    roster = pd.DataFrame({"id":range(10)})
    plan = mf.allocate_double_ratings(roster, work="id", first="A", n=4, seed=42)
    logbook = roster.assign(A=1, B=np.where(plan.DoubleScore,0,np.nan))
    def check(p, d):
        ab, ba = [mf.audit_double_ratings(p,d,work="id",difference=k,selection="planned")
                  for k in [("A","B"),("B","A")]]
        pd.testing.assert_series_equal(ab["rows"].PairStatus,ba["rows"].PairStatus)
        assert ab["off_plan"] == ba["off_plan"]
        return ab
    ok = check(plan, logbook)
    assert (ok["selected"],ok["retained"],ok["off_plan"],ok["unknown_role"]) == (4,4,0,0)
    role_missing = plan.drop(columns="FirstRater")
    assert check(role_missing,logbook)["unknown_role"] == 6
    i,j = plan.index[~plan.DoubleScore][:2]
    logbook.loc[[i,j],"B"] = 1
    logbook.loc[j,"A"] = np.nan
    assert check(plan,logbook)["off_plan"] == 2
    assert check(role_missing,logbook)["off_plan"] == 1
    plan.loc[j,"FirstRater"] = "B"
    assert check(plan,logbook)["off_plan"] == 1
    with pytest.raises(ValueError,match="conflicts"):
        mf.audit_double_ratings(plan,logbook,**PAIR,first="A")


def test_selection_requires_roster_and_a_bound_even_after_filtering():
    d = frame([(0,1)]*40+[(1,0)]*40+[(0,0)]*40+[(1,1)]*40)
    chosen = (d.A==0) | (d.id%4==0)
    d.loc[~chosen,"B"] = np.nan
    plan = d[["id"]].assign(DoubleScore=chosen, FirstRater="A", Initial=d.A,
                            InclusionProbability=np.where(d.A==0,1,.25))
    def audit(**changes):
        return mf.audit_double_ratings(plan.assign(**changes),d,**PAIR,selection="score",first_score="Initial")
    out = audit()
    assert out["minimum_ratio"] == 4 and not out["selection_issues"]
    assert out["by_first_score"].selected.tolist() == [80,20]
    assert mf.paired_rater_interval(out["pairs"],**PAIR).status == "score_selection"
    assert mf.paired_rater_interval(out["pairs"],**PAIR,retention_ratio=2).status == "insufficient_retention_bound"
    with pytest.raises(ValueError,match="conflict"):
        mf.paired_rater_interval(out["pairs"],**PAIR,selection="planned")
    ref = mf.paired_rater_interval(d,**PAIR,selection="score",retention_ratio=4)
    assert ref.estimate is None and ref.lower < 0 < ref.upper
    assert ref.lower == pytest.approx(logit(beta.ppf(.025,40,11))-log(4))
    assert mf.paired_rater_interval(out["pairs"],**PAIR,retention_ratio=4).lower == pytest.approx(ref.lower)
    assert mf.paired_rater_interval(d,**PAIR,selection="quota",retention_ratio=4).status=="fixed_quota"
    assert "first_score_mismatch" in audit(Initial=1-d.A)["selection_issues"]
    assert "zero_probability" in audit(InclusionProbability=chosen.astype(int))["selection_issues"]
    m = mf.fit(long(d), **LONG, rating_min=0, rating_max=1, selection="score", interval_requests=REQUEST)
    table = m.tables("intervals")[0][1]
    assert not table.CIEligible.any()
    assert table[["SE", "Lower", "Upper"]].isna().all().all()
    assert table.ConditionalUse.eq("Withheld").all()
    assert "ConditionalLower" not in table and "ConditionalUpper" not in table
    pytest.importorskip("matplotlib")
    assert "score_selection" in m.report("html")


def test_singleton_does_not_erase_exact_interval(tmp_path):
    pairs = [(0,1)]*6+[(1,0)]+[(0,0)]*4+[(1,1)]*4
    args = dict(**LONG,rating_min=0,rating_max=1,interval_requests=REQUEST)
    a = mf.fit(long(frame(pairs)),**args)
    b = mf.fit(long(frame(pairs+[(0,np.nan)])),**args)
    path = tmp_path/"mixed.mfrm"
    b.save(path)
    b = mf.load_project(path)
    for obj in [a,b]:
        t = obj.tables("intervals")[0][1].iloc[0]
        assert (t.CompletePairs,t.DiscordantPairs)==(15,7)
        assert t.ConditionalEstimate==pytest.approx(log(6))
        assert t.ConditionalLower==pytest.approx(logit(beta.ppf(.025,6,2)))
        assert t.ConditionalUpper==pytest.approx(logit(beta.ppf(.975,7,1)))
        assert t.ZeroDecisionDiffers
        assert "15 complete" in str(obj) and "ConditionalComparison" in obj.summary().Field.values
    assert t.SelectionHold == "selection_unconfirmed" and not t.CIEligible
    assert "Exploratory" in str(b)
    pytest.importorskip("matplotlib")
    fig = b.plot("interval")
    assert any("exploratory" in tick.get_text() for ax in fig.axes for tick in ax.get_yticklabels())
    assert "ConditionalLower" in b.report("html")
    tex = b.export(tmp_path/"mixed.tex",format="tex",kind="intervals",presentation="explained").read_text(encoding="utf-8")
    assert tex.count(r"\begin{longtable}") == 1
    # LaTeX permits wrapping inside long labels. Check the visible text.
    plain = tex.replace(r"\allowbreak{}", "")
    for text in ("Conditional","1.792","5.620","7 unequal","Withheld","selection"):
        assert text in plain


def test_single_task_and_planning_use_same_sensitivity_envelope():
    model = dict(ability_bounds=(-6,6),normal_sd=1.,location_bounds=(-1.,1.),contamination=0.,margin=.1)
    tasks = {"u":(0.,.5)}
    core = [(1.,0.,1.)]
    result = mf.plan_calibrated_contrast(designs={"one":tasks},scenarios={"equal":(core,core)},
        budget=60000,replicates=20,seed=123,**model)
    assert result["recommended"] is None
    plan = result["designs"]["one"]
    assert plan["sensitivity_bound"]==1 and plan["scenarios"]["equal"]["withheld"]==20
    scores = np.tile(np.repeat([0,1,2],[9600,10800,9600]),2)
    data = pd.DataFrame(dict(id=range(len(scores)),u=scores,g=np.repeat(["A","B"],30000)))
    def analyze(**kwargs):
        return mf.calibrated_group_contrast(data,work="id",group="g",groups=("A","B"),
            tasks=tasks,assume_calibrated=True,**model,**kwargs)
    safer = analyze()
    old = analyze(sensitivity_bound=0.)
    assert old["decision"] == "within_margin"
    assert safer["assumed_interval"]["decision"]==old["decision"]
    assert safer["decision"]=="withheld" and safer["lower"] < old["lower"] < old["upper"] < safer["upper"]
    assert safer["method"] == plan["method"] == "category_bounds"
    assert safer["half_width"] <= plan["design_half_width"]
    for cap in [-1,1.1,True]:
        with pytest.raises(ValueError):
            analyze(sensitivity_bound=cap)


def test_profile_contrast_matches_independent_conditional_score():
    # Within every nonextreme binary work the population term cancels.
    # Three raters, each possible winner and loser, and missing C ratings.
    from scipy.optimize import root
    from scipy.special import softmax
    rows = [(1,0,0)]*12+[(0,1,0)]*19+[(0,0,1)]*5+[(0,1,1)]*10+[(1,0,1)]*4+[(1,1,0)]*13
    rows += [(0,1,None)]*7+[(1,0,None)]*5
    def score(x):
        v = np.r_[x, 0.]
        pair = 12*softmax(-v[:2])-np.array([5,7])
        return (36*softmax(-v)-[12,19,5]-27*softmax(v)+[10,4,13])[:2]+pair
    ref = root(score,[0.,0.],tol=1e-12)
    assert np.linalg.norm(score(ref.x))<1e-10
    d = pd.DataFrame(rows,columns=list("ABC")).rename_axis("id").reset_index()
    answer = mf.conditional_rater_contrast(d,**PAIR,additional_raters=("C",),
        method="profile",rating_max=1,selection="planned")
    assert answer["estimate"] == pytest.approx(ref.x[0]-ref.x[1],abs=1e-9)


@pytest.mark.parametrize("method,model",[("JMLE","PCM"),("MML","RSM")])
def test_settings_are_retained_when_outputs_are_deferred(method,model,tmp_path):
    d = pd.DataFrame(dict(id=np.arange(180)//3, r=list("ABC")*60,
                          s=np.random.default_rng(51).choice(["1","1.5","4"],180)))
    d.loc[:1,"s"] = ["0.0"," "]
    fixed = [dict(Facet="r",Level="A",Anchor=.5)]
    opts = dict(**LONG, rating_levels=[1,1.5,4], missing_codes=0,
                anchors=fixed, selection="planned")
    with pytest.raises(ValueError, match="typo"):
        mf.fit(d,**dict(opts,anchors=fixed+[dict(Facet="typo",Level="B",Anchor=.25)]))
    opts.update(method=method,model=model)
    if model=="PCM":
        opts["step_facet"]="r"
    direct = mf.fit(d,**opts,outputs="measures")
    base = mf.fit(d,**opts)
    base.save(tmp_path/"partial.mfrm")
    for a in (base,mf.load_project(tmp_path/"partial.mfrm")):
        final = a.diagnose(outputs="measures")
        assert final["rating_selection"]=="planned" and final["rating_scale"]["missing_counts"]==(1,)
        assert final["fit_settings"]["anchors"]==fixed
        assert final["fit_settings"]["method"]==method and final["fit_settings"]["model"]==model
        assert len(final["result"]["prep"]["data"])==178
        assert final["result"]["params"]["facets"]["r"][0]==.5
        pd.testing.assert_frame_equal(final.tables("fair_average")[0][1],direct.tables("fair_average")[0][1],
                                      check_dtype=False,atol=1e-10,rtol=1e-10)
