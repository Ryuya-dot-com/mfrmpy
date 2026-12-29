from math import comb

import numpy as np
import pandas as pd
import pytest

import mfrmpy as mf
from mfrmpy._core.pair_review import median_interval

COL = dict(person="Person", facets=["Rater","Task","Criterion"], score="Score", rating_min=0, rating_max=5)
PAIR = dict(rater="Rater", difference=("R1","R2"), work_facets=["Task"])
REQ = [dict(facet="Rater",difference=PAIR["difference"],work_facets=["Task"])]
MML = dict(method="MML", population_sd="estimate", quad_points="adaptive")


def test_standardized_direction():
    def panel(prefix, shares):
        rows = []
        for peer, count in zip("BCDE",shares):
            for i in range(abs(count)):
                key = prefix+peer+str(i)
                for r,grade in (("A",2),(peer,2-int(np.sign(count)))):
                    rows.append((key, "S"+key, "Content",r,grade))
        return pd.DataFrame(rows,columns=["Work","Source","Probe","Rater","Grade"])
    for design,expected in [((9,9,-1,-1),"replicated"),((-1,-1,9,9),"composition_sensitive"),
                            ((-9,-9,1,1),"not_replicated")]:
        check = mf.allocate_double_ratings(panel("old",(9,9,-1,-1)),work="Work",seed=0,n=0,
                 review={"coaching":dict(levels=4,confirm=panel("new",design))})
        row=check["priorities"].iloc[0]
        details=check["comparisons"]
        assert row.Status==expected
        assert row.Mean==pytest.approx(details.Weight @ details.Mean)
        assert row.NewMean==pytest.approx(details.NewWeight @ details.NewMean)
        if expected=="composition_sensitive":
            assert row.StandardizedMean==pytest.approx(-.8) and row.Reversals==4
            assert "Practice only" in str(check)


def test_sparse_direction():
    d=mf.load_example()
    order=d.groupby("Person").Score.mean().sort_values().index
    keep=d.Person.isin(order[:15])==d.Rater.isin(["R1","R3"])
    part=d[keep | (d.Person.eq(order[14]) & d.Rater.eq("R2"))]
    audit=mf.check_rater_contrast(part,**COL,**PAIR,compare_methods=True)
    s=audit["sensitivity"]
    assert not s["zero_inclusion_changed"] and s["sign_changed"]
    assert s["hold_direction"] and "single_link" in s["review_reasons"]
    assert audit["pair_evidence"]["MatchedIDs"]==1
    assert "MedianLower" not in audit["pair_evidence"]


@pytest.mark.parametrize("spec", [MML, dict(method="JMLE"), dict(method="MML", population_prior_sd=1.,quad_points=61)])
def test_declared_units(tmp_path,spec):
    d=mf.load_example()
    fit=mf.fit(d,**COL,**spec,interval_requests=REQ)
    fit.save(tmp_path/"trial.mfrm")
    restored=mf.load_project(tmp_path/"trial.mfrm")
    rows=restored.tables("interval")[0][1]
    pd.testing.assert_frame_equal(fit.tables("interval")[0][1],rows)
    row=rows.iloc[-1]
    assert (row.SharedIDs,row.SharedWorks,row.MatchedCells)==(30,60,240)
    assert (row.MedianScoreGap,row.MedianLower,row.MedianUpper)==(.5,.25,.875)
    out=tmp_path/"trial.out"
    restored.export(out,format="out",kind="interval")
    assert "60 shared works" in out.read_text(encoding="utf-8")
    restored.export(tmp_path/"tables",format="csv",kind="interval")
    info=pd.read_csv(tmp_path/"tables/00_manifest.csv")
    assert pd.read_csv(tmp_path/"tables"/info.File.iloc[0]).iloc[-1].SharedWorks==60


def test_no_shared_work():
    d=mf.load_example()
    first=d.Person.str[1:].astype(int).mod(2).eq(1)==d.Task.eq("Task1")
    d=d[d.Rater.isin(PAIR["difference"]) & (first==d.Rater.eq("R1"))].reset_index(drop=True)
    fit=mf.fit(d,**COL,**MML,interval_requests=REQ)
    row=fit.tables("interval")[0][1].iloc[-1]
    assert row.AssignmentSupport=="observed" and row.Review=="no_matches"
    assert (row.SharedIDs,row.SharedWorks,row.MatchedCells)==(30,0,0)
    assert "No same-condition pairs" in str(fit)
    assert "higher ratings for the first" not in str(fit)
    assert mf.check_rater_contrast(d,**COL,rater="Rater",difference=PAIR["difference"])["pair_evidence"]["SharedWorks"] is None

    pytest.importorskip("matplotlib")
    from xml.etree import ElementTree as ET
    import re

    # A row without an overlap statistic is different from a measured zero.
    html = fit.report("html", plots=[])
    table, = [ET.fromstring(t) for t in re.findall(r"<table\b.*?</table>", html, re.S) if "SharedWorks" in t]
    col = [c.text for c in table.findall("./thead/tr/th")].index("SharedWorks")
    counts = [tr[col].text for tr in table.findall("./tbody/tr")]
    assert counts[:-1] and set(counts[:-1]) == {"—"}
    assert float(counts[-1]) == 0


def test_clones_preserved_but_intervals_blocked():
    d=mf.load_example()
    dup=pd.concat([d,d.assign(Criterion=d.Criterion+" copy")],ignore_index=True)
    check=mf.check_design(dup,**COL,interval_requests=REQ)
    assert not check["ok"] and check["included_rows"]==1920
    a=mf.fit(dup,**COL,**MML,interval_requests=REQ)
    row=a.tables("interval")[0][1].iloc[-1]
    assert row.CIUse=="withheld" and row.Reason=="identical_profiles"
    assert pd.isna(row.Lower) and pd.isna(row.SE)
    assert "Identical score profiles" in str(a)
    assert not mf.check_design(dup,**COL,interval_requests=[dict(facet="Rater",difference=PAIR["difference"])])["ok"]


def test_order_limits():
    for n in (1,5,6,10,20,30):
        bounds=median_interval(list(range(n)),.95)
        tail=lambda k: 2*sum(comb(n,i) for i in range(k+1))/2**n
        if n<6:
            assert bounds is None
        else:
            lo,hi=bounds
            assert hi==n-1-lo and tail(lo)<=.05<tail(lo+1)


@pytest.mark.parametrize("bad",["Rater",["Rater"],["Task","Task"],["Unknown"]])
def test_work_spec(bad):
    with pytest.raises(ValueError,match="work_facets"):
        mf.check_design(mf.load_example(),**COL,interval_requests=[dict(REQ[0],work_facets=bad)])


def test_csv(tmp_path):
    file=tmp_path/"a.csv"
    file.write_text('\ufeffID,Score,Note\n01,2,"a,b"\nNA,,z\n', encoding="utf-8")
    frame=mf.read_ratings(file,usecols=["Score","ID"])
    assert frame.values.tolist()==[["2","01"],["","NA"]]
    for text in ["ID,Score,Score\n1,0,1","ID,Score\n2,1,3","ID,Score\n1", "ID,Score\n", "ID, Score\n01,1"]:
        file.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError):
            mf.read_ratings(file,usecols=["Score"])


def test_conditional_tail_by_enumeration():
    from itertools import combinations
    from mfrmpy._core.pair_review import concentration

    sizes=[3,2,4,1]
    signs=np.array([1,1,-1,1,1,-1,-1,-1,-1,1])
    groups=np.repeat(range(len(sizes)),sizes)
    observed={i:signs[groups==i] for i in range(4)}
    actual=concentration(observed)
    def discord(x):
        return sum(x[i]!=x[j] for i,j in combinations(range(len(x)),2) if groups[i]==groups[j])
    counts=[]
    for selected in combinations(range(10),5):
        counts.append(discord([i in selected for i in range(10)]))
    assert actual["DependenceP"] == pytest.approx(np.mean(np.array(counts)<=discord(signs)))
    assert concentration({i:-v for i,v in observed.items()})==actual


def test_local_dependence_and_independent_units():
    d=mf.load_example()
    # Every criterion moves in one direction on the same work, without identical profiles.
    keep=d.Rater.isin(["R1","R2"])
    grades=d.Criterion.map({"Content":0,"Language":1,"Organization":2,"Mechanics":3})
    d.loc[keep,"Score"]=(grades+((d.Rater=="R1")==(d.Task=="Task1")).astype(int))[keep]
    result=mf.check_design(d,**COL,interval_requests=REQ)
    info=result["comparisons"][0]["pair_evidence"]
    assert info["Review"]=="within_work_dependence" and info["DependenceP"]<.05
    assert info["MedianScoreGap"]==0 and not result["ok"]
    model=mf.fit(d,**COL,**MML,interval_requests=REQ)
    row=model.tables("interval")[0][1].iloc[-1]
    assert not row.CIEligible and row.MedianScoreGap==0
    assert row.Reason=="within_work_dependence"


@pytest.mark.parametrize("allocation,returned", [("independent",True),("unknown",False),("ability",False)])
def test_allocation_guard(tmp_path,allocation,returned):
    d=mf.load_example()
    d=d[~(d.Person.eq(d.Person.iloc[0]) & d.Rater.eq("R1"))].reset_index(drop=True)
    request=dict(REQ[0],allocation=allocation)
    check=mf.check_design(d,**COL,interval_requests=[request])
    assert check["comparisons"][0]["pair_evidence"]["AllocationHold"] is not returned
    model=mf.fit(d,**COL,**MML,interval_requests=[request])
    path=tmp_path/"test.mfrm"
    model.save(path)
    for obj in (model,mf.load_project(path)):
        row=obj.tables("interval")[0][1].iloc[-1]
        assert row.Allocation==allocation and bool(row.CIEligible)==returned
        if not returned:
            assert row.Reason=="allocation_review" and np.isfinite(row.Estimate)
            assert pd.isna(row.Lower) and pd.isna(row.SE)


def test_repeated_work_keys_need_occasion():
    data = mf.load_example()
    data = pd.concat([data, data[data.Rater.eq("R1")].iloc[:1]], ignore_index=True)
    with pytest.warns(UserWarning, match="Repeated person-facet"):
        result = mf.check_design(data, **COL, interval_requests=REQ)
    assert not result["ok"] and "Repeated rating keys" in result["summary"]
    with pytest.warns(UserWarning, match="Repeated person-facet"):
        fit = mf.fit(data, **COL, **MML, interval_requests=REQ)
    row = fit.tables("interval")[0][1].iloc[-1]
    assert not row.CIEligible and row.Review == "repeated_cells"
    assert row.Reason == "stat.ratings.unresolved_repeats"
    assert "MedianScoreGap" not in row


def test_roundoff_is_not_a_reversal():
    data = mf.load_example()
    keys = ["Person", "Task", "Criterion"]
    first = data[data.Rater.eq("R1")].set_index(keys).Score
    other = data.Rater.eq("R2")
    data.loc[other, "Score"] = first.reindex(data[other].set_index(keys).index).to_numpy()
    check = mf.check_rater_contrast(data, **COL, **PAIR, compare_methods=True)
    decision = check["sensitivity"]
    assert decision["direction"] == "undetermined" and decision["sign_changed"] is None
    assert decision["hold_direction"]
