"""One independent person can supply many dependent criterion marks."""
import numpy as np
import pandas as pd
import pytest
import mfrmpy as mf

OPTIONS=dict(person="Person",facets=["Rater","Task","Criterion"],score="Score",
             rater="Rater",difference=("R1","R2"),rating_min=0,rating_max=5,
             work_facets=["Task"],compare_methods="paired")


def pair(x,**kw):
    return mf.check_rater_contrast(x,**(OPTIONS|kw))["paired"]


def ratings(d):
    return pd.DataFrame([(str(p),"x",str(c),r,int(2+(r=="R2")*v))
        for p,marks in enumerate(d) for c,v in enumerate(marks) for r in ("R1","R2")],
        columns=["Person","Task","Criterion","Rater","Score"])


def test_delete_whole_ids_includes_all_tasks_and_direction():
    x=mf.load_example()
    p=pair(x)
    assert p["informative_ids"]==30 and p["matched_cells"]==240
    assert p["use"]=="screening_only" and not p["supports_formal_inference"]
    assert not p["hold_direction"]
    wide=x.pivot(index=["Person","Task","Criterion"],columns="Rater",values="Score")
    wide=wide.reset_index().reset_index(names="key")
    def ref(d):
        return mf.paired_rater_interval(d,work="key",difference=("R1","R2"),
                                        rating_levels=range(6)).estimate
    vals=[ref(wide[wide.Person!=u]) for u in wide.Person.unique()]
    assert p["estimate"]==pytest.approx(ref(wide))
    assert p["se"]==pytest.approx(np.std(vals)*np.sqrt(29))
    assert p["deletion_range"]==pytest.approx([min(vals),max(vals)])
    rev=pair(x.iloc[::-1],difference=("R2","R1"))
    assert rev["estimate"]==pytest.approx(-p["estimate"])
    assert rev["upper"]==pytest.approx(-p["lower"])
    assert p["width"]==pytest.approx(p["upper"]-p["lower"])


def test_unequal_counts_and_identical_zero_disagreement_ids():
    d=[[1],[1],[1],[1],[-1],[-1],[0],[0]]
    p=pair(ratings(d))
    assert p["estimate"]==pytest.approx(np.log(2)) and p["matched_ids"]==8
    assert p["informative_ids"]==6 and p["hold_direction"]
    expected=np.std([np.log(1.5)]*4+[np.log(4)]*2)*np.sqrt(5)
    assert p["se"]==pytest.approx(expected)
    assert p["upper"]==pytest.approx(np.log(2)+2.5705818366*expected)


@pytest.mark.parametrize("marks,reason", [
    ([[0]]*12,"all_tied"),([[1]]*7,"one_direction"),
    ([[1],[-1],[0]]*2,"few_informative_ids"),
    ([[1]]*6+[[-1]],"unstable_deletion"),
    ([[1,-1]]*7,"no_spread")])
def test_zero_uncertainty_is_never_imputed(marks,reason):
    r=pair(ratings(marks))
    assert r["reason"]==reason and r["use"]=="withheld"
    assert r["lower"] is None and r["upper"] is None and r["hold_direction"]


def test_guarded_selection_and_missing_keys():
    x=mf.load_example()
    p=pair(x,allocation="ability")
    assert p["estimate"] is not None and p["lower"] is None
    assert p["reason"]=="allocation_review"
    assert pair(x,selection="score")["estimate"] is None
    assert pair(x,selection="unknown")["estimate"] is None
    y=x.drop(x[x.Rater=="R1"].index[:1])
    assert pair(y)["reason"]=="selection_unconfirmed"
    roster=x.drop(columns="Score")
    assert pair(y,planned_assignments=roster,selection="planned")["reason"]=="reconcile_roster"
    clone=x[x.Criterion==x.Criterion.iloc[0]].assign(Criterion="extra")
    assert pair(pd.concat([x,clone],ignore_index=True))["reason"]=="identical_profiles"
    assert pair(pd.concat([x,x.iloc[:1]],ignore_index=True))["reason"]=="repeated_cells"
    with pytest.raises(ValueError,match="work_facets"):
        pair(x,work_facets=None)


def test_sparse_and_indirect():
    x=mf.load_example()
    one=x[(x.Person==x.Person.iloc[0]) | (x.Rater!="R1")]
    assert pair(one,allocation="independent",selection="planned")["lower"] is None
    split=x[(x.Rater!="R2")|(x.Person!=x.Person.iloc[0])]
    split=split[(split.Rater!="R1")|(split.Person==x.Person.iloc[0])]
    assert pair(split)["reason"]=="no_matches"


def test_automatic_review_and_previous_route():
    x=mf.load_example()
    check=mf.check_rater_contrast(x,**(OPTIONS|dict(compare_methods=True)))
    assert check["paired"]==pair(x)
    assert "ID jackknife" in check["review"] and len(check["sensitivity"]["estimates"])==2
    nofit=mf.check_rater_contrast(x,**(OPTIONS|dict(compare_methods=False)))
    assert "paired" not in nofit and "sensitivity" not in nofit


def test_dependent_signs_and_saved_model_are_separate(tmp_path):
    x=ratings([[1,1,1,0],[1,1,0,1],[-1,-1,-1,0],[-1,-1,0,-1],
               [1,0,1,1],[-1,0,-1,-1],[0,-1,-1,-1],[0,1,1,1]]*2)
    paired=mf.check_rater_contrast(x,**OPTIONS)
    assert paired["pair_evidence"]["Review"]=="within_work_dependence"
    p=paired["paired"]
    assert p["hold_direction"] and p["use"]=="screening_only"
    assert "Do not restore" in paired["review"]
    d=mf.load_example()
    fit=mf.fit(d,person="Person",facets=OPTIONS["facets"],score="Score",rating_min=0,rating_max=5,
           method="JMLE",interval_requests=[dict(facet="Rater",difference=("R1","R2"),work_facets=["Task"])])
    fit.save(tmp_path/"saved.mfrm")
    t=mf.load_project(tmp_path/"saved.mfrm").tables("interval")[0]
    assert "compare_methods='paired'" in t[2]
    assert t[1].iloc[-1].MatchedIDs==30
    assert "jackknife" not in t[1].iloc[-1].Interval


def test_undeclared_allocation_keeps_only_a_descriptive_point():
    x=mf.load_example()
    x=x.loc[~((x.Rater=="R1") & (x.Person==x.Person.iloc[0]))]
    p=pair(x)
    assert p["reason"]=="allocation_review" and p["estimate"] is not None
    assert p["width"] is None
    assert pair(x,selection="score")["estimate"] is None
    assert pair(x,allocation="independent",selection="planned")["use"]=="screening_only"
