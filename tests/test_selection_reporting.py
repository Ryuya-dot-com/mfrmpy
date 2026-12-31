"""Retain point estimates without publishing intervals for selected ratings."""
from itertools import product

import numpy as np
import pandas as pd
import pytest

import mfrmpy as mf


@pytest.fixture(scope="module")
def ratings():
    return pd.DataFrame([dict(Person=f"{p:03d}", Rater=f"R{r}", Task=f"T{t}", Score=(p+2*r+t)%3)
                         for p, r, t in product(range(30), range(3), range(2))])


FIXED = dict(person="Person", score="Score", rating_min=0, rating_max=2,
             method="MML", quad_points=61, reltol=1e-11)
PAIR = ("R1", "R0")
RULES = [("score", "score_selection"), ("quota", "fixed_quota"),
         ("unknown", "selection_unconfirmed"), ("planned", "")]


def _check(frame, reason):
    assert frame.Estimate.notna().all()
    for col in ("SE", "Lower", "Upper", "WaldP", "HolmP", "Width"):
        if col in frame:
            assert (frame[col].isna() if reason else frame[col].notna()).all(), col
    if "CIEligible" in frame:
        assert frame.CIEligible.eq(not reason).all()
    if reason:
        assert frame.Reason.eq(reason).all()


@pytest.mark.parametrize("rule,reason", RULES)
def test_joint_and_anchor_selection(ratings, rule, reason, tmp_path):
    fit = mf.fit(ratings, **FIXED, selection=rule, facets=["Rater", "Task"],
                 interval_requests=[dict(facet="Rater", difference=PAIR)],
                 joint_settings=dict(facet_a="Rater", facet_b="Task", difference=(("R2","T0"),("R0","T0"))))
    fit = fit.with_anchor_sensitivity(rater="Rater", difference=PAIR, intervals=True,
                                      scenarios={"other": dict(population_prior_sd=1.1)})
    fit.save(tmp_path / "s.mfrm")
    for result in (fit, mf.load_project(tmp_path / "s.mfrm")):
        joint = result.tables("joint")[0][1]
        assert len(joint) == 7
        _check(joint, reason)
        _check(result.tables("intervals")[0][1], reason)
        tables = dict((title, table) for title, table, _ in result.tables("anchor_sensitivity"))
        for name in ("Anchor sensitivity intervals", "Anchor sensitivity levels"):
            _check(tables[name], reason)
        if reason:
            assert tables["Anchor sensitivity levels"].JointCovariance.isna().all()
    if reason:
        for kind in ("joint", "anchor_sensitivity", "intervals"):
            manifest = pd.read_csv(result.export(tmp_path / kind, format="csv", kind=kind)[0])
            assert not manifest.CIEligible.any()
        pytest.importorskip("matplotlib")
        assert reason in result.report("html")
        if rule == "score":
            for options in (dict(kind="joint"), dict(kind="anchor_sensitivity"),
                            dict(kind="anchor_sensitivity", view="difference")):
                fig = result.plot(**options)
                assert "Score-based selection" in fig._supxlabel.get_text()
                if options == dict(kind="anchor_sensitivity"):
                    for ax in fig.axes:
                        lo, hi = ax.get_xlim()
                        assert lo <= -.05 and hi >= .05
                        assert "less than 1e-9" in ax.get_xlabel()
                    assert fig.axes[0].get_xlim() == fig.axes[-1].get_xlim()
                assert any(reason in t.get_text() for ax in fig.axes for t in [*ax.texts, *ax.get_yticklabels()])


@pytest.mark.parametrize("rule,reason", RULES)
def test_group_contrast_selection(ratings, rule, reason, tmp_path):
    schools = mf.prepare_rater_dff_data(ratings.assign(School=np.where(ratings.Person.lt("015"), "A","B")),
                                        rater="Rater", group="School", cell_facet="Cell")
    fit = mf.fit(schools, **FIXED, selection=rule, facets=["Task","Cell"], noncenter_facet="Cell",
                 interval_requests=[dict(facet="Cell")])
    result = fit.with_rater_dff(rater="Rater", group="School", cell_facet="Cell",
                                 difference=PAIR, group_difference=("B","A"), important_difference=.3)
    result.save(tmp_path / "g.mfrm", include_extra_data=True)
    for obj in (result, mf.load_project(tmp_path / "g.mfrm")):
        frame = obj.tables("rater_dff")[0][1]
        _check(frame, reason)
        if reason:
            assert frame.Status.item() == "point_only" and "No group contrast interval" in str(obj)
    manifest = pd.read_csv(obj.export(tmp_path/"group", format="csv", kind="rater_dff")[0])
    assert bool(manifest.CIEligible.iloc[0]) == (not reason)


@pytest.mark.parametrize("work", [None, ["Task"]])
@pytest.mark.parametrize("missing,extra", [(False,False), (True,False), (False,True)])
def test_roster_discrepancy_always_holds_direction(work, missing, extra):
    data = mf.load_example()
    plan = data.iloc[int(extra):].drop(columns="Score")
    result = mf.check_rater_contrast(data.iloc[int(missing):], person="Person",
        facets=["Rater","Task","Criterion"], score="Score", rating_min=0, rating_max=5,
        rater="Rater", difference=("R1","R2"), work_facets=work, compare_methods=True,
        planned_assignments=plan, selection="planned")
    assert len(result["plan"]["missing"]) == int(missing)
    assert len(result["plan"]["unplanned"]) == int(extra)
    review = result["sensitivity"]
    assert review["hold_direction"] == (missing or extra)
    assert review["review_reasons"].count("reconcile_roster") == int(missing or extra)
