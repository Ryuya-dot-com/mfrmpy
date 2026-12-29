"""Only a pair of observed adjacent grades can close a practice search."""
import pandas as pd
import pytest
import mfrmpy as mf

C = ["ID", "Probe", "Rater"]
G = [*C, "Grade"]


def sample():
    return pd.DataFrame([(str(i), "P", r, 0 if r == "A" else 2)
                         for i in range(6) for r in "ABC"] +
                        [("x", "P", "B", 1)], columns=G)


def ask(d, extra, check=None):
    opt = dict(levels=4, additional=extra)
    if check is not None:
        opt["confirm"] = check
    return mf.allocate_double_ratings(d, work="ID", n=0, seed=0, review={"coaching": opt})


def plan(d, **kwargs):
    return ask(d, kwargs)["additional"]


@pytest.mark.parametrize("flip", [False, True])
def test_one_more_grade_frozen_focus_and_separate_evidence(flip):
    d = sample()
    if flip:
        d.Grade = 2-d.Grade
        d.loc[d.Rater == "A", "Grade"] = 3
        d.loc[d.ID == "x", "Grade"] = 0
        # The smallest crossed step is 0/1 for both directions.
    d["Source"] = "secret-"+d.ID
    check = d.assign(ID="c"+d.ID, Source="check-"+d.ID)
    first = ask(d, 1, check)
    step = first["additional"]
    assert step["status"] == "rate" and step["unit"] == "x"
    assert step["assignments"].to_dict("records") == [dict(ID="x", Probe="P", Rater="A")]
    assert not len(first["examples"]) and "secret-" not in str(first)
    assert "full rubric (0 to 3)" in str(first).replace("\n", " ")
    log = step["assignments"].assign(Grade=int(flip))
    final = ask(d, dict(n=1, observed=log), check)
    assert final["additional"]["status"] == "found"
    assert final["additional"]["assignments"].empty and final["examples"].iloc[0].Works == ("x",)
    for tab in ["evidence", "priorities"]:
        pd.testing.assert_frame_equal(first[tab].drop(columns="Action", errors="ignore"),
                                      final[tab].drop(columns="Action", errors="ignore"))
    miss = ask(d, dict(n=1, observed=log.assign(Grade=2)), check)
    assert miss["additional"]["status"] == "exhausted" and miss["examples"].empty
    assert ask(d.sample(frac=1,random_state=9), 1, check.assign(Grade=0))["additional"]["work"] == "x"


def test_peer_can_finish_without_focal_capacity_and_only_for_this_probe():
    d = sample().iloc[:-1]
    d = pd.concat([d, pd.DataFrame([("w", "P", "A", 0), ("w", "Q", "C", 1)], columns=G)])
    a = plan(d, n=2, capacity={"B": 1, "C": 1})
    assert a["assignments"].Rater.tolist() == ["B"]
    assert plan(d, n=2, capacity={"C": 1})["status"] == "hold"
    found = plan(d, n=2, capacity={"B": 1}, observed=a["assignments"].assign(Grade=1))
    assert found["status"] == "found"
    assert plan(d, n=2, capacity={"B": 1}, observed=a["assignments"].assign(Grade=2))["status"] == "hold"


def test_no_reuse_of_related_versions_across_probes_or_log():
    d = sample().assign(Material=lambda t: t.ID)
    d.loc[d.ID == "x", "Material"] = "0"
    assert plan(d, n=2)["status"] == "collect"
    assert plan(d, n=1)["status"] == "hold"
    bad = pd.DataFrame([("x", "P", "A", 1)], columns=G)
    with pytest.raises(ValueError):
        plan(d, n=2, observed=bad)
    with pytest.raises(ValueError, match="Material"):
        plan(d, n=2, observed=bad.assign(ID="z"))
    with pytest.raises(ValueError, match="material"):
        plan(d, n=2, observed=bad.assign(ID="z", Material="0"))
    d.loc[0,"Material"] = "unexpected"
    with pytest.raises(ValueError, match="Material"):
        plan(d, n=2)


def test_two_readings_require_joint_feasibility_and_cancel_on_failure():
    d = sample()
    d.loc[d.ID == "x", "Grade"] = 2
    eligible = pd.DataFrame([("x", "P", "A"), ("x", "P", "C")], columns=C)
    assert plan(d, n=1, eligible=eligible)["status"] == "hold"
    assert plan(d, n=2, eligible=eligible.head(1))["status"] == "hold"
    a = plan(d, n=2, eligible=eligible)
    assert a["status"] == "rate" and a["reserve"] == "C"
    assert a["assignments"].Rater.tolist() == ["A"]
    log = a["assignments"].assign(Grade=0)
    second = plan(d, n=2, eligible=eligible, observed=log)
    assert second["assignments"].Rater.tolist() == ["C"]
    stop = plan(d, n=2, eligible=eligible, observed=log.assign(Grade=2))
    assert stop["remaining"] == 1 and stop["status"] == "hold"


def test_new_work_stays_separate_from_original_registers_and_pairs():
    d = sample().assign(Source=lambda t: "s"+t.ID, Material=lambda t: t.ID)
    y = d.drop(columns="Material").assign(ID="y"+d.ID, Source="y"+d.Source)
    empty = d[C].iloc[:0]
    assert plan(d, n=3, eligible=empty)["status"] == "hold"
    req = dict(n=3, eligible=empty, new=["A", "C"])
    assert ask(d, req, y.drop(columns="Source"))["additional"]["status"] == "hold"
    first = ask(d, req, y)["additional"]
    assert first["status"] == "collect" and first["reserve"] == "C" and first["work"] is None
    log = first["assignments"].assign(ID="w", Unit="u", Grade=0, Source="sw", Material="new")
    for key, value in [("ID","yx"), ("Unit","yx"), ("Unit","x"), ("Source","sx"), ("Source","ysx")]:
        with pytest.raises(ValueError):
            ask(d, dict(req, observed=log.assign(**{key:value})), y)
    second = ask(d, dict(req, observed=log), y)["additional"]
    assert second["work"] == "w" and second["unit"] == "u"
    assert second["assignments"].Rater.tolist() == ["C"]
    both = pd.concat([log,log.assign(Rater="C", Grade=1)])
    assert ask(d, dict(req, observed=both), y)["additional"]["status"] == "found"
    again = ask(d, dict(req, observed=log.assign(Grade=2)), y)["additional"]
    assert again["status"] == "collect" and again["remaining"] == 2


def test_non_directional_and_available_do_not_request_more():
    d = sample()
    assert plan(d.assign(Grade=2), n=2)["status"] == "not_applicable"
    d.loc[d.Rater != "A", "Grade"] = 1
    a = plan(d, n=2)
    assert a["status"] == "available" and a["assignments"].empty


@pytest.mark.parametrize("option", [
    dict(n=True), dict(n=0), dict(n=1, information="score"), dict(n=2, new=["A","Z"]),
    dict(n=1, eligible=sample()), dict(n=1, capacity={"B": True}), dict(n=1, capacity={"Z": 0}),
    dict(n=1, observed=sample().head(1)), dict(n=1, observed=sample().head(2)),
    dict(n=2, observed=sample().tail(1).assign(Rater="A",Grade=4)),
    dict(n=2, observed=sample().tail(1).assign(Rater="A",Grade=True)),
    dict(n=2, observed=sample().tail(1).assign(Rater="A",Unit="unrelated")),
    dict(n=2, eligible=sample()[C].head(1).assign(ID="unknown")),
    dict(n=2, observed=sample().tail(1).assign(Rater="A",Probe="Q")),
    dict(n=2, observed=pd.concat([sample().tail(1).assign(Rater="A")]*2)),
])
def test_reject_invalid_or_leaky_requests(option):
    with pytest.raises(ValueError):
        ask(sample(), option)
