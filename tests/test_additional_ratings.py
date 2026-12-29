"""Planning is blinded to grades and cannot change the observed design."""
import itertools
import numpy as np
import pandas as pd
import pytest
import mfrmpy as mf


def check(data, additional, pair=("A", "B"), **settings):
    return mf.check_rater_contrast(
        data, person="Student", facets=["Reader", "Task"], rater="Reader",
        score="Grade", difference=pair, additional=additional, **settings)


def sample(readers):
    return pd.DataFrame(dict(Student=range(len(readers)), Task="01",
                             Reader=list(readers), Grade=np.arange(len(readers)) % 3))


def test_direct_blind_and_reversible():
    data = sample("AAABBBCC")
    data = pd.concat([data, data.assign(Task="02")], ignore_index=True)
    out = check(data, 4)
    assert out["status"] == "common_location_only"
    p = out["additional"]
    assert p["status"] == "proposed" and p["before"] == 0 and p["after"] == 2
    assert p["worst_one_missing"] == 1.5 and p["load"] == {"A": 2, "B": 2}
    ids = p["assignments"]
    assert list(ids) == ["Student", "Task", "Reader"] and ids.Student.nunique() == 4
    assert ids.Student.dtype == data.Student.dtype and ids.Task.value_counts().max() == 2
    assert ids.merge(data).empty
    alternate = data.sample(frac=1, random_state=18).assign(Grade=1)
    trial = check(alternate, {"n": 4, "seed": 0}, ("B", "A"))["additional"]
    pd.testing.assert_frame_equal(ids, trial["assignments"])
    assert "additional" not in check(data, None)


def test_indirect_pair_may_require_two_readings():
    data = sample("ABC")
    allowed = data.iloc[:2].drop(columns="Grade").assign(Reader="C")
    cfg = dict(n=1, capacity={"C": 2}, eligible=allowed)
    assert check(data, cfg)["additional"]["status"] == "no_gain"
    cfg.update(n=2)
    p = check(data, cfg)["additional"]
    assert p["fragile"] and p["after"] == .25 and p["worst_one_missing"] == 0
    assert p["used"] == 2 and p["load"] == {"C": 2}
    assert check(data, cfg, planned_assignments=allowed)["additional"]["status"] == "no_candidates"
    for rule in ["score", "quota", "unknown"]:
        out = check(data, cfg, selection=rule)
        assert out["additional"]["status"] == out["hold_reason"]
        assert out["additional"]["assignments"].empty


def test_information_and_reader_restrictions():
    data = sample("AAAABB").assign(External=[2, 1, 4, 3, 1, 1])
    p = check(data, dict(n=4, capacity={"B": 2}, information="External"))["additional"]
    assert set(p["assignments"].Student) == {2, 3}
    assert p["after"] == pytest.approx(.875) and p["used"] == 2
    blocked = data.assign(Grade=[1, 2, None, 1, 0, 2])
    with pytest.raises(ValueError, match="missing records"):
        check(blocked, 2)
    eligible = data.iloc[[0]].assign(Reader="B")
    assert check(blocked, dict(n=2, eligible=eligible))["additional"]["used"] == 1
    for bad in [eligible.assign(Student="0"), eligible.assign(Student=90), eligible.assign(Reader="X")]:
        with pytest.raises(ValueError):
            check(data, dict(n=2, eligible=bad))


@pytest.mark.parametrize("bad", [0, -2, True, 1.2, {}, {"n": 1, "cost": 1},
                                  {"n": 1, "capacity": {"A": -1}},
                                  {"n": 1, "capacity": {"D": 1}},
                                  {"n": 1, "information": "Grade"},
                                  {"n": 1, "information": "bad"}])
def test_invalid_options(bad):
    with pytest.raises(ValueError):
        check(sample("ABC").assign(bad=[0, 1, 1]), bad)


def test_no_duplicate_assignments_or_incompatible_scales():
    data = sample("ABCC")
    with pytest.raises(ValueError, match="Repeated"):
        check(pd.concat([data, data]), 1)
    with pytest.raises(ValueError, match="unanchored"):
        check(data, 1, positive_facets=["Reader"])
    with pytest.raises(ValueError, match="one information"):
        check(pd.concat([data.assign(P=1), data.iloc[:1].assign(Reader="B", P=2)]),
              dict(n=1, information="P"))


def test_independent_full_work_regression_and_one_missing():
    data = sample("AACDBD")
    data = pd.concat([data, data.iloc[[0, 1, 4]].assign(Reader=["C", "D", "D"])])
    p = check(data, 2)["additional"]
    def precision(more):
        joined = pd.concat([data, more])
        x = pd.get_dummies(joined[["Student", "Reader"]].astype(str), dtype=float)
        c = (x.columns == "Reader_A").astype(float) - (x.columns == "Reader_B")
        b, *_ = np.linalg.lstsq(x.to_numpy().T, c, rcond=None)
        return 0. if not np.allclose(x.to_numpy().T @ b, c) else 1/(b@b)
    a = p["assignments"]
    assert p["before"] == pytest.approx(precision(a.iloc[:0]))
    assert p["after"] == pytest.approx(precision(a))
    assert p["worst_one_missing"] == pytest.approx(min(precision(a.drop(i)) for i in a.index))
    possible = [(i, r) for i, r in itertools.product(range(6), "ABCD")
                if not ((data.Student == i) & (data.Reader == r)).any()]
    assert p["after"] == pytest.approx(max(
        precision(pd.DataFrame(choices, columns=["Student", "Reader"]))
        for choices in itertools.combinations(possible, 2) if choices[0][0] != choices[1][0]))


def test_limited_search_is_explicit_and_respects_budget():
    p = check(sample("ABC"*10), dict(n=5, capacity={"A": 2, "B": 3, "C": 1}))["additional"]
    assert p["search"] == "bounded" and p["used"] == 5
    assert p["load"] == {"A": 2, "B": 3} and p["after"] == 2.5
