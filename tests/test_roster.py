"""Prospective reader plans, without access to potential grades."""
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

import mfrmpy as mf


def example():
    return pd.DataFrame(dict(Work=list("abcdef"), Unit=list("123456"),
                             Task=list("XXYYXX"), Rater=list("ABCABC")))


def suggest(x=None, n=3, **options):
    return mf.allocate_double_ratings(example() if x is None else x, work="Work", seed=7,
        n=n, plan={"difference": ("A", "B"), "practice": ("X", 1, 2), **options})


def audit(p, log):
    return mf.audit_double_ratings(p, log, work="Work", difference=("A", "B"))


def test_grade_free_same_work_and_blind_returns():
    p = suggest()
    assert p["after"] == 1.5 and p["worst_one_missing"] == 1
    assert p["planned"]["practice_units"] == 2 and p["used"] == 3
    pd.testing.assert_frame_equal(p["assignments"], suggest(example().iloc[::-1])["assignments"])
    log = p["roster"][["Work", "Rater"]].copy()
    log["Grade"] = log.Rater.map(dict(A=1, B=2, C=1))
    a = audit(p, log)
    assert a["planned"] == a["returned"] and len(a["examples"]) == 2
    assert a["practice_next"].empty and a["follow_up"].empty
    a = audit(p, log.iloc[:7])
    assert a["returned"]["shared_works"] == 1 and len(a["returned"]["critical_units"]) == 1
    assert len(a["follow_up"]) == 2 and "Grade" not in a["follow_up"]
    assert a["practice_next"].empty
    empty = audit(p, log.iloc[:0])
    assert len(empty["follow_up"]) == len(log) and not empty["returned"]["linked"]
    p["roster"].loc[0, "Unit"] = "other"
    with pytest.raises(ValueError, match="unchanged"):
        audit(p, log)


def test_separate_practice_search_never_replaces_missing_or_changes_budget():
    p = suggest(n=1)
    log = p["roster"][["Work", "Rater"]].assign(Grade=1)
    a = audit(p, log)
    assert a["examples"].empty and "Grade" not in a["practice_next"]
    assert len(a["practice_next"]) in (1, 2)
    assert p["used"] == 1 and "separate" in a["summary"]
    assert audit(p, log.iloc[:-1])["practice_next"].empty
    empty = suggest(eligible=example()[["Work", "Rater"]].iloc[:0])
    assert empty["used"] == 0
    assert "new performance" in audit(empty, log.iloc[:6])["summary"]


def test_distinct_works_and_people_are_separate():
    x = example()
    x["Unit"] = ["u", "u", "v", "v", "v", "v"]
    p = suggest(x, capacity={"B": 0})
    assert p["planned"]["shared_units"] == 2
    assert not p["planned"]["shared_works"] and not p["planned"]["linked"]
    assert suggest(x)["assignments"].Unit.is_unique


def test_capacity_and_indirect_path_against_series_formula():
    x = example()
    eligible = pd.DataFrame({"Work": ["a", "b", "c", "d", "e", "f"], "Rater": list("CCACCB")})
    p = suggest(x, n=4, capacity={"A": 1, "B": 1, "C": 2}, eligible=eligible)
    assert p["used"] == 4 and p["planned"]["linked"] and not p["planned"]["shared_works"]
    assert p["load"] == {"A": 1, "B": 1, "C": 2}
    assert p["after"] == .5 and p["worst_one_missing"] == pytest.approx(1/3)
    assert p["planned"]["critical_units"] == [] and "Indirect" in p["summary"]
    assert set(map(tuple, p["assignments"][["Work","Rater"]].values)) <= set(map(tuple, eligible.values))


def test_weighted_choice_against_independent_four_reader_least_squares():
    x = example()
    x.Rater = list("ABCDDA")
    x["Pilot"] = [1, 4, 2, 3, 2, 1]
    p = suggest(x, n=2, information="Pilot")
    readers = list("ABCD")
    def loss(works):
        edges = [np.eye(4)[readers.index(x.Rater[i])] - np.eye(4)[j] for i, j in works]
        # Target potentials are 1 and 0. Minimize over the other two.
        z = np.array(edges) * np.sqrt([x.Pilot[i]/8 for i, j in works])[:, None]
        fit = np.linalg.lstsq(z[:, 2:], -z[:, 0], rcond=None)[0]
        return np.sum((z[:, 2:] @ fit + z[:, 0])**2)
    opts = [(i, j) for i in range(len(x)) for j, r in enumerate(readers) if r != x.Rater[i]]
    assert p["after"] == pytest.approx(max(loss((a,b)) for a,b in combinations(opts,2) if a[0] != b[0]))


@pytest.mark.parametrize("options", [
    dict(difference=("A","A")), dict(capacity={"A": True}), dict(practice=("Z", 1, 2)),
    dict(practice=("X", 1, 3)), dict(eligible=example()), dict(information="Grade"),
    dict(allocation="automatic"), dict(unknown=True),
])
def test_invalid_requests(options):
    with pytest.raises(ValueError):
        suggest(**options)


def test_invalid_ids_outcomes_and_logs():
    x = example()
    for broken in (x.assign(Grade=1), x.assign(Work="reused"), x.assign(Unit=""), x.assign(Rater="A ")):
        with pytest.raises(ValueError):
            suggest(broken)
    p = suggest()
    log = x[["Work", "Rater"]].assign(Grade=1)
    for bad in (log.assign(Grade=np.nan), log.assign(Rater="Z"), pd.concat([log, log])):
        with pytest.raises(ValueError):
            audit(p, bad)
    with pytest.raises(ValueError):
        mf.allocate_double_ratings(x, work="Work", seed=7, n=2, first="A", plan={"difference":("A","B")})
