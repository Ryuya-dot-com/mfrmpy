"""Public paired prompt-separation checks and failure handling."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mfrmpy import _prompt_likelihood as likelihood
from mfrmpy.explanatory import check_prompt_contrast, check_prompt_separation


def panel(gaps=((1, -1), (1, -1), (1, -1))):
    # Three independent profiles. Only the first has a negative prompt mean.
    rows = []
    for i, ((m, w), signs) in enumerate(zip([(-1, 0), (1, 1), (1, -1)], gaps)):
        for j, d in enumerate(signs):
            rows.extend([(f"{i}/{j}", str(m), r, m, m + w, s)
                         for r, s in zip("AB", (2., 2. + d))])
    return pd.DataFrame(rows, columns=["work", "task", "who", "M", "X", "mark"])


def options(**updates):
    return dict(work="work", prompt="task", rater="who", feature="X", score="mark",
                difference=("A", "B"), prompt_mean="M") | updates


def audit(df, **updates):
    return check_prompt_separation(df, **options(**updates))


def test_joint_solution_and_profile_information():
    result = audit(panel())
    assert result["separation"] == "overlap" and result["common_prompts"] == 2
    assert result["mean_source"] == "supplied"
    assert result["contrasts"].status.tolist() == ["finite", "finite"]
    assert result["contrasts"].invariant.all()
    np.testing.assert_allclose(result["contrasts"].information, [1/3, 1/4])
    assert (result["works"].status == "retained").all()


def test_quasi_separation_leaves_one_invariant_contrast():
    data = panel(((1, 1), (1, -1), (1, -1)))
    original = data.copy()
    result = audit(data)
    assert result["separation"] == "quasi_complete"
    checks = result["contrasts"]
    assert checks.target.tolist() == ["between", "within"]
    assert checks.estimable.all()
    assert checks.invariant.tolist() == [False, True]
    assert checks.status.tolist() == ["separated", "finite_limit"]
    assert checks.direction.tolist() == ["decrease", "none"]
    assert pd.isna(checks.information.iloc[0])
    assert checks.information.iloc[1] == pytest.approx(.25)
    assert result["works"].query("status == 'separated'").work.tolist() == ["0/0", "0/1"]
    rev = audit(data.sample(frac=1, random_state=7), difference=("B", "A"))
    assert rev["contrasts"].direction.tolist() == ["increase", "none"]
    pd.testing.assert_frame_equal(result["works"], rev["works"])
    pd.testing.assert_frame_equal(original, data)


def test_one_way_and_one_reversal():
    complete = audit(panel(((1,), (1,), (1,))))
    assert complete["separation"] == "complete"
    assert complete["contrasts"].direction.tolist() == ["both", "both"]
    assert (complete["contrasts"].status == "separated").all()
    near = audit(panel(((1,)*30 + (-1,), (1, -1), (1, -1))))
    assert near["separation"] == "overlap"
    assert (near["contrasts"].status == "finite").all()


def test_omissions_and_ties_retain_the_planned_means():
    data = panel()
    data.loc[1, "mark"] = np.nan
    data.loc[3, "mark"] = 2
    data = data.drop(5)
    result = audit(data, prompt_mean=None)
    assert result["mean_source"] == "planned_works"
    assert result["works"].status.tolist()[:3] == ["missing", "tie", "unpaired"]
    np.testing.assert_allclose(result["works"]["mean"], [-1, -1, 1, 1, 1, 1])
    assert result["contrasts"].iloc[0].status == "not_estimable"
    for mark in (2, None):
        empty = audit(data.assign(mark=mark))
        assert empty["separation"] == "no_comparisons"
        assert (empty["contrasts"].status == "no_comparisons").all()


def test_confounded_slopes_and_a_separate_component():
    df = panel()
    constant = audit(df.assign(X=df.M))
    assert constant["contrasts"].status.tolist() == ["finite", "not_estimable"]
    other = df.assign(who=df.who.map({"A": "C", "B": "D"}), work="new" + df.work,
                      mark=(df.who == "B").astype(int))
    both = pd.concat([df, other])
    assert audit(both)["contrasts"].status.tolist() == ["finite_limit", "finite_limit"]
    disconnected = audit(both, difference=("A", "C"))
    assert (disconnected["contrasts"].status == "disconnected").all()


def test_overlap_is_not_evidence_of_shared_prompts():
    df = panel()
    # A and B each link to C over two different prompts.
    parts = []
    for a, prefix in [("A", "a"), ("B", "b")]:
        parts.append(df.assign(who=df.who.map({"A": a, "B": "C"}),
                               work=prefix + df.work, task=prefix + df.task))
    result = audit(pd.concat(parts), prompt_mean=None)
    assert result["common_prompts"] == 0
    assert result["contrasts"].estimable.all()
    assert result["contrasts"].status.tolist() == ["no_common_prompt", "finite"]


def test_multirater_remains_design_only_and_scores_are_required():
    df = panel()
    multi = pd.concat([df, df.iloc[[0]].assign(who="C")])
    assert check_prompt_contrast(multi, **options())["contrasts"].estimable.all()
    with pytest.raises(ValueError, match="two planned raters"):
        audit(multi)
    with pytest.raises(ValueError, match="score"):
        audit(df, score=None)


def test_weak_curvature_does_not_imply_separation():
    data = panel()
    data["X"] = 2 * data.M + 1.e-4 * (data.X - data.M)
    result = audit(data)
    assert result["separation"] == "overlap"
    assert result["contrasts"].invariant.all()
    assert check_prompt_contrast(data, **options())["contrasts"].estimable.all()
    assert (result["contrasts"].status == "weak_curvature").all()
    exact = data.assign(X=2*data.M)
    assert not check_prompt_contrast(exact, **options())["contrasts"].estimable.any()
    assert not audit(exact)["contrasts"].estimable.any()


def test_gap_magnitudes_change_information_not_the_face():
    one = audit(panel())
    two = audit(panel(((2, -2),) * 3))
    assert one["separation"] == two["separation"]
    np.testing.assert_allclose(two["contrasts"].information, 4 * one["contrasts"].information)


def test_close_to_collinear_separator_cannot_be_certified_as_overlap():
    # At m=0 a small departure from the line distinguishes the reversed mark.
    # Treating that departure as zero would give a spurious positive balance.
    records = [(str(m), m, r, m, 2*m + (1.e-10 if m == 0 else 0.), y)
               for m in (-1, 0, 1) for r, y in zip("AB", (1, 0 if m == 0 else 2))]
    data = pd.DataFrame(records, columns=["work", "task", "who", "M", "X", "mark"])
    outcome = audit(data)
    assert outcome["separation"] in {"complete", "undetermined"}
    assert set(outcome["contrasts"].status) <= {"separated", "undetermined"}


def test_invariance_to_reference_labels_and_feature_units():
    data = panel(((2, -1), (1, -1, 1), (1, -2)))
    altered = data.assign(who=data.who.map({"A": "z", "B": "a"}),
                          M=data.M*3 + 7, X=data.X*3 + 7)
    altered.index = np.zeros(len(data), dtype=int)
    original = audit(data)
    other = audit(altered, difference=("z", "a"))
    pd.testing.assert_frame_equal(original["contrasts"], other["contrasts"])
    np.testing.assert_array_equal(original["works"].gap, -other["works"].gap)


@pytest.mark.parametrize("issue,expected", [
    ("limit", "not_evaluated"), ("lp", "undetermined"), ("step", "nonconvergence"),
    ("singular", "numerical_failure"),
])
def test_unsuccessful_numerics_never_produce_finite_status(monkeypatch, issue, expected):
    if issue == "limit":
        monkeypatch.setattr(likelihood, "MAX_DENSE_CELLS", 1)
    if issue == "lp":
        monkeypatch.setattr(likelihood, "linprog", lambda *a, **k: SimpleNamespace(success=False))
    if issue == "step":
        monkeypatch.setattr(likelihood, "_fit", lambda *a: None)
    if issue == "singular":
        def fail(*args):
            raise np.linalg.LinAlgError
        monkeypatch.setattr(likelihood, "_fit", fail)
    result = audit(panel())
    assert (result["contrasts"].status == expected).all()
    assert result["contrasts"].information.isna().all()
