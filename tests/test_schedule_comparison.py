import numpy as np
import pandas as pd
import pytest

from mfrmpy import compare_rating_schedules, generate_rating_schedule


WORKS = pd.DataFrame({"Unit": ["a", "a", "b", "c"], "Work": [1, 2, 3, 4]})
REFS = pd.DataFrame({"Unit": ["r"], "Work": [5]})
OPTIONS = dict(target="last-first", reference_budget=2, scale_origin="first window", seed=42,
               templates=3, sessions_per_template=4, quantile=.5, task=None)


def plan(seed):
    return generate_rating_schedule(WORKS, references=REFS, task=None, seed=seed,
                                    window_sizes={"first": 2, "last": 2},
                                    reference_budget={"first": 1, "last": 1})


def test_paired_draws_independent_splits_and_fixed_cutoffs():
    calls = []
    draws = []

    def factory(seed):
        calls.append(seed)
        return plan(seed)

    def simulate(schedule, target, rng, sessions, include_change):
        assert target == "last-first" and sessions == 4
        noise = rng.random(sessions)
        draws.append(noise[0])
        # Deliberately include failed fits, and one value exactly at the cutoff.
        return {"null": [0, 1, np.nan, 2], "change": [2, 1, np.nan, 3]} if include_change else {
            "null": [0, 1, np.nan, 2]}

    result = compare_rating_schedules(dict(a=factory, b=factory), simulate=simulate, **OPTIONS)
    for shared in (calls, draws):
        assert shared[::2] == shared[1::2]
        assert len(set(shared)) == 3 * OPTIONS["templates"]
    assert result.split.tolist() == ["selection", "selection", "confirmation", "confirmation"]
    assert (result[["detected", "false_positive", "change_returned", "null_returned",
                    "threshold", "calibration_evaluated", "calibration_returned", "rank"]]
            == [6, 3, 9, 9, 1, 12, 9, 1]).all().all()
    assert result.detection_rate.eq(.5).all() and result.false_positive_rate.eq(.25).all()
    pd.testing.assert_frame_equal(result, compare_rating_schedules(dict(a=factory, b=factory),
                                                                   simulate=simulate, **OPTIONS))


def test_confirmation_can_reverse_selection():
    allocation_ids = {int(np.random.SeedSequence([42, split, 0]).spawn(2)[0].generate_state(1)[0]): split
                      for split in range(3)}

    def make(name):
        return lambda seed: plan(seed).assign(arm=name, phase=allocation_ids[seed])

    def simulate(schedule, target, rng, sessions, include_change):
        phase, name = schedule.loc[0, ["phase", "arm"]]
        wins = (phase == 1 and name == "a") or (phase == 2 and name == "b")
        return {"null": np.zeros(sessions), "change": np.repeat(int(wins), sessions)}

    result = compare_rating_schedules(dict(a=make("a"), b=make("b")), simulate=simulate,
                                      **{**OPTIONS, "templates": 1})
    assert result["rank"].tolist() == [1, 2, 2, 1]


@pytest.mark.parametrize("missing", ["calibration", "null", "change"])
def test_unavailable_evidence_withholds_ranking(missing):
    def simulate(schedule, target, rng, sessions, include_change):
        no_cal = missing == "calibration" and not include_change
        no_null = missing == "null" and include_change
        return {"null": np.full(sessions, np.nan if no_cal or no_null else 0.),
                "change": np.full(sessions, np.nan if missing == "change" else 1.)}

    result = compare_rating_schedules(dict(a=plan, b=plan), simulate=simulate, **OPTIONS)
    assert result["rank"].isna().all()
    if missing == "calibration":
        assert result.threshold.isna().all() and result.detected.isna().all()
    else:
        assert result[f"{missing}_returned"].eq(0).all()


@pytest.mark.parametrize("transform, reason", [
    (lambda x: x.loc[~x.Reference], "budget"),
    (lambda x: x.assign(Work=x.Work.replace({4: 3})), "exactly once"),
    (lambda x: x.assign(Work=x.Work.replace({5: 4})), "distinct IDs"),
    (lambda x: x.assign(Unit=x.Unit.replace({"b": "other"})), "same ordinary works"),
])
def test_rejects_unequal_cost_or_inventory(transform, reason):
    def simulate(schedule, target, rng, n, include_change):
        return {"null": np.zeros(n), "change": np.ones(n)}

    with pytest.raises(ValueError, match=reason):
        compare_rating_schedules(dict(a=plan, b=lambda seed: transform(plan(seed))),
                                 simulate=simulate, **OPTIONS)


@pytest.mark.parametrize("value", [np.ones((4, 1)), np.array([1, 2, 3, np.inf])])
def test_rejects_malformed_estimates(value):
    with pytest.raises(ValueError, match="per session"):
        compare_rating_schedules(dict(a=plan, b=plan), simulate=lambda *args: {"null": value}, **OPTIONS)


def test_two_window_essay_comparison_requires_a_shared_reference():
    essays = pd.DataFrame({"Writer": list("abcdefg"), "Essay": range(7)})
    references = pd.DataFrame({"Writer": ["r"], "Essay": [7]})

    def candidate(budget):
        def make(seed):
            return generate_rating_schedule(essays, unit="Writer", work="Essay", task=None, seed=seed,
                                            window_sizes={"first": 3, "last": 4}, references=references,
                                            reference_budget=budget)
        return make

    def reference_difference(schedule, target, rng, n, include_change):
        # One continuous score per reference presentation in this illustrative study.
        panel = schedule[schedule.Reference]
        errors = rng.normal(size=(n, len(panel)))
        early, late = (panel.Window.eq(w).to_numpy() for w in ("first", "last"))
        if early.any() and late.any():
            null = errors[:, early].mean(axis=1) - errors[:, late].mean(axis=1)
        else:
            null = np.full(n, np.nan)
        return {"null": null, "change": null + 1.0}

    result = compare_rating_schedules(
        {"both": candidate({"first": 1, "last": 1}), "first_only": candidate({"first": 2})},
        simulate=reference_difference, unit="Writer", work="Essay", **OPTIONS)
    assert result.loc[result.candidate.eq("both"), "rank"].eq(1).all()
    assert result.loc[result.candidate.eq("first_only"), "rank"].isna().all()


def test_zero_budget_and_rater_identity():
    def simulator(schedule, target, rng, n, include_change):
        return {"null": np.zeros(n), "change": np.ones(n)}

    options = {**OPTIONS, "reference_budget": 0, "reference": None, "rater": "Marker"}
    ordinary = WORKS.assign(Marker="R1")
    result = compare_rating_schedules({"a": lambda _: ordinary, "b": lambda _: ordinary.iloc[::-1]},
                                      simulate=simulator, **options)
    assert result.ordinary_works.eq(len(WORKS)).all()
    with pytest.raises(ValueError, match="one rater"):
        compare_rating_schedules({"a": lambda _: ordinary, "b": lambda _: ordinary.assign(Marker=list("abbb"))},
                                 simulate=simulator, **options)
    with pytest.raises(ValueError, match="same ordinary works, units, tasks and rater"):
        compare_rating_schedules({"a": lambda _: ordinary, "b": lambda _: ordinary.assign(Marker="R2")},
                                 simulate=simulator, **options)
