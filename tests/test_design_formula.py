"""Formula-style facet design specification (``design=``).

The design string is a thin specification layer over the facet selection,
the in-model ``facet_interactions`` arguments and ``dummy_facets``,
mirroring the grammar and the translation of mfrmr's
``fit_mfrm(formula = ...)``: one-sided, ``+`` between terms, and two-way
``:`` interactions only. These tests pin the parser's acceptance and
rejection classes and the exact equivalence of the formula form with the
explicit form, including the headline case of a facet that appears only
inside an interaction (its main effect is fixed at zero via
``dummy_facets`` and the interaction is fitted inside the JMLE model).
"""
import re

import numpy as np
import pandas as pd
import pytest

import mfrmpy
from mfrmpy._core.design_formula import parse_design


def ratings(with_group=False):
    data = pd.DataFrame([
        dict(Person=f"{p:03d}", Rater=f"R{r}", Task=f"T{t}", Score=(p + 2 * r + t) % 3)
        for p in range(30) for r in range(3) for t in range(2)
    ])
    if with_group:
        data["Group"] = np.where(data.Person.str[1:].astype(int) % 2, "G1", "G0")
    return data


def settings(model="RSM", method="JMLE"):
    return dict(person_col="Person", score_col="Score",
                rating_min=0, rating_max=2, model=model, method=method,
                quad_points=61 if method == "MML" else 15, maxit=100)


def assert_same_fit(formula, explicit):
    for result_a, result_b in ((formula["result"], explicit["result"]),):
        params_a, params_b = result_a["params"], result_b["params"]
        assert params_a.keys() == params_b.keys()
        for facet, values in params_a["facets"].items():
            np.testing.assert_allclose(values, params_b["facets"][facet], rtol=0, atol=1e-10)
        np.testing.assert_allclose(params_a["steps"], params_b["steps"], rtol=0, atol=1e-10)
        for key, cells in (params_a.get("interactions") or {}).items():
            np.testing.assert_allclose(
                cells, params_b["interactions"][key], rtol=0, atol=1e-10)
        assert result_a["summary"]["LogLik"].iloc[0] == pytest.approx(
            result_b["summary"]["LogLik"].iloc[0], abs=1e-10)


# ---------------------------------------------------------------- parser ---

def test_parse_main_effects_and_optional_tilde():
    plain = parse_design("Rater + Task")
    tilde = parse_design("~ Rater + Task")
    assert plain["facets"] == tilde["facets"] == ["Rater", "Task"]
    assert plain["interactions"] == [] and plain["dummy_facets"] == []
    assert plain["facet_cols"] == ["Rater", "Task"]
    assert tilde["source"] == "~ Rater + Task"


def test_parse_interaction_with_both_main_effects():
    record = parse_design("Rater + Task + Rater:Task")
    assert record["interactions"] == [["Rater", "Task"]]
    assert record["dummy_facets"] == []
    assert record["facet_cols"] == ["Rater", "Task"]


def test_parse_interaction_only_facet_is_a_dummy_facet():
    record = parse_design("~ Rater + Task + Rater:Group")
    assert record["facets"] == ["Rater", "Task"]
    assert record["interactions"] == [["Rater", "Group"]]
    assert record["dummy_facets"] == ["Group"]
    assert record["facet_cols"] == ["Rater", "Task", "Group"]


@pytest.mark.parametrize("design, message", [
    ("Person ~ Rater + Task", "one-sided"),
    ("Rater ~ Task", "one-sided"),
    ("~", "one-sided"),
    ("Rater + .", "'.'"),
    ("Rater * Task", "'*'"),
    ("Rater + Rater:Task:Group", "two-way"),
    ("0 + Rater + Task", "intercept"),
    ("Rater + Task + 1", "intercept"),
    ("log(Rater) + Task", "function call"),
    ("Rater + Task + Rater", "duplicates an earlier main effect"),
    ("Rater + Task + Rater:Task + Task:Rater", "duplicates an earlier interaction"),
    ("Rater + Rater:Rater", "self-interaction"),
    ("Rater + ", "empty term"),
    ("", "nonblank"),
    (None, "nonblank"),
])
def test_parse_rejections(design, message):
    with pytest.raises(ValueError, match=re.escape(message) if message.startswith("'") else message):
        parse_design(design)


# ------------------------------------------------------------ equivalence ---

@pytest.fixture(scope="module")
def mains_pair():
    explicit = mfrmpy.fit(ratings(), outputs="standard", facet_cols=["Rater", "Task"], **settings())
    formula = mfrmpy.fit(ratings(), outputs="standard", design="Rater + Task", **settings())
    return formula, explicit


def test_main_effects_only_equivalence(mains_pair):
    formula, explicit = mains_pair
    assert_same_fit(formula, explicit)
    np.testing.assert_allclose(
        formula["result"]["params"]["theta"], explicit["result"]["params"]["theta"],
        rtol=0, atol=1e-10)
    assert formula["fit_settings"]["design"] == "Rater + Task"
    assert formula["fit_settings"]["design_terms"] == {
        "facets": ["Rater", "Task"], "interactions": [], "dummy_facets": []}
    assert formula["fit_settings"]["facet_cols"] == ["Rater", "Task"]


def test_fit_entry_point_accepts_design(mains_pair):
    _, explicit = mains_pair
    fitted = mfrmpy.fit(ratings(), design="~ Rater + Task", **settings())
    np.testing.assert_allclose(
        fitted["result"]["params"]["facets"]["Rater"],
        explicit["result"]["params"]["facets"]["Rater"], rtol=0, atol=1e-10)


def test_check_design_matches_main_effect_columns(monkeypatch):
    from mfrmpy._core import engine

    monkeypatch.setattr(engine, "mfrm_estimate", lambda **_: pytest.fail("preflight refitted"))
    data = ratings()
    args = dict(person="Person", score="Score", rating_min=0, rating_max=2)
    expected = mfrmpy.check_design(data, facets=["Rater", "Task"], **args)
    assert expected["ok"]
    assert mfrmpy.check_design(data, design="~ Rater + Task", **args) == expected
    with pytest.raises(ValueError, match="Specify the facet design once"):
        mfrmpy.check_design(data, design="Rater + Task", facets=["Rater", "Task"], **args)
    with pytest.raises(ValueError, match="design facet 'Group'"):
        mfrmpy.check_design(data, design="Rater + Task + Rater:Group", **args)
    with pytest.raises(ValueError, match="MFRM workflow only"):
        mfrmpy.check_design(data, workflow="gd", design="Rater + Task", **args)


@pytest.fixture(scope="module")
def interaction_pair():
    explicit = mfrmpy.fit(
        ratings(), outputs="standard", facet_cols=["Rater", "Task"],
        facet_interactions=[("Rater", "Task")], **settings())
    formula = mfrmpy.fit(
        ratings(), outputs="standard", design="~ Rater + Task + Rater:Task", **settings())
    return formula, explicit


def test_interaction_equivalence(interaction_pair):
    formula, explicit = interaction_pair
    assert_same_fit(formula, explicit)
    assert formula["analysis_id"] == explicit["analysis_id"]
    assert set(formula["result"]["params"]["interactions"]) == {"Rater:Task"}
    assert formula["fit_settings"]["design_terms"]["interactions"] == [["Rater", "Task"]]
    assert formula["fit_settings"]["facet_interactions"] == [["Rater", "Task"]]


@pytest.fixture(scope="module")
def headline_pair():
    explicit = mfrmpy.fit(
        ratings(with_group=True), outputs="standard", facet_cols=["Rater", "Task", "Group"],
        facet_interactions=[("Rater", "Group")], dummy_facets=["Group"],
        **settings())
    formula = mfrmpy.fit(
        ratings(with_group=True), outputs="standard", design="~ Rater + Task + Rater:Group",
        **settings())
    return formula, explicit


@pytest.mark.parametrize("constraint", ["anchors", "group_anchors", "dummy"])
def test_interaction_needs_observed_links_even_at_full_rank(constraint):
    data = pd.DataFrame([
        (str(i), r, t, (i + j + k) % 2)
        for i in range(4) for j, r in enumerate("AB" if i < 2 else "CD") for k, t in enumerate("XY")
    ], columns=["Work", "Rater", "Task", "Score"])
    options = dict(person="Work", score="Score", rating_min=0, rating_max=1)
    if constraint == "anchors":
        options["anchors"] = [dict(Facet="Rater", Level=r, Anchor=0.) for r in "AC"]
    elif constraint == "group_anchors":
        options["group_anchors"] = [dict(Facet="Rater", Level=r, Group=g, GroupValue=0.)
                                    for r, g in zip("ABCD", "1122")]
    design = "Task + Rater:Task" if constraint == "dummy" else "Rater + Task + Rater:Task"
    pre = mfrmpy.check_design(data, design=design, **options)
    assert not pre["ok"] and pre["status"] == "disconnected" and pre["nullity"] == 0
    assert "Rater" in pre["summary"] and "interaction" in pre["summary"]
    assert "交互作用" in pre["summary_ja"] and "Rater" in pre["summary_ja"]
    with pytest.raises(ValueError, match="splits into 2 disconnected Person components"):
        mfrmpy.fit(data, design=design, **options)
    if constraint != "dummy":
        assert mfrmpy.check_design(data, design="Rater + Task", **options)["ok"]


def test_unrelated_anchor_does_not_link_a_dummy_facet():
    data = ratings(with_group=True)
    anchors = [dict(Facet="Task", Level="T0", Anchor=.5)]
    pre = mfrmpy.check_design(data, person="Person", design="Rater + Task + Rater:Group",
                              score="Score", rating_min=0, rating_max=2, anchors=anchors)
    assert pre["ok"] and pre["status"] == "anchored_ok"
    assert "fixed at zero" in pre["summary"] and "Anchors link" not in pre["summary"]
    formula = mfrmpy.fit(data, design="Rater + Task + Rater:Group", anchors=anchors, **settings())
    explicit = mfrmpy.fit(data, facet_cols=["Rater", "Task", "Group"], anchors=anchors,
                          facet_interactions=[("Rater", "Group")], dummy_facets=["Group"], **settings())
    assert_same_fit(formula, explicit)
    assert formula["analysis_id"] == explicit["analysis_id"]


def test_interaction_only_facet_fits_as_dummy(headline_pair):
    formula, explicit = headline_pair
    assert_same_fit(formula, explicit)
    assert formula["analysis_id"] == explicit["analysis_id"]
    params = formula["result"]["params"]
    # The headline mfrmr case: Group appears only inside the interaction,
    # so its main effect is fixed at exactly zero while the interaction is
    # fitted inside the model.
    np.testing.assert_array_equal(params["facets"]["Group"], np.zeros(2))
    assert set(params["interactions"]) == {"Rater:Group"}
    assert formula["fit_settings"]["dummy_facets"] == ["Group"]
    assert formula["fit_settings"]["design_terms"]["dummy_facets"] == ["Group"]


def test_design_fit_survives_save_load(mains_pair, tmp_path):
    formula, _ = mains_pair
    path = tmp_path / "design.mfrm"
    formula.save(path)
    loaded = mfrmpy.load_project(path)
    assert loaded["fit_settings"]["design"] == "Rater + Task"
    assert loaded["fit_settings"]["design_terms"]["facets"] == ["Rater", "Task"]


# ------------------------------------------------------- documented limits ---

def test_design_interaction_under_mml_points_to_joint_settings():
    with pytest.raises(ValueError, match="JMLE-only.*joint_settings"):
        mfrmpy.fit(ratings(), outputs="standard", design="Rater + Task + Rater:Task",
                       **settings(method="MML"))


def test_multiple_interactions_fit_in_model():
    analysis = mfrmpy.fit(
        ratings(with_group=True), outputs="standard",
        design="Rater + Task + Group + Rater:Task + Rater:Group",
        **settings())
    interactions = analysis["result"]["params"]["interactions"]
    assert set(interactions) == {"Rater:Task", "Rater:Group"}
    assert analysis["fit_settings"]["facet_interactions"] == [
        ["Rater", "Task"], ["Rater", "Group"]]


def test_unknown_design_facet_is_named():
    with pytest.raises(ValueError, match="design facet 'Judge' is not a column"):
        mfrmpy.fit(ratings(), outputs="standard", design="Judge + Task", **settings())


@pytest.mark.parametrize("explicit", [
    dict(facet_cols=["Rater", "Task"]),
    dict(facets=["Rater", "Task"]),
])
def test_design_conflicts_with_explicit_facets(explicit):
    with pytest.raises(ValueError, match="Specify the facet design once"):
        mfrmpy.fit(ratings(), outputs="standard", design="Rater + Task", **explicit, **settings())


def test_design_conflicts_with_explicit_joint_settings():
    with pytest.raises(ValueError, match="Specify the facet design once"):
        mfrmpy.fit(ratings(), outputs="standard", design="Rater + Task + Rater:Task",
                       joint_settings=dict(facet_a="Rater", facet_b="Task"),
                       **settings(method="MML"))


def test_design_conflicts_with_explicit_facet_interactions():
    with pytest.raises(ValueError, match="Specify the facet design once"):
        mfrmpy.fit(ratings(), outputs="standard", design="Rater + Task + Rater:Task",
                       facet_interactions=[("Rater", "Task")], **settings())


def test_design_conflicts_with_explicit_dummy_facets():
    with pytest.raises(ValueError, match="Specify the facet design once"):
        mfrmpy.fit(ratings(with_group=True), outputs="standard",
                       design="Rater + Task + Rater:Group",
                       dummy_facets=["Group"], **settings())
