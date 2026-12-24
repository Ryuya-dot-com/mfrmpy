"""Joint failures and invariants at the public analysis boundary."""

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import mfrmpy as m


RATINGS = dict(person="Person", facets=["Rater"], score="Score", rating_min=0, rating_max=2)
EXAMPLE = dict(RATINGS, facets=["Rater", "Task", "Criterion"], rating_max=5)


@pytest.mark.parametrize("high", [1, 2])
def test_separation_survives_missing_category_and_reload(tmp_path, high):
    data = pd.DataFrame(dict(Person=list("aabbccddee"), Rater=list("ABABCDCDBC"),
                             Score=[high, 0, 0, high] * 2 + [high, 0]))
    a = m.fit(data, **RATINGS, outputs="standard",
              interval_requests=[dict(facet="Rater", difference=["B", "C"])])
    path = tmp_path / "bridge.mfrm"
    a.save(path)
    restored = m.load_project(path)
    for fit in (a, restored):
        _, table, note = fit.tables("measures")[0]
        assert table[["Estimate", "ModelSE", "Lower", "Upper", "OutfitMnSq"]].eq("").all().all()
        assert table.StatusReason.str.startswith("stat.category.").all()
        assert "Score separation" in note
        assert fit.tables("interval")[0][1].Status.item() == "no_finite_contrast_mle"
    folder = tmp_path / "csv"
    restored.export(folder, format="csv", kind="measures")
    file = pd.read_csv(folder / "00_manifest.csv").File.item()
    assert pd.read_csv(folder / file).Estimate.isna().all()


@pytest.mark.figures
def test_no_free_location_plot_at_joint_boundary():
    data = pd.DataFrame(dict(Person=list("aabbccddee"), Rater=list("ABABCDCDBC"),
                             Score=[2, 0, 0, 2] * 2 + [2, 0]))
    a = m.fit(data, **RATINGS, outputs="standard")
    for kind in ("wright", "rater_severity", "facet", "step"):
        ax = a.plot(kind).axes[0]
        assert not ax.collections and "Score separation" in ax.texts[0].get_text()


def test_agreement_needs_one_rating_per_cell(tmp_path):
    data = pd.DataFrame(dict(Person=list("aaaabbbbcccc"), Rater=list("AABB")*3,
                             Score=[0, 2, 1, 1, 1, 1, 0, 2, 0, 2, 1, 1]))
    with pytest.warns(UserWarning, match="Repeated"):
        a = m.fit(data, **RATINGS, outputs="agreement")
    path = tmp_path / "repeated.mfrm"
    a.save(path)
    for fit in (a, m.load_project(path)):
        (_, held, note), = fit.tables("agreement")
        assert held.Status.item() == "Withheld" and "occasion" in note
        assert "ExactPct" not in held and "ExpectedExactPct" not in held
    data["Occasion"] = ["first", "second"] * 6
    resolved = m.fit(data, **dict(RATINGS, facets=["Rater", "Occasion"]), outputs="agreement")
    row = resolved.tables("agreement")[0][1].set_index("Facet").loc["Rater"]
    assert row.ComparedPairs == 6 and row.ExactPct == 0


def test_combination_keys_do_not_merge_after_relabeling(tmp_path):
    data = m.load_example()
    original = m.fit(data, **EXAMPLE, outputs=["pca", "agreement"])
    # Preserve factor order to isolate key collisions from optimizer stopping error.
    renamed = data.replace({"Rater": {"R1": "A", "R2": "A_B", "R4": "_context"},
                            "Task": {"Task1": "B_C", "Task2": "C"}})
    a = m.fit(renamed, **EXAMPLE, outputs=["pca", "agreement"])
    path = tmp_path / "labels.mfrm"
    a.save(path)
    restored = m.load_project(path)
    pca = restored["diagnostics"]["pca"]
    assert pca["residual_matrix"].columns.is_unique
    assert pca["residual_matrix"].shape == (30, 32)
    np.testing.assert_allclose(pca["eigenvalues"], original["diagnostics"]["pca"]["eigenvalues"], atol=1e-12)
    pd.testing.assert_frame_equal(restored.tables("agreement")[0][1], original.tables("agreement")[0][1])
    assert restored.tables("pca")[0][1].ResidualColumns.iloc[0] == 32


@pytest.mark.parametrize("kind", ["datetime", "duration", "arrow_time32", "arrow_time64"])
@pytest.mark.parametrize("method", ["anova", "minque0"])
def test_temporal_scores_do_not_turn_into_numeric_ticks(kind, method):
    import datetime
    import pyarrow as pa

    d = pd.DataFrame(dict(Person=list("aabbccdd"), Rater=list("XY")*4, Score=[1,2,3,4,5,4,4,5]))
    options = dict(workflow="gd", gd_settings=dict(object_facet="Person", random_facets=["Rater"], method=method))
    result = m.fit(d, **options)["gd_analysis"]["result"]
    assert result["observed_coefficients"]["G"] == pytest.approx(.875)
    if kind in ("datetime", "duration"):
        convert = pd.to_datetime if kind == "datetime" else pd.to_timedelta
        d["Score"] = convert(d.Score, unit="s")
    else:
        arrow_type = pa.time32("s") if kind == "arrow_time32" else pa.time64("ns")
        d["Score"] = pd.Series([datetime.time(0, 0, int(v)) for v in d.Score], dtype=pd.ArrowDtype(arrow_type))
    for data in (d, d.assign(Score=d.Score.mask(d.index == 0))):
        assert not m.check_design(data, **options)["ok"]
        result = m.fit(data, **options)["gd_analysis"]["result"]
        assert not result["available"] and result["reason_code"] == "invalid_scores"


def test_positive_facets_follow_design_order_across_processes():
    code = """
import mfrmpy as m
facets = ["Rater", "Task", "Criterion"]
a = m.fit(m.load_example(), person="Person", facets=facets, score="Score",
          rating_min=0, rating_max=5, positive_facets=facets[::-1])
assert a["result"]["config"]["positive_facets"] == facets
print(a["analysis_id"])
"""
    ids = [subprocess.check_output(
        [sys.executable, "-c", code], cwd=Path(m.__file__).resolve().parents[1],
        env=dict(os.environ, PYTHONHASHSEED=seed), text=True) for seed in ("1", "3")]
    assert ids[0] == ids[1]
