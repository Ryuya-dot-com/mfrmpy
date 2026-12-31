"""Cross-check user input and small numerical limits independently of saved output."""
from collections import UserList
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2, norm

import mfrmpy as mf
from mfrmpy._core import exports
from mfrmpy._core.diagnostic_sums import facet_bias


@pytest.mark.parametrize("name", ["ScoreNumeric", "ScoreFractional", "IncludedInLikelihood",
    "ExclusionReason", "PersonMissing", "ScoreNonFinite", "ScoreMissingOrNonNumeric",
    "FacetMissing", "LikelihoodAction", "MissingColumns"])
@pytest.mark.parametrize("role", ["Rater", "Person", "Score"])
def test_selected_fields_do_not_overwrite_audit(name, role):
    data = mf.load_example()
    data.loc[0, "Score"] = np.nan
    columns = dict(person="Person", facets=["Rater", "Task", "Criterion"],
                   score="Score", rating_min=0, rating_max=5)
    data[name] = data[role]
    assert mf.check_design(data, **columns)["ok"]
    if role == "Rater":
        columns["facets"][0] = name
    else:
        columns[role.lower()] = name
    check = mf.check_design(data, **columns)
    assert not check["ok"] and name in check["summary"]
    with pytest.raises(ValueError, match=name):
        mf.fit(data, **columns)


def test_text_column_sequence(tmp_path):
    file = tmp_path / "raw.csv"
    file.write_text("ID,Grade\n003,2\n", encoding="utf-8")
    result = mf.read_ratings(file, usecols=UserList(["Grade","ID"]))
    assert list(result) == ["Grade","ID"] and list(result.iloc[0]) == ["2","003"]
    for bad in ("ID", b"ID", UserList(["ID","ID"]), [["ID"]], [], [1], [None]):
        with pytest.raises(ValueError):
            mf.read_ratings(file, usecols=bad)


def _gd(level):
    data = pd.DataFrame(dict(Work=np.repeat(range(4),2), Rater=["A","B"]*4, Score=[1,1,1,2,3,4,4,5]))
    config = dict(object_facet="Work", random_facets=["Rater"], score_col="Score",
                  coefficient_intervals=dict(method="normal_delta", assumption="normal", confidence=level))
    return mf.fit(data, workflow="gd", gd_settings=config)["gd_analysis"]["result"]["coefficient_intervals"]["observed"]


def test_extreme_g_interval():
    from scipy.special import logit
    standard = _gd(.95)
    level = np.nextafter(1., 0.)
    tail = _gd(level)
    assert 0 < tail["G_lower"] < standard["G_lower"] < standard["G_upper"] < tail["G_upper"] < 1
    def radius(record):
        return logit(record["G_upper"]) - logit(record["G_lower"])
    assert radius(tail) / radius(standard) == pytest.approx(norm.isf((1-level)/2) / norm.isf(.025))


def test_unrepresentable_interval():
    with pytest.raises(ValueError, match="confidence"):
        _gd(1e-18)


def test_right_tail_is_not_subtracted_from_one():
    data = pd.DataFrame(dict(Observed=[20,0], Expected=[10,10], Residual=[10,-10],
                             StdResidual=[10,-10], Var=[1,1], Rater=["A","A"]))
    row = facet_bias(data, ["Rater"]).iloc[0]
    assert row.ChiP == pytest.approx(chi2.sf(200,1), abs=0, rel=1e-14)


@pytest.mark.parametrize("builder", ["tables", "mixed", "named", "sidecar", "osf"])
def test_zip_rejects_colliding_names(builder):
    frame = pd.DataFrame({"value":[1]})
    with ZipFile(BytesIO(exports.build_tables_zip({"A":frame, "B":frame}))) as z:
        assert z.namelist() == ["A.csv", "B.csv"]
    with pytest.raises(ValueError, match="Duplicate ZIP"):
        if builder == "tables":
            exports.build_tables_zip({"A/B":frame, "A_B":frame})
        elif builder == "sidecar":
            exports.build_tables_zip({"A":frame}, {"A.csv":"notes"})
        elif builder == "osf":
            exports.build_osf_zip({"A/B":frame, "A_B":frame})
        elif builder == "mixed":
            exports.build_mixed_asset_zip({"A/B":"first","A_B":"second"})
        else:
            exports.build_named_asset_zip({"A/B":"first","A_B":"second"},"svg")


@pytest.mark.installed
def test_documentation_points_to_current_guide():
    from importlib.metadata import metadata
    urls = metadata("mfrmpy").get_all("Project-URL")
    guide = "21b59645ec837f3eac91f4d623dadce95f48fc89"
    assert f"Documentation, https://github.com/Ryuya-dot-com/mfrmpy/blob/{guide}/docs/python_library.md" in urls
