"""Coverage, state trajectories and group estimates are different quantities."""
import numpy as np
import pandas as pd
import pytest

import mfrmpy as mf
from mfrmpy import plots

pytest.importorskip("matplotlib")


def roster():
    return pd.DataFrame({
        "r": list("AABBCDD"), "target": list("XXXYXYZ"), "item": list("1112211"),
        "panel": [1, 1, 1, 1, 2, 2, 2], "score": [0, 0, 2, 2, 1, None, 2],
    })


def test_counts_follow_exact_keys_not_just_raters_or_targets():
    data = roster()
    keys = ["target", "item"]
    figure = plots.rater_network(data, rater="r", units=keys, group="panel")
    observed = plots.rater_network(data, rater="r", units=keys, group="panel", score="score")
    assert [line.get_label() for line in figure.axes[0].lines] == ["A / B (1)"]
    assert [line.get_label() for line in observed.axes[0].lines] == ["A / B (1)"]
    assert "3 connected components" in figure.axes[0].get_legend().get_title().get_text()
    assert figure._suptitle is None
    data.loc[len(data)] = ["D", "X", "1", 2, None]
    invited = plots.rater_network(data, rater="r", units=keys, group="panel")
    assert [l.get_label() for l in invited.axes[0].lines] == ["A / B (1)", "A / D (1)", "B / D (1)"]
    assert [l.get_linestyle() for l in invited.axes[0].lines] == ["-", "--", "--"]
    assert len(plots.rater_network(data, rater="r", units=keys, score="score").axes[0].lines) == 1
    assert [t.get_position() for t in figure.axes[0].texts] == [t.get_position() for t in invited.axes[0].texts]
    assert len(plots.rater_network(data, rater="r", units="target").axes[0].lines) == 6


def test_matrix_direction_and_absence():
    data = roster()
    data.loc[len(data)] = ["A", "B", "2", 1, 0]
    opts = dict(rater="r", target="target", units="item", group="panel")
    ax = plots.peer_matrix(data, **opts).axes[0]
    names = [t.get_text() for t in ax.get_xticklabels()]
    assert names == list("ABCDXYZ") == [t.get_text() for t in ax.get_yticklabels()]
    cells = ax.images[0].get_array()
    assert cells[0, 1] == cells[0, 4] == cells[3, 5] == 1
    assert cells.mask[1, 0] and cells.mask.diagonal().all()
    assert plots.peer_matrix(data, score="score", **opts).axes[0].images[0].get_array().mask[3, 5]
    partial = data.mask(data.score.isna())
    assert plots.peer_matrix(partial, score="score", **opts).axes[0].images[0].get_array().mask[3, 5]
    with pytest.raises(ValueError, match="home group"):
        plots.peer_matrix(data.assign(panel=range(len(data))), **opts)
    with pytest.raises(ValueError, match="distinct"):
        plots.rater_network(data, rater="r", units=["r", "target"])
    with pytest.raises(ValueError, match="observed"):
        plots.rater_network(data.assign(score=np.nan), rater="r", units="target", score="score")


def test_group_estimates_and_supplied_endpoints():
    d = pd.DataFrame(dict(g=["G", "G"], m=["a", "b"], value=[0., .5], ref=[.1, .1],
                          lo=[-.2, .3], hi=[.4, .7]))
    args = dict(group="g", estimate="value", method="m", reference="ref")
    fig = plots.group_effects(d, lower="lo", upper="hi", **args)
    marks = fig.axes[0].collections
    np.testing.assert_allclose(marks[0].get_offsets(), [[.1, 0]])
    np.testing.assert_allclose(marks[1].get_segments()[0][:, 0], [-.2, .4])
    np.testing.assert_allclose(marks[4].get_offsets()[:, 0], [.5])
    assert len(plots.group_effects(d, **args).axes[0].collections) == 3
    with pytest.raises(ValueError, match="both"):
        plots.group_effects(d, lower="lo", **args)
    with pytest.raises(ValueError, match="reference"):
        plots.group_effects(d.assign(ref=[0, 1]), **args)
    with pytest.raises(ValueError, match="one estimate"):
        plots.group_effects(d.assign(m="a"), **args)
    with pytest.raises(ValueError, match="include"):
        plots.group_effects(d, xlim=(-1, .2), **args)


def test_fitted_network_survives_archiving(tmp_path, monkeypatch):
    from mfrmpy._core import engine
    data = mf.load_example().rename(columns={"Score": "Grade", "Person": "Writer"})
    result = mf.fit(data, person="Writer", facets=["Rater", "Task", "Criterion"],
                    score="Grade", rating_min=0, rating_max=5)
    result.save(tmp_path / "example.mfrm")
    monkeypatch.setattr(engine, "mfrm_estimate", lambda *a, **kw: pytest.fail("unexpected refit"))
    restored = mf.load_project(tmp_path / "example.mfrm")
    assert "rater_network" in restored.summary().set_index("Field").loc["AvailablePlots", "Value"]
    ax = restored.plot("rater_network").axes[0]
    assert len(ax.lines) == 6 and all(line.get_label().endswith("(240)") for line in ax.lines)
    with pytest.raises(ValueError, match="facet"):
        restored.plot("rater_network", facet="Missing")
    for key, count in [("Person", 30), (["Person", "Task"], 60)]:
        alt = restored.plot("rater_network", units=key).axes[0]
        assert len(alt.lines) == 6 and all(line.get_label().endswith(f"({count})") for line in alt.lines)
        assert "Person" in alt.get_legend().get_title().get_text()
    for units in (["Rater"], ["Person", "Score"], ["Task"]):
        with pytest.raises(ValueError, match="Person"):
            restored.plot("rater_network", units=units)
    restored.export(tmp_path / "net.svg", format="svg", kind="rater_network")
    assert "Observed shared units" in (tmp_path / "net.svg").read_text(encoding="utf-8")
    assert "Observed shared units" in restored.report("html", plots=["rater_network"])


def test_drift_arrows_and_estimates_replay_retained_states(tmp_path, monkeypatch):
    from matplotlib.patches import FancyArrowPatch
    from mfrmpy._core import drift
    rows = pd.DataFrame(dict(r=["R"]*4, w=["X","Y"]*2, y=list("AACC"), s=[4, 5, 2, 2]))
    result = mf.fit(rows, workflow="drift", drift_settings=dict(
        rater="r", work="w", occasion="y", score="s", occasions=list("ABC"),
        calibrations={"X": -.5, "Y": .5}, steps=[-1., -.35, .35, 1.], innovation_sd=.5))
    result.save(tmp_path / "drift.mfrm")
    monkeypatch.setattr(drift, "fit", lambda *a, **kw: pytest.fail("unexpected refit"))
    restored = mf.load_project(tmp_path / "drift.mfrm")
    table = restored.tables("drift")[0][1]
    graph, ax = restored.plot("drift", view="network", level="R").axes
    assert len([p for p in graph.patches if isinstance(p, FancyArrowPatch)]) == 4
    assert "No ratings" in [t.get_text() for t in graph.texts]
    np.testing.assert_allclose(ax.lines[1].get_ydata(), table.Severity)
    for i, row in enumerate(table.itertuples()):
        np.testing.assert_allclose(ax.collections[3*i].get_segments()[0][:, 1], [row.Lower, row.Upper])
    with pytest.raises(ValueError, match="network"):
        restored.plot("drift", view="difference")
