"""Conditional rater severity, changes, missing occasions and archival behavior."""
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
from scipy.special import log_softmax, logsumexp, roots_hermitenorm, softmax

import mfrmpy


LEVELS = np.linspace(-1.25, 1.25, 12)
SETTINGS = dict(rater="Rater", work="Work", occasion="Year", score="Score",
                occasions=["A", "B", "C"], calibrations={f"V{i}": x for i, x in enumerate(LEVELS)},
                steps=[-1., -.35, .35, 1.], innovation_sd=.5)


def panel(middle=1.3):
    path = np.array([0., middle, .6])
    draws = np.random.default_rng(20261203).random((3, 12))
    eta = LEVELS[None, :] - path[:, None]
    p = softmax(eta[..., None] * np.arange(5) - np.r_[0., np.cumsum(SETTINGS["steps"])], axis=-1)
    scores = 1 + (draws[..., None] > p.cumsum(axis=-1)).sum(axis=-1)
    return pd.DataFrame(dict(Rater="R3", Work=[f"V{i}" for i in range(12)] * 3,
                             Year=np.repeat(list("ABC"), 12), Score=scores.ravel()))


def fit(df, **kwargs):
    return mfrmpy.fit(df, workflow="drift", drift_settings={**SETTINGS, **kwargs})


def table(a):
    return a.tables("drift")[0][1]


def test_joint_smoothing_against_conditional_integrals():
    data = panel()
    data = data[(data.Year != "B") | data.Work.isin(["V1", "V4", "V7", "V10"])]
    result = table(fit(data))
    assert result.SharedWorks.tolist() == [0, 4, 4]
    assert result.ChangeSupport.tolist() == ["baseline", "shared_works", "shared_works"]

    # Condition on B first. A and C are then independent under the Gaussian prior.
    z, w = roots_hermitenorm(321)
    logw = np.log(w)
    tau = .5
    b = np.sqrt(1 + tau**2) * z
    a = b[:, None] / (1 + tau**2) + tau / np.sqrt(1 + tau**2) * z
    c = b[:, None] + tau * z

    def likelihood(year, x):
        logp = np.zeros_like(x)
        for row in data[data.Year == year].itertuples():
            eta = SETTINGS["calibrations"][row.Work] - x
            logits = np.cumsum(np.concatenate([np.zeros_like(eta[..., None]),
                                               eta[..., None] - SETTINGS["steps"]], axis=-1), axis=-1)
            logp += log_softmax(logits, axis=-1)[..., row.Score-1]
        return logp

    wa = logw + likelihood("A", a)
    wc = logw + likelihood("C", c)
    wb = softmax(logw + likelihood("B", b) + logsumexp(wa, axis=1) + logsumexp(wc, axis=1))
    for values, weights, row, mean, sd in [
        (b, wb, 1, "Severity", "PosteriorSD"),
        (b[:, None]-a, wb[:, None]*softmax(wa, axis=1), 1, "Change", "ChangeSD"),
        (c-b[:, None], wb[:, None]*softmax(wc, axis=1), 2, "Change", "ChangeSD"),
    ]:
        center = np.sum(values * weights)
        spread = np.sqrt(np.sum(weights * (values - center)**2))
        np.testing.assert_allclose(result.loc[row, [mean, sd]].astype(float), [center, spread], atol=2e-7)
    assert result.PStricter.iloc[1] > .5
    assert result.PStricter.iloc[2] < .5
    assert result.GridMaxChange.max() <= .005


def test_no_scores_cannot_distinguish_a_spike_from_gradual_change():
    def hide(df):
        return df.assign(Score=df.Score.mask(df.Year == "B"))
    a = table(fit(hide(panel(.3))))
    b = table(fit(hide(panel())))
    pd.testing.assert_frame_equal(a, b)
    assert a.Status.tolist() == ["observed", "interpolated", "observed"]
    assert a.ChangeSupport.tolist() == ["baseline", "model_only", "model_only"]
    assert a.Ratings.tolist() == [12, 0, 12]
    assert np.isnan(a.Change.iloc[0]) and np.isnan(a.PStricter.iloc[0])
    assert a.Severity.iloc[1] == pytest.approx(a.Severity.iloc[[0, 2]].mean())
    assert a.ChangeSD.iloc[1] == pytest.approx(a.ChangeSD.iloc[2])
    assert a.ChangeSD.iloc[1] < np.linalg.norm(a.PosteriorSD[:2])
    assert table(fit(hide(panel()), innovation_sd=1.)).PosteriorSD.iloc[1] > a.PosteriorSD.iloc[1]


def test_extrapolation_and_sign_symmetry():
    df = panel().iloc[:18].copy()
    df = df[(df.Year == "B") | (df.index >= 6)]
    flipped = df.assign(Rater="R2", Score=6-df.Score,
                        Work=df.Work.map(lambda name: f"V{11-int(name[1:])}"))
    a = table(fit(pd.concat([df, flipped]).sample(frac=1, random_state=1)))
    x = a[a.Rater == "R3"]
    y = a[a.Rater == "R2"]
    assert x.ChangeSupport.tolist() == ["baseline", "calibrated_only", "model_only"]
    np.testing.assert_allclose(x.Severity, -y.Severity, atol=1e-10)
    np.testing.assert_allclose(x.Lower, -y.Upper, atol=1e-10)
    np.testing.assert_allclose(x.PStricter, 1-y.PStricter, atol=1e-10)
    assert x.Status.iloc[-1] == "extrapolated"
    assert x.PStricter.iloc[-1] == pytest.approx(.5)
    assert x.ChangeSD.iloc[-1] == pytest.approx(.5)
    np.testing.assert_allclose(x.ChangeLower.iloc[-1], -.979982, atol=.001)


def test_drift_project_and_reports(tmp_path, monkeypatch):
    from mfrmpy._core import drift
    a = fit(panel())
    a.save(tmp_path / "drift.mfrm")
    monkeypatch.setattr(drift, "fit", lambda *args: pytest.fail("unexpected refit"))
    b = mfrmpy.load_project(tmp_path / "drift.mfrm")
    pd.testing.assert_frame_equal(table(a), table(b))
    assert "Rater drift" in str(b) and "earlier ratings only" in str(b)
    assert "conditional_posterior_equal_tailed" in b.summary().Value.tolist()
    assert "credible intervals" in b.report()
    assert "observed-score G/D" not in b.report()
    assert b.export(tmp_path / "csv", format="csv", kind="drift")
    with pytest.raises(ValueError):
        b.diagnose()
    pytest.importorskip("matplotlib")
    assert "R3" in b.plot().axes[0].get_xlabel()
    with pytest.raises(ValueError, match="rater"):
        b.plot("drift", level="R7")
    assert "<h1>Rater drift across occasions on calibrated works</h1>" in b.report("html")
    with ZipFile(b.export(tmp_path / "report.zip", format="zip")) as report:
        assert any(f.endswith(".svg") for f in report.namelist())


@pytest.mark.parametrize("changes", [
    {"innovation_sd": 0}, {"innovation_sd": .0001}, {"initial_sd": -1}, {"level": 1},
    {"occasions": ["A", "A"]}, {"occasions": ["A", "C"]}, {"calibrations": {"V0": .1}},
    {"steps": []}, {"steps": [np.nan]}, {"extra": 1}, {"rater": "Work"},
])
def test_drift_guards(changes):
    with pytest.raises(ValueError):
        fit(panel(), **changes)


def test_invalid_observations_and_workflows():
    df = panel()
    for data in (df.assign(Work="unknown"), df.assign(Score=1.5), df.assign(Score=0),
                 df.assign(Rater=None), df.assign(Score=np.nan), pd.concat([df, df])):
        with pytest.raises(ValueError):
            fit(data)
    with pytest.raises(ValueError, match="drift_settings"):
        mfrmpy.fit(df, drift_settings=SETTINGS)
    with pytest.raises(ValueError, match="Standalone"):
        mfrmpy.fit(df, workflow="drift", drift_settings=SETTINGS, method="MML")
