"""Forecasts must stay on the correct side of the prediction date."""
import numpy as np
import pandas as pd
import pytest
from scipy.special import roots_hermitenorm, softmax

import mfrmpy as mf
from mfrmpy.drift import predict_next


CFG = dict(rater="Judge", occasion="Time", work="Task", score="Points",
           occasions=[1, 2, 3, 4], calibrations={"i": -.7, "j": .5, "k": 1.2},
           steps=[-.8, .3], rating_min=-1, initial_sd=.85, innovation_sd=.4, level=.90)


def history():
    return pd.DataFrame({"Judge": ["P"]*3, "Time": [1, 1, 2],
                         "Task": ["i", "j", "j"], "Points": [1, 0, -1]})


def predict(df, target=3, works=("k", "i"), **options):
    return predict_next(df, drift_settings={**CFG, **options}, target=target, works=works)


def test_conditional_score_prediction_by_independent_quadrature():
    # Integrate over independent initial and innovation draws on the real line.
    z, weight = roots_hermitenorm(61)
    weight = weight / weight.sum()
    a = .85 * z[:, None]
    b = a + .4*z[None, :]
    c = b[:, :, None] + .4*z

    def pr(x, level):
        t = level - x
        return softmax(np.stack((np.zeros_like(t), t+.8, 2*t+.5), axis=-1), axis=-1)

    w = weight[:, None] * weight * pr(a, -.7)[..., 2] * pr(a, .5)[..., 1] * pr(b, .5)[..., 0]
    w = w / w.sum()
    table = predict(history())
    assert table.Work.unique().tolist() == ["k", "i"]
    for name, level in [("k", 1.2), ("i", -.7)]:
        rows = table[table.Work == name]
        target = np.einsum("ij,k,ijkl->l", w, weight, pr(c, level))
        assert rows.Score.tolist() == [-1, 0, 1]
        np.testing.assert_allclose(rows.Probability, target, rtol=0, atol=2e-10)
        np.testing.assert_allclose(rows.ExpectedScore, target[2]-target[0], atol=2e-10)
    first = table.iloc[0]
    assert first.Origin == first.LastObserved == "2"
    assert first.OriginRatings == 1 and first.HistoryRatings == 3
    assert first.FilteredSeverity == pytest.approx((w*b).sum(), abs=1e-10)
    assert first.ForecastSeverity == pytest.approx(first.FilteredSeverity, abs=1e-10)
    assert first.ForecastSD**2 == pytest.approx(first.FilteredSD**2+.4**2, abs=1e-10)
    assert first.Level == .90 and first.GridMaxChange <= .005


def test_empty_origin_and_independent_chains():
    h = history()
    both = pd.concat([h.iloc[:2], h.assign(Judge="Q")])
    table = predict(both)
    for judge, data in [("P", h.iloc[:2]), ("Q", h.assign(Judge="Q"))]:
        rows = table[table.Rater == judge].reset_index(drop=True)
        pd.testing.assert_frame_equal(rows, predict(data))
        fitted = mf.fit(data, workflow="drift", drift_settings={**CFG, "occasions": [1, 2, 3]})
        t = fitted.tables("drift")[0][1]
        row = rows.iloc[0]
        np.testing.assert_allclose([row.FilteredSeverity, row.FilteredSD],
                                   [t.Severity.iloc[1], t.PosteriorSD.iloc[1]], atol=1e-10)
        np.testing.assert_allclose([row.ForecastSeverity, row.ForecastSD, row.ForecastLower, row.ForecastUpper],
                                   [t.Severity.iloc[2], t.PosteriorSD.iloc[2], t.Lower.iloc[2], t.Upper.iloc[2]],
                                   atol=.005)
    assert table.iloc[0].LastObserved == "1" and table.iloc[0].OriginRatings == 0
    assert table.iloc[0].ForecastSD**2 == pytest.approx(predict(h.iloc[:2], target=2).iloc[0].FilteredSD**2 + .32)


def test_no_peeking_and_no_duplicate_updates():
    h = history()
    for time in [3, 4]:
        extra = h.iloc[:1].assign(Time=time, Task="k")
        with pytest.raises(ValueError, match="strictly before"):
            predict(pd.concat([h, extra]))
        pd.testing.assert_frame_equal(predict(pd.concat([h, extra.assign(Points=np.nan)])), predict(h))
    with pytest.raises(ValueError, match="Duplicate"):
        predict(pd.concat([h, h.iloc[:1]]))
    pd.testing.assert_frame_equal(predict(h), predict(h, occasions=[1, 2, 3]))
    # Rebuild from the expanded history. Only the new forecast can change.
    more = pd.concat([h, h.iloc[:1].assign(Time=3, Task="k", Points=-1)])
    assert predict(more, target=4).FilteredSeverity.iloc[0] > predict(h).ForecastSeverity.iloc[0]


@pytest.mark.parametrize("kwargs", [
    {"target": 1}, {"target": 9}, {"works": []}, {"works": "k"}, {"works": ["k","k"]},
    {"works": ["unknown"]}, {"innovation_sd": 0.0001}, {"level": 1.}, {"initial_sd": -1.},
])
def test_guards(kwargs):
    with pytest.raises(ValueError):
        predict(history(), **kwargs)
