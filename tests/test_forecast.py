import numpy as np
import pandas as pd
import pytest

from covidpipe.config import ANALYSIS_END
from covidpipe.forecast import backtest, metrics, models
from covidpipe.forecast.features import build_panel, make_supervised


def test_origins_are_scorable_and_evenly_spaced():
    ors = backtest.origins()
    assert ors[-1] + pd.Timedelta(days=21) == ANALYSIS_END
    assert ors[0] >= backtest.FIRST_ORIGIN
    assert set(np.diff(ors)) == {pd.Timedelta(days=28)}


def test_target_is_the_value_h_days_ahead(silver):
    panel = build_panel(silver)
    sup = make_supervised(panel)
    row = sup[(sup["state"] == "CA") & (sup["h"] == 14) & sup["target"].notna()].iloc[100]
    later = panel[(panel["state"] == "CA") & (panel["date"] == row["date"] + pd.Timedelta(days=14))]
    assert row["target"] == pytest.approx(later["z"].iloc[0] - row["z0"])


def test_leakage_guard_raises():
    rows = pd.DataFrame({"target_date": pd.to_datetime(["2021-05-01", "2021-05-03"])})
    with pytest.raises(AssertionError):
        backtest.check_no_leakage(rows, pd.Timestamp("2021-05-02"))


def test_forecasts_do_not_depend_on_data_after_the_origin(silver):
    """Rewrite every value after the origin; forecasts made at the origin must not move."""
    origin = pd.Timestamp("2021-06-16")
    p1, _ = backtest.forecast_origin(build_panel(silver), make_supervised(build_panel(silver)), origin, quick=True)

    future = silver.copy()
    after = future["date"] > origin
    for c in ["current_hospitalized_patients_per100k", "new_confirmed_7d_per100k",
              "current_intensive_care_patients_per100k", "stringency_index"]:
        future.loc[after, c] = future.loc[after, c] * 7 + 3
    p2, _ = backtest.forecast_origin(build_panel(future), make_supervised(build_panel(future)), origin, quick=True)

    assert set(p1["model"]) == {"naive", "ets", "lgbm", "lgbm_cqr"}
    np.testing.assert_allclose(p1[models.QCOLS].to_numpy(), p2[models.QCOLS].to_numpy())
    assert not np.allclose(p1["y_true"], p2["y_true"])  # the outcomes did change


def test_quantiles_are_ordered(silver):
    origin = pd.Timestamp("2021-09-08")
    panel = build_panel(silver)
    p, _ = backtest.forecast_origin(panel, make_supervised(panel), origin, quick=True)
    q = p[models.QCOLS].to_numpy()
    assert (np.diff(q, axis=1) >= 0).all()
    assert (q >= 0).all()


def test_interval_score_by_hand():
    # inside: width only; below: width + 2/alpha * miss
    s = metrics.interval_score([5, 1], [2, 2], [8, 8], alpha=0.2)
    assert s.tolist() == [6.0, 6.0 + 10 * 1]


def test_summary_metrics():
    p = pd.DataFrame({"y_true": [10.0, 20.0], "median": [12.0, 20.0], "lo80": [9, 21], "hi80": [11, 25],
                      "lo95": [8, 15], "hi95": [12, 25]})
    s = metrics.summarize(p)
    assert s["mae"] == 1.0
    assert s["wape_pct"] == pytest.approx(100 * 2 / 30)
    assert s["coverage80_pct"] == 50.0 and s["coverage95_pct"] == 100.0


def test_conformal_widens_intervals_that_were_too_narrow():
    rng = np.random.default_rng(1)
    y = rng.normal(0, 1, 2000)
    narrow = np.column_stack([np.full_like(y, q) for q in (-0.5, -0.3, 0.0, 0.3, 0.5)])
    h = np.full(len(y), 7)
    out = models.conformal_adjust(narrow[:1000], h[:1000], narrow[1000:], y[1000:], h[1000:])
    cov95 = ((y[:1000] >= out[:, 0]) & (y[:1000] <= out[:, 4])).mean()
    cov80 = ((y[:1000] >= out[:, 1]) & (y[:1000] <= out[:, 3])).mean()
    assert 0.93 <= cov95 <= 0.97 and 0.77 <= cov80 <= 0.83
