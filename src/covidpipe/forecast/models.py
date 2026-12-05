"""Forecast models. Each returns predicted quantiles of the log change z(t+h) - z(t).

- naive: no change, with intervals from the spread of recent h-day changes across all states
- ets: damped-trend exponential smoothing fitted per state on the last 120 days
- lgbm: one global LightGBM model per quantile, trained on all states and horizons
- lgbm_cqr: the same model, with intervals widened or narrowed by conformalized quantile
  regression on the 28 days before the origin
"""
from __future__ import annotations

import logging
import math
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import CATEGORICAL, FEATURES

log = logging.getLogger(__name__)

QUANTILES = (0.025, 0.1, 0.5, 0.9, 0.975)
QCOLS = ["lo95", "lo80", "median", "hi80", "hi95"]
# (lower column, upper column, miscoverage) for the two intervals
INTERVALS = (("lo80", "hi80", 0.2), ("lo95", "hi95", 0.05))


def _sorted(q: np.ndarray) -> np.ndarray:
    """Quantile models fitted separately can cross; sorting each row restores the order."""
    return np.sort(q, axis=1)


def naive(train: pd.DataFrame, test: pd.DataFrame, origin: pd.Timestamp, window: int = 180) -> np.ndarray:
    out = np.empty((len(test), len(QUANTILES)))
    recent = train[train["target_date"] > origin - pd.Timedelta(days=window)]
    for h in test["h"].unique():
        changes = recent.loc[recent["h"] == h, "target"].dropna()
        q = np.quantile(changes, QUANTILES) if len(changes) >= 30 else np.zeros(len(QUANTILES))
        q[2] = 0.0  # persistence: the point forecast is "no change"
        out[(test["h"] == h).to_numpy()] = q
    return _sorted(out)


def ets(panel: pd.DataFrame, test: pd.DataFrame, origin: pd.Timestamp, fallback: np.ndarray,
        window: int = 120) -> tuple[np.ndarray, int]:
    """Fit one model per state. A state whose fit fails keeps the naive forecast."""
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel

    out = fallback.copy()
    n_fallback = 0
    hist = panel[(panel["date"] <= origin) & (panel["date"] > origin - pd.Timedelta(days=window))]
    series = {k: g.sort_values("date")["z"].to_numpy() for k, g in hist.groupby("location_key")}
    hmax = int(test["h"].max())
    for key, idx in test.groupby("location_key").groups.items():
        z = series.get(key)
        try:
            if z is None or np.isnan(z).any() or len(z) < 60:
                raise ValueError("short or gappy history")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = ETSModel(pd.Series(z), error="add", trend="add", damped_trend=True).fit(disp=False)
                pred = res.get_prediction(start=len(z), end=len(z) + hmax - 1)
                f80 = pred.summary_frame(alpha=0.2)
                f95 = pred.summary_frame(alpha=0.05)
            rows = test.loc[idx]
            for i, h in zip(idx, rows["h"]):
                j = int(h) - 1
                q = np.array([f95["pi_lower"].iloc[j], f80["pi_lower"].iloc[j], f80["mean"].iloc[j],
                              f80["pi_upper"].iloc[j], f95["pi_upper"].iloc[j]]) - z[-1]
                if not np.isfinite(q).all():
                    raise ValueError("non-finite forecast")
                out[test.index.get_loc(i)] = q
        except Exception as exc:  # noqa: BLE001 - any failure falls back to naive
            n_fallback += 1
            log.debug("ets %s at %s fell back to naive: %s", key, origin.date(), exc)
    return _sorted(out), n_fallback


def _lgbm_params(quick: bool) -> dict:
    return dict(objective="quantile", n_estimators=120 if quick else 300, learning_rate=0.05,
                num_leaves=15, min_child_samples=50, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.8, random_state=0, verbose=-1)


def fit_quantile_models(train: pd.DataFrame, quick: bool = False) -> list[lgb.LGBMRegressor]:
    X, y = train[FEATURES], train["target"]
    models = []
    for q in QUANTILES:
        m = lgb.LGBMRegressor(alpha=q, **_lgbm_params(quick))
        m.fit(X, y, categorical_feature=CATEGORICAL)
        models.append(m)
    return models


def predict_quantiles(models: list[lgb.LGBMRegressor], X: pd.DataFrame) -> np.ndarray:
    return _sorted(np.column_stack([m.predict(X[FEATURES]) for m in models]))


def conformal_adjust(pred_test: np.ndarray, test_h: np.ndarray, pred_cal: np.ndarray,
                     cal_y: np.ndarray, cal_h: np.ndarray) -> np.ndarray:
    """Conformalized quantile regression (Romano et al., 2019), calibrated per horizon.

    The score max(lower - y, y - upper) is how far the calibration outcome fell outside the
    interval (negative when inside). Its finite-sample (1 - alpha) quantile is added to both ends."""
    out = pred_test.copy()
    for h in np.unique(test_h):
        cm, tm = cal_h == h, test_h == h
        if cm.sum() < 20:
            continue
        for lo_col, hi_col, alpha in INTERVALS:
            lo, hi = QCOLS.index(lo_col), QCOLS.index(hi_col)
            scores = np.maximum(pred_cal[cm, lo] - cal_y[cm], cal_y[cm] - pred_cal[cm, hi])
            n = len(scores)
            k = min(math.ceil((n + 1) * (1 - alpha)), n)
            qhat = np.sort(scores)[k - 1]
            out[tm, lo] -= qhat
            out[tm, hi] += qhat
    return _sorted(out)
