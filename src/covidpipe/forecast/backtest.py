"""Rolling-origin backtest: re-train every 28 days and forecast 7, 14 and 21 days ahead.

At each origin a model may only learn from rows whose outcome was known by that day
(target_date <= origin). Scores are pooled over all origins and states.
"""
from __future__ import annotations

import json
import logging
import time

import duckdb
import numpy as np
import pandas as pd

from ..config import ANALYSIS_END, WAVE_BINS, WAVES, Paths
from . import metrics, models
from .features import HORIZONS, build_panel, make_supervised

log = logging.getLogger(__name__)

FIRST_ORIGIN = pd.Timestamp("2021-01-04")  # leaves ~5 months of hospital data to train on


def origins(step_days: int = 28) -> list[pd.Timestamp]:
    """Origins counted back from the last day a 21-day forecast can still be scored."""
    last = ANALYSIS_END - pd.Timedelta(days=max(HORIZONS))
    out, o = [], last
    while o >= FIRST_ORIGIN:
        out.append(o)
        o -= pd.Timedelta(days=step_days)
    return out[::-1]


def check_no_leakage(train: pd.DataFrame, origin: pd.Timestamp) -> None:
    if (train["target_date"] > origin).any():
        raise AssertionError(f"training rows after origin {origin.date()}")


def forecast_origin(panel, sup, origin, quick=False) -> tuple[pd.DataFrame, dict]:
    known = sup[(sup["target_date"] <= origin) & sup["target"].notna()]
    test = sup[(sup["date"] == origin) & sup["y_true"].notna()].reset_index(drop=True)
    check_no_leakage(known, origin)

    preds = {"naive": models.naive(known, test, origin)}
    preds["ets"], n_fb = models.ets(panel, test, origin, fallback=preds["naive"])

    lgb_full = models.fit_quantile_models(known, quick)
    preds["lgbm"] = models.predict_quantiles(lgb_full, test)

    cal_start = origin - pd.Timedelta(days=28)
    proper, cal = known[known["target_date"] <= cal_start], known[known["target_date"] > cal_start]
    lgb_proper = models.fit_quantile_models(proper, quick)
    preds["lgbm_cqr"] = models.conformal_adjust(
        models.predict_quantiles(lgb_proper, test), test["h"].to_numpy(),
        models.predict_quantiles(lgb_proper, cal), cal["target"].to_numpy(), cal["h"].to_numpy())

    frames = []
    for name, q in preds.items():
        f = test[["location_key", "state", "date", "h", "target_date", "y_true"]].copy()
        f.insert(0, "model", name)
        # back to patients per 100k; occupancy cannot go below zero
        f[models.QCOLS] = np.clip(np.expm1(test["z0"].to_numpy()[:, None] + q), 0, None)
        frames.append(f)
    info = {"origin": str(origin.date()), "train_rows": len(known), "test_rows": len(test),
            "ets_fallbacks": n_fb}
    return pd.concat(frames, ignore_index=True), info


def run(paths: Paths, quick: bool = False) -> dict:
    t0 = time.perf_counter()
    silver = pd.read_parquet(paths.silver)
    panel = build_panel(silver)
    sup = make_supervised(panel)
    ors = origins(84 if quick else 28)

    all_preds, info = [], []
    for o in ors:
        p, i = forecast_origin(panel, sup, o, quick)
        all_preds.append(p)
        info.append(i)
        log.info("backtest origin %s: %s test rows, ETS fallbacks %s", i["origin"], i["test_rows"],
                 i["ets_fallbacks"])
    preds = pd.concat(all_preds, ignore_index=True).rename(columns={"date": "origin"})
    preds["wave"] = pd.cut(preds["target_date"], WAVE_BINS, labels=WAVES)

    out_dir = paths.root / "data" / "forecast"
    out_dir.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(out_dir / "backtest_predictions.parquet", index=False)
    if paths.warehouse.exists():  # keep the forecasts next to the actuals for SQL analysis
        con = duckdb.connect(str(paths.warehouse))
        try:
            con.register("preds_df", preds.assign(wave=preds["wave"].astype(str)))
            con.execute("CREATE OR REPLACE TABLE fact_backtest_forecast AS SELECT * FROM preds_df")
        finally:
            con.close()

    overall = metrics.metrics_table(preds, ["model"])
    by_h = metrics.metrics_table(preds, ["model", "h"])
    by_wave = metrics.metrics_table(preds, ["model", "wave"])
    paths.reports.mkdir(parents=True, exist_ok=True)
    pd.concat([overall.assign(group="overall"), by_h.assign(group="horizon"),
               by_wave.assign(group="wave")]).to_csv(paths.reports / "backtest_metrics.csv", index=False)
    _write_summary(paths, overall, by_h, by_wave, info, quick)

    from . import plots
    plots.make_all(preds, by_h, paths.figures)

    secs = round(time.perf_counter() - t0, 1)
    best = overall.sort_values("interval_score95").iloc[0]["model"]
    return {"origins": len(ors), "predictions": len(preds), "seconds": secs,
            "ets_fallbacks": int(sum(i["ets_fallbacks"] for i in info)), "best_interval_score95": best}


def _fmt(t: pd.DataFrame, cols: list[str]) -> str:
    show = t[cols].copy()
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = "\n".join("| " + " | ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in r) + " |"
                     for r in show.itertuples(index=False))
    return head + body + "\n"


def _write_summary(paths, overall, by_h, by_wave, info, quick) -> None:
    cols = ["mae", "wape_pct", "coverage80_pct", "coverage95_pct", "width95", "interval_score95",
            "skill_mae_pct", "skill_interval_score95_pct"]
    text = [
        "# Backtest: 7/14/21-day forecasts of hospital occupancy per 100k, 51 states", "",
        f"Origins: {len(info)} ({info[0]['origin']} to {info[-1]['origin']}"
        f"{', quick mode' if quick else ', every 28 days'}). "
        f"Forecasts scored per model: {overall['n'].iloc[0]:,}. "
        f"ETS fits that fell back to naive: {sum(i['ets_fallbacks'] for i in info)}.", "",
        "Skill columns compare with the naive forecast: positive means better.", "",
        "## All horizons", "", _fmt(overall, ["model"] + cols),
        "## By horizon (days)", "", _fmt(by_h, ["model", "h"] + cols),
        "## By wave of the target date", "", _fmt(by_wave, ["model", "wave"] + cols),
    ]
    (paths.reports / "backtest_summary.md").write_text("\n".join(text), encoding="utf-8")
    (paths.reports / "backtest_origins.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
