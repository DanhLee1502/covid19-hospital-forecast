"""Accuracy and calibration metrics, computed on the original scale (patients per 100k)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def interval_score(y, lo, hi, alpha: float):
    """Winkler / interval score (Gneiting & Raftery, 2007): width plus a penalty of 2/alpha
    times the distance by which the outcome misses the interval. Lower is better."""
    y, lo, hi = map(np.asarray, (y, lo, hi))
    return (hi - lo) + 2 / alpha * (lo - y) * (y < lo) + 2 / alpha * (y - hi) * (y > hi)


def summarize(p: pd.DataFrame) -> dict:
    y, e = p["y_true"], (p["median"] - p["y_true"]).abs()
    return {
        "n": len(p),
        "mae": e.mean(),
        "wape_pct": 100 * e.sum() / y.abs().sum(),
        "coverage80_pct": 100 * ((y >= p["lo80"]) & (y <= p["hi80"])).mean(),
        "coverage95_pct": 100 * ((y >= p["lo95"]) & (y <= p["hi95"])).mean(),
        "width80": (p["hi80"] - p["lo80"]).mean(),
        "width95": (p["hi95"] - p["lo95"]).mean(),
        "interval_score80": interval_score(y, p["lo80"], p["hi80"], 0.2).mean(),
        "interval_score95": interval_score(y, p["lo95"], p["hi95"], 0.05).mean(),
    }


def metrics_table(preds: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    rows = [{**dict(zip(by, k if isinstance(k, tuple) else (k,))), **summarize(g)}
            for k, g in preds.groupby(by, observed=True)]
    t = pd.DataFrame(rows)
    # skill relative to the naive forecast in the same group (positive = better than naive)
    keys = [c for c in by if c != "model"]
    base = t[t["model"] == "naive"].set_index(keys) if keys else t[t["model"] == "naive"]
    for m in ("mae", "interval_score95"):
        ref = (t.set_index(keys).index.map(base[m]) if keys else base[m].iloc[0])
        t[f"skill_{m}_pct"] = 100 * (1 - t[m] / np.asarray(ref, dtype=float))
    return t
