"""Backtest figures for the README (static PNG)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# Fixed colour per model, whatever subset is plotted. Naive is the neutral baseline.
COLORS = {"naive": "#8c8c8c", "ets": "#257de0", "lgbm": "#f47230", "lgbm_cqr": "#00b894"}
LABELS = {"naive": "Naive", "ets": "ETS (damped)", "lgbm": "LightGBM quantile",
          "lgbm_cqr": "LightGBM + conformal"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fan_chart(preds: pd.DataFrame, out: Path, state: str = "FL", model: str = "lgbm_cqr") -> None:
    p = preds[(preds["state"] == state) & (preds["model"] == model)]
    actual = (preds[preds["state"] == state][["target_date", "y_true"]]
              .drop_duplicates("target_date").sort_values("target_date"))
    fig, ax = plt.subplots(figsize=(10, 4.2))
    c = COLORS[model]
    for _, g in p.groupby("origin"):
        g = g.sort_values("h")
        o = g["origin"].iloc[0]
        start = actual.loc[actual["target_date"] <= o, "y_true"]
        y0 = start.iloc[-1] if len(start) else g["median"].iloc[0]
        x = [o, *g["target_date"]]
        ax.fill_between(x, [y0, *g["lo95"]], [y0, *g["hi95"]], color=c, alpha=0.15, linewidth=0)
        ax.fill_between(x, [y0, *g["lo80"]], [y0, *g["hi80"]], color=c, alpha=0.30, linewidth=0)
        ax.plot(x, [y0, *g["median"]], color=c, linewidth=2)
    # the scored outcomes, marked where they were forecast
    ax.plot(p["target_date"], p["y_true"], "o", ms=4, color=INK, zorder=3)
    _style(ax)
    ax.set_ylabel("Hospital patients per 100k (7-day mean)", color=INK2, fontsize=9)
    ax.set_title(f"{state}: {LABELS[model]} forecasts 7, 14, 21 days ahead, one fan per origin",
                 loc="left", color=INK, fontsize=11)
    ax.plot([], [], color=c, linewidth=2, label="Median forecast")
    ax.fill_between([], [], [], color=c, alpha=0.30, label="80% interval")
    ax.fill_between([], [], [], color=c, alpha=0.15, label="95% interval")
    ax.plot([], [], "o", ms=4, color=INK, label="Actual (at forecast dates)")
    ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def coverage_chart(by_h: pd.DataFrame, out: Path) -> None:
    pooled = (by_h.assign(c80=by_h["coverage80_pct"] * by_h["n"], c95=by_h["coverage95_pct"] * by_h["n"])
              .groupby("model")[["c80", "c95", "n"]].sum())
    models = [m for m in COLORS if m in pooled.index]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    for ax, col, nominal in ((axes[0], "c80", 80), (axes[1], "c95", 95)):
        vals = [pooled.loc[m, col] / pooled.loc[m, "n"] for m in models]
        ypos = range(len(models))[::-1]
        ax.barh(list(ypos), vals, height=0.6, color=[COLORS[m] for m in models])
        ax.axvline(nominal, color=INK, linestyle="--", linewidth=1)
        ax.set_ylim(-1.0, len(models) - 0.5)
        ax.text(nominal - 1, -0.75, f"target {nominal}%", color=INK, fontsize=9, ha="right", va="center")
        for y, v in zip(ypos, vals):  # value inside the bar end, clear of the target line
            ax.text(v - 1.5, y, f"{v:.0f}%", va="center", ha="right", fontsize=9, color="#ffffff",
                    fontweight="bold")
        ax.set_xlim(0, 105)
        ax.set_title(f"{nominal}% interval: share of outcomes inside", loc="left", color=INK, fontsize=10)
        _style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
    axes[0].set_yticks(list(range(len(models))[::-1]), [LABELS[m] for m in models], color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def error_by_horizon(by_h: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for m in [m for m in COLORS if m in set(by_h["model"])]:
        d = by_h[by_h["model"] == m].sort_values("h")
        ax.plot(d["h"], d["wape_pct"], "-o", color=COLORS[m], linewidth=2, ms=8, label=LABELS[m])
        ax.annotate(LABELS[m], (d["h"].iloc[-1], d["wape_pct"].iloc[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK)
    hs = sorted(by_h["h"].unique())
    ax.set_xticks(hs, [f"{h} days" for h in hs])
    ax.set_xlim(hs[0] - 2, hs[-1] + 7)
    ax.set_ylim(0, None)
    ax.set_ylabel("WAPE (%), lower is better", color=INK2, fontsize=9)
    ax.set_title("Forecast error by horizon, all states and origins", loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=INK)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def make_all(preds: pd.DataFrame, by_h: pd.DataFrame, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    fan_chart(preds, folder / "fan_chart_FL.png")
    coverage_chart(by_h, folder / "interval_coverage.png")
    error_by_horizon(by_h, folder / "wape_by_horizon.png")
