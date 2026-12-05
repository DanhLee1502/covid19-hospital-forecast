"""Stage 3 (gold): load the cleaned data into a DuckDB star schema and build analysis views.

The database is built in a temporary file and swapped in at the end, so a failed load never
leaves a half-built warehouse behind. ``reconcile`` compares the SQL views with the summary
tables the original notebook produced in pandas.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .config import PROJECT_ROOT, Paths

log = logging.getLogger(__name__)
SQL_DIR = PROJECT_ROOT / "sql"


def _dim_state(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["location_key", "subregion1_code", "subregion1_name", "region", "population",
            "area_sq_km", "density_per_km2", "life_expectancy", "latitude", "longitude"]
    s = (df.sort_values("date").groupby("location_key", as_index=False)[cols[1:]].last())
    if s["population"].isna().any():
        raise ValueError("a state has no population figure")
    s = s.rename(columns={"subregion1_code": "state_code", "subregion1_name": "state_name"})
    s["region"] = s["region"].astype(str)
    s.insert(0, "state_key", np.arange(1, len(s) + 1))
    return s


def _dim_date(df: pd.DataFrame) -> pd.DataFrame:
    d = (df[["date", "year", "month", "week", "wave", "in_analysis_period"]]
         .drop_duplicates("date").sort_values("date"))
    d = d.rename(columns={"date": "date_key", "month": "month_start", "week": "week_start"})
    d["iso_weekday"] = d["date_key"].dt.isocalendar().day.astype(int)
    d["wave"] = d["wave"].astype(str).replace("nan", None)
    return d[["date_key", "year", "month_start", "week_start", "iso_weekday", "wave",
              "in_analysis_period"]]


def build(silver: pd.DataFrame, db_path: Path) -> dict:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = db_path.with_suffix(".building.duckdb")
    tmp.unlink(missing_ok=True)

    dim_state = _dim_state(silver)
    dim_date = _dim_date(silver)
    fact = silver.merge(dim_state[["state_key", "location_key"]], on="location_key", how="left")
    fact = fact.rename(columns={"date": "date_key"})

    con = duckdb.connect(str(tmp))
    try:
        con.execute((SQL_DIR / "schema.sql").read_text(encoding="utf-8"))
        fact_cols = [r[0] for r in con.execute("DESCRIBE fact_state_daily").fetchall()]
        con.register("dim_state_df", dim_state)
        con.register("dim_date_df", dim_date)
        con.register("fact_df", fact[fact_cols])
        con.execute("INSERT INTO dim_state SELECT * FROM dim_state_df")
        con.execute("INSERT INTO dim_date SELECT * FROM dim_date_df")
        con.execute(f"INSERT INTO fact_state_daily SELECT {', '.join(fact_cols)} FROM fact_df")
        con.execute((SQL_DIR / "views.sql").read_text(encoding="utf-8"))
        counts = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                  for t in ["dim_state", "dim_date", "fact_state_daily"]}
    finally:
        con.close()
    os.replace(tmp, db_path)
    log.info("warehouse: %s -> %s", counts, db_path)
    return counts


# legacy column -> view column, for the reconciliation
_STATE_COLS = {
    "total_confirmed": "total_confirmed", "total_deceased": "total_deceased",
    "confirmed_per100k": "confirmed_per100k", "deceased_per100k": "deceased_per100k",
    "case_fatality_pct": "case_fatality_pct", "pct_fully_vaccinated": "pct_fully_vaccinated",
    "peak_hospitalized_per100k": "peak_hospitalized_per100k",
    "mean_mobility_workplaces": "mean_mobility_workplaces",
    "mean_stringency_2020": "mean_stringency_2020",
    "deceased_per100k_Trước Delta": "deceased_per100k_pre_delta",
    "deceased_per100k_Delta": "deceased_per100k_delta",
    "deceased_per100k_Omicron": "deceased_per100k_omicron",
}
_NATIONAL_COLS = ["new_confirmed", "new_deceased", "current_hospitalized_patients",
                  "new_confirmed_7d", "new_deceased_7d", "new_confirmed_7d_per100k",
                  "new_deceased_7d_per100k", "pct_fully_vaccinated"]


def _compare(old: pd.DataFrame, new: pd.DataFrame, key: str, cols: dict[str, str]) -> list[dict]:
    m = old.merge(new, on=key, suffixes=("_legacy", "_sql"))
    rows = []
    for lc, nc in cols.items():
        a = m[lc + "_legacy" if lc == nc else lc].astype(float)
        b = m[nc + "_sql" if lc == nc else nc].astype(float)
        both = a.notna() & b.notna()
        rel = (np.abs(a - b) / np.maximum(np.abs(a), 1e-9))[both]
        rows.append({"column": nc, "rows": int(len(m)),
                     "null_mismatch": int((a.isna() != b.isna()).sum()),
                     "max_rel_diff": float(rel.max()) if len(rel) else 0.0})
    return rows


def reconcile(db_path: Path, legacy_dir: Path, report_dir: Path, tol: float = 1e-9) -> dict:
    """Check the SQL views against the original notebook outputs, if those files are present."""
    state_f, nat_f = legacy_dir / "covid_state_summary.csv", legacy_dir / "covid_national_daily.csv"
    if not (state_f.exists() and nat_f.exists()):
        log.info("reconcile: legacy reference files not found, skipped")
        return {"skipped": True}
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        v_state = con.execute("SELECT * FROM v_state_summary").df()
        v_nat = con.execute("SELECT * FROM v_national_daily").df()
    finally:
        con.close()
    old_state = pd.read_csv(state_f)
    old_nat = pd.read_csv(nat_f, parse_dates=["date"])
    v_nat["date"] = pd.to_datetime(v_nat["date"])

    rows = ([{"table": "v_state_summary", **r} for r in _compare(old_state, v_state, "location_key", _STATE_COLS)]
            + [{"table": "v_national_daily", **r}
               for r in _compare(old_nat, v_nat, "date", {c: c for c in _NATIONAL_COLS})])
    ok = all(r["null_mismatch"] == 0 and r["max_rel_diff"] <= tol for r in rows)

    report_dir.mkdir(parents=True, exist_ok=True)
    lines = ["# Reconciliation: SQL views vs. original notebook outputs", "",
             f"Tolerance: relative difference <= {tol:g}. Result: **{'match' if ok else 'MISMATCH'}**", "",
             "| View | Column | Rows | Null mismatches | Max relative difference |", "|---|---|---|---|---|"]
    lines += [f"| {r['table']} | {r['column']} | {r['rows']} | {r['null_mismatch']} | {r['max_rel_diff']:.2e} |"
              for r in rows]
    (report_dir / "reconciliation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("reconcile: %s columns compared, %s", len(rows), "match" if ok else "MISMATCH")
    return {"skipped": False, "match": ok, "columns": len(rows)}
