"""The pipeline stages, each reading the previous stage's output from disk.

Every stage can run on its own (``python -m covidpipe clean``), and ``run`` chains them.
A JSON run log records what each stage did and how long it took.
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import clean as clean_mod
from . import ingest, quality, warehouse
from .config import Paths

log = logging.getLogger(__name__)


def stage_ingest(paths: Paths, source: str = "local", local_dir: Path | None = None,
                 force: bool = False) -> dict:
    df = ingest.run(paths, source=source, local_dir=local_dir, force=force)
    return {"rows": len(df), "columns": len(df.columns)}


def stage_clean(paths: Paths) -> dict:
    bronze = pd.read_parquet(paths.bronze)
    df, stats = clean_mod.clean(bronze)
    paths.silver.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(paths.silver, index=False)
    paths.reports.mkdir(parents=True, exist_ok=True)
    (paths.reports / "cleaning_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def stage_check(paths: Paths) -> dict:
    df = pd.read_parquet(paths.silver)
    checks = quality.run_checks(df)
    quality.write_report(checks, paths.reports)
    quality.assert_ok(checks)
    return {"checks": len(checks), "failed_errors": 0,
            "failed_warnings": sum(not c.passed for c in checks)}


def stage_load(paths: Paths) -> dict:
    df = pd.read_parquet(paths.silver)
    counts = warehouse.build(df, paths.warehouse)
    rec = warehouse.reconcile(paths.warehouse, paths.legacy_reference, paths.reports)
    if not rec.get("skipped") and not rec["match"]:
        raise RuntimeError("SQL views do not match the original outputs; see reports/reconciliation.md")
    return {**counts, "reconciliation": rec}


def stage_backtest(paths: Paths, quick: bool = False) -> dict:
    from .forecast import backtest  # heavy imports only when needed
    return backtest.run(paths, quick=quick)


STAGES = {"ingest": stage_ingest, "clean": stage_clean, "check": stage_check,
          "load": stage_load, "backtest": stage_backtest}


def run_stages(names: list[str], paths: Paths, **opts) -> dict:
    record = {"started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "stages": []}
    try:
        for name in names:
            kwargs = {k: v for k, v in opts.items()
                      if k in STAGES[name].__code__.co_varnames[:STAGES[name].__code__.co_argcount]}
            t0 = time.perf_counter()
            log.info("stage %s ...", name)
            out = STAGES[name](paths, **kwargs)
            secs = round(time.perf_counter() - t0, 2)
            record["stages"].append({"stage": name, "status": "ok", "seconds": secs, "result": out})
            log.info("stage %s done in %.1fs", name, secs)
        record["status"] = "ok"
    except Exception as exc:
        record["stages"].append({"stage": name, "status": "failed", "error": str(exc)})
        record["status"] = "failed"
        raise
    finally:
        paths.reports.mkdir(parents=True, exist_ok=True)
        (paths.reports / "pipeline_run.json").write_text(
            json.dumps(record, indent=2, default=str), encoding="utf-8")
    return record
