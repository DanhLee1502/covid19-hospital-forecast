"""Stage 1 (bronze): collect the per-state source files and keep only the columns we use.

The source files have ~600 columns (age, sex and vaccine-brand breakdowns, search trends).
Ingestion is idempotent: files already on disk are reused unless ``force`` is set, every file is
fingerprinted with SHA-256 in a manifest, and a schema check fails fast if a column disappears.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import SOURCE_BASE_URL, STATES, Paths

log = logging.getLogger(__name__)

# Columns kept from the source, grouped as in the original study.
SOURCE_COLUMNS: list[str] = [
    # identifiers and time
    "date", "location_key", "subregion1_code", "subregion1_name",
    # epidemiology
    "new_confirmed", "new_deceased", "new_tested",
    "cumulative_confirmed", "cumulative_deceased", "cumulative_tested",
    # hospital
    "new_hospitalized_patients", "current_hospitalized_patients", "current_intensive_care_patients",
    # vaccination
    "new_persons_vaccinated", "new_persons_fully_vaccinated", "new_vaccine_doses_administered",
    "cumulative_persons_vaccinated", "cumulative_persons_fully_vaccinated",
    "cumulative_vaccine_doses_administered",
    # policy (Oxford tracker)
    "stringency_index", "school_closing", "workplace_closing", "cancel_public_events",
    "restrictions_on_gatherings", "stay_at_home_requirements", "facial_coverings",
    "vaccination_policy",
    # mobility (Google)
    "mobility_retail_and_recreation", "mobility_grocery_and_pharmacy", "mobility_parks",
    "mobility_transit_stations", "mobility_workplaces", "mobility_residential",
    # population and geography
    "population", "area_sq_km", "life_expectancy", "latitude", "longitude",
    # weather
    "average_temperature_celsius", "relative_humidity",
]


# Without these the pipeline cannot run. Other columns may be absent for a state
# (DC has no mobility or life-expectancy data): they are added as NaN and recorded in the manifest.
REQUIRED_COLUMNS = {"date", "location_key", "subregion1_code", "subregion1_name", "new_confirmed",
                    "new_deceased", "current_hospitalized_patients", "population", "area_sq_km"}


class SchemaError(RuntimeError):
    """A source file is missing columns the pipeline depends on."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path, retries: int = 3) -> None:
    """Download to a temporary file, then rename, so a failed run never leaves a half file."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "covidpipe"})
            with urllib.request.urlopen(req, timeout=60) as r, tmp.open("wb") as f:
                shutil.copyfileobj(r, f)
            os.replace(tmp, dest)
            return
        except OSError as exc:  # network errors subclass OSError
            log.warning("download %s failed (attempt %d/%d): %s", url, attempt, retries, exc)
            time.sleep(2 * attempt)
    raise RuntimeError(f"could not download {url}")


def collect_files(paths: Paths, source: str = "local", local_dir: Path | None = None,
                  force: bool = False, states: list[str] = STATES) -> list[dict]:
    """Make sure one raw CSV per state is on disk. Returns one manifest entry per state."""
    paths.raw_csv.mkdir(parents=True, exist_ok=True)
    entries = []
    for st in states:
        dest = paths.raw_csv / f"US_{st}.csv"
        have = dest.exists() and dest.stat().st_size > 0
        if have and not force:
            action = "cached"
        elif source == "remote":
            _download(f"{SOURCE_BASE_URL}US_{st}.csv", dest)
            action = "downloaded"
        elif source == "local":
            if local_dir is None:
                raise FileNotFoundError(f"{dest} is missing and no --local-dir was given")
            shutil.copy2(Path(local_dir) / f"US_{st}.csv", dest)
            action = "copied"
        else:
            raise ValueError(f"unknown source {source!r}")
        entries.append({"state": st, "file": dest.name, "bytes": dest.stat().st_size,
                        "sha256": _sha256(dest), "action": action})
    return entries


def read_raw(paths: Paths, states: list[str] = STATES) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Read the kept columns from every state file and check the schema.

    Returns the data and, per state, the optional columns that were absent and filled with NaN."""
    wanted = set(SOURCE_COLUMNS)
    frames, absent = [], {}
    for st in states:
        f = paths.raw_csv / f"US_{st}.csv"
        d = pd.read_csv(f, usecols=lambda c: c in wanted, low_memory=False)
        missing = wanted - set(d.columns)
        if missing & REQUIRED_COLUMNS:
            raise SchemaError(f"{f.name} is missing required columns: {sorted(missing & REQUIRED_COLUMNS)}")
        if missing:
            absent[st] = sorted(missing)
            log.warning("%s has no %s: filled with NaN", f.name, sorted(missing))
        frames.append(d.reindex(columns=SOURCE_COLUMNS))
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    return df, absent


def run(paths: Paths, source: str = "local", local_dir: Path | None = None,
        force: bool = False, states: list[str] = STATES) -> pd.DataFrame:
    entries = collect_files(paths, source, local_dir, force, states)
    df, absent = read_raw(paths, states)
    paths.bronze.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(paths.bronze, index=False)
    manifest = {
        "ingested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": source if any(e["action"] != "cached" for e in entries) else "cache",
        "source_url": SOURCE_BASE_URL,
        "rows": len(df), "columns": len(df.columns),
        "date_min": str(df["date"].min().date()), "date_max": str(df["date"].max().date()),
        "optional_columns_absent": absent,
        "files": entries,
    }
    paths.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    actions = pd.Series([e["action"] for e in entries]).value_counts().to_dict()
    log.info("ingest: %s files %s -> %s rows x %s cols", len(entries), actions, len(df), len(df.columns))
    return df
