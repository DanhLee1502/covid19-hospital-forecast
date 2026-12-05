"""Command line: python -m covidpipe {ingest,clean,check,load,backtest,run} [options]."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config import Paths
from .pipeline import STAGES, run_stages


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="covidpipe", description=__doc__)
    p.add_argument("stage", choices=[*STAGES, "run"], help="stage to run; 'run' runs all of them")
    p.add_argument("--source", choices=["local", "remote"], default="local",
                   help="where to get missing raw files: a local folder or the public bucket")
    p.add_argument("--local-dir", type=Path, help="folder holding US_XX.csv files (with --source local)")
    p.add_argument("--force", action="store_true", help="fetch raw files again even if cached")
    p.add_argument("--quick", action="store_true", help="fewer backtest origins and trees (for CI)")
    p.add_argument("--root", type=Path, help="project folder (default: this repository)")
    a = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    paths = Paths(a.root) if a.root else Paths()
    names = list(STAGES) if a.stage == "run" else [a.stage]
    try:
        run_stages(names, paths, source=a.source, local_dir=a.local_dir, force=a.force, quick=a.quick)
    except Exception as exc:  # the run log already records the failure
        logging.getLogger("covidpipe").error("pipeline failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
