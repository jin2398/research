"""Collect simulator logs, then update CT status without running training."""
import argparse
import csv
import json
import sqlite3
import time
from pathlib import Path

from filelock import FileLock, Timeout
from ct_config import load_ct_paths
from ct_ingest import merge_logs
from ct_monitor import monitor_once

ROOT = Path(__file__).resolve().parent


def run_once():
    paths = load_ct_paths()
    paths["state_path"].parent.mkdir(parents=True, exist_ok=True)

    with FileLock(str(paths["state_path"]) + ".cycle.lock", timeout=0):
        ingestion = merge_logs(
            ROOT / "data/simulated_logs.csv",
            paths["logs_path"],
        )

        status = monitor_once(
            logs_path=paths["logs_path"],
            metrics_path=paths["metrics_path"],
            state_path=paths["state_path"],
            train_command=None,
            initialize_baseline=False,
        )

    return {"ingestion": ingestion, "monitor": status}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval-sec", type=int, default=60)
    args = parser.parse_args()

    if args.interval_sec < 1:
        parser.error("--interval-sec must be >= 1")

    try:
        while True:
            try:
                result = run_once()
            except (
                OSError, ValueError, csv.Error, sqlite3.Error, Timeout
            ) as exc:
                print(json.dumps({
                    "cycle_error": str(exc),
                    "will_retry": args.watch,
                }, ensure_ascii=False, indent=2), flush=True)

                if not args.watch:
                    raise SystemExit(1) from exc
            else:
                print(
                    json.dumps(result, ensure_ascii=False, indent=2),
                    flush=True,
                )

            if not args.watch:
                break

            time.sleep(args.interval_sec)

    except KeyboardInterrupt:
        print("CT collection and monitoring stopped.", flush=True)


if __name__ == "__main__":
    main()