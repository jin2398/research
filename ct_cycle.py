"""Collect durable API/simulator events, optionally train and request deployment."""
import argparse
import csv
import json
import os
import shlex
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock, Timeout
from ct_config import load_ct_paths
from ct_ingest import merge_logs
from ct_monitor import monitor_once
from src.serving.event_log import export_snapshot
from src.serving.model_release import request_release, read_json, release_dir

ROOT = Path(__file__).resolve().parent


def initialize_baseline():
    paths = load_ct_paths()
    target = paths['logs_path']
    paths['state_path'].parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(paths['state_path']) + '.cycle.lock', timeout=0):
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            original = ROOT / 'data/behavior_logs.csv'
            with TemporaryDirectory(dir=target.parent) as directory:
                temp = Path(directory) / 'baseline.csv'
                shutil.copyfile(original, temp)
                temp.replace(target)
        return monitor_once(target, paths['metrics_path'], paths['state_path'], initialize_baseline=True)


def run_once(*, train=False, deploy=False, training_timeout_sec=7200):
    paths = load_ct_paths()
    paths['state_path'].parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(paths['state_path']) + '.cycle.lock', timeout=0):
        target = paths['logs_path']
        if not target.is_file():
            raise FileNotFoundError('Initialize CT first: python ct_cycle.py --init-baseline')
        ingestion = {}
        # A consistent SQLite export prevents API writers from racing CSV ingestion.
        with target.open(encoding='utf-8-sig', newline='') as handle:
            columns = next(csv.reader(handle))
        with TemporaryDirectory(dir=target.parent, prefix='.api_events_') as directory:
            snapshot = Path(directory) / 'events.csv'
            export_snapshot(snapshot, columns)
            ingestion['api'] = merge_logs(snapshot, target)
        simulator = ROOT / 'data/simulated_logs.csv'
        if simulator.exists():
            ingestion['simulator'] = merge_logs(simulator, target)
        argv = [sys.executable, str(ROOT / 'ct_train.py')]
        command = (subprocess.list2cmdline(argv) if os.name == 'nt' else shlex.join(argv)) if train else None
        status = monitor_once(target, paths['metrics_path'], paths['state_path'],
            train_command=command, initialize_baseline=False, training_timeout_sec=training_timeout_sec)
        if deploy and status.get('last_training_result_path'):
            request_release(ROOT, Path(status['last_training_result_path']), status['model_version'])
        deployment = read_json(release_dir(ROOT) / 'status.json')
        active = read_json(release_dir(ROOT) / 'active.json')
    return {'ingestion': ingestion, 'monitor': status, 'deployment': deployment, 'active_model': active}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--interval-sec', type=int, default=60)
    parser.add_argument('--train', action='store_true', help='Train only when the existing 10,000-row threshold is met')
    parser.add_argument('--deploy', action='store_true', help='Ask the API to validate and activate the latest trained run')
    parser.add_argument('--training-timeout-sec', type=int, default=7200)
    parser.add_argument('--init-baseline', action='store_true', help='Initialize before collecting new events; never resets an existing baseline')
    args = parser.parse_args()
    if args.interval_sec < 1 or args.training_timeout_sec < 1:
        parser.error('Intervals and timeouts must be positive')
    if args.init_baseline:
        print(json.dumps(initialize_baseline(), ensure_ascii=False, indent=2))
        return
    try:
        while True:
            try:
                result = run_once(train=args.train, deploy=args.deploy, training_timeout_sec=args.training_timeout_sec)
            except (OSError, ValueError, RuntimeError, csv.Error, sqlite3.Error, Timeout) as exc:
                print(json.dumps({'cycle_error': str(exc), 'will_retry': args.watch}, ensure_ascii=False), flush=True)
                if not args.watch:
                    raise SystemExit(1) from exc
            else:
                print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
            if not args.watch:
                break
            time.sleep(args.interval_sec)
    except KeyboardInterrupt:
        print('CT collection and monitoring stopped.', flush=True)


if __name__ == '__main__':
    main()
