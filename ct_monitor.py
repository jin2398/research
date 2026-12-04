"""CodiSay CT monitor (CLI): log growth trigger, HitRate alarm, version history.

Safety: on first run, register existing logs with --init-baseline. Never invoke
an unspecified training command. Versions change only after command exit code 0.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shlex
import subprocess
import time
import os
from uuid import uuid4
from filelock import FileLock, Timeout as FileLockTimeout
from ct_training_result import validate_training_result
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from ct_config import load_ct_paths

HIT_RATE_THRESHOLD = 0.20
NEW_LOGS_THRESHOLD = 10_000
DEFAULT_VERSION = "v1.0"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def count_log_rows(path: Path) -> int:
    """Count CSV data rows, ignoring the header; handles UTF-8 BOM."""
    if not path.is_file():
        return 0
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return max(0, sum(1 for _ in csv.reader(handle)) - 1)


def read_hit_rate(path: Path) -> Optional[float]:
    """Accept verified external recommendation metrics, never fabricate scores."""
    from src.serving.model_release import active_metrics
    if path.resolve() == load_ct_paths()["metrics_path"]:
        path = active_metrics(Path(__file__).resolve().parent) or path
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("Metrics JSON must be an object")
    value = data.get("hit_rate_at_50", data.get("hit_rate"))
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("HitRate must be numeric")
    rate = float(value)
    if not 0 <= rate <= 1:
        raise ValueError("HitRate must be in [0, 1]")
    return rate


def read_state(path: Path) -> dict:
    if not path.is_file():
        return {"model_version": DEFAULT_VERSION, "last_trained_log_count": 0,
                "baseline_initialized": False, "history": []}
    state = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(state, dict):
        raise ValueError("CT state must be a JSON object")
    state.setdefault("model_version", DEFAULT_VERSION)
    state.setdefault("last_trained_log_count", 0)
    state.setdefault("history", [])
    # Backwards compatibility with state files from previous app versions.
    state.setdefault("baseline_initialized", "last_observed_log_count" in state)
    return state


def write_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def bump_minor_version(version: str) -> str:
    match = re.fullmatch(r"v(\d+)\.(\d+)", version)
    if not match:
        raise ValueError("Expected version format: v1.0")
    return f"v{match.group(1)}.{int(match.group(2)) + 1}"


def _event(state: dict, kind: str, detail: str) -> None:
    state.setdefault("history", []).append({"at_utc": _now(), "event": kind,
                                              "detail": detail,
                                              "model_version": state["model_version"]})
    state["history"] = state["history"][-100:]


def assess_ct(hit_rate: Optional[float], new_logs: int, *, baseline_initialized: bool = True) -> dict:
    """Pure assessment used by CLI and in-memory dashboard simulation."""
    if hit_rate is not None and (isinstance(hit_rate, bool) or not 0 <= hit_rate <= 1):
        raise ValueError("HitRate must be within [0, 1] or missing")
    if new_logs < 0:
        raise ValueError("new_logs cannot be negative")
    return {
        "performance_alert": hit_rate is not None and hit_rate <= HIT_RATE_THRESHOLD,
        "training_due": bool(baseline_initialized and new_logs >= NEW_LOGS_THRESHOLD),
        "hit_rate": hit_rate,
        "new_logs_since_training": new_logs,
    }
def monitor_once(
    logs_path: Path,
    metrics_path: Path,
    state_path: Path,
    train_command: Optional[str] = None,
    initialize_baseline: bool = False,
    training_timeout_sec: int = 1800,
) -> dict:
    state_path = Path(state_path).resolve()
    state_path.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(state_path) + ".lock")
    try:
        lock.acquire(timeout=0)
    except FileLockTimeout as exc:
        raise BlockingIOError(
            f"CT 상태 파일을 다른 실행이 사용 중입니다: {state_path}"
        ) from exc

    try:
        return _monitor_once_unlocked(
            logs_path=logs_path,
            metrics_path=metrics_path,
            state_path=state_path,
            train_command=train_command,
            initialize_baseline=initialize_baseline,
            training_timeout_sec=training_timeout_sec,
        )
    finally:
        lock.release()

def _monitor_once_unlocked(
    logs_path: Path,
    metrics_path: Path,
    state_path: Path,
    train_command: Optional[str] = None,
    initialize_baseline: bool = False,
    training_timeout_sec: int = 1800,
) -> dict:
    """Persist a single CT check. Real training only via CLI trusted command.

    The first check never treats pre-existing 1,000,000 synthetic logs as new:
    baseline registration is required before counting any new records.
    """
    if training_timeout_sec < 1:
        raise ValueError("training_timeout_sec must be >= 1")
    state = read_state(state_path)

    if not logs_path.is_file():
        raise FileNotFoundError(
            f"Log CSV is missing; CT state preserved: {logs_path}"
        )

    count = count_log_rows(logs_path)
    hit_rate = read_hit_rate(metrics_path)
    notifications: list[str] = []
    previously_due = bool(state.get("training_due"))
    previously_alert = bool(state.get("performance_alert"))
    last_trained = int(state["last_trained_log_count"])

    if not logs_path.is_file():
        notifications.append(f"Log CSV is missing: {logs_path}")
    if not state["baseline_initialized"] and not initialize_baseline:
        notifications.append("Baseline not initialized. Run --init-baseline first; no training executed.")
    if initialize_baseline:
        if not logs_path.is_file():
            notifications.append("Cannot initialize baseline: log CSV is missing.")
        elif state["baseline_initialized"]:
            notifications.append("Baseline already initialized; reset blocked to avoid losing new-log progress.")
        else:
            last_trained = count
            state["baseline_initialized"] = True
            _event(state, "baseline_initialized", f"Existing {count:,} log rows registered")
            notifications.append(f"Initialized baseline at {count:,} existing rows.")

    previous_count = max(
        last_trained,
        int(state.get("last_observed_log_count", last_trained)),
    )

    if state["baseline_initialized"] and count < previous_count:
        raise ValueError(
            f"Log row count decreased ({previous_count} -> {count}); "
            "CT state preserved. Check log rotation/replacement."
        )

    new_logs = max(0, count - last_trained) if state["baseline_initialized"] else 0
    assessment = assess_ct(hit_rate, new_logs, baseline_initialized=state["baseline_initialized"])
    if assessment["performance_alert"]:
        notifications.append(f"ALERT: HitRate@50 {hit_rate:.3f} <= {HIT_RATE_THRESHOLD:.2f}")
        if not previously_alert:
            _event(state, "performance_alert", f"HitRate@50={hit_rate:.3f}")
    if assessment["training_due"] and not previously_due:
        _event(state, "training_due", f"New log rows={new_logs:,}")

    trained = False
    training_error = None
    if assessment["training_due"]:
        if train_command and train_command.strip():
            try:
                next_version = bump_minor_version(state["model_version"])
                run_id = uuid4().hex
                run_dir = state_path.resolve().parent / "ct_runs" / run_id
                run_dir.mkdir(parents=True, exist_ok=False)
                result_path = run_dir / "result.json"

                env = os.environ.copy()
                env.update({
                    "CT_RUN_ID": run_id,
                    "CT_OUTPUT_DIR": str(run_dir),
                    "CT_RESULT_PATH": str(result_path),
                    "CT_LOGS_PATH": str(logs_path.resolve()),
                    "CT_LOG_COUNT": str(count),
                })
                command = (
                    train_command.strip()
                    if os.name == "nt"
                    else shlex.split(train_command)
                )
                if not command:
                    raise ValueError("empty train command")

                subprocess.run(
                    command,
                    check=True,
                    timeout=training_timeout_sec,
                    env=env,
                    shell=False,
                )
                verified = validate_training_result(result_path, run_id)
            except (
                subprocess.CalledProcessError,
                subprocess.TimeoutExpired,
                OSError,
                ValueError,
            ) as exc:
                training_error = str(exc)
                notifications.append(
                    f"Training or output validation failed; "
                    f"version unchanged: {training_error}"
                )
                _event(state, "training_failed", training_error)
            else:
                state["model_version"] = next_version
                last_trained = count
                new_logs = 0
                trained = True
                state["last_trained_at_utc"] = _now()
                state["last_training_run_id"] = run_id
                state["last_training_result_path"] = str(result_path)
                state["last_training_metrics_path"] = verified["metrics_file"]
                state["last_training_hit_rate"] = verified["hit_rate"]
                notifications.append(
                    f"Training outputs validated: version -> {next_version}"
                )
                _event(
                    state,
                    "training_completed",
                    f"Validated run={run_id}; {count:,} rows at trigger",
                )
        else:
            notifications.append(
                "Training due, but --train-command not set; "
                "no training executed."
            )

    state.update({
        "last_trained_log_count": last_trained,
        "last_observed_log_count": count,
        "new_logs_since_training": new_logs,
        "hit_rate": hit_rate,
        "performance_alert": assessment["performance_alert"],
        "training_due": bool(state["baseline_initialized"] and new_logs >= NEW_LOGS_THRESHOLD),
        "training_error": training_error,
        "alerts": notifications,
        "checked_at_utc": _now(),
    })
    write_state(state_path, state)
    return {**state, "trained": trained}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CodiSay continuous training monitor",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    try:
        ct_paths = load_ct_paths()
    except (OSError, ValueError) as exc:
        parser.error(f"CT 설정을 읽을 수 없습니다: {exc}")

    parser.add_argument(
        "--logs",
        type=Path,
        default=ct_paths["logs_path"],
        help="증가량을 감시할 로그 CSV 경로",
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=ct_paths["metrics_path"],
        help="추천 평가 지표 JSON 경로",
    )
    parser.add_argument(
        "--state",
        type=Path,
        default=ct_paths["state_path"],
        help="CT 기준점과 실행 이력을 저장할 JSON 경로",
    )

    parser.add_argument(
        "--train-command",
        type=str,
        default=None,
        help="Locally trusted model training command",
    )
    parser.add_argument(
        "--init-baseline",
        action="store_true",
        help="Register existing CSV rows as baseline (one-time)",
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Poll periodically",
    )
    parser.add_argument(
        "--interval-sec",
        type=int,
        default=60,
    )
    parser.add_argument(
        "--training-timeout-sec",
        type=int,
        default=1800,
    )

    args = parser.parse_args()
    if args.interval_sec < 1 or args.training_timeout_sec < 1:
        parser.error("--interval-sec and --training-timeout-sec must be >= 1")

    try:
        while True:
            try:
                status = monitor_once(
                    args.logs,
                    args.metrics,
                    args.state,
                    args.train_command,
                    args.init_baseline,
                    args.training_timeout_sec,
                )
            except (OSError, ValueError, csv.Error) as exc:
                error_status = {
                    "monitor_error": str(exc),
                    "checked_at_utc": _now(),
                    "will_retry": args.watch,
                }
                print(
                    json.dumps(error_status, ensure_ascii=False, indent=2),
                    flush=True,
                )

                if not args.watch:
                    raise SystemExit(1) from exc
            else:
                print(
                    json.dumps(status, ensure_ascii=False, indent=2),
                    flush=True,
                )
                args.init_baseline = False

            if not args.watch:
                break

            time.sleep(args.interval_sec)

    except KeyboardInterrupt:
        print("CT 모니터링을 종료합니다.", flush=True)


if __name__ == "__main__":
    main()
