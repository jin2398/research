"""Run existing training inside a dedicated CT directory."""

import argparse
import csv
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import yaml

from ct_evaluation import batched_evaluation
from ct_training_config import PROJECT_ROOT, prepare_training_config
from ct_training_result import validate_training_result


def use_snapshot(config_path: Path, snapshot: Path) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["data"]["events_path"] = str(snapshot)
    config_path.write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()

    names = (
        "CT_RUN_ID", "CT_OUTPUT_DIR", "CT_RESULT_PATH",
        "CT_LOGS_PATH", "CT_LOG_COUNT",
    )
    missing = [name for name in names if not os.environ.get(name, "").strip()]
    if missing:
        parser.error("Missing CT environment: " + ", ".join(missing))

    run_id = os.environ["CT_RUN_ID"]
    run_dir = Path(os.environ["CT_OUTPUT_DIR"]).resolve()
    result_path = Path(os.environ["CT_RESULT_PATH"]).resolve()
    logs_path = Path(os.environ["CT_LOGS_PATH"]).resolve()
    expected_count = int(os.environ["CT_LOG_COUNT"])
    if run_dir.name != run_id or result_path != run_dir / "result.json":
        raise ValueError("Invalid CT run directory or result path")
    if expected_count < 1:
        raise ValueError("Training requires a non-empty source log")

    generated = prepare_training_config(run_dir, logs_path)
    snapshot = run_dir / "behavior_logs.snapshot.csv"
    before = logs_path.stat()
    shutil.copyfile(logs_path, snapshot)
    after = logs_path.stat()
    before_stamp = (before.st_size, before.st_mtime_ns, before.st_ino)
    after_stamp = (after.st_size, after.st_mtime_ns, after.st_ino)
    if before_stamp != after_stamp:
        raise ValueError("Source log changed while creating the snapshot")
    with snapshot.open("r", encoding="utf-8-sig", newline="") as handle:
        actual_count = max(0, sum(1 for _ in csv.reader(handle)) - 1)
    if actual_count != expected_count:
        raise ValueError("Snapshot row count differs from the CT trigger count")
    with snapshot.open("rb") as handle:
        snapshot_hash = hashlib.file_digest(handle, "sha256").hexdigest()

    config = use_snapshot(generated, snapshot)
    if config["evaluation"].get("run_stage3"):
        rerank = use_snapshot(
            Path(config["evaluation"]["rerank_config"]), snapshot
        )
        encoder_path = rerank["session"].get("encoder_config")
        if encoder_path:
            use_snapshot(Path(encoder_path), snapshot)

    if args.prepare_only:
        print(json.dumps({
            "prepared_only": True,
            "run_id": run_id,
            "source_rows": actual_count,
            "config_path": str(generated),
        }, ensure_ascii=False, indent=2))
        return

    old_pythonpath = os.environ.get("PYTHONPATH", "")
    os.environ["PYTHONPATH"] = str(PROJECT_ROOT) + (
        os.pathsep + old_pythonpath if old_pythonpath else ""
    )
    previous_cwd = Path.cwd()
    try:
        os.chdir(run_dir)
        from src.recommendation.pipeline import retrain
        from src.recommendation.dataset import RetrievalRankingConfig

        with batched_evaluation(batch_size=4096):
            retrain(RetrievalRankingConfig.from_yaml(generated))
    finally:
        os.chdir(previous_cwd)

    artifacts = (
        "two_tower.pt", "deepfm.pt", "encoders.json",
        "item_embeddings.npy", "items.index",
        "user_state.pkl", "popularity.npy",
    )
    result = {
        "run_id": run_id,
        "model_files": [f"model/{name}" for name in artifacts],
        "metrics_file": "recommendation_metrics.json",
        "source_log_path": str(logs_path),
        "source_log_count": actual_count,
        "snapshot_file": snapshot.name,
        "snapshot_sha256": snapshot_hash,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    pending = run_dir / "result.pending.json"
    pending.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    validate_training_result(pending, run_id)
    pending.replace(result_path)
    print(f"CT result validated: {result_path}", flush=True)


if __name__ == "__main__":
    main()