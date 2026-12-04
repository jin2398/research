"""File-based CT release requests and one atomic active-model/metrics pointer.

The worker requests a release. Only the serving process may activate it after
loading and smoke-testing the candidate. Existing model files are never replaced.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from uuid import uuid4

from ct_training_result import validate_training_result


def release_dir(root: Path) -> Path:
    return root / "artifacts/ct_deployment"


def read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Invalid release document: {path}")
    return value


def atomic_json(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def resolve_result(root: Path, release: dict) -> Path:
    value = Path(release["result_path"])
    result = (root / value).resolve()
    if value.is_absolute() or not result.is_relative_to((root / "artifacts").resolve()):
        raise ValueError("Release result must be inside project artifacts")
    if result.parent.name != release["run_id"] or result.name != "result.json":
        raise ValueError("Release run directory does not match run_id")
    validate_training_result(result, release["run_id"])
    if not (result.parent / "retrieval_ranking.yaml").is_file():
        raise ValueError("Release retrieval_ranking.yaml is missing")
    return result


def request_release(root: Path, result: Path, version: str) -> dict:
    release = {"run_id": result.parent.name,
               "result_path": result.resolve().relative_to(root.resolve()).as_posix(),
               "model_version": version}
    resolve_result(root, release)
    directory = release_dir(root)
    # Idempotent cycle restart; a rejected request is retried explicitly, not every minute.
    for name in ("active.json", "request.json"):
        existing = read_json(directory / name)
        if existing and existing.get("run_id") == release["run_id"]:
            return existing
    release["request_id"] = uuid4().hex
    atomic_json(directory / "request.json", release)
    return release


def active_metrics(root: Path) -> Path | None:
    active = read_json(release_dir(root) / "active.json")
    if not active:
        return None
    result = resolve_result(root, active)
    return Path(validate_training_result(result, active["run_id"])["metrics_file"])
