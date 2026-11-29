"""Validate outputs recorded by the CT training runner."""

import json
from pathlib import Path


def validate_training_result(
    result_path: Path,
    expected_run_id: str,
) -> dict:
    """Check run identity, model files, and evaluation metrics."""
    result_path = Path(result_path)

    if not expected_run_id:
        raise ValueError("Expected run_id must not be empty")

    if not result_path.is_file():
        raise FileNotFoundError(
            f"Training result is missing: {result_path}"
        )

    result = json.loads(result_path.read_text(encoding="utf-8-sig"))
    if not isinstance(result, dict):
        raise ValueError("Training result must be a JSON object")

    if result.get("run_id") != expected_run_id:
        raise ValueError("Training result run_id does not match")

    output_dir = result_path.resolve().parent

    def checked_file(value: object) -> Path:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Output path must be a non-empty string")

        relative_path = Path(value)
        if relative_path.is_absolute():
            raise ValueError("Output paths must be relative")

        path = (output_dir / relative_path).resolve()
        if not path.is_relative_to(output_dir):
            raise ValueError("Output file must be inside the run directory")

        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Output file is missing or empty: {path}")

        return path

    model_files = result.get("model_files")
    if not isinstance(model_files, list) or not model_files:
        raise ValueError("At least one model file is required")

    model_paths = [checked_file(value) for value in model_files]
    metrics_path = checked_file(result.get("metrics_file"))

    if metrics_path in model_paths:
        raise ValueError("Model files and metrics file must be separate")

    metrics = json.loads(metrics_path.read_text(encoding="utf-8-sig"))
    if not isinstance(metrics, dict):
        raise ValueError("Metrics must be a JSON object")

    hit_rate = metrics.get("hit_rate_at_50", metrics.get("hit_rate"))
    if isinstance(hit_rate, bool) or not isinstance(hit_rate, (int, float)):
        raise ValueError("HitRate must be numeric")
    if not 0 <= hit_rate <= 1:
        raise ValueError("HitRate must be within [0, 1]")

    return {
        "run_id": expected_run_id,
        "model_files": [str(path) for path in model_paths],
        "metrics_file": str(metrics_path),
        "hit_rate": float(hit_rate),
    }