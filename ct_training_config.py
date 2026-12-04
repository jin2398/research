"""Prepare a separate Stage 1/2 configuration for a CT run."""

from pathlib import Path
from ct_stage3_config import prepare_stage3_config
from ct_config import load_ct_paths
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent


def prepare_training_config(
    run_dir: Path,
    expected_logs_path: Path,
    config_path: Path | None = None,
) -> Path:
    source = config_path or PROJECT_ROOT / "config" / "retrieval_ranking.yaml"
    config = yaml.safe_load(Path(source).read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict):
        raise ValueError("Training config must be a YAML mapping")

    for key in ("events_path", "catalog_path", "products_path"):
        path = (PROJECT_ROOT / config["data"][key]).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Training input is missing: {path}")
        config["data"][key] = str(path)

    expected = (PROJECT_ROOT / expected_logs_path).resolve()

    if expected != load_ct_paths()["logs_path"].resolve():
        raise ValueError(
            "Requested training log does not match config/ct.json"
        )

    if not expected.is_file() or expected.stat().st_size == 0:
        raise FileNotFoundError(
            f"CT training log is missing or empty: {expected}"
        )

    evaluation = config["evaluation"]
    if evaluation.get("run_stage3"):
        rerank = (PROJECT_ROOT / evaluation["rerank_config"]).resolve()
        if not rerank.is_file():
            raise FileNotFoundError(f"Stage 3 config is missing: {rerank}")
        evaluation["rerank_config"] = str(rerank)

    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    if any(run_dir.iterdir()):
        raise ValueError("CT run directory must be empty")

    model_dir = run_dir / "model"
    model_dir.mkdir()
    config["output"]["dir"] = str(model_dir)
    evaluation["report_path"] = str(run_dir / "retrieval_ranking_eval.json")
    evaluation["dashboard_metrics_path"] = str(
        run_dir / "recommendation_metrics.json"
    )

    prepare_stage3_config(config, run_dir, PROJECT_ROOT)

        # CT 실행 폴더에 생성한 설정만 통합 로그로 연결합니다.
    config["data"]["events_path"] = str(expected)

    if evaluation.get("run_stage3"):
        rerank_path = Path(evaluation["rerank_config"]).resolve()

        if rerank_path.parent != run_dir:
            raise ValueError(
                "CT must only edit generated Stage 3 configs"
            )

        rerank = yaml.safe_load(
            rerank_path.read_text(encoding="utf-8")
        )
        rerank["data"]["events_path"] = str(expected)

        encoder_value = rerank["session"].get("encoder_config")
        if encoder_value:
            encoder_path = Path(encoder_value).resolve()

            if encoder_path.parent != run_dir:
                raise ValueError(
                    "CT must only edit generated encoder configs"
                )

            encoder = yaml.safe_load(
                encoder_path.read_text(encoding="utf-8")
            )
            encoder["data"]["events_path"] = str(expected)

            encoder_path.write_text(
                yaml.safe_dump(
                    encoder,
                    allow_unicode=True,
                    sort_keys=False,
                ),
                encoding="utf-8",
            )

        rerank_path.write_text(
            yaml.safe_dump(
                rerank,
                allow_unicode=True,
                sort_keys=False,
            ),
            encoding="utf-8",
        )

    generated = run_dir / "retrieval_ranking.yaml"
    with generated.open("x", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, allow_unicode=True, sort_keys=False)
    return generated