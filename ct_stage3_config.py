"""Create CT-only copies of Stage 3 configuration files."""

from pathlib import Path
import yaml


def prepare_stage3_config(config: dict, run_dir: Path, project_root: Path) -> None:
    evaluation = config["evaluation"]
    if not evaluation.get("run_stage3"):
        return

    def input_file(value: str) -> str:
        path = (project_root / value).resolve()
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Stage 3 input is missing or empty: {path}")
        return str(path)

    def read_config(value: str) -> dict:
        path = Path(input_file(value))
        data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError(f"Expected a YAML mapping: {path}")
        return data

    def write_config(name: str, data: dict) -> str:
        path = run_dir / name
        with path.open("x", encoding="utf-8") as handle:
            yaml.safe_dump(data, handle, allow_unicode=True, sort_keys=False)
        return str(path.resolve())

    rerank = read_config(evaluation["rerank_config"])
    for key in ("events_path", "products_path", "catalog_path"):
        if rerank["data"].get(key):
            rerank["data"][key] = input_file(rerank["data"][key])
    if Path(rerank["data"]["events_path"]) != Path(config["data"]["events_path"]):
        raise ValueError("Stage 3 and Stage 1/2 log paths do not match")

    clip_value = rerank["data"].get("clip_artifacts_dir")
    if clip_value:
        clip_dir = (project_root / clip_value).resolve()
        input_file(str(clip_dir / "products.index"))
        input_file(str(clip_dir / "products.jsonl"))
        rerank["data"]["clip_artifacts_dir"] = str(clip_dir)

    encoder_value = rerank["session"].get("encoder_config")
    if encoder_value:
        encoder = read_config(encoder_value)
        for key in ("events_path", "products_path", "clip_artifacts_dir"):
            if encoder["data"].get(key):
                encoder["data"][key] = str(
                    (project_root / encoder["data"][key]).resolve()
                )
        encoder["output"]["model_path"] = input_file(encoder["output"]["model_path"])
        encoder["output"]["report_path"] = str(run_dir / "session_encoder_report.json")
        rerank["session"]["encoder_config"] = write_config("session_encoder.yaml", encoder)

    store = rerank.get("exploration", {}).get("store", {})
    if "path" in store:
        store["path"] = str(run_dir / "bandit_state.json")
    evaluation["rerank_config"] = write_config("rerank.yaml", rerank)