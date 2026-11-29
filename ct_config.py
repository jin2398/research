"""CT CLI와 대시보드에서 사용하는 공통 경로 설정."""

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "config" / "ct.json"

REQUIRED_KEYS = {
    "logs_path",
    "metrics_path",
    "state_path",
}


def load_ct_paths() -> dict[str, Path]:
    """설정을 검증하고 프로젝트 루트 기준 절대경로로 반환한다."""
    with CONFIG_PATH.open("r", encoding="utf-8-sig") as handle:
        config = json.load(handle)

    if not isinstance(config, dict):
        raise ValueError("CT 설정은 JSON 객체여야 합니다.")

    missing_keys = REQUIRED_KEYS - config.keys()
    if missing_keys:
        raise ValueError(
            f"CT 설정에 필수 항목이 없습니다: {sorted(missing_keys)}"
        )

    unknown_keys = config.keys() - REQUIRED_KEYS
    if unknown_keys:
        raise ValueError(
            f"CT 설정에 알 수 없는 항목이 있습니다: {sorted(unknown_keys)}"
        )

    paths = {}

    for key in REQUIRED_KEYS:
        value = config[key]

        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key}는 비어 있지 않은 경로 문자열이어야 합니다.")

        paths[key] = (PROJECT_ROOT / value.strip()).resolve()

    return paths