"""Freeze a fresh group of catalog photo requests for the texture experiment."""

from pathlib import Path

from scripts.prepare_search_v7 import CONFIG_PATH, FOLDER as V7, PRIOR_PATHS, V6, freeze
from scripts.prepare_search_v8 import FOLDER as V8
from scripts.prepare_search_v9 import FOLDER as V9

FOLDER = Path("data/search_eval/v10_image_20261127")


if __name__ == "__main__":
    freeze(FOLDER, {"test": 500}, (*PRIOR_PATHS, V6 / "test/queries.jsonl",
          V7 / "valid/queries.jsonl", V7 / "test/queries.jsonl", V8 / "test/queries.jsonl",
          V9 / "test/queries.jsonl"), "v10-image-catalog-20261127",
          partition_map={"valid": "test", "test": "test"})
