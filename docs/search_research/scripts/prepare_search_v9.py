"""Freeze unused catalog queries for the next re-ranking comparison."""

from pathlib import Path

from scripts.prepare_search_v7 import CONFIG_PATH, FOLDER as V7, PRIOR_PATHS, V6, freeze
from scripts.prepare_search_v8 import FOLDER as V8

FOLDER = Path("data/search_eval/v9_image_20261127")


if __name__ == "__main__":
    freeze(FOLDER, {"test": 500}, (*PRIOR_PATHS, V6 / "test/queries.jsonl",
          V7 / "valid/queries.jsonl", V7 / "test/queries.jsonl", V8 / "test/queries.jsonl"),
          "v9-image-catalog-20261127")
